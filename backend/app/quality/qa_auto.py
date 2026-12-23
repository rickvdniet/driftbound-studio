"""Automatic visual QA for a preview (phase 1).

Frames are composed in memory BEFORE encoding (codec start-up differences can't cause false alarms), at
half resolution and with grain switched off (grain is random per frame and would hide real jumps).
Every check reports what was measured, the target, and whether a failure blocks approval.
"""
from pathlib import Path

import cv2
import numpy as np

from app.media.animation.effects import REFERENCE_WIDTH, Shimmer
from app.media.rendering.render import build_effects, compose_frame, fit_image

SAMPLE_S = (0, 5, 15, 30, 45, 58)  # for a 60 s loop; longer/shorter loops scale these (see sample_frames)
LOOP_RATIO_MAX = 2.0          # region jump at the loop point vs normal frame-to-frame change
SEAM_PAIRS = 24               # normal frame steps sampled over the loop for the seam check (median)
SEAM_NATURAL_MAX = 4.0        # above this the loop point always fails, whatever the effect's own step range
VISIBLE_MIN = 0.25            # mean |diff| (0..255) in the effect's region, effect on vs off
PLUME_SOURCE_MIN = 0.10       # plume opacity just above its source, every sampled frame
PLUME_TOP_MAX = 0.02          # plume opacity at the top of its box (faded out)
LEAK_MAX_FRAC = 0.02          # changed pixels outside an effect's mask, relative to its mask area
STATIC_MAX = 1.5              # max |diff| (0..255) outside all effect areas
PUMP_WARN, PUMP_FAIL = 1.0, 3.0  # whole-frame mean brightness range over the loop (0..255)
SHIMMER_MIN_PX, SHIMMER_MAX_PX = 0.3, 6.0  # measured motion, in pixels of a 1920-wide frame
SWAY_MIN_PX, SWAY_MAX_PX = 1.0, 4.0        # tip displacement of a sway, px @1920
SWAY_COHERENCE_MIN = 0.8                   # correlation of each block's horizontal shift with the tip block
FLAKE_VISIBLE_MIN = 2.0                    # median peak change (0..255) at each visible particle, effect on vs off
FLASH_CLIP_MAX = 0.005                     # pixels a flash newly pushes to 254-255, share of its area
SYNC_TOL_S = 0.15                          # linked sound vs its visible cause: allowed timing slack beyond the delay


def sway_blocks(e, f_list, scale: float) -> dict:
    """Measure a sway effect as the viewer sees it: split its area into 6 blocks (3 bands from the pivot to the
    tips x left/right of the trunk line) and measure each block's shift along the bend direction (dense optical
    flow, mean over the block's mask) per frame. scale converts px of the measured frame to output px."""
    x0, y0, x1, y1 = e.roi
    ref = np.clip(e.base[y0:y1, x0:x1] * 255 + 0.5, 0, 255).astype(np.uint8).mean(axis=2).astype(np.uint8)
    along = ((e.gx - e.pivot[0]) * e.axis[0] + (e.gy - e.pivot[1]) * e.axis[1]) / e.reach
    side = (e.gx - e.pivot[0]) * e.perp[0] + (e.gy - e.pivot[1]) * e.perp[1]
    m = (e.mask[y0:y1, x0:x1] > 0.5) & (along > 0)
    if m.sum() < 60:
        return {"blocks": [], "shifts": np.zeros((0, len(f_list)))}
    qs = np.quantile(along[m], [0, 1 / 3, 2 / 3, 1])
    mid = float(np.median(side[m]))
    blocks, names = [], []
    for i, band in enumerate(("low", "mid", "top")):
        in_band = m & (along >= qs[i]) & (along <= qs[i + 1])
        for sname, sel in (("left", side < mid), ("right", side >= mid)):
            blocks.append(in_band & sel)
            names.append(f"{band} {sname}")
    blocks.append(m & (along >= np.quantile(along[m], 0.85)))  # the tips: outermost 15% of the crown
    names.append("tips")
    shifts = np.zeros((len(blocks), len(f_list)))
    for j, f in enumerate(f_list):
        cur = np.clip(e(e.base.copy(), f)[y0:y1, x0:x1] * 255 + 0.5, 0, 255).astype(np.uint8).mean(axis=2).astype(np.uint8)
        flow = cv2.calcOpticalFlowFarneback(ref, cur, None, 0.5, 3, 9, 3, 5, 1.1, 0)
        bend = flow[..., 0] * e.perp[0] + flow[..., 1] * e.perp[1]
        for i, blk in enumerate(blocks):
            shifts[i, j] = float(bend[blk].mean()) * scale if blk.any() else 0.0
    return {"blocks": names, "shifts": shifts}


def sway_report(e, render: dict, W: int) -> dict:
    """Coherence, wind lean and tip displacement of one sway effect (numbers in output px and px @1920).
    Blocks: low/mid/top x left/right. Every block is correlated with the mean of the two top blocks."""
    fps = render["fps"]
    f_list = list(range(0, e.T, max(1, fps // 4)))
    r = sway_blocks(e, f_list, render["width"] / W)
    sh = r["shifts"]
    if not len(sh):
        return {"ok": False}
    tip = sh[6]
    corr = []
    for x in sh[:6]:
        a, b = x - x.mean(), tip - tip.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        corr.append(float((a * b).sum() / den) if den > 1e-9 else 0.0)
    to1920 = REFERENCE_WIDTH / render["width"]
    p95 = float(np.abs(tip).max())  # peak over the loop = the sway's amplitude as seen at the tips
    return {"ok": True, "blocks": r["blocks"][:6], "shifts": sh[:6], "tip_shifts": tip, "times": [round(f / fps, 2) for f in f_list],
            "corr": corr, "mean": [float(x.mean()) for x in sh[:6]], "peak": [float(np.abs(x).max()) for x in sh[:6]],
            "tip_p95_out": p95, "tip_p95_1920": p95 * to1920, "tip_mean_1920": float(tip.mean()) * to1920,
            "lean": e.lean, "has_wind": e.gust is not None and abs(e.lean) > 1e-6}


def flake_visibility(e, delta: np.ndarray, f: int, lit_only: bool = False) -> list[float]:
    """Peak change at each particle that is inside the frame and its mask (sparse effects: per flake, not
    averaged over the whole mask). lit_only: dust with "lit_by" is meant to show only where light falls, so
    only the particles in the light (at least half lit) are judged."""
    lit = getattr(e, "lit", None) if lit_only else None
    pos = e.positions(f)
    x, y = pos[0], pos[1]
    rad = pos[2] if len(pos) > 2 else np.ones(len(x))  # window drops: anywhere on the drop, not only its centre
    h, w = delta.shape
    out = []
    for xi, yi, ri in zip(x, y, rad):
        xi, yi, k = int(round(xi)), int(round(yi)), max(1, int(np.ceil(ri)))
        if 1 <= xi < w - 1 and 1 <= yi < h - 1 and e.mask[yi, xi] > 0.5 and (lit is None or lit[yi, xi] >= 0.5):
            out.append(float(delta[max(0, yi - k):yi + k + 1, max(0, xi - k):xi + k + 1].max()))
    return out


def local_displacement(ref_u8: np.ndarray, cur_u8: np.ndarray, where: np.ndarray) -> float:
    """95th percentile of per-pixel displacement (px) between two grayscale images, via dense optical flow.
    Shimmer moves each spot in a different direction, so a global shift estimate would average out to ~0."""
    flow = cv2.calcOpticalFlowFarneback(ref_u8, cur_u8, None, 0.5, 3, 9, 3, 5, 1.1, 0)
    mag = np.hypot(flow[..., 0], flow[..., 1])[where]
    return float(np.percentile(mag, 95)) if mag.size else 0.0


def sample_frames(T: int, fps: int, loop_s: float) -> list[int]:
    """Sampled frames spread over the whole loop (0, 5, 15, 30, 45, 58 s for a 60 s loop, scaled for others),
    plus the last frame."""
    k = loop_s / 60.0
    return sorted({min(T - 1, int(round(s * k * fps))) for s in SAMPLE_S} | {T - 1})


def pan_speed(e, fps: int) -> dict:
    """Measured horizontal speed of a pan layer from its rendered pixels (phase correlation between frames),
    in px/s of this frame and px/s @1920, next to the speed the settings imply."""
    x0, y0, x1, y1 = e.roi
    T, w = e.T, e.w
    expect = e.dir * e.travel_px() / (T / fps)  # px/s at this resolution
    # step between compared frames: shift of ~10% of the visible width (well inside phase correlation's range)
    k = int(max(1, min(T // 4, np.floor(0.1 * (x1 - x0) * T / max(e.travel_px(), 1e-6)))))
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    gray = lambda f: cv2.cvtColor(e.band(f)[0].astype(np.float32), cv2.COLOR_BGR2GRAY)
    shifts = []
    for f in (0, T // 3, 2 * T // 3):
        (dx, _), resp = cv2.phaseCorrelate(gray(f), gray(f + k), win)
        if resp > 0.05:
            shifts.append(dx / k * fps)
    meas = float(np.median(shifts)) if shifts else None
    s = REFERENCE_WIDTH / w
    return {"measured": meas, "measured_1920": None if meas is None else meas * s, "expected": expect,
            "expected_1920": expect * s, "step_frames": k}


def window_lights_item(e, T: int, fps: int):
    levels = np.stack([e.levels(f) for f in range(0, T, max(1, fps // 2))])
    lit = (levels > 0.5).sum(axis=1)
    cap = max(1, int(np.ceil(e.n / 3)))
    st = "fail" if lit.max() >= e.n else ("warn" if lit.max() > cap + 1 or lit.min() < 1 else "pass")
    return _item("strength", f"Lit windows over time: {_name(e)}", st, f"{int(lit.min())}-{int(lit.max())} of {e.n}",
                 f"1 to ~{cap}, never all", None, blocking=True, effect=_name(e))


def _item(group, check, status, measured=None, target=None, detail=None, blocking=False, effect=None):
    return {"group": group, "check": check, "status": status, "measured": measured, "target": target,
            "detail": detail, "blocking": bool(blocking and status == "fail"), "effect": effect}


def _name(e) -> str:
    c = getattr(e, "cfg", {}) or {}
    return c.get("id") or c.get("type", type(e).__name__)


def _region(e, w, h, pad=4):
    """Bounding box (x0, y0, x1, y1) of where an effect acts."""
    for attr in ("roi", "box"):
        if hasattr(e, attr):
            x0, y0, x1, y1 = getattr(e, attr)
            break
    else:
        ys, xs = np.nonzero(e.mask > 0.05)
        if not len(xs):
            return None
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def _dist_to_region(e, r, w, h) -> float:
    er = _region(e, w, h, pad=0)
    if er is None:
        return 1e9
    dx = max(er[0] - r[2], r[0] - er[2], 0)
    dy = max(er[1] - r[3], r[1] - er[3], 0)
    return float(np.hypot(dx, dy))


def _crop(fr, r):
    x0, y0, x1, y1 = r
    return fr[y0:y1, x0:x1].astype(np.float32)


def _full_mask(e) -> bool:
    return float(e.mask.min()) > 0.99


def _type(e) -> str | None:
    return (getattr(e, "cfg", {}) or {}).get("type")


def _spills_light(e) -> bool:
    c = getattr(e, "cfg", {}) or {}
    # fire/candle light is meant to spill around its mask; an ambient glow stays inside its mask
    if c.get("type") == "lightning":
        return float((c.get("params") or {}).get("spill", 0) or 0) > 0
    return _falls_into_room(c) or (c.get("type") == "glow" and (c.get("params") or {}).get("kind", "fire") != "ambient")


def _falls_into_room(cfg: dict) -> bool:
    """Light rays leave their mask (the window) by design: the light falls into the room."""
    return (cfg or {}).get("type") == "light_rays"


RAYS_DETAIL = "Light falling into the room is intended"


def reevaluate(qa: dict, anim: dict) -> list[str]:
    """Apply rules that changed after a preview was checked to its stored results, without rendering anything:
    the containment item of a light_rays effect becomes "n/a". Changes `qa` in place; returns the changed checks."""
    rays = {e.get("id") or e.get("type") for e in anim.get("effects", []) if _falls_into_room(e)}
    changed = []
    for key in ("items", "visual_items"):
        for i in qa.get(key) or []:
            if i.get("check", "").startswith("Stays inside its mask: ") and i.get("effect") in rays and i.get("status") != "n/a":
                was = f"{i['status']} ({i.get('measured')})"
                i.update(status="n/a", measured=None, target=None, detail=RAYS_DETAIL, blocking=False)
                if key == "items":
                    changed.append(f"{i['check']}: {was} -> n/a")
    qa["blocking"] = any(i.get("blocking") for i in qa.get("items") or [])
    return changed


def _spill_pad(e, W: int) -> int:
    """How far a light's spill reaches past its mask (px at QA resolution): ~3 sigma of its blur, at least 24."""
    prm = (getattr(e, "cfg", {}) or {}).get("params") or {}
    if _falls_into_room(getattr(e, "cfg", {})):  # rays reach `length` (a fraction of the width) from the window
        return max(24, int(1.1 * float(prm.get("length", 0.35)) * W))
    key, default = ("spill_radius", 0.2) if _is_flash(e) else ("radius", 0.06)
    return max(24, int(3 * float(prm.get(key, default)) * W))


def _is_light(e) -> bool:
    return _type(e) == "glow"


def _is_flash(e) -> bool:
    return _type(e) == "lightning"


def footage_item(e) -> dict:
    """Flashes / glitches inside the part of the clip an overlay uses: they flash every loop cycle."""
    from app.media import footage
    prm = e.cfg.get("params") or {}
    try:
        sc = footage.scan(Path(e.p["_abs_path"]))
    except Exception as ex:  # noqa: BLE001
        return _item("footage", f"Clip has no flashes or glitches: {_name(e)}", "warn", None, None,
                     f"could not scan the clip: {str(ex)[:120]}", effect=_name(e))
    bad = footage.in_range(sc["glitches"], prm.get("trim"))
    where = ", ".join(f"{g['kind']} at {g['start_s']:.2f} s ({g['ratio']}x)" for g in bad[:6])
    hint = None
    if bad:
        hint = f"{where}. They show every loop cycle (and pump a glow that follows this clip)."
        if sc.get("clean_trim"):
            hint += f" Clean part: trim {sc['clean_trim']}"
    return _item("footage", f"Clip has no flashes or glitches: {_name(e)}", "warn" if bad else "pass",
                 f"{len(bad)} found" + (" in the trimmed part" if prm.get("trim") else ""), "0", hint, effect=_name(e))


def flash_items(e, comp, effects, fps: int) -> list[dict]:
    """Lightning: no blow-out at any flash. Each flash's brightest frame is composed with and without the
    lightning; pixels the flash newly pushes to 254-255 and the brightest pixel it lit are measured."""
    peaks = [pk for _, pk in e.flashes()]
    if not peaks:
        return [_item("strength", f"Flashes present: {_name(e)}", "fail", "0 flashes in the loop", ">= 1",
                      "The linked schedule has no events (per_loop 0?)", blocking=True, effect=_name(e))]
    others = [o for o in effects if o is not e]
    area = e.area > 0.05
    limit = e.peak * 255
    worst_clip, worst_peak, at = 0.0, 0.0, 0
    for f in peaks:
        on, off = comp(f).astype(np.float32), comp(f, others).astype(np.float32)
        hi_on, hi_off = on.max(axis=2), off.max(axis=2)
        # a flash may not make a pixel brighter than the ceiling, unless it already was that bright (a rain
        # streak at 255 in one channel stays; the flash only lifts its other channels)
        lit = ((on - off).max(axis=2) > 1.0) & (hi_off < limit)
        newly = (hi_on >= 254) & (hi_off < 254)
        clip = float(newly[area].mean()) if area.any() else 0.0
        pk = float(hi_on[lit].max(initial=0.0))
        if clip > worst_clip or (clip == worst_clip and pk > worst_peak):
            at = f
        worst_clip, worst_peak = max(worst_clip, clip), max(worst_peak, pk)
    ok = worst_clip <= FLASH_CLIP_MAX and worst_peak <= limit + 1.5
    return [_item("strength", f"Flashes do not blow out the frame: {_name(e)}", "pass" if ok else "fail",
                  f"{len(peaks)} flashes; brightest pixel lit from below the ceiling {worst_peak:.0f}/255; newly clipped {worst_clip:.2%} "
                  f"of the window (worst at t={at / fps:.2f} s)",
                  f"<= {limit:.0f}/255 (peak {e.peak:g}) and <= {FLASH_CLIP_MAX:.1%} newly clipped",
                  None if ok else "Lower amount or peak, or effects drawn above the lightning brighten it further",
                  blocking=True, effect=_name(e))]


def sync_items(anim: dict, audio_cfg: dict | None, render: dict, workspace: Path) -> list[dict]:
    """Linked events: every linked sound (thunder, loud crackle, linked sample) in the preview loop must have its
    visible cause (flash, glow bump) at the schedule's delay, within SYNC_TOL_S. Visual times are read from the
    curves the effects actually draw (per frame); sound times from the layers' own schedulers over one loop.
    Cheap (tiny frames, no audio synthesis), so it runs on every preview build, also when the visual QA is reused."""
    from app.media import events as ev
    from app.media.mixing.mixer import Channel
    scene = (anim or {}).get("_scene") or (audio_cfg or {}).get("_scene")
    if not ev.scene_events(scene):
        return []
    fps, loop_s = render["fps"], float(render["loop_seconds"])
    T = int(round(loop_s * fps))
    tol = max(SYNC_TOL_S, 1.5 / fps)
    linked = [e for e in anim.get("effects", []) if e.get("enabled", True) and
              (e["type"] == "lightning" or (e["type"] == "glow" and (e.get("params") or {}).get("link")))]
    # bump timing does not depend on "follows" (the footage only shapes the flicker), and the overlay is not built here
    small = {**anim, "effects": [{**e, "attach_to": None, "params": {k: v for k, v in (e.get("params") or {}).items()
                                                                     if k != "follows"}} for e in linked]}
    nvar = ev.variations(scene)  # loop cycle c shows variation c: checked for every variation
    span = f"{nvar} loop variations" if nvar > 1 else "one loop"
    vis = {}  # schedule -> visible event start times (s), from the drawn curves
    for v in range(nvar if linked else 0):
        for e in build_effects(np.zeros((36, 64, 3), np.float32), ev.for_variant(small, v), 64, 36, T, fps, workspace):
            if _is_flash(e):
                vis.setdefault(e.cfg.get("params", {}).get("link", "lightning"), []).extend(
                    v * loop_s + f / fps for f, _ in e.flashes())
            else:
                onsets = e.bump_onsets()
                for name in [n.strip() for n in e.cfg["params"]["link"].split(",") if n.strip()]:
                    vis.setdefault(name, []).extend(v * loop_s + f / fps for f in onsets)
    snd = {}  # schedule -> [(time_s, layer id)]
    for layer in (audio_cfg or {}).get("layers", []):
        prm = layer.get("params") or {}
        names = [prm.get("link")] if layer["type"] in ("thunder", "fire") else [s.get("link") for s in prm.get("samples") or []]
        if layer.get("mute") or not any(names):
            continue
        lay = Channel(layer, 48000, int(audio_cfg.get("seed", 1)), scene).layer
        n = 48000
        while lay.t < loop_s * nvar * 48000:
            lay.times(n)
            lay.t += n
        for t, _, _, name in lay.fired:
            if t < loop_s * nvar:
                snd.setdefault(name, []).append((t, layer["id"]))
    items = []
    for name in sorted(set(vis) | set(snd)):
        spec = ev.scene_events(scene).get(name, {})
        kind = ev.kind_of(name, spec) if spec else "event"
        d_lo, d_hi = ev.delay_range(spec) if kind == "lightning" else (0.0, 0.0)
        v = sorted(vis.get(name, []))
        miss, delays = [], []
        for t, lid in snd.get(name, []):
            near = [t - x for x in v if d_lo - tol <= t - x <= d_hi + tol]
            if near:
                delays.append(min(near, key=lambda d: abs(d - (d_lo + d_hi) / 2)))
            else:
                miss.append(f"{lid} at {t:.2f} s")
        n_snd = len(snd.get(name, []))
        what = "thunder" if kind == "lightning" else "linked sound"
        cause = "flash" if kind == "lightning" else "visible bump"
        if not n_snd:
            items.append(_item("sync", f"Linked events '{name}': sound and picture", "warn", f"{len(v)} visible, 0 sounds",
                               None, "Something on screen follows this schedule, but no sound layer is linked to it"))
            continue
        ok = not miss
        dtxt = f"; delays {min(delays):.2f}-{max(delays):.2f} s" if delays else ""
        items.append(_item("sync", f"Every {what} has its {cause}: '{name}'", "pass" if ok else "fail",
                           f"{n_snd - len(miss)}/{n_snd} matched over {span} ({len(v)} {cause}{'es' if cause == 'flash' else 's'}){dtxt}",
                           f"{cause} {d_lo:g}-{d_hi:g} s before the sound (± {tol:.2f} s)",
                           ("No " + cause + " for: " + ", ".join(miss[:6])) if miss else None, blocking=True))
        if kind == "lightning" and len(v) > n_snd:
            items.append(_item("sync", f"Every flash has thunder: '{name}'", "warn", f"{n_snd} thunders / {len(v)} flashes",
                               "equal", "Some flashes are silent: add or unmute a thunder layer linked to this schedule"))
    return items


def _worst_static_region(diff: np.ndarray, still: np.ndarray, limit: float):
    """Bounding box (x0, y0, x1, y1) of the changed area around the largest change outside all effect areas."""
    d = np.where(still, diff, 0)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    hot = (d > max(limit / 2, 0.5)).astype(np.uint8)
    n, lab = cv2.connectedComponents(cv2.dilate(hot, np.ones((7, 7), np.uint8)))
    ys, xs = np.nonzero(lab == lab[y, x]) if n > 1 and lab[y, x] else (np.array([y]), np.array([x]))
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, float(d[y, x])


def run(image_path: Path, anim: dict, render: dict, workspace: Path, out_dir: Path, polygons_by_mask: dict) -> dict:
    W, H = render["width"] // 4 * 2, render["height"] // 4 * 2  # half resolution
    fps, loop_s = render["fps"], render["loop_seconds"]
    T = int(round(loop_s * fps))
    anim_q = {**anim, "grain": 0.0, "camera": None, "look": None}  # effects are checked in a still, ungraded frame; the camera on its own below
    base = fit_image(image_path, W, H, anim.get("fit", "cover"), tuple(anim.get("focus", (0.5, 0.5))))
    effects = build_effects(base, anim_q, W, H, T, fps, workspace)
    items, crops = [], []
    samples = sample_frames(T, fps, loop_s)
    comp = lambda f, eff=effects: compose_frame(base, eff, f, T, anim_q)
    full = {f: comp(f).astype(np.float32) for f in samples}
    base_u8 = np.clip(base * 255 + 0.5, 0, 255).astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not effects:
        items.append(_item("visual", "Animated effects present", "warn", 0, ">= 1", "The scene is a still image"))

    # 2. loop seam per effect region (frame T-1 -> 0 vs normal consecutive pairs). The normal step is the median
    # of SEAM_PAIRS pairs spread over the loop (offset so they avoid the wrap points of pingpong and crossfade
    # cycles): real footage (flames) varies a lot from step to step, and a mean of a few pairs misjudges it.
    n_pairs = min(SEAM_PAIRS, max(1, (T - 2) // 2))
    pairs = sorted({(a, a + 1) for a in (int((k + 0.37) * T / n_pairs) for k in range(n_pairs)) if 0 < a < T - 1})
    need = {T - 1, 0} | {a for p in pairs for a in p}
    fr = {f: comp(f).astype(np.float32) for f in need}
    for e in effects:
        r = _region(e, W, H)
        if r is None:
            continue
        d = lambda a, b: float(np.abs(_crop(fr[a], r) - _crop(fr[b], r)).mean())
        steps = np.array([d(a, b) for a, b in pairs])
        normal = float(np.median(steps)) + 1e-3
        wrap = d(T - 1, 0)
        ratio = wrap / normal
        natural = float(np.percentile(steps, 90)) / normal  # how far this area's own steps go (flames: often 2x)
        ok = ratio <= LOOP_RATIO_MAX or (ratio <= SEAM_NATURAL_MAX and ratio <= natural * 1.1)
        items.append(_item("loop", f"Seamless loop: {_name(e)}", "pass" if ok else "fail",
                           round(ratio, 2), f"<= {LOOP_RATIO_MAX} x the median frame step, or within this area's own "
                                            f"step range (90th percentile {natural:.2f}x)",
                           None if ok else "The loop point is a bigger jump than the effect makes anywhere else",
                           blocking=True, effect=_name(e)))

    # 3 + 5. visibility and containment, per effect (effect on vs off)
    for i, e in enumerate(effects):
        r = _region(e, W, H)
        others = effects[:i] + effects[i + 1:]
        diffs, leak_px, inside_px, flakes, in_light = [], 0, 0, [], []
        is_particles = (getattr(e, "cfg", {}) or {}).get("type") in ("particles", "window_drops")
        m_in = cv2.dilate((e.mask > 0.02).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        at = [pk for _, pk in e.flashes()][:4] if _is_flash(e) else samples  # a flash is only visible while it flashes
        if getattr(e, "RARE", False):  # a rare detail is only there during its moments
            at = e.peak_frames()[:4] or samples
        if _type(e) == "surface_reflection":  # mirrors the other lights: also look while a flash is at its peak
            at = list(samples) + [pk for o in effects if _is_flash(o) for _, pk in o.flashes()][:2]
        for f in at:
            without = comp(f, others).astype(np.float32)
            delta = np.abs((full[f] if f in full else comp(f).astype(np.float32)) - without).max(axis=2)
            if r is not None:
                diffs.append(float(_crop(delta[..., None], r).mean()))
            if is_particles:
                flakes += flake_visibility(e, delta, f)
                if getattr(e, "lit", None) is not None:
                    in_light += flake_visibility(e, delta, f, lit_only=True)
            if not _full_mask(e) and not _spills_light(e):
                leak_px = max(leak_px, int(((delta > 2) & ~m_in).sum()))
                inside_px = max(inside_px, int(m_in.sum()))
        vis = max(diffs) if diffs else 0.0
        if is_particles:  # sparse effects: a few bright flakes in a big mask are visible, even if the area mean is low
            # dust with "lit_by" is drawn at lit_min outside the light on purpose: judge it where the light falls
            judged, where = (in_light, " in the light") if in_light else (flakes, "")
            per = float(np.median(judged)) if judged else 0.0
            ok = per >= FLAKE_VISIBLE_MIN
            one = "drop" if e.cfg["type"] == "window_drops" else "particle"
            hint = "Drops too faint: raise highlight or size, or check the mask" if one == "drop" else \
                "Particles too faint: raise opacity or size, or check the mask"
            prm = e.cfg.get("params") or {}
            if one == "particle" and prm.get("kind") == "dust":  # what takes the brightness away, with the values in use
                blur, lm = float(prm.get("depth_blur", 1.2)), float(prm.get("lit_min", 0.15))
                hint = (f"Dust too faint. Opacity and size change little here: depth_blur {blur:g} spreads the far half of "
                        f"these small motes over several pixels (try 0.3-0.5)"
                        + (f", and lit_min {lm:g} draws dust outside the light at {lm:.0%} (try 0.25-0.4)" if e.lit is not None else "")
                        + (". No dust mote was in the light in the sampled frames: is the light area very small?"
                           if e.lit is not None and not in_light else ""))
            items.append(_item("visibility", f"Visible: {_name(e)}", "pass" if ok else "fail",
                               f"{per:.1f} per {one}{where} ({len(judged)} of {len(flakes)} measured; area mean {vis:.2f})",
                               f">= {FLAKE_VISIBLE_MIN} median peak change per {one}{where}",
                               None if ok else hint, blocking=True, effect=_name(e)))
        else:
            items.append(_item("visibility", f"Visible: {_name(e)}", "pass" if vis >= VISIBLE_MIN else "fail",
                               round(vis, 2), f">= {VISIBLE_MIN} mean change in its area",
                               None if vis >= VISIBLE_MIN else "No visible effect: check its mask, opacity/strength or source",
                               blocking=True, effect=_name(e)))
        if _full_mask(e):
            items.append(_item("containment", f"Stays inside its mask: {_name(e)}", "n/a", None, None,
                               "Covers the full frame by design", effect=_name(e)))
        elif _spills_light(e):
            items.append(_item("containment", f"Stays inside its mask: {_name(e)}", "n/a", None, None,
                               RAYS_DETAIL if _falls_into_room(e.cfg) else "Light spill around the mask is intended",
                               effect=_name(e)))
        else:
            frac = leak_px / max(inside_px, 1)
            items.append(_item("containment", f"Stays inside its mask: {_name(e)}",
                               "pass" if frac <= LEAK_MAX_FRAC else "fail", f"{leak_px} px ({frac:.1%})",
                               f"<= {LEAK_MAX_FRAC:.0%} of its area", None, blocking=True, effect=_name(e)))
        # zoom crop of each animated element (sample at ~15 s)
        if r is not None:
            f15 = samples[min(2, len(samples) - 1)]
            c = full[f15][r[1]:r[3], r[0]:r[2]].astype(np.uint8)
            s = 240 / max(c.shape[:2])
            c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_LANCZOS4)
            path = out_dir / f"qa_{i:02d}_{''.join(ch if ch.isalnum() else '_' for ch in _name(e))}.jpg"
            cv2.imwrite(str(path), c, [cv2.IMWRITE_JPEG_QUALITY, 88])
            crops.append({"effect": _name(e), "path": path, "t": round(f15 / fps, 1)})

    # 4. strength checks per effect type
    for e in effects:
        t = (getattr(e, "cfg", {}) or {}).get("type")
        if t == "lightning":
            items += flash_items(e, comp, effects, fps)
        elif t in ("smoke", "steam"):
            x0, y0, x1, y1 = e.roi
            sx = int(np.clip(np.mean([wp["xc"][-1, 0] if np.ndim(wp["xc"]) else wp["xc"] for wp in e.wisps]) - x0, 0, x1 - x0 - 1))
            src_row = int(np.clip(np.argmin(np.abs(e.d[:, 0])), 0, y1 - y0 - 1))
            lo = [float(e.density(f)[max(0, src_row - 6):max(1, src_row - 1), max(0, sx - 4):sx + 5].max())
                  for f in range(0, T, max(1, fps // 2))]
            items.append(_item("strength", f"Plume attached to its source: {_name(e)}",
                               "pass" if min(lo) >= PLUME_SOURCE_MIN else "fail", round(min(lo), 3),
                               f">= {PLUME_SOURCE_MIN} opacity just above the source in every sampled frame",
                               None, blocking=True, effect=_name(e)))
            top = max(float(e.density(f)[: max(1, (y1 - y0) // 30)].max()) for f in range(0, T, max(1, fps)))
            items.append(_item("strength", f"Plume fades out at its height: {_name(e)}",
                               "pass" if top <= PLUME_TOP_MAX else "warn", round(top, 3), f"<= {PLUME_TOP_MAX}",
                               "Whether it clears the structure above needs a 'blocker' mask role (phase 2)",
                               effect=_name(e)))
        elif t == "shimmer":
            r = _region(e, W, H, pad=0)
            if r is None:
                continue
            ref = _crop(np.clip(base * 255 + 0.5, 0, 255).astype(np.uint8), r).mean(axis=2).astype(np.uint8)
            mask_r = e.mask[r[1]:r[3], r[0]:r[2]] > 0.5
            shifts = []
            for f in range(0, T, max(1, fps // 6)):
                cur = _crop(np.clip(e(base.copy(), f) * 255 + 0.5, 0, 255).astype(np.uint8), r).mean(axis=2).astype(np.uint8)
                if min(ref.shape) > 8 and mask_r.any():
                    shifts.append(local_displacement(ref, cur, mask_r) * render["width"] / W)  # output-resolution px
            if shifts:
                peak = float(np.percentile(shifts, 95))  # output-resolution px
                ref = peak * REFERENCE_WIDTH / render["width"]  # same motion expressed on a 1920-wide frame
                st = "pass" if SHIMMER_MIN_PX <= ref <= SHIMMER_MAX_PX else "warn"
                amp_f, _ = Shimmer.fractions(e.cfg.get("params") or {})
                items.append(_item("strength", f"Real displacement: {_name(e)}", st,
                                   f"{peak:.1f} px at {render['width']} px wide ({ref:.1f} px @1920), 95th pct.",
                                   f"{SHIMMER_MIN_PX}-{SHIMMER_MAX_PX} px @1920 (candle ~2 px, sway 1-3 px)",
                                   f"setting amplitude={amp_f:.5f} of width (= {amp_f * render['width']:.1f} px at output)",
                                   effect=_name(e)))
        elif t == "sway":
            rep_ = sway_report(e, render, W) if e.roi is not None else {"ok": False}
            if not rep_["ok"]:
                items.append(_item("strength", f"Sway is coherent: {_name(e)}", "fail", "no measurable area", None,
                                   "The mask is empty or entirely below the pivot", blocking=True, effect=_name(e)))
                continue
            # low blocks (next to the pivot) barely move, so flutter dominates them: listed, judged from mid up
            cmin = min(rep_["corr"][2:])
            low, top = max(rep_["peak"][0:2]), min(rep_["peak"][4:6])
            ok = cmin >= SWAY_COHERENCE_MIN and top > low
            shifts_txt = "; ".join(f"{n}: peak {pk:.2f} px, mean {mn:+.2f}, r {c:.2f}"
                                   for n, pk, mn, c in zip(rep_["blocks"], rep_["peak"], rep_["mean"], rep_["corr"]))
            items.append(_item("strength", f"Sway is coherent: {_name(e)}", "pass" if ok else "fail",
                               f"min r {cmin:.2f} (mid+top); tips {top:.2f} px vs near pivot {low:.2f} px",
                               f"mid and top blocks r >= {SWAY_COHERENCE_MIN} with the tips; tips move most",
                               "Output px along the bend direction: " + shifts_txt, blocking=True, effect=_name(e)))
            if rep_["has_wind"]:
                leans = rep_["tip_mean_1920"] * np.sign(rep_["lean"]) > 0
                items.append(_item("strength", f"Sway follows the wind: {_name(e)}", "pass" if leans else "fail",
                                   f"tip mean {rep_['tip_mean_1920']:+.2f} px @1920 along the bend direction",
                                   "leans downwind (mean shift has the wind's sign)", None, blocking=True, effect=_name(e)))
            else:
                items.append(_item("strength", f"Sway follows the wind: {_name(e)}", "n/a", None, None,
                                   "No scene wind: the sway is symmetric", effect=_name(e)))
            v = rep_["tip_p95_1920"]
            set_1920 = e.amp * e.force * REFERENCE_WIDTH / e.w
            items.append(_item("strength", f"Real displacement: {_name(e)}",
                               "pass" if SWAY_MIN_PX <= v <= SWAY_MAX_PX else "warn",
                               f"tips {rep_['tip_p95_out']:.1f} px at {render['width']} px wide ({v:.1f} px @1920), peak over the loop",
                               f"{SWAY_MIN_PX}-{SWAY_MAX_PX} px @1920",
                               f"setting: {set_1920:.1f} px @1920 at the very tip (amplitude x wind force {e.force:.2f}); "
                               "the measured average over the outer crown is lower", effect=_name(e)))
        elif t == "window_lights":
            items.append(window_lights_item(e, T, fps))
        elif t == "video_overlay":
            items.append(footage_item(e))
        elif t == "pan_layer":
            if e.roi is None:
                items.append(_item("strength", f"Real displacement: {_name(e)}", "fail", "not visible", None,
                                   "The strip does not overlap its mask: check y_offset, scale and the mask",
                                   blocking=True, effect=_name(e)))
                continue
            sp = pan_speed(e, fps)
            m, x = sp["measured_1920"], sp["expected_1920"]
            ok = m is not None and np.sign(m) == np.sign(x) and abs(m - x) <= max(0.05 * abs(x), 0.3)
            st = "warn" if m is None else ("pass" if ok else "fail")
            items.append(_item("strength", f"Real displacement: {_name(e)}", st,
                               "not measurable (too little detail in the strip)" if m is None else
                               f"{m:+.1f} px/s @1920 ({sp['measured']:+.1f} px/s at {W} px wide, QA resolution)",
                               f"{x:+.1f} px/s @1920 (= {e.tiles} x strip width per loop; + = to the right), within 5%",
                               f"travel per loop {e.travel_px() * REFERENCE_WIDTH / W:.0f} px @1920; "
                               f"measured over steps of {sp['step_frames']} frames", blocking=True, effect=_name(e)))
            for c in e.children:
                if (getattr(c, "cfg", {}) or {}).get("type") == "window_lights":
                    items.append(window_lights_item(c, T, fps))

    # 6. static areas stay static (outside every effect area)
    # Frame-wide light (ambient glow) legitimately changes everything a little; measure motion without it.
    light_only = [e for e in effects if (_full_mask(e) and _is_light(e)) or _is_flash(e)]
    movers = [e for e in effects if e not in light_only]
    # static overlays (glass reflection) never change over time: their area is checked like the rest
    movers = [e for e in movers if not getattr(e, "STATIC", False)]
    if any(_full_mask(e) for e in movers):
        items.append(_item("static", "Areas without effects stay still", "n/a", None, None,
                           "A moving effect covers the full frame, so there is no static area to check"))
    else:
        if light_only:
            full = {f: comp(f, movers).astype(np.float32) for f in samples}
        union = np.zeros((H, W), np.uint8)
        for e in movers:
            r = _region(e, W, H, pad=_spill_pad(e, W) if _spills_light(e) else 10)
            if r:
                union[r[1]:r[3], r[0]:r[2]] = 1
        still = union == 0
        diffs = {f: np.abs(full[f] - full[samples[0]]).max(axis=2) for f in samples}
        wf = max(samples, key=lambda f: float(diffs[f][still].max(initial=0)))
        worst = float(diffs[wf][still].max(initial=0))
        detail = "measured without frame-wide light effects and lightning" if light_only else None
        if worst > STATIC_MAX:
            x0, y0, x1, y1, _ = _worst_static_region(diffs[wf], still, STATIC_MAX)
            near = min(movers, key=lambda e: _dist_to_region(e, (x0, y0, x1, y1), W, H), default=None)
            where = (f"worst area x {x0 / W:.2f}-{x1 / W:.2f}, y {y0 / H:.2f}-{y1 / H:.2f} of the frame "
                     f"at t={wf / fps:.1f} s" + (f"; nearest effect: {_name(near)}" if near is not None else ""))
            detail = where + ("; " + detail if detail else "")
            pad = 24
            cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
            c = full[wf][cy0:cy1, cx0:cx1].astype(np.uint8).copy()
            cv2.rectangle(c, (x0 - cx0, y0 - cy0), (x1 - cx0 - 1, y1 - cy0 - 1), (0, 0, 255), 1)
            s = 240 / max(c.shape[:2])
            c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_NEAREST)
            path = out_dir / "qa_static_worst.jpg"
            cv2.imwrite(str(path), c, [cv2.IMWRITE_JPEG_QUALITY, 88])
            crops.append({"effect": "static: worst area", "path": path, "t": round(wf / fps, 1)})
        items.append(_item("static", "Areas without effects stay still", "pass" if worst <= STATIC_MAX else "fail",
                           round(worst, 2), f"<= {STATIC_MAX} (0-255)", detail, blocking=True))

    # 7. mask sanity: shapes vs polygons (feather merging neighbours)
    for e in effects:
        c = getattr(e, "cfg", {}) or {}
        name = c.get("mask") if isinstance(c.get("mask"), str) else None
        n_poly = polygons_by_mask.get(name) if name else None
        if not n_poly or n_poly < 2:
            continue
        n_shapes = cv2.connectedComponents((e.mask > 0.05).astype(np.uint8))[0] - 1
        st = "pass" if n_shapes == n_poly else ("fail" if c.get("type") == "window_lights" else "warn")
        items.append(_item("masks", f"Mask '{name}' shapes stay separate ({_name(e)})", st,
                           f"{n_shapes} shapes / {n_poly} polygons", "equal",
                           None if st == "pass" else "Neighbouring polygons merge: lower 'feather' or space them",
                           blocking=True, effect=_name(e)))

    # 7b. slow camera move: exactly the start frame at the loop point, and small
    if (anim.get("camera") or {}).get("zoom"):
        from app.media.rendering.render import CAMERA_MAX_ZOOM, camera_matrix
        cam = anim["camera"]
        at_seam = camera_matrix(cam, T, T, W, H) is None and camera_matrix(cam, 0, T, W, H) is None
        z = float(cam["zoom"])
        steps = [camera_matrix(cam, f, T, W, H) for f in range(0, T, max(1, T // 400))]
        peak_px = max((abs(m[0, 0] - 1) * W / 2 + abs(m[0, 2] - (1 - m[0, 0]) * float(cam.get("focus", (0.5, 0.5))[0]) * W)
                       for m in steps if m is not None), default=0.0)
        items.append(_item("loop", "Camera move returns exactly to the start frame", "pass" if at_seam else "fail",
                           f"zoom up to {min(z, CAMERA_MAX_ZOOM):.1%}, ~{peak_px * render['width'] / W:.0f} px at the edges",
                           f"identity at the loop point; zoom <= {CAMERA_MAX_ZOOM:.0%}", None, blocking=True))

    # 8. brightness pumping (lightning flashes are brief light events by design: checked on their own above)
    steady = [e for e in effects if not _is_flash(e)]
    # light rays linked to the flashes are counted here: they must stay soft
    means = [float(compose_frame(base, steady, f, T, anim_q).mean()) for f in range(0, T, max(1, fps // 2))]
    rng_b = max(means) - min(means)
    items.append(_item("visual", "No brightness pumping (whole frame)",
                       "pass" if rng_b <= PUMP_WARN else ("warn" if rng_b <= PUMP_FAIL else "fail"),
                       round(rng_b, 2), f"<= {PUMP_WARN} (0-255 mean over the loop)",
                       "measured without lightning" if len(steady) < len(effects) else None, blocking=True))
    return {"items": items, "crops": crops, "resolution": [W, H], "samples_s": [round(f / fps, 2) for f in samples]}
