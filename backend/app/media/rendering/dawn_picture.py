"""Dawn with a second picture: the same scene painted twice (night and morning), one loop built per picture
with the same motion, and a slow cross-fade between the two loops in the full video.

data.scene.daylight = {"to": "second_picture", "from": 0.86, "until": 0.98}
data.morning_image_asset_id = <approved, aligned morning image>
effect["morning"] = {"intensity": 0.5, "color": "#FFC890"}   # strength factor (0 = off) and colour in the morning loop
layer["morning_db"] = -6                                      # sound: change in dB over the same window

Parts of the final (see daylight.plan / concat_list): night loop x k (copied), the cross-fade (encoded), morning
loop x the rest (copied). The cross-fade is computed in linear light, so the middle is not darker and greyer than
both ends. Both loops come from the same settings, seeds and event moments, so whatever moves is in the same
place in both: nothing is seen twice halfway. What can differ is the painting itself, which is what the
alignment check is for.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from app.media.rendering.daylight import read_frames

KIND = "second_picture"
ALIGN_MIN = 0.55          # edge match below this blocks the build. A starting point from test pairs, not a standard.
ALIGN_WARN = 0.70
ALIGN_W = 640             # alignment and scores are computed on frames of this width
GAMMA = 2.2
_TO_LIN = (np.arange(256, dtype=np.float32) / 255) ** GAMMA


def active(scene: dict | None) -> bool:
    return ((scene or {}).get("daylight") or {}).get("to") == KIND


# ---------------------------------------------------------------- the morning loop's settings

def night_anim(anim: dict) -> dict:
    """The animation as the night loop sees it: without the morning overrides, so changing only those does not
    make the night loop stale. Configs without overrides come back unchanged (same object)."""
    if not any("morning" in e for e in anim.get("effects", []) if isinstance(e, dict)):
        return anim
    return {**anim, "effects": [{k: v for k, v in e.items() if k != "morning"} for e in anim["effects"]]}


def morning_anim(anim: dict) -> dict:
    """The same animation with each effect's morning overrides applied. Seeds, timing, masks and camera are
    untouched: only how strong an effect is (0 = off) and its colour."""
    out = []
    for e in anim.get("effects", []):
        m = e.get("morning") or {}
        e2 = {k: v for k, v in e.items() if k != "morning"}
        if m:
            k = float(m.get("intensity", 1.0))
            prm = dict(e2.get("params") or {})
            if k <= 0:
                e2["enabled"] = False
            elif k != 1.0:
                prm["intensity"] = float(prm.get("intensity", 1.0)) * k
            if m.get("color"):
                prm["color"] = m["color"]
            if m.get("path"):  # pan layer: another strip in the morning (same shape, so it moves at the same speed)
                prm["path"] = m["path"]
                if m.get("asset_id") is not None:
                    prm["asset_id"] = m["asset_id"]
            e2["params"] = prm
        out.append(e2)
    return {**anim, "effects": out}


def validate_overrides(anim: dict) -> list[str]:
    from app.media.animation.effects import EFFECTS
    bad = []
    for e in anim.get("effects", []):
        m = e.get("morning")
        if m is None:
            continue
        name = e.get("id") or e.get("type")
        strip = {"path", "asset_id"} if e.get("type") == "pan_layer" else set()
        if not isinstance(m, dict) or set(m) - {"intensity", "color"} - strip:
            bad.append(f"{name}: 'morning' takes only intensity (0-2) and color" + (", and for a pan layer a morning strip" if strip else ""))
            continue
        if "path" in m and (not isinstance(m["path"], str) or not m["path"] or ".." in m["path"].replace("\\", "/").split("/")):
            bad.append(f"{name}: the morning strip must be a file inside the workspace")
        if not 0 <= float(m.get("intensity", 1.0)) <= 2:
            bad.append(f"{name}: morning intensity must be between 0 and 2")
        if m.get("color") and "color" not in getattr(EFFECTS.get(e.get("type")), "PARAMS", {}):
            bad.append(f"{name}: this effect has no colour to change in the morning")
    return bad


# ---------------------------------------------------------------- alignment of the two paintings

def _edges(img: np.ndarray) -> np.ndarray:
    """Edge strength 0..1 of a BGR uint8 image, made comparable between a dark and a light version of a scene:
    local contrast is equalised first, so the same wall edge counts at night and in the morning."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    g = cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return mag / max(float(np.percentile(mag, 99.5)), 1e-6)


def edge_match(a: np.ndarray, b: np.ndarray, tol: int = 2) -> dict:
    """How well the strong edges of two pictures of the same scene coincide (0..1), within `tol` px at ALIGN_W:
    the share of a's edges that have an edge of b next to them, and the other way round; the lower one counts.
    A heuristic measure. Light that differs (a lit window, a shadow) lowers it a little; a shifted wall a lot."""
    h = int(round(a.shape[0] * ALIGN_W / a.shape[1]))
    ea, eb = (_edges(cv2.resize(x, (ALIGN_W, h), interpolation=cv2.INTER_AREA)) for x in (a, b))
    sa, sb = (e > max(0.25, float(np.percentile(e, 88))) for e in (ea, eb))
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    near = lambda s: cv2.dilate(s.astype(np.uint8), k) > 0
    ab = float((sa & near(sb)).sum()) / max(int(sa.sum()), 1)
    ba = float((sb & near(sa)).sum()) / max(int(sb.sum()), 1)
    miss = (sa & ~near(sb)) | (sb & ~near(sa))
    return {"score": round(min(ab, ba), 3), "night_edges_found": round(ab, 3), "morning_edges_found": round(ba, 3),
            "kind": "heuristic", "_miss": miss}


def align(night: np.ndarray, morning: np.ndarray) -> tuple[np.ndarray, dict]:
    """Morning picture resized and warped onto the night picture (both BGR uint8; the result has the night
    picture's size). The warp (shift, scale, rotation, shear) is found on the edges, not on brightness.
    Returns (aligned, report); when no warp improves the match, the resized picture is kept as it is."""
    H, W = night.shape[:2]
    mh, mw = morning.shape[:2]
    s = max(W / mw, H / mh)  # cover, centred: the same framing rule as the artwork itself
    r = cv2.resize(morning, (int(np.ceil(mw * s)), int(np.ceil(mh * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    y0, x0 = (r.shape[0] - H) // 2, (r.shape[1] - W) // 2
    plain = np.ascontiguousarray(r[y0:y0 + H, x0:x0 + W])
    before = edge_match(night, plain)
    h = int(round(H * ALIGN_W / W))
    ea, eb = (cv2.GaussianBlur(_edges(cv2.resize(x, (ALIGN_W, h), interpolation=cv2.INTER_AREA)), (0, 0), 2.0) for x in (night, plain))
    M = np.eye(2, 3, dtype=np.float32)
    best, report = plain, {"warped": False}
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
        _, M = cv2.findTransformECC(ea, eb, M, cv2.MOTION_AFFINE, crit, None, 5)
        f = W / ALIGN_W  # the same warp at full size
        Mf = M.copy()
        Mf[:, 2] *= f
        cand = cv2.warpAffine(plain, Mf, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        after = edge_match(night, cand)
        if after["score"] > before["score"] + 0.005:
            best = cand
            report = {"warped": True, "shift_px": [round(float(Mf[0, 2]), 1), round(float(Mf[1, 2]), 1)],
                      "scale": round(float(np.sqrt(abs(np.linalg.det(M[:, :2])))), 4)}
    except cv2.error:
        report = {"warped": False, "note": "no warp found: the pictures are compared as they are"}
    m = edge_match(night, best)
    m.pop("_miss")
    return best, {**m, **report, "before_alignment": before["score"], "blocks_build": m["score"] < ALIGN_MIN,
                  "threshold": ALIGN_MIN}


# ---------------------------------------------------------------- the cross-fade

def blend(night: np.ndarray, morning: np.ndarray, k: float) -> np.ndarray:
    """Cross-fade of two uint8 BGR frames in linear light; k = 0 gives the night frame exactly, 1 the morning."""
    if k <= 0:
        return night
    if k >= 1:
        return morning
    lin = cv2.addWeighted(cv2.LUT(night, _TO_LIN), 1 - k, cv2.LUT(morning, _TO_LIN), k, 0)
    return cv2.convertScaleAbs(cv2.pow(lin, 1 / GAMMA), alpha=255)


def _looped(video: Path, w: int, h: int, times: int):
    for _ in range(times):
        yield from read_frames(video, w, h)


def render_crossfade(night: Path, morning: Path, out: Path, masters: int, frames: int, *, w: int, h: int, fps: int,
                     encoder: str, crf: int, preset: str, progress=None, threads: int | None = None) -> Path:
    """`masters` loop lengths in which the night loop becomes the morning loop, encoded like the loops themselves
    so the three parts can be joined by stream copy. Frames are blended on a few threads, in order."""
    from app.media.rendering.render import encode_frames
    total = masters * frames
    pairs = zip(_looped(night, w, h, masters), _looped(morning, w, h, masters))

    def gen():
        with ThreadPoolExecutor(max_workers=threads or max(1, min(6, (cv2.getNumberOfCPUs() or 2) - 1))) as pool:
            batch, i = [], 0
            for a, b in pairs:
                batch.append((a, b, i / max(total - 1, 1)))
                i += 1
                if len(batch) == 24:
                    yield from pool.map(lambda t: blend(*t), batch)
                    batch = []
            yield from pool.map(lambda t: blend(*t), batch)

    encode_frames(gen(), out, w=w, h=h, fps=fps, total=total, encoder=encoder, crf=crf, preset=preset, progress=progress,
                  label="dawn: cross-fade, frame")
    return out


def blend_rate(w: int, h: int, n: int = 12) -> float:
    """Frames per second this machine blends at this size (measured now, single thread): for the time estimate."""
    import time
    rng = np.random.default_rng(1)
    a, b = (rng.integers(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(2))
    t0 = time.perf_counter()
    for i in range(n):
        blend(a, b, (i + 1) / (n + 1))
    return n / max(time.perf_counter() - t0, 1e-6)


def benchmark(w: int, h: int, fps: int, encoder: str, crf: int, preset: str, tmp: Path) -> float:
    """Frames per second of the whole cross-fade step (blend + encode) on this machine, measured now on a 2 s
    sample of soft test pictures. Real footage with much fine detail encodes somewhat slower."""
    import time
    from app.media.rendering.render import encode_frames
    rng = np.random.default_rng(1)
    soft = lambda: cv2.resize(rng.integers(0, 255, (h // 40 + 1, w // 40 + 1, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    a, b, n = soft(), soft(), max(24, 2 * fps)
    t0 = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(6, (cv2.getNumberOfCPUs() or 2) - 1))) as pool:
            encode_frames(pool.map(lambda i: blend(a, b, (i + 1) / (n + 1)), range(n)), tmp, w=w, h=h, fps=fps, total=n,
                          encoder=encoder, crf=crf, preset=preset)
    finally:
        tmp.unlink(missing_ok=True)
    return n / max(time.perf_counter() - t0, 1e-6)


# ---------------------------------------------------------------- what the preview shows, and the checks

def samples(night: Path, morning: Path, d: Path, stamp: str, *, w: int, h: int, fps: int, seconds: float = 30.0) -> dict:
    """A sped-up version of the whole change (`seconds` long, the loops keep playing at normal speed while the
    light changes) and stills at 0, 25, 50, 75 and 100%. Made with the same blend as the full video."""
    from app.media.rendering.render import encode_frames
    n = int(round(seconds * fps))
    sw = min(w, 1280) // 2 * 2
    sh = int(round(h * sw / w)) // 2 * 2
    small = lambda f: f if sw == w else cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA)
    stills, lum, at = {}, [], {int(round(q * (n - 1))): q for q in (0, 0.25, 0.5, 0.75, 1.0)}
    pair50 = None

    def gen():
        nonlocal pair50
        loops = int(np.ceil(n / max(1, sum(1 for _ in read_frames(night, w, h)))))
        for i, (a, b) in enumerate(zip(_looped(night, w, h, loops), _looped(morning, w, h, loops))):
            if i >= n:
                break
            f = blend(a, b, i / (n - 1))
            lum.append((float(f.mean()), float(a.mean()), float(b.mean())))
            if i in at:
                stills[at[i]] = cv2.resize(f, (480, int(round(h * 480 / w))), interpolation=cv2.INTER_AREA)
                if at[i] == 0.5:
                    pair50 = (a.copy(), b.copy())
            yield small(f)

    video = d / f"dawn_change_{stamp}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    encode_frames(gen(), video, w=sw, h=sh, fps=fps, total=n, encoder="libx264", crf=20, preset="veryfast")
    strip = d / f"dawn_stills_{stamp}.jpg"
    cv2.imwrite(str(strip), np.hstack([stills[q] for q in sorted(stills)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return {"video": video, "stills": strip, "checks": checks_from(lum, pair50)}


def checks_from(lum: list[tuple], pair50) -> list[dict]:
    """Checks on the change itself, from the frames of the sped-up sample (so before any full render).
    lum: per frame the mean brightness of (the blended frame, the night frame, the morning frame)."""
    items = []
    steps = np.abs(np.diff(np.asarray(lum, np.float64).reshape(-1, 3), axis=0))
    # the loops themselves flicker (fire, lightning): only what the change adds on top of the two loops counts
    extra = steps[:, 0] - steps[:, 1:].max(axis=1) if len(steps) else np.zeros(1)
    worst, loops = float(extra.max()), float(steps[:, 1:].max()) if len(steps) else 0.0
    ok = worst <= 1.0
    items.append({"check": "No sudden brightness step during the change", "status": "pass" if ok else "warn",
                  "measured": f"the change adds at most {max(worst, 0.0):.2f} per frame in this 30 s sample; the loops themselves "
                              f"step up to {loops:.2f} (fire, lightning; 0-255)",
                  "detail": None if ok else "One frame of the change differs more from the one before than the two loops explain"})
    if pair50 is not None:
        m = edge_match(*pair50)
        m.pop("_miss")
        st = "pass" if m["score"] >= ALIGN_WARN else "warn" if m["score"] >= ALIGN_MIN else "fail"
        items.append({"check": "No double edges halfway (the two loops show the same shapes)", "status": st,
                      "measured": f"edge match {m['score']:.0%} of the two rendered frames at 50%", "kind": "heuristic",
                      "detail": None if st == "pass" else "Edges that exist in only one of the two pictures show as faint doubles "
                                                          "halfway. Look at the 50% still."})
    return items


def final_checks(final: Path, pl: dict, master_s: float, duration_s: float, *, w: int, h: int, fps: int,
                 morning: Path | None = None) -> list[dict]:
    """After the full render: jumps where the three parts are joined, the total length, and whether the picture
    after the change is still on the loop's clock (the sound is laid on that clock)."""
    from app.media.rendering import ffmpeg as ff
    items = []

    def window(t: float, n: int, src: Path = final, diff: bool = True):
        """Frame-to-frame change of n frames starting at time t (keyframe-accurate seek, then decoding)."""
        cmd = ["-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(src), "-frames:v", str(n), "-an",
               "-vf", f"scale={ALIGN_W}:-2", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        import subprocess
        from app.config.settings import get_settings
        raw = subprocess.run([get_settings().ffmpeg, "-hide_banner", "-nostdin", *cmd], capture_output=True).stdout
        sh = len(raw) // (ALIGN_W * n) if n else 0
        if sh == 0:
            return None
        fr = np.frombuffer(raw[: ALIGN_W * sh * n], np.uint8).reshape(n, sh, ALIGN_W).astype(np.float32)
        return np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2)) if diff else fr

    half = max(2, int(fps))
    ordinary = window(master_s - half / fps, 2 * half)  # an ordinary loop join, in the untouched night part
    for name, t in (("start of the change", pl["starts_s"]), ("end of the change", pl["ends_s"])):
        if t >= duration_s - 1:
            continue
        d = window(t - half / fps, 2 * half)
        if d is None or ordinary is None:
            items.append({"check": f"No jump at the {name}", "status": "warn", "measured": "could not be read"})
            continue
        j, ref = float(d[half - 1]), max(float(ordinary[half - 1]), float(np.median(d)), 0.05)
        ok = j <= 3 * ref + 0.5
        items.append({"check": f"No jump at the {name} ({t / 60:.1f} min)", "status": "pass" if ok else "fail",
                      "measured": f"step {j:.2f}; an ordinary loop join {float(ordinary[half - 1]):.2f} (0-255)"})
    t = duration_s - min(master_s / 2, 5.0)  # near the very end: any drift over the whole video would show here
    if morning is not None and pl.get("after", 0) > 0:
        got, want = window(t, 3, diff=False), window(t % master_s, 3, morning, diff=False)
        if got is None or want is None or got.shape != want.shape:
            items.append({"check": "Picture and sound still in sync after the change", "status": "warn", "measured": "could not be read"})
        else:
            dd = float(np.abs(got - want).mean())
            items.append({"check": "Picture and sound still in sync after the change", "status": "pass" if dd < 1.0 else "fail",
                          "measured": f"the frame at {t / 60:.1f} min differs {dd:.2f} (0-255) from the same moment of the morning loop",
                          "detail": "sound events are placed on the loop's clock; the picture is still exactly on it"})
    info = ff.probe(final)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), {})
    dv, da = float(v.get("duration") or info["format"]["duration"]), float(a.get("duration") or info["format"]["duration"])
    ok = abs(dv - duration_s) <= 1.5 / fps + 0.05 and abs(da - duration_s) <= 0.1
    items.append({"check": "Same total length, picture and sound", "status": "pass" if ok else "fail",
                  "measured": f"picture {dv:.2f} s, sound {da:.2f} s, asked {duration_s:.2f} s"})
    return items
