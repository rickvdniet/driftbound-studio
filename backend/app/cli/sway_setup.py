"""Replace a twisting shimmer on a tree with a sway effect, set the scene wind, and measure the result.

Run from the backend folder (the studio may keep running):
    .venv\\Scripts\\python -m app.cli.sway_setup snowy-christmas-village-at-night
Options: --pivot 0.91 0.62, --dry-run (measure only, change nothing), --no-full-qa (skip the full QA run).

What it does (no build, no render, no approvals):
1. scene.wind: direction and strength from the snow particles' wind (fractions of the width per second).
2. The shimmer on mask --mask (default tree_branches) becomes a sway on the same mask with its pivot at the
   trunk base. Other shimmers (the candle flame) stay as they are.
3. The audio layer --gust-layer (default window_gusts) follows the scene's gust signal if it is a procedural
   wind layer, so the gusts you hear are the gusts you see.
4. Measures the sway on frames (half resolution, like qa_auto): shift per block over time, coherence, wind lean,
   tip displacement, and writes frame previews plus a pivot check image. Then runs the full visual QA.
"""
import argparse
import copy
import json
from datetime import datetime

import cv2
import numpy as np
from sqlalchemy import select

from app.db import session
from app.media.animation.effects import REFERENCE_WIDTH
from app.media.animation.masks import build_mask, preview_overlay
from app.media.rendering.render import build_effects, fit_image, frame_iter
from app.models import Project
from app.quality import qa_auto
from app.services import pipeline
from app.services import workspace as wsp


def _find_project(db, key: str) -> Project:
    p = db.get(Project, key)
    if p:
        return p
    for cand in db.scalars(select(Project)):
        if key.lower() in (cand.name or "").lower():
            return cand
    raise SystemExit(f"Project '{key}' not found")


def _frac_wind(e: dict) -> float | None:
    p = e.get("params") or {}
    w = p.get("wind")
    if not w:
        return None
    return float(w) if p.get("units") == "frac" else float(w) / REFERENCE_WIDTH


def _trunk_hint(mask: np.ndarray, pivot, w, h):
    """Bottom of the mask part nearest the pivot: where the crown ends (the trunk base is at or below it)."""
    n, lab = cv2.connectedComponents((mask > 0.5).astype(np.uint8))
    if n < 2:
        return None
    px, py = pivot[0] * w, pivot[1] * h
    best, bd = None, 1e18
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        d = float(np.min((xs - px) ** 2 + (ys - py) ** 2))
        if d < bd:
            best, bd = (xs, ys), d
    xs, ys = best
    yb = ys.max()
    low = ys >= yb - max(2, int(0.01 * h))
    return float(xs[low].mean()) / w, float(yb) / h, float(xs.min()) / w, float(xs.max()) / w, float(ys.min()) / h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--mask", default="tree_branches")
    ap.add_argument("--pivot", nargs=2, type=float, default=[0.91, 0.62])
    ap.add_argument("--gust-layer", default="window_gusts")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-full-qa", action="store_true")
    a = ap.parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    with session() as db:
        p = _find_project(db, a.project)
        pid, data = p.id, copy.deepcopy(p.data)
        img_path = pipeline._image_path(db, p)
    d = wsp.project_dir(pid)
    out_dir = d / "quality" / f"sway_setup_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    anim, audio = copy.deepcopy(data["animation"]), copy.deepcopy(data["audio"])
    r = data["render"]
    print(f"Project {pid}: render {r['width']}x{r['height']} @ {r['fps']} fps, loop {r['loop_seconds']} s")

    # 1. scene wind from the snow
    winds = [(e.get("id"), _frac_wind(e)) for e in anim.get("effects", []) if e.get("type") == "particles"]
    winds = [(i, v) for i, v in winds if v]
    for e in anim.get("effects", []):
        if e.get("type") in ("smoke", "steam"):
            print(f"  {e.get('type')} {e.get('id')}: bend={(e.get('params') or {}).get('bend')} (positive = to the right)")
    for i, v in winds:
        print(f"  particles {i}: wind {v:+.4f} of width/s ({v * REFERENCE_WIDTH:+.0f} px/s @1920)")
    if winds:
        vals = np.array([v for _, v in winds])
        strength, sign = float(np.abs(vals).mean()), (1.0 if vals.mean() >= 0 else -1.0)
    else:
        strength, sign = 0.0275, 1.0
        print("  no particle wind found: using 0.0275 of width/s to the right")
    gust_layer = next((l for l in audio.get("layers", []) if l.get("id") == a.gust_layer), None)
    rate = float(((gust_layer or {}).get("params") or {}).get("gust_rate", 0.12))
    scene = copy.deepcopy(data.get("scene") or {})
    scene["wind"] = {"direction": [sign, 0.0], "strength": round(strength, 5),
                     "gusts": {"rate": rate, "seed": int((scene.get("wind") or {}).get("gusts", {}).get("seed", 1))}}
    print(f"scene.wind = {json.dumps(scene['wind'])}")

    # 3. gust audio layer
    if gust_layer is None:
        print(f"Audio layer '{a.gust_layer}' not found; layers: {[l.get('id') + ':' + l.get('type') for l in audio.get('layers', [])]}")
    elif gust_layer.get("type") == "wind":
        gust_layer.setdefault("params", {})["gust_source"] = "scene"
        print(f"Audio layer '{a.gust_layer}' (wind) now follows the scene gust signal")
    else:
        print(f"Audio layer '{a.gust_layer}' is type '{gust_layer.get('type')}': only procedural 'wind' layers can follow "
              "the scene gusts. Its sound stays as it is; the sway gusts follow the scene signal.")

    # 2. shimmer on the tree -> sway
    effects, replaced = [], None
    for e in anim.get("effects", []):
        if e.get("type") == "shimmer" and e.get("mask") == a.mask and replaced is None:
            replaced = e
            new = {"type": "sway", "id": (e.get("id") or "shimmer").replace("shimmer", "sway"), "mask": a.mask,
                   "seed": e.get("seed", 11),
                   "params": {"pivot": [round(a.pivot[0], 4), round(a.pivot[1], 4)], "axis": [0, -1],
                              "amplitude": round(2.5 / REFERENCE_WIDTH, 6), "flutter": round(0.5 / REFERENCE_WIDTH, 6),
                              "units": "frac"}}
            if "intensity" in (e.get("params") or {}):
                new["params"]["intensity"] = e["params"]["intensity"]
            if e.get("enabled") is False:
                new["enabled"] = False
            effects.append(new)
            print(f"Replacing {e.get('id')} (shimmer on '{a.mask}') with {new['id']} (sway): {json.dumps(new['params'])}")
        else:
            effects.append(e)
    already = next((e for e in effects if e.get("type") == "sway" and e.get("mask") == a.mask), None)
    if replaced is None and already is None:
        raise SystemExit(f"No shimmer or sway on mask '{a.mask}' found")
    if replaced is None:
        already["params"]["pivot"] = [round(a.pivot[0], 4), round(a.pivot[1], 4)]
        print(f"{already['id']} is already a sway; pivot set to {already['params']['pivot']}")
    anim["effects"] = effects
    sway_cfg = next(e for e in effects if e.get("type") == "sway" and e.get("mask") == a.mask)

    # pivot check image (mask outline + pivot + trunk axis) at 960 wide
    base_bgr = cv2.imread(str(img_path))
    W9, H9 = 960, int(960 * base_bgr.shape[0] / base_bgr.shape[1])
    im9 = cv2.resize(base_bgr, (W9, H9), interpolation=cv2.INTER_AREA)
    m9 = build_mask(anim["masks"].get(a.mask), W9, H9, wsp.ws())
    hint = _trunk_hint(m9, a.pivot, W9, H9)
    if hint:
        print(f"Mask '{a.mask}' near the pivot: x {hint[2]:.3f}-{hint[3]:.3f}, top y {hint[4]:.3f}, "
              f"bottom at x {hint[0]:.3f}, y {hint[1]:.3f}. Pivot used: {a.pivot}. "
              "The pivot should be the trunk base (at or below the bottom of the crown).")
    ov = preview_overlay(im9, m9)
    pp = (int(a.pivot[0] * W9), int(a.pivot[1] * H9))
    cv2.line(ov, pp, (pp[0], max(0, pp[1] - int(0.5 * H9))), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(ov, pp, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
    cv2.imwrite(str(out_dir / "pivot_check.jpg"), ov)

    # 4. measure (half resolution, like qa_auto) before saving anything
    new_data = {**data, "animation": anim, "audio": audio, "scene": scene}
    anim_r = pipeline.with_scene(anim, new_data)
    W, H = r["width"] // 4 * 2, r["height"] // 4 * 2
    fps, T = r["fps"], int(round(r["loop_seconds"] * r["fps"]))
    base = fit_image(img_path, W, H, anim.get("fit", "cover"), tuple(anim.get("focus", (0.5, 0.5))))
    only = {**anim_r, "effects": [sway_cfg]}
    e = build_effects(base, only, W, H, T, fps, wsp.ws())[0]
    rep = qa_auto.sway_report(e, r, W)
    if not rep["ok"]:
        raise SystemExit("The sway has no measurable area: is the mask above the pivot?")
    print(f"\nSway measured at {W}x{H} (half resolution), shifts in output px ({r['width']} wide) along the bend "
          f"direction (+ = {'right' if e.perp[0] > 0 else 'down'}); wind force {e.force:.2f}, lean {e.lean:+.2f}")
    print(f"{'block':<11}{'peak':>7}{'mean':>8}{'min':>8}{'max':>8}{'r(tips)':>9}")
    for n_, sh, c in zip(rep["blocks"], rep["shifts"], rep["corr"]):
        print(f"{n_:<11}{np.abs(sh).max():7.2f}{sh.mean():+8.2f}{sh.min():+8.2f}{sh.max():+8.2f}{c:9.2f}")
    tip = rep["tip_shifts"]
    print(f"{'tips (15%)':<11}{np.abs(tip).max():7.2f}{tip.mean():+8.2f}{tip.min():+8.2f}{tip.max():+8.2f}")
    print("\nShift per block over time (output px), every 2 s:")
    print("   t  " + "".join(f"{n_:>11}" for n_ in rep["blocks"]) + "       tips   gust")
    step = max(1, int(round(2 / (rep["times"][1] - rep["times"][0]))))
    for j in range(0, len(rep["times"]), step):
        t = rep["times"][j]
        g = float(e.gust_at(t)) if e.gust is not None else 0.0
        print(f"{t:5.1f} " + "".join(f"{x[j]:+11.2f}" for x in rep["shifts"]) + f"{tip[j]:+11.2f}{g:7.2f}")
    print(f"\nTips: peak {rep['tip_p95_out']:.2f} px at {r['width']} wide = {rep['tip_p95_1920']:.2f} px @1920 "
          f"(target {qa_auto.SWAY_MIN_PX}-{qa_auto.SWAY_MAX_PX}); mean {rep['tip_mean_1920']:+.2f} px @1920 "
          f"({'leans downwind' if rep['tip_mean_1920'] * np.sign(e.lean or 1) > 0 else 'does NOT lean downwind'})")
    print(f"Coherence: min r (mid+top) {min(rep['corr'][2:]):.2f} (target >= {qa_auto.SWAY_COHERENCE_MIN})")

    if a.dry_run:
        print(f"\nDry run: nothing saved. Pivot check: {out_dir / 'pivot_check.jpg'}")
        return

    (out_dir / "config_before.json").write_text(json.dumps({k: data.get(k) for k in ("animation", "audio", "scene")}, indent=1), encoding="utf-8")
    with session() as db:
        p = db.get(Project, pid)
        pipeline.update_config(db, p, animation=anim, audio=audio, scene=scene)
    print(f"\nSaved. Previous config backed up in {out_dir / 'config_before.json'}")

    # frame previews at 960 (same path as the dashboard's frame preview): rest, most downwind, most upwind
    D = e.D
    picks = {"rest": int(np.argmin(np.abs(D))), "downwind": int(np.argmax(D * np.sign(e.lean or 1))),
             "upwind": int(np.argmin(D * np.sign(e.lean or 1)))}
    with session() as db:
        anim_now = pipeline.anim_cfg(db.get(Project, pid))
    for name, f in picks.items():
        fr = next(frame_iter(img_path, anim_now, 960, 540, fps, r["loop_seconds"], wsp.ws(), frames=[f]))
        cv2.imwrite(str(out_dir / f"frame_{name}_t{f / fps:05.1f}.jpg"), fr)
    print(f"Frame previews and pivot check: {out_dir}")

    if not a.no_full_qa:
        print("\nFull visual QA (half resolution, a few minutes; changes nothing)...")
        polys = {k: len((v or {}).get("polygons", [])) for k, v in (anim.get("masks") or {}).items()}
        res = qa_auto.run(img_path, anim_now, r, wsp.ws(), out_dir / "qa", polys)
        for it in res["items"]:
            flag = "BLOCKING " if it.get("blocking") else ""
            print(f"  [{it['status']:>4}] {flag}{it['check']}: {it.get('measured')}")
        print("\nSway block details are in the 'Sway is coherent' row above.")


if __name__ == "__main__":
    main()
