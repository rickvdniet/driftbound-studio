"""Measure the footage overlays of a project frame by frame over one whole loop, in memory (no video encoding).

    python -m app.cli.overlay_seams <project_id> [--full]

For each video_overlay: the median frame step, the step at the loop point (frame T-1 -> 0), at every pingpong
turnaround and crossfade start, how far the clip's own steps spread, and whether the motion mirrors exactly
around each reversal. A skipped frame shows as about 2x the median, a repeated (held) frame as 0x.
Measures at half resolution like the QA (--full: output resolution). Reads the project only; changes nothing.
"""
import argparse
import sys

import numpy as np

from app.db import session
from app.models import Asset, Project
from app.services import workspace as wsp


def measure(o) -> dict:
    T = o.T
    prev, first, steps = None, None, np.empty(T)
    for f in range(T):
        x = o._loop_frame(f % o.P)
        if f == 0:
            first = x
        else:
            steps[f - 1] = float(np.abs(x - prev).mean()) * 255
        prev = x
    steps[T - 1] = float(np.abs(first - prev).mean()) * 255
    med = float(np.median(steps)) + 1e-9
    out = {"frames": len(o.frames), "median": med, "wrap": steps[T - 1] / med, "zero_to_one": steps[0] / med,
           "p10": float(np.percentile(steps, 10)) / med, "p90": float(np.percentile(steps, 90)) / med,
           "held": int((steps < 0.05 * med).sum()), "worst": [(int(f), round(float(steps[f] / med), 2)) for f in np.argsort(-steps)[:5]]}
    if o.pingpong:
        turns = [int(round(T * (k + 0.5) / o.reps)) for k in range(o.reps)]
        out["mode"] = f"pingpong, {o.reps} round trip(s), clip frames used {o.Lp}"
        out["turnarounds"] = [(t, round(steps[t - 1] / med, 2), round(steps[t] / med, 2)) for t in turns]
        out["mirror"] = max(float(np.abs(o._loop_frame(t - 1) - o._loop_frame(t + 1)).mean()) * 255 / med for t in turns)
    else:
        out["mode"] = f"crossfade {o.X} frames, period {o.P} ({T // o.P} per loop)" if o.X else f"native loop, period {o.P}"
        inner = [k * o.P - 1 for k in range(1, T // o.P)]
        out["same_seam_inside"] = float(np.mean(steps[inner])) / med if inner else None
        out["during_crossfade"] = float(np.mean([steps[i] for i in range(o.X)])) / med if o.X else None
    return out


def main(argv=None) -> int:
    from app.media.rendering.render import build_effects, fit_image
    from app.services import pipeline
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project_id")
    ap.add_argument("--full", action="store_true", help="measure at output resolution (slower)")
    a = ap.parse_args(argv)
    with session() as db:
        p = db.get(Project, a.project_id)
        if not p:
            print(f"no project {a.project_id!r}")
            return 1
        data = p.data
        img = wsp.resolve(db.get(Asset, data["approved_image_asset_id"]).path) if data.get("approved_image_asset_id") else None
    if img is None:
        print("approve an image first")
        return 1
    anim = pipeline.with_scene(data["animation"], data)
    r = data["render"]
    W, H = (r["width"], r["height"]) if a.full else (r["width"] // 4 * 2, r["height"] // 4 * 2)
    fps, T = r["fps"], int(round(r["loop_seconds"] * r["fps"]))
    overlays = [e for e in anim.get("effects", []) if e.get("type") == "video_overlay" and e.get("enabled", True)]
    if not overlays:
        print("no enabled footage overlays in this project")
        return 0
    base = fit_image(img, W, H, anim.get("fit", "cover"), tuple(anim.get("focus", (0.5, 0.5))))
    effects = build_effects(base, {**anim, "effects": [{**e, "attach_to": None} for e in overlays]}, W, H, T, fps, wsp.ws())
    print(f"{a.project_id}: loop {T} frames at {fps} fps, measured at {W}x{H} in memory. Steps are x the median step.")
    for o in effects:
        m = measure(o)
        print(f"\n{o.cfg.get('id')}  ({m['mode']}; {m['frames']} decoded frames)")
        print(f"  median step {m['median']:.3f}/255; the clip's own steps run from {m['p10']:.2f}x (10%) to {m['p90']:.2f}x (90%)")
        print(f"  loop point T-1 -> 0: {m['wrap']:.2f}x    0 -> 1: {m['zero_to_one']:.2f}x    held frames: {m['held']}")
        if o.pingpong:
            for t, before, after in m["turnarounds"]:
                print(f"  turnaround at frame {t}: {t - 1}->{t} {before:.2f}x, {t}->{t + 1} {after:.2f}x")
            print(f"  mirror around the turnaround (frame t-1 vs t+1): {m['mirror']:.3f}x (0 = exact)")
        elif m["same_seam_inside"] is not None:
            print(f"  the same clip seam inside the loop: {m['same_seam_inside']:.2f}x; steps during the crossfade: {m['during_crossfade']:.2f}x")
        print(f"  largest steps (frame, x): {m['worst']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
