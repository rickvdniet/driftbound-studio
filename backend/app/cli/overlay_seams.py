"""Measure the footage overlays of a project frame by frame over one whole loop, in memory (no video encoding).

    python -m app.cli.overlay_seams <project_id> [--full] [--video <preview or master .mp4>]

For each video_overlay: the median frame step, the step at the loop point (frame T-1 -> 0), at every pingpong
turnaround and crossfade start, how far the clip's own steps spread, and whether the motion mirrors exactly
around each reversal. A skipped frame shows as about 2x the median, a repeated (held) frame as 0x.
Measures at half resolution like the QA (--full: output resolution). Reads the project only; changes nothing.

--video: also decode that file and print, per overlay area, the step sizes of the encoded frames next to the frames
as rendered in memory, around the loop point, each turnaround and a few ordinary places. Equal columns: the
encoder adds nothing. A step that is large only in the file: the encoder (for example a keyframe).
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


def video_frames(path: str, idx: list[int], w: int, h: int) -> dict:
    """Frames `idx` of a video file, scaled to w x h (float32 BGR in [0,1]); decodes the file once."""
    import subprocess
    sel = "+".join(f"eq(n\\,{i})" for i in sorted(set(idx)))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select={sel},scale={w}:{h}:flags=area", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32) / 255
    return dict(zip(sorted(set(idx)), fr))


def compare_with_video(path, base, anim, effects, W, H, T, fps, workspace) -> None:
    from app.media.rendering.render import build_effects, compose_frame
    allfx = build_effects(base, {**anim, "camera": None, "look": None, "grain": 0.0}, W, H, T, fps, workspace)
    for o in effects:
        turns = [int(round(T * (k + 0.5) / o.reps)) for k in range(o.reps)] if o.pingpong else []
        starts = sorted({T - 2, T - 1, 0, 1, T // 3, T // 3 + 1, 2 * T // 3} | {t + k for t in turns for k in (-2, -1, 0, 1)})
        need = sorted({f % T for s in starts for f in (s, s + 1)})
        enc = video_frames(path, need, W, H)
        x0, y0, x1, y1 = o.box
        raw = {f: compose_frame(base, allfx, f, T, {})[y0:y1, x0:x1].astype(np.float32) for f in need}  # 0-255
        print(f"\n{o.cfg.get('id')}: step inside its area, in memory vs in the file (0-255)")
        for s in starts:
            a, b = s % T, (s + 1) % T
            note = "  <- loop point" if a == T - 1 else "  <- turnaround" if (b in turns or a in turns) else ""
            print(f"  {a:>5} -> {b:<5} in memory {np.abs(raw[b] - raw[a]).mean():6.2f}   in the file "
                  f"{np.abs(enc[b][y0:y1, x0:x1] - enc[a][y0:y1, x0:x1]).mean() * 255:6.2f}{note}")
    print("\nThe file also holds the look, camera move and grain, which the in-memory frames leave out.")


def main(argv=None) -> int:
    from app.media.rendering.render import build_effects, fit_image
    from app.services import pipeline
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project_id")
    ap.add_argument("--full", action="store_true", help="measure at output resolution (slower)")
    ap.add_argument("--video", help="a preview or master file of this project to compare the encoded frames with")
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
    if a.video:
        compare_with_video(a.video, base, anim, effects, W, H, T, fps, wsp.ws())
    return 0


if __name__ == "__main__":
    sys.exit(main())
