"""What is left of a scene after a YouTube-like re-encode.

YouTube re-compresses every upload at a bitrate that depends on the resolution. Dark scenes with fine rain, dust
or grain lose the most: particles smear away and smooth shadows break into bands. This module re-encodes a few
seconds with VP9 at a bitrate of that order and measures, per effect area, how much of the frame-to-frame motion
is left, and how much of the dark picture went flat.

The bitrates are rough estimates of what YouTube serves (kind: heuristic), not YouTube's encoder or its real
numbers; the measurements are real for this simulation. Treat the result as a warning light, then look yourself."""
from pathlib import Path

import cv2
import numpy as np

from app.media.rendering import ffmpeg as ff

# Rough VP9 video bitrates per output height (kbit/s). Estimates, not published figures.
SIM_KBPS = {720: 1200, 1080: 2300, 1440: 6000, 2160: 12000}
KEPT_WARN, KEPT_BAD = 0.6, 0.35      # share of an effect's motion that survives (heuristic thresholds)
FLAT_WARN = 0.15                     # extra share of dark 8x8 blocks that went completely flat


def sim_kbps(height: int) -> int:
    return SIM_KBPS[min(SIM_KBPS, key=lambda h: abs(h - int(height)))]


def encode_like_youtube(src: Path, out: Path, height: int, fps: int) -> dict:
    """Re-encode src at the simulated bitrate. VP9 when this FFmpeg has it, else H.264 at 1.5x the bitrate."""
    kbps = sim_kbps(height)
    try:
        ff.run(["-y", "-i", str(src), "-an", "-c:v", "libvpx-vp9", "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.5)}k",
                "-bufsize", f"{kbps * 2}k", "-deadline", "good", "-cpu-used", "4", "-row-mt", "1", "-g", str(fps * 4),
                "-pix_fmt", "yuv420p", str(out)], timeout=1800)
        return {"codec": "VP9", "kbps": kbps}
    except ff.FFmpegError:
        k = int(kbps * 1.5)
        ff.run(["-y", "-i", str(src), "-an", "-c:v", "libx264", "-b:v", f"{k}k", "-maxrate", f"{int(k * 1.5)}k", "-bufsize",
                f"{k * 2}k", "-preset", "medium", "-g", str(fps * 4), "-pix_fmt", "yuv420p", str(out)], timeout=1800)
        return {"codec": "H.264 (this FFmpeg has no VP9 encoder)", "kbps": k}


def _gray_frames(path: Path, scale_w: int):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                return
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            yield g if g.shape[1] <= scale_w else cv2.resize(g, (scale_w, round(g.shape[0] * scale_w / g.shape[1])),
                                                             interpolation=cv2.INTER_AREA)
    finally:
        cap.release()


def _flat_share(g: np.ndarray) -> float:
    """Share of the dark 8x8 blocks (mean < 70 of 255) in which every pixel has the same value."""
    h, w = g.shape[0] // 8 * 8, g.shape[1] // 8 * 8
    b = g[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    dark = b.mean(axis=1) < 70
    return float((np.ptp(b[dark], axis=1) < 0.5).mean()) if dark.any() else 0.0


def measure(src: Path, sim: Path, regions: dict[str, np.ndarray], scale_w: int = 1280) -> dict:
    """regions: {effect id: mask 0..1 at any size}. Kept = how much of the original frame-to-frame change inside
    the region comes back in the re-encode (the re-encode's change projected on the original's; the encoder's own
    flicker does not count). Measured at up to 1280 px wide: about what a viewer at normal distance resolves."""
    a_prev = b_prev = None
    mot = {k: [0.0, 0.0] for k in ["whole picture", *regions]}
    flat_a, flat_b, n, masks = [], [], 0, None
    for a, b in zip(_gray_frames(src, scale_w), _gray_frames(sim, scale_w)):
        if masks is None:
            masks = {k: cv2.resize(m.astype(np.float32), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA) > 0.3
                     for k, m in regions.items()}
            masks["whole picture"] = np.ones(a.shape, bool)
        if a_prev is not None:
            da, db = a - a_prev, b - b_prev
            for k, m in masks.items():
                if m.any():  # without the region's overall brightness change (a flash, a flicker): that always survives
                    xa, xb = da[m] - da[m].mean(), db[m] - db[m].mean()
                    mot[k][0] += float((xa ** 2).mean())
                    mot[k][1] += float((xa * xb).mean())
        if n % 12 == 0:
            flat_a.append(_flat_share(a))
            flat_b.append(_flat_share(b))
        a_prev, b_prev, n = a, b, n + 1
    # None: (almost) nothing moves there (mean square change under 0.05 grey levels per frame)
    kept = {k: (round(max(0.0, v[1] / v[0]), 2) if v[0] > 0.05 * max(1, n - 1) else None) for k, v in mot.items()}
    return {"frames": n, "kept": kept, "flat_before": round(float(np.mean(flat_a or [0])), 3),
            "flat_after": round(float(np.mean(flat_b or [0])), 3)}


def items(m: dict, sim: dict, height: int, kinds: dict[str, str]) -> list[dict]:
    """Readable findings. kinds: {effect id: effect type}, to give fitting advice."""
    out = []
    bigger = {1080: "1440p", 1440: "4K"}.get(int(height))
    more = (f"Rendering at {bigger} helps most: YouTube gives it roughly {sim_kbps({'1440p': 1440, '4K': 2160}[bigger]) / sim['kbps']:.1f}x "
            f"the bitrate (estimate)") if bigger else "This is already the highest resolution"
    for k, v in m["kept"].items():
        if v is None or k == "whole picture":
            continue
        fine = kinds.get(k) in ("particles", "stars", "window_drops", "window_droplets", "living_detail")
        tip = (f"Make it survive: larger or brighter particles, fewer of them, less depth blur. {more}" if fine
               else f"Slow, soft movement compresses well; a stronger effect survives better. {more}")
        level = "ok" if v >= KEPT_WARN else "warn" if v >= KEPT_BAD else "error"
        out.append({"level": level, "check": f"'{k}' keeps {round(100 * min(v, 1.5))}% of its movement", "effect": k,
                    "detail": None if level == "ok" else tip})
    extra = m["flat_after"] - m["flat_before"]
    out.append({"level": "ok" if extra < FLAT_WARN else "warn",
                "check": f"Dark areas that went flat: {100 * m['flat_before']:.0f}% before, {100 * m['flat_after']:.0f}% after",
                "detail": None if extra < FLAT_WARN else
                "Smooth shadows are breaking into flat patches and bands. A little film grain (0.002-0.004) or a slightly "
                f"brighter black level hides it. {more}"})
    return out


def side_by_side(src: Path, sim: Path, out: Path, box: tuple[int, int, int, int], fps: int, label: str):
    """Left the Studio's picture, right the simulation, the same 1:1 pixels (no scaling)."""
    x0, y0, w, h = box
    a, b = cv2.VideoCapture(str(src)), cv2.VideoCapture(str(sim))
    tmp = out.with_suffix(".raw.mp4")
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * w + 4, h))
    try:
        while True:
            oa, fa = a.read()
            ob, fb = b.read()
            if not (oa and ob):
                break
            row = np.hstack([fa[y0:y0 + h, x0:x0 + w], np.full((h, 4, 3), 90, np.uint8), fb[y0:y0 + h, x0:x0 + w]])
            cv2.putText(row, "Studio", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(row, label, (w + 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
            wr.write(row)
    finally:
        a.release(), b.release(), wr.release()
    ff.run(["-y", "-i", str(tmp), "-an", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out)], timeout=600)
    tmp.unlink(missing_ok=True)
