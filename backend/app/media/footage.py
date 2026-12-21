"""Footage scan: find single frames or short bursts in a clip that are much brighter or darker than the frames
around them (a camera flash, a white frame, a dropped/corrupt frame). On a looped overlay such a frame shows
up as a flash every cycle and makes a glow that follows the footage pump.

Measured on a tiny grey copy of the clip (64x36), so a 30 s clip scans in about a second.
"""
import subprocess
from pathlib import Path

import numpy as np

SCAN_W, SCAN_H = 64, 36
BRIGHT_RATIO = 1.6   # a burst this many times brighter than the local median brightness is a flash
DARK_RATIO = 0.6     # ... or this much darker is a dark glitch
MIN_ABS = 0.03       # and the difference is at least this much (0..1), so noise in black footage doesn't count
MAX_BURST_S = 1.0    # longer changes are lighting changes in the footage, not glitches
JUMP_RATIO = 4.0     # a frame that differs from both neighbours this many times more than they differ: glitch


def _fps(path: Path) -> float:
    from app.media.rendering import ffmpeg as ff
    v = next(s for s in ff.probe(path)["streams"] if s["codec_type"] == "video")
    num, _, den = str(v.get("avg_frame_rate") or v.get("r_frame_rate") or "25/1").partition("/")
    rate = float(num) / float(den or 1) if float(den or 1) else 25.0
    return rate if 1 <= rate <= 240 else 25.0


def decode_small(path: Path, max_s: float = 600) -> tuple[np.ndarray, float]:
    """(frames as float32 [n, 36, 64] in 0..1, frame rate) at the clip's own frame rate."""
    from app.config.settings import get_settings
    raw = subprocess.run([get_settings().ffmpeg, "-v", "error", "-i", str(path), "-t", str(max_s), "-an",
                          "-vf", f"scale={SCAN_W}:{SCAN_H},format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    n = len(raw) // (SCAN_W * SCAN_H)
    fr = np.frombuffer(raw[: n * SCAN_W * SCAN_H], np.uint8).reshape(n, SCAN_H, SCAN_W).astype(np.float32) / 255
    return fr, _fps(path)


def find_glitches(frames: np.ndarray, fps: float) -> list[dict]:
    """[{start_s, end_s, kind (flash|dark|glitch), ratio}] for every short burst that stands out."""
    from scipy.ndimage import median_filter
    n = len(frames)
    if n < 5:
        return []
    m = frames.mean(axis=(1, 2)).astype(np.float64)
    win = max(5, int(round(fps * 2)) | 1)  # +- 1 s
    med = median_filter(m, size=win, mode="nearest")
    ratio = (m + 0.02) / (med + 0.02)
    bad = ((ratio > BRIGHT_RATIO) | (ratio < DARK_RATIO)) & (np.abs(m - med) > MIN_ABS)
    # content glitch: a frame unlike both neighbours while the neighbours are alike (same brightness possible)
    d = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    jump = np.zeros(n, bool)
    for i in range(1, n - 1):
        around = float(np.abs(frames[i + 1] - frames[i - 1]).mean()) + 0.004
        if min(d[i - 1], d[i]) > JUMP_RATIO * around and min(d[i - 1], d[i]) > 0.02:
            jump[i] = True
    out = []
    i = 0
    while i < n:
        if bad[i] or jump[i]:
            j = i
            while j + 1 < n and (bad[j + 1] or jump[j + 1]):
                j += 1
            if (j - i + 1) / fps <= MAX_BURST_S:
                seg = ratio[i:j + 1]
                peak = float(seg.max() if seg.max() >= 1 else seg.min())
                kind = "flash" if peak > BRIGHT_RATIO else "dark" if peak < DARK_RATIO else "glitch"
                out.append({"start_s": round(i / fps, 3), "end_s": round((j + 1) / fps, 3), "kind": kind,
                            "ratio": round(peak, 2), "frames": j - i + 1})
            i = j + 1
        else:
            i += 1
    return out


def clean_trim(duration_s: float, glitches: list[dict], margin_s: float = 0.3) -> list[float] | None:
    """Longest [start_s, end_s] of the clip that keeps margin_s away from every glitch (None: clip is clean)."""
    if not glitches:
        return None
    cuts = sorted((max(0.0, g["start_s"] - margin_s), min(duration_s, g["end_s"] + margin_s)) for g in glitches)
    best, t = (0.0, 0.0), 0.0
    for a, b in cuts + [(duration_s, duration_s)]:
        if a - t > best[1] - best[0]:
            best = (t, a)
        t = max(t, b)
    return [round(best[0], 2), round(best[1], 2)]


def scan(path: Path) -> dict:
    """Scan a clip: {duration_s, fps, glitches, clean_trim}. Stored on the clip asset and shown in the UI."""
    frames, fps = decode_small(path)
    dur = len(frames) / fps
    g = find_glitches(frames, fps)
    return {"duration_s": round(dur, 3), "fps": round(fps, 3), "glitches": g, "clean_trim": clean_trim(dur, g)}


def in_range(glitches: list[dict], trim) -> list[dict]:
    """Glitches inside the part of the clip an overlay uses (trim [a, b], or the whole clip)."""
    if not trim:
        return list(glitches)
    a, b = float(trim[0]), float(trim[1])
    return [g for g in glitches if g["end_s"] > a and g["start_s"] < b]
