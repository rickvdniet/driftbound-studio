"""A slow change of daylight over the whole video (night to dawn, dusk to night).

data.scene.daylight = {
    "to": "dawn",              # or "nightfall"
    "strength": 0.6,           # 0..1: how far the picture goes towards that state
    "outside_mask": "window",  # mask name: where the sky is seen; the rest is the room (optional)
    "from": 0.86, "until": 0.98   # fractions of the video length between which it changes
}

The picture loop is not rendered again. For the final:
  1. graded:     one copy of the visual master in its end state (every frame graded),
  2. transition: the master cross-faded into that copy over a whole number of master lengths,
  3. the final is master x k, transition, graded x the rest, joined by stream copy.
The first k masters are the untouched master and the change never starts in the first 15 minutes, so the start of
the final equals the approved preview. This is a grade of the finished picture, not a new lighting: shadows do
not move and lamps and fire keep their brightness.
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np

from app.config.settings import get_settings
from app.media.rendering import ffmpeg as ff

EARLIEST_S = 900.0
KEYS = {"to", "strength", "outside_mask", "from", "until"}
# gain: brightness factor, lift: added light (haze), tint: colour the light moves to, amount: how far.
# spill: how much of the outside change reaches the room around the window. Starting points, chosen by eye.
PRESETS = {
    "dawn": {"outside": (2.2, 0.05, "#FFDCC0", 0.35), "room": (1.18, 0.0, "#DDE4F0", 0.12), "spill": 0.35},
    "nightfall": {"outside": (0.35, 0.0, "#40558A", 0.40), "room": (0.80, 0.0, "#C8D0E8", 0.10), "spill": 0.30},
}


def spec(scene: dict | None) -> dict | None:
    d = (scene or {}).get("daylight")
    if not d:
        return None
    return {"to": d.get("to", "dawn"), "strength": float(d.get("strength", 0.6)), "outside_mask": d.get("outside_mask"),
            "from": float(d.get("from", 0.86)), "until": float(d.get("until", 0.98))}


def validate(scene: dict | None, masks: dict | None = None):
    d = (scene or {}).get("daylight")
    if d is None:
        return
    if not isinstance(d, dict) or set(d) - KEYS:
        raise ValueError(f"scene.daylight must be an object with: {sorted(KEYS)}")
    if not d:
        return
    c = spec(scene)
    if c["to"] not in PRESETS and c["to"] != "second_picture":
        raise ValueError(f"scene.daylight.to must be one of {sorted(PRESETS) + ['second_picture']}")
    if not 0 < c["strength"] <= 1:
        raise ValueError("scene.daylight.strength must be above 0 and at most 1")
    if not 0 <= c["from"] < c["until"] <= 1:
        raise ValueError("scene.daylight: 'from' must be before 'until', both between 0 and 1 (fractions of the video length)")
    if c["outside_mask"] and masks is not None and c["outside_mask"] not in masks:
        raise ValueError(f"scene.daylight.outside_mask '{c['outside_mask']}' is not a mask of this project")


def plan(duration_s: float, master_s: float, cfg: dict, earliest_s: float | None = None) -> dict | None:
    """How many master lengths play untouched, how many the change takes, how many follow in the end state.
    None when the video is too short for the change to start."""
    earliest_s = EARLIEST_S if earliest_s is None else earliest_s
    total = int(np.ceil(duration_s / master_s - 1e-9))
    before = max(1, int(np.ceil(max(cfg["from"] * duration_s, earliest_s) / master_s - 1e-9)))
    if before >= total:
        return None
    n = min(max(1, int(round((cfg["until"] - cfg["from"]) * duration_s / master_s))), total - before)
    return {"before": before, "transition": n, "after": total - before - n,
            "starts_s": before * master_s, "ends_s": (before + n) * master_s}


class Grade:
    """The end state as per-pixel maps; __call__(frame uint8 BGR, amount 0..1) -> uint8 BGR."""

    def __init__(self, cfg: dict, masks: dict | None, w: int, h: int, workspace: Path | None = None):
        from app.media.animation.effects import hex2bgr
        from app.media.animation.masks import build_mask
        pre, s = PRESETS[cfg["to"]], cfg["strength"]
        name = cfg.get("outside_mask")
        out = build_mask((masks or {})[name], w, h, workspace) if name and name in (masks or {}) else np.zeros((h, w), np.float32)
        near = cv2.GaussianBlur(out, (0, 0), 0.12 * w) if out.any() else out
        near = near / max(float(near.max()), 1e-6) * (1 - out) * pre["spill"]  # light from outside on the room around it
        room = 1 - out
        (go, lo, to, ao), (gr, _, tr, ar) = pre["outside"], pre["room"]
        self.gain = (1 + s * ((go - 1) * (out + near) + (gr - 1) * room * (1 - near)))[..., None].astype(np.float32)
        self.lift = (s * lo * out)[..., None].astype(np.float32)
        norm = lambda c: c / max(float(c @ np.array([0.114, 0.587, 0.299], np.float32)), 1e-6)  # same brightness
        self.amount = (s * (ao * out + ar * room))[..., None].astype(np.float32)
        self.tint = (norm(hex2bgr(to)) * out[..., None] + norm(hex2bgr(tr)) * room[..., None]).astype(np.float32)

    def __call__(self, frame: np.ndarray, amount: float = 1.0) -> np.ndarray:
        x = frame.astype(np.float32) / 255
        y = x * (1 + (self.gain - 1) * amount) + self.lift * amount
        lum = y @ np.array([0.114, 0.587, 0.299], np.float32)
        a = self.amount * amount
        y = y * (1 - a) + lum[..., None] * self.tint * a
        return np.clip(y * 255 + 0.5, 0, 255).astype(np.uint8)


def read_frames(video: Path, w: int, h: int):
    """Decoded frames of a video as uint8 BGR arrays, one at a time."""
    cmd = [get_settings().ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video),
           "-vf", "scale=in_color_matrix=bt709:in_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=bgr24",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        n = w * h * 3
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.kill()
        proc.wait()


def render_graded(master: Path, out: Path, grade: Grade, *, w: int, h: int, fps: int, frames: int, encoder: str, crf: int,
                  preset: str, progress=None) -> Path:
    """The master in its end state, encoded exactly like the master so the two can be joined by stream copy."""
    from app.media.rendering.render import encode_frames
    encode_frames((grade(f) for f in read_frames(master, w, h)), out, w=w, h=h, fps=fps, total=frames, encoder=encoder,
                  crf=crf, preset=preset, progress=progress, label="daylight: end state, frame")
    return out


def render_transition(master: Path, graded: Path, out: Path, masters: int, frames: int, *, fps: int, h: int, encoder: str,
                      crf: int, preset: str) -> Path:
    """`masters` master lengths in which the master fades into its graded copy (a straight cross-fade)."""
    fmt = "nv12" if encoder == "h264_qsv" else "yuv420p"
    total = masters * frames
    graph = (f"[1:v]format=yuva420p,fade=t=in:st=0:d={total / fps:.6f}:alpha=1[c];"
             f"[0:v][c]overlay=format=yuv420,format={fmt},"
             "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[v]")
    ff.run(["-y", "-stream_loop", str(masters - 1), "-i", str(master), "-stream_loop", str(masters - 1), "-i", str(graded),
            "-filter_complex", graph, "-map", "[v]", "-frames:v", str(total),
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            *ff.video_encoder_args(encoder, crf, preset, fps, h), "-movflags", "+faststart", "-an", str(out)])
    return out


def concat_list(path: Path, master: Path, transition: Path, graded: Path, pl: dict, master_s: float) -> Path:
    """ffconcat file: the untouched master, the transition, then the end state until the video is over."""
    q = lambda p: "file '" + str(p.resolve()).replace("\\", "/").replace("'", "'\\''") + "'"
    lines = ["ffconcat version 1.0"]
    for p, n, dur in ((master, pl["before"], master_s), (transition, 1, master_s * pl["transition"]), (graded, pl["after"], master_s)):
        for _ in range(n):
            lines += [q(p), f"duration {dur:.6f}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sample_image(frame: np.ndarray, grade: Grade, out: Path, width: int = 640) -> Path:
    """The same frame at the start, halfway the change and in the end state, side by side."""
    h = int(round(frame.shape[0] * width / frame.shape[1]))
    row = [cv2.resize(grade(frame, a), (width, h), interpolation=cv2.INTER_AREA) for a in (0.0, 0.5, 1.0)]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out
