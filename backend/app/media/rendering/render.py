"""Visual masters, previews and long-duration final assembly (spec 19 + 24)."""
import subprocess
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.config.settings import get_settings
from app.media.animation.effects import EFFECTS
from app.media.animation.masks import build_mask
from app.media.mixing.mixer import limited, stream
from app.media.rendering.look import apply_look, is_active
from app.media.rendering import ffmpeg as ff

Progress = Callable[[float, str], None]


def fit_image(path: Path, w: int, h: int, mode: str = "cover", focus=(0.5, 0.5)) -> np.ndarray:
    """Fit artwork to the frame without stretching: crop ('cover') or pad ('pad'). Returns float32 BGR 0..1."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    ih, iw = img.shape[:2]
    if mode == "pad":
        s = min(w / iw, h / ih)
        nw, nh = int(round(iw * s)), int(round(ih * s))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
        out = np.zeros((h, w, 3), np.uint8)
        y, x = (h - nh) // 2, (w - nw) // 2
        out[y:y + nh, x:x + nw] = r
    else:
        s = max(w / iw, h / ih)
        nw, nh = int(np.ceil(iw * s)), int(np.ceil(ih * s))
        r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
        x = int((nw - w) * focus[0])
        y = int((nh - h) * focus[1])
        out = r[y:y + h, x:x + w]
    return out.astype(np.float32) / 255.0


def _effect_mask(e: dict, anim: dict, w, h, workspace: Path):
    spec = e.get("mask")
    if isinstance(spec, str):  # named mask defined on the project
        name, spec = spec, anim.get("masks", {}).get(spec)
        if spec is None and e["type"] in ("video_overlay", "pan_layer"):
            # Falling back to the full frame would scale the clip to the whole picture (and cost GBs of RAM),
            # or slide a landscape over the whole artwork.
            raise ValueError(f"The {e['type'].replace('_', ' ')} '{e.get('id', e['type'])}' uses mask '{name}', "
                             f"which isn't drawn in this project yet. Draw '{name}' in section 2 (Region masks), then rebuild.")
    return build_mask(spec, w, h, workspace)


def _make_effect(e: dict, i: int, anim: dict, w, h, T, fps, workspace: Path, base, mask, frame_w: int):
    params = dict(e.get("params", {}))
    params["_frame_w"] = frame_w
    if e["type"] in ("sway", "particles", "glow", "lightning", "light_rays", "living_detail"):  # scene wind / linked event schedules (shared with audio)
        params["_scene"] = anim.get("_scene")
    if e["type"] in ("video_overlay", "pan_layer"):  # asset path is workspace-relative in the config
        params["_abs_path"] = str((workspace / params["path"]).resolve())
    for key in ("spill_mask", "lit_by"):  # params that name another mask of the project
        name = params.get(key)
        if isinstance(name, str) and name not in ("glow", "lights"):
            spec = (anim.get("masks") or {}).get(name)
            if spec is None:
                raise ValueError(f"Effect '{e.get('id', e['type'])}': {key} '{name}' is not a mask of this project "
                                 f"(masks: {sorted(anim.get('masks') or {})})")
            params["_mask_" + key] = build_mask(spec, w, h, workspace)
    if e["type"] == "glow" and float(params.get("shape", 0) or 0) > 0 and w == frame_w:  # not on pan strips
        params["_depth"] = read_depth(anim, w, h, workspace, f"Glow '{e.get('id', 'glow')}' with shape")
    if e["type"] == "lightning" and float(params.get("room_shape", 0) or 0) > 0 and w == frame_w:
        params["_depth"] = read_depth(anim, w, h, workspace, f"Lightning '{e.get('id', 'lightning')}' with room_shape")
    obj = EFFECTS[e["type"]](w, h, T, fps, params, mask, int(e.get("seed", i + 1)), base)
    obj.cfg = e  # QA reports and measures per effect
    if params.get("behind") is not None and w == frame_w:
        d = read_depth(anim, w, h, workspace, f"Effect '{e.get('id', e['type'])}' with behind")
        edge = 0.04  # soft edge in depth, so the effect fades out behind an object instead of being cut
        obj.in_front = cv2.merge([np.clip((d - float(params["behind"])) / edge + 0.5, 0, 1).astype(np.float32)] * 3)
    return obj


def build_effects(base, anim: dict, w, h, T, fps, workspace: Path):
    """Effects in drawing order: pan layers first (lower z first, right above the base image), then every
    other effect in list order, then lightning, then glass reflections on top of everything. Effects with "attach_to": <pan layer id> are built on that layer's strip
    (their mask in strip coordinates) and drawn by the layer, so they move with it."""
    cfgs = [(i, e) for i, e in enumerate(anim.get("effects", [])) if e.get("enabled", True)]
    pans, others, attached = {}, [], []
    for i, e in cfgs:
        if e.get("attach_to"):
            if e["type"] == "glass_reflection":
                raise ValueError(f"Glass reflection '{e.get('id', e['type'])}' cannot be attached to a pan layer: "
                                 "it reflects the room, so it stays still on the glass")
            attached.append((i, e))
            continue
        obj = _make_effect(e, i, anim, w, h, T, fps, workspace, base, _effect_mask(e, anim, w, h, workspace), w)
        if e["type"] == "pan_layer":
            pans[e.get("id") or f"pan_layer_{i}"] = obj
        else:
            others.append(obj)
    for i, e in attached:
        pan = pans.get(e["attach_to"])
        if pan is None:
            raise ValueError(f"Effect '{e.get('id', e['type'])}' is attached to '{e['attach_to']}', "
                             "which is not an enabled pan layer in this project")
        if e["type"] == "pan_layer":
            raise ValueError("A pan layer cannot be attached to another pan layer")
        a = pan.alpha[..., None]
        strip_rgb = np.where(a > 1e-4, pan.prem / np.maximum(a, 1e-4), 0.0).astype(np.float32)
        spec = e.get("mask")
        if isinstance(spec, str):
            spec = anim.get("masks", {}).get(spec)
        if spec and spec.get("feather", 0.01):  # feather stays a fraction of the FRAME width, as everywhere
            spec = {**spec, "feather": float(spec.get("feather", 0.01)) * w / pan.ws}
        mask = build_mask(spec, pan.ws, pan.hs, workspace)  # polygons normalized to the strip, not the frame
        pan.children.append(_make_effect(e, i, anim, pan.ws, pan.hs, T, fps, workspace, strip_rgb, mask, w))
    link_effects(others)
    ordered = sorted(pans.values(), key=lambda o: float((o.cfg.get("params") or {}).get("z", 0)))
    # lightning after the other effects, so nothing drawn later lifts a flash past its brightness ceiling
    flashes = [o for o in others if o.cfg["type"] == "lightning"]
    on_top = [o for o in others if o.cfg["type"] == "glass_reflection"]
    mirrors = [o for o in others if o.cfg["type"] == "surface_reflection"]  # after the lightning: a flash is mirrored too
    return ordered + [o for o in others if o.cfg["type"] not in ("glass_reflection", "lightning", "surface_reflection")] + \
        flashes + mirrors + on_top

def link_effects(effects: list):
    """Effects that read other effects: lightning glints on the window drops/glass, a glow follows the brightness
    of a footage overlay ("follows"), dust lights up in the glow areas ("lit_by": "glow")."""
    by_id = {(o.cfg.get("id") or ""): o for o in effects}
    glows = [o for o in effects if o.cfg["type"] == "glow"]
    for o in effects:
        t = o.cfg["type"]
        if t == "lightning":
            o.glass = [x for x in effects if x.cfg["type"] in ("window_drops", "window_droplets")]
        elif t == "glow" and o.p.get("follows"):
            src = by_id.get(o.p["follows"])
            if src is None or src.cfg["type"] != "video_overlay":
                raise ValueError(f"Glow '{o.cfg.get('id', 'glow')}' follows '{o.p['follows']}', which is not an enabled "
                                 f"footage overlay (video_overlay) in this project")
            o.follow(src)
        elif t == "particles":
            rays = [x for x in effects if x.cfg["type"] == "light_rays"]
            if o.p.get("lit_by") in ("glow", "lights"):
                o.light_from(glows, rays if o.p["lit_by"] == "lights" else [])
            if float(o.p.get("light_tint", 0) or 0) > 0 or float(o.p.get("flash", 0) or 0) > 0:
                o.lights_from(glows, rays, [x for x in effects if x.cfg["type"] == "lightning"])


GRAIN_SIGMA = 1.4
GRAIN_NORM = 2 * np.sqrt(np.pi) * GRAIN_SIGMA  # std of blurred unit white noise is 1 / (2 sqrt(pi) sigma)


def _grain_and_quantize(fr: np.ndarray, f: int, amount: float, seed: int) -> np.ndarray:
    """Anti-banding: soft luminance grain (stronger in dark areas, where banding shows). Seeded per frame index, so renders are reproducible and parallel == serial."""
    h, w = fr.shape[:2]
    rng = np.random.default_rng((seed * 1_000_003 + f) & 0xFFFFFFFF)
    g = rng.standard_normal((h, w), dtype=np.float32)
    # Coarse grain (~3 px): cheap for the encoder (small files) and it survives YouTube's re-encode, unlike
    # pixel-level noise. Factor restores std ~1 after the blur.
    g = cv2.GaussianBlur(g, (0, 0), GRAIN_SIGMA) * GRAIN_NORM
    luma = fr.mean(axis=2)
    fr = fr + (g * amount * (1.0 - 0.7 * np.clip(luma, 0, 1)))[..., None]
    return np.clip(fr * 255 + 0.5, 0, 255).astype(np.uint8)


CAMERA_MAX_ZOOM = 0.02


def camera_matrix(cam: dict | None, f: int, T: int, w: int, h: int):
    """Very slow camera move, exactly periodic in the loop (None = no move at this frame).

    cam = {"zoom": 0.012, "focus": [0.5, 0.5], "drift": 0.5, "cycles": 1}: a push-in of up to `zoom` (1.2%) towards
    `focus` and back, `cycles` times per loop, plus an optional sideways drift that stays inside the zoom margin
    (drift 0..1 of that margin), so no edge ever shows. Frame 0 and frame T are the unmoved image."""
    if not cam or not float(cam.get("zoom", 0)):
        return None
    z = min(float(cam["zoom"]), CAMERA_MAX_ZOOM)
    c = max(1, int(cam.get("cycles", 1)))
    ph = 2 * np.pi * c * (f % T) / T
    k = (1 - np.cos(ph)) / 2  # 0 at the loop point, 1 halfway: eases in and out
    if k < 1e-12:
        return None
    s = 1 + z * k
    fx, fy = (float(v) for v in cam.get("focus", (0.5, 0.5)))
    margin = (s - 1) * min(fx, 1 - fx) * w  # how far the picture can slide before an edge would show
    ox = float(np.clip(cam.get("drift", 0.0), 0, 1)) * margin * np.sin(ph)
    return np.float32([[s, 0, (1 - s) * fx * w + ox], [0, s, (1 - s) * fy * h]])


PARALLAX_SMOOTH = 0.008  # depth blur (fraction of the width): object edges stretch softly instead of tearing


def depth_path(anim: dict) -> str | None:
    return anim.get("depth") or (anim.get("camera") or {}).get("depth")


def load_depth(anim: dict, w: int, h: int, workspace: Path) -> np.ndarray | None:
    """Depth map for camera.parallax (white = near), cropped exactly like the artwork; None when not used."""
    cam = anim.get("camera") or {}
    if not float(cam.get("parallax", 0) or 0) or not float(cam.get("zoom", 0) or 0):
        return None
    d = read_depth(anim, w, h, workspace, "camera.parallax")
    return np.clip(cv2.GaussianBlur(d, (0, 0), PARALLAX_SMOOTH * w), 0, 1)


def read_depth(anim: dict, w: int, h: int, workspace: Path, user: str) -> np.ndarray:
    """The project's depth map (0 = far, 1 = near) fitted to the frame exactly like the artwork."""
    rel = depth_path(anim)
    if not rel:
        raise ValueError(f"{user} needs a depth map: click \"Make depth map\" in section 3 (or set animation.depth)")
    path = Path(workspace) / rel
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH) if path.exists() else None
    if raw is None:
        raise ValueError(f"cannot read the depth map {rel}")
    d = raw.astype(np.float32) / (65535 if raw.dtype == np.uint16 else 255)
    ih, iw = d.shape
    fx, fy = anim.get("focus", (0.5, 0.5))
    pad = anim.get("fit", "cover") == "pad"
    s = min(w / iw, h / ih) if pad else max(w / iw, h / ih)
    rnd_ = (lambda v: int(round(v))) if pad else (lambda v: int(np.ceil(v)))  # same rounding as fit_image
    nw, nh = rnd_(iw * s), rnd_(ih * s)
    d = cv2.resize(d, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if pad:
        y, x = (h - nh) // 2, (w - nw) // 2
        d = cv2.copyMakeBorder(d, y, h - nh - y, x, w - nw - x, cv2.BORDER_REPLICATE)
    else:
        x, y = int((nw - w) * fx), int((nh - h) * fy)
        d = d[y:y + h, x:x + w]
    return np.ascontiguousarray(d)


def parallax_maps(M, depth: np.ndarray, parallax: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel source positions: the nearest parts make the full camera move M, the farthest (1 - parallax) of it.
    Every pixel moves at most as far as M, so no edge can show either."""
    h, w = depth.shape
    k = 1 - parallax * (1 - depth)
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    s = float(M[0, 0])
    return x + k * ((x - M[0, 2]) / s - x), y + k * ((y - M[1, 2]) / s - y)


def compose_frame(base, effects, f: int, T: int, anim: dict, depth: np.ndarray | None = None) -> np.ndarray:
    """One output frame. Single code path for serial previews, parallel workers and loop checks."""
    fr = base.copy()
    for e in effects:
        nearer = getattr(e, "in_front", None)
        if nearer is None:
            fr = e(fr, f % T)
        else:  # things nearer than the effect's depth keep the picture as it was before the effect
            new = e(fr, f % T)
            fr = new + (fr - new) * nearer
    M = camera_matrix(anim.get("camera"), f, T, fr.shape[1], fr.shape[0])
    if M is not None and depth is not None:
        mx, my = parallax_maps(M, depth, float(anim["camera"]["parallax"]))
        fr = cv2.remap(fr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    elif M is not None:
        fr = cv2.warpAffine(fr, M, (fr.shape[1], fr.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if is_active(anim.get("look")):
        fr = apply_look(fr, anim["look"])
    grain = float(anim.get("grain", 0.0))
    if grain > 0:
        return _grain_and_quantize(fr, f % T, grain, int(anim.get("grain_seed", 1)))
    return np.clip(fr * 255 + 0.5, 0, 255).astype(np.uint8)


def frame_iter(image_path: Path, anim: dict, w: int, h: int, fps: int, loop_s: float, workspace: Path, frames=None):
    base = fit_image(image_path, w, h, anim.get("fit", "cover"), tuple(anim.get("focus", (0.5, 0.5))))
    T = int(round(loop_s * fps))
    effects = build_effects(base, anim, w, h, T, fps, workspace)
    depth = load_depth(anim, w, h, workspace)
    for f in (frames if frames is not None else range(T)):
        yield compose_frame(base, effects, f, T, anim, depth)


# ---------------------------------------------------------------- parallel rendering (one process per CPU core)

_W: dict = {}


def _worker_init(image_path, anim, w, h, fps, loop_s, workspace):
    cv2.setNumThreads(1)  # one process per core already: OpenCV threads inside each worker would only compete
    # An exception here would only surface as "BrokenProcessPool"; keep it and re-raise it per task instead,
    # so the user sees the real cause (e.g. "mask 'flames' isn't drawn in this project").
    try:
        base = fit_image(Path(image_path), w, h, anim.get("fit", "cover"), tuple(anim.get("focus", (0.5, 0.5))))
        T = int(round(loop_s * fps))
        _W.update(base=base, effects=build_effects(base, anim, w, h, T, fps, Path(workspace)), T=T, anim=anim,
                  depth=load_depth(anim, w, h, Path(workspace)))
    except Exception as e:  # noqa: BLE001
        _W["init_error"] = e


def _worker_frames(rng: tuple[int, int]) -> np.ndarray:
    if "init_error" in _W:
        raise _W["init_error"]
    return np.stack([compose_frame(_W["base"], _W["effects"], f, _W["T"], _W["anim"], _W["depth"]) for f in range(*rng)])


def auto_workers(w: int, h: int, requested: int | None = None) -> int:
    """Use all cores but one, limited by free RAM (each worker holds a few full-resolution float frames)."""
    import os

    import psutil
    if requested and requested > 0:
        return requested
    per_worker = w * h * 3 * 4 * 14 + 350e6
    by_ram = int(psutil.virtual_memory().available * 0.6 // per_worker)
    return max(1, min((os.cpu_count() or 2) - 1, by_ram, 8))


def iter_frames_parallel(image_path: Path, anim: dict, w: int, h: int, fps: int, loop_s: float, workspace: Path,
                         workers: int, batch: int = 6, n_frames: int | None = None, start: int = 0):
    """Yield the T loop frames in order, computed by `workers` processes. Identical to frame_iter's output.
    n_frames/start: only that many frames, from frame `start` (for short previews).

    At most 2 batches per worker are in flight, so memory stays bounded even when the encoder is slower than
    the workers. A crashed worker raises BrokenProcessPool instead of hanging."""
    import multiprocessing as mp
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    T = int(round(loop_s * fps))
    N = T if n_frames is None else n_frames
    if workers <= 1:
        yield from frame_iter(image_path, anim, w, h, fps, loop_s, workspace, frames=range(start, start + N))
        return
    ranges = iter([(start + i, start + min(N, i + batch)) for i in range(0, N, batch)])
    ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                             initargs=(str(image_path), anim, w, h, fps, loop_s, str(workspace)))
    pending = deque()
    try:
        for r in ranges:
            pending.append(ex.submit(_worker_frames, r))
            if len(pending) >= workers * 2:
                break
        while pending:
            try:
                frames = pending.popleft().result()
            except BrokenProcessPool as e:
                raise RuntimeError("A render worker process crashed (often: not enough memory). "
                                   "Close other programs or lower render.workers in Settings.") from e
            nxt = next(ranges, None)
            if nxt:
                pending.append(ex.submit(_worker_frames, nxt))
            yield from frames
    finally:
        for f in pending:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)


def pick_encoder(preferred: str = "auto") -> str:
    if preferred not in ("auto", "", None):
        return preferred
    for enc in ("h264_nvenc", "h264_qsv", "h264_videotoolbox", "h264_amf"):
        if enc in ff.listed_encoders() and ff.test_encoder(enc):
            return enc
    return "libx264"


class RateMeter:
    """Frames per minute over the last ~2 minutes, ignoring worker start-up, for an ETA that doesn't jump around."""

    def __init__(self, window_s: float = 120.0):
        self.window, self.samples = window_s, []

    def add(self, done: int, now: float | None = None):
        now = time.time() if now is None else now
        self.samples.append((now, done))
        while len(self.samples) > 2 and now - self.samples[1][0] > self.window:
            self.samples.pop(0)

    def per_min(self) -> float | None:
        if len(self.samples) < 2:
            return None
        (t0, d0), (t1, d1) = self.samples[0], self.samples[-1]
        return (d1 - d0) / (t1 - t0) * 60 if t1 - t0 >= 5 and d1 > d0 else None

    def status(self, remaining: int) -> str:
        r = self.per_min()
        if not r:
            return "measuring speed…"
        left = remaining / r
        eta = f"~{left:.0f} min left" if left >= 2 else f"~{left * 60:.0f} s left"
        return f"{r:.0f} frames/min · {eta}"


def encode_frames(frames, out: Path, *, w: int, h: int, fps: int, total: int, encoder="libx264", crf=18,
                  preset="medium", progress: Progress | None = None, label="frame") -> float:
    """Pipe uint8 BGR frames straight into the encoder (no frame list in memory). Returns seconds taken."""
    cmd = [get_settings().ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *ff.color_args(encoder),
           *ff.video_encoder_args(encoder, crf, preset, fps, h),
           "-movflags", "+faststart", "-an", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    rate = RateMeter()
    try:
        for i, fr in enumerate(frames):
            proc.stdin.write(fr.tobytes())
            rate.add(i + 1)
            if progress and i % max(1, fps) == 0:
                progress((i + 1) / total, f"{label} {i + 1}/{total} · {rate.status(total - i - 1)}")
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise ff.FFmpegError(err[-1500:])
    except BaseException:
        proc.kill()
        proc.wait()
        try:
            out.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return time.time() - t0


def render_master(image_path: Path, anim: dict, out: Path, *, w: int, h: int, fps: int, loop_s: float,
                  workspace: Path, encoder="libx264", crf=18, preset="medium", progress: Progress | None = None,
                  workers: int | None = 1, variants: int = 1) -> dict:
    """Render one seamless loop (T frames) as an H.264 master with closed GOPs (safe for stream-copy looping).
    workers=None: automatic (all cores but one, limited by free RAM).
    variants > 1: the master holds that many loops back to back, each with its own event moments (scene.variations)."""
    from app.media.events import for_variant
    T = int(round(loop_s * fps))
    workers = auto_workers(w, h, workers) if workers is None else max(1, workers)
    frames = (fr for v in range(variants)
              for fr in iter_frames_parallel(image_path, for_variant(anim, v), w, h, fps, loop_s, workspace, workers))
    secs = encode_frames(frames, out, w=w, h=h, fps=fps, total=T * variants, encoder=encoder, crf=crf, preset=preset,
                         progress=progress, label=f"visual master ({workers} workers) frame")
    return {"frames": T * variants, "seconds": secs, "encoder": encoder, "workers": workers, "variants": variants}


def loop_check(master: Path, image_path: Path, anim: dict, w: int, h: int, fps: int, loop_s: float, workspace: Path,
               variants: int = 1) -> dict:
    """Compare the jump across the loop boundary (last->first frame) with ordinary frame-to-frame change.
    Uses the exact generated frames (pre-encode) so the measurement reflects the animation itself.
    variants > 1: every join between two loop variations is checked; the worst one is reported."""
    from app.media.events import for_variant
    T = int(round(loop_s * fps))
    idx = [T - 2, T - 1, 0, 1, T // 2, T // 2 + 1]
    if variants > 1:
        get = lambda v, frames: [f.astype(np.float32) for f in
                                 frame_iter(image_path, for_variant(anim, v), w, h, fps, loop_s, workspace, frames=frames)]
        ends = [get(v, [T - 2, T - 1, 0, 1]) for v in range(variants)]
        d = lambda a, b: float(np.mean(np.abs(a - b)))
        worst = None
        for v in range(variants):
            a, b = ends[v], ends[(v + 1) % variants]
            normal = np.mean([d(a[0], a[1]), d(b[2], b[3])]) + 1e-6
            bright = abs(float(a[1].mean()) - float(b[2].mean()))
            tb = np.mean([abs(float(a[0].mean()) - float(a[1].mean())), abs(float(b[2].mean()) - float(b[3].mean()))])
            r = {"boundary_diff": round(d(a[1], b[2]), 4), "typical_diff": round(float(normal), 4),
                 "ratio": round(d(a[1], b[2]) / float(normal), 2), "brightness_jump": round(bright, 4),
                 "brightness_ratio": round(bright / (float(tb) + 0.05), 2), "join": f"variation {v + 1} -> {(v + 1) % variants + 1}"}
            if worst is None or r["ratio"] > worst["ratio"]:
                worst = r
        return {**worst, "variations": variants, "seamless": bool(worst["ratio"] < 2.5 and worst["brightness_ratio"] < 4.0)}
    fr = [f.astype(np.float32) for f in frame_iter(image_path, anim, w, h, fps, loop_s, workspace, frames=idx)]
    d = lambda a, b: float(np.mean(np.abs(a - b)))
    normal = np.mean([d(fr[0], fr[1]), d(fr[2], fr[3]), d(fr[4], fr[5])]) + 1e-6
    boundary = d(fr[1], fr[2])
    m = lambda a: float(a.mean())
    bright = abs(m(fr[1]) - m(fr[2]))
    typical_bright = np.mean([abs(m(fr[0]) - m(fr[1])), abs(m(fr[2]) - m(fr[3])), abs(m(fr[4]) - m(fr[5]))])
    ratio = boundary / normal
    bratio = bright / (typical_bright + 0.05)
    return {"boundary_diff": round(boundary, 4), "typical_diff": round(float(normal), 4), "ratio": round(float(ratio), 2),
            "brightness_jump": round(bright, 4), "brightness_ratio": round(float(bratio), 2),
            "seamless": bool(ratio < 2.5 and bratio < 4.0)}


def audio_to_wav(audio_cfg, duration_s, out: Path, sr, profile, ceiling_db, force_s=None, stats=None):
    from scipy.io import wavfile
    data = np.concatenate(list(limited(stream(audio_cfg, duration_s, sr, profile=profile, force_s=force_s, stats=stats),
                                       ceiling_db, sr, stats=stats)))
    if stats is not None:
        stats["limiter"] = {int(s): round(-20 * float(np.log10(g)), 2) for s, g in stats["limiter"].items()}
    wavfile.write(out, sr, data)
    return out


def mux_preview(master: Path, audio_wav: Path, out: Path, duration_s: float, audio_kbps=192):
    ff.run(["-y", "-stream_loop", "-1", "-i", str(master), "-i", str(audio_wav), "-t", str(duration_s),
            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", f"{audio_kbps}k",
            "-movflags", "+faststart", "-shortest", str(out)])
    return out


def estimate_size_bytes(duration_s: float, video_kbps: float, audio_kbps: float) -> int:
    return int(duration_s * (video_kbps + audio_kbps) * 1000 / 8 * 1.02)


def render_final(master: Path, audio_cfg: dict, duration_s: float, out: Path, *, sr=48000, profile=None,
                 ceiling_db=-2.0, audio_kbps=192, progress: Progress | None = None, playlist: Path | None = None) -> dict:
    """Long-duration assembly: the approved visual master is looped by stream copy (no re-encode),
    audio is synthesized chunk-by-chunk and piped straight into the AAC encoder (constant memory).
    playlist (daylight change): an ffconcat file of the masters to play in order, in place of looping one."""
    tmp = out.with_suffix(".partial.mp4")
    video = ["-f", "concat", "-safe", "0", "-i", str(playlist)] if playlist else ["-stream_loop", "-1", "-i", str(master)]
    cmd = [get_settings().ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *video,
           "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-",
           "-map", "0:v", "-map", "1:a", "-t", f"{duration_s:.3f}", "-c:v", "copy",
           "-c:a", "aac", "-b:a", f"{audio_kbps}k", "-ar", str(sr), "-movflags", "+faststart", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0, done = time.time(), 0.0
    try:
        for chunk in limited(stream(audio_cfg, duration_s, sr, profile=profile), ceiling_db, sr):
            proc.stdin.write(chunk.astype(np.float32).tobytes())
            done += len(chunk) / sr
            if progress and int(done) % 30 == 0:
                el = time.time() - t0
                rate = done / max(el, 1e-6)
                progress(done / duration_s, f"assembled {done / 3600:.2f}/{duration_s / 3600:.2f} h, "
                                            f"{rate:.0f}x realtime, ~{(duration_s - done) / max(rate, 1e-6) / 60:.0f} min left")
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise ff.FFmpegError(err[-1500:])
        tmp.replace(out)
    except BaseException:
        proc.kill()
        proc.wait()
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {"seconds": time.time() - t0}
