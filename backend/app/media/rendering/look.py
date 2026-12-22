"""Optional finishing pass over the whole frame (animation.look): glow around lights, colour and vignette.

It only depends on the frame itself, so a periodic animation stays periodic. Applied after the camera move and
before the grain. Off (byte-identical output) when animation.look is missing or all zero."""
from functools import lru_cache

import cv2
import numpy as np

LOOK_KEYS = {  # name: (min, max, default)
    "bloom": (0, 1, 0.0), "bloom_threshold": (0.2, 0.95, 0.4), "vignette": (0, 1, 0.0),
    "warmth": (-1, 1, 0.0), "saturation": (-1, 1, 0.0), "contrast": (0, 1, 0.0)}
LUMA = np.float32([0.0722, 0.7152, 0.2126])  # BT.709, BGR order


def is_active(look: dict | None) -> bool:
    return bool(look) and any(float(look.get(k, 0) or 0) for k in LOOK_KEYS if k != "bloom_threshold")


def _vignette(w: int, h: int) -> np.ndarray:
    """0 in the middle, 1 in the corners, smooth (elliptical, so it fits 16:9)."""
    x = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    r = np.clip((np.sqrt((x * x + y * y) / 2) - 0.35) / 0.65, 0, 1)
    return r * r * (3 - 2 * r)


def bloom_light(fr: np.ndarray, threshold: float) -> np.ndarray:
    """Soft light spilling from the bright parts: a tight halo plus a wide one, computed at 1/8 size (it is blurry)."""
    h, w = fr.shape[:2]
    sm = cv2.resize(fr, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
    peak = sm.max(axis=2, keepdims=True)
    light = sm * np.clip((peak - threshold) / (1 - threshold), 0, 1)
    sw = sm.shape[1]
    halo = 1.0 * cv2.GaussianBlur(light, (0, 0), 0.008 * sw) + 3.0 * cv2.GaussianBlur(light, (0, 0), 0.05 * sw)
    return cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR)


@lru_cache(maxsize=2)
def _vignette3(w: int, h: int, amount: float) -> np.ndarray:
    g = 1 - 0.65 * amount * _vignette(w, h)
    return cv2.merge([g, g, g])


def apply_look(fr: np.ndarray, look: dict) -> np.ndarray:
    """OpenCV calls instead of numpy expressions: much faster on full frames."""
    v = {k: float(look.get(k, d)) for k, (_, _, d) in LOOK_KEYS.items()}
    fr = np.clip(fr, 0, 1).astype(np.float32, copy=False)
    if v["bloom"]:  # screen blend, a + b - ab: lights glow without clipping to flat white
        b = np.clip(v["bloom"] * bloom_light(fr, v["bloom_threshold"]), 0, 1)
        fr = cv2.subtract(cv2.add(fr, b), cv2.multiply(fr, b))
    if v["warmth"] or v["saturation"]:  # one 3x3 colour matrix: saturation, then warmth
        k = 1 + 0.5 * v["saturation"]
        m = np.eye(3, dtype=np.float32) * k + (1 - k) * LUMA[None, :]
        m = np.float32([1 - 0.12 * v["warmth"], 1.0, 1 + 0.08 * v["warmth"]])[:, None] * m
        fr = cv2.transform(fr, m)
    if v["contrast"]:  # half-strength S-curve at most (3x^2 - 2x^3): deeper darks, brighter lights, ends stay put
        c = 0.5 * v["contrast"]
        fr = np.clip(fr, 0, 1, out=fr)
        sq = cv2.multiply(fr, fr)
        fr = cv2.addWeighted(cv2.addWeighted(fr, 1 - c, sq, 3 * c, 0), 1.0, cv2.multiply(sq, fr), -2 * c, 0)
    if v["vignette"]:
        fr = cv2.multiply(fr, _vignette3(fr.shape[1], fr.shape[0], v["vignette"]))
    return fr
