"""Scene wind: one direction, strength and gust signal shared by visuals (sway) and sound (wind layers).

data.scene.wind = {
    "direction": [dx, dy],      # screen direction the wind blows to; [1, 0] = to the right
    "strength": 0.027,          # fraction of the frame width per second (same unit as particle "wind" in frac)
    "gusts": {"rate": 0.12, "seed": 1}   # gusts per second (roughly), seed of the gust pattern
}

The gust signal is periodic in the loop length (integer harmonics), so the video loop stays seamless and a gust
you hear in an 8-hour render lines up with the gust you see in every repetition of the loop.
"""
import copy

import numpy as np

WIND_REF = 0.026  # strength at which sway moves its nominal amplitude (a light breeze: ~50 px/s @1920)


def scene_wind(scene: dict | None) -> dict | None:
    w = (scene or {}).get("wind")
    if not w:
        return None
    d = np.asarray(w.get("direction", [1.0, 0.0]), float)
    n = float(np.hypot(*d))
    if n < 1e-9:
        return None
    return {"direction": (d / n).tolist(), "strength": float(w.get("strength", WIND_REF)),
            "gusts": dict(w.get("gusts") or {})}


class GustSignal:
    """g(t) in [0, 1], periodic in loop_s: a few seeded integer harmonics, normalised and made peaky (gusty)."""

    def __init__(self, loop_s: float, rate: float = 0.12, seed: int = 1, sharpness: float = 1.6):
        self.loop_s = float(loop_s)
        rng = np.random.default_rng(int(seed) + 7919)
        k_max = max(2, int(round(self.loop_s * max(rate, 1e-3) * 1.5)))
        self.k = np.arange(1, k_max + 1, dtype=np.float64)
        self.a = rng.uniform(0.5, 1.0, k_max) / np.sqrt(self.k)
        self.ph = rng.uniform(0, 2 * np.pi, k_max)
        self.sharp = sharpness
        grid = self._raw(np.linspace(0, self.loop_s, 4096, endpoint=False))
        self.lo, self.hi = float(grid.min()), float(grid.max())

    def _raw(self, t):
        t = np.asarray(t, np.float64)
        return np.cos(2 * np.pi * np.multiply.outer(t, self.k) / self.loop_s + self.ph) @ self.a

    def __call__(self, t):
        x = np.clip((self._raw(t) - self.lo) / max(self.hi - self.lo, 1e-9), 0, 1)
        return x ** self.sharp


def gust_for(scene: dict | None, loop_s: float) -> GustSignal | None:
    w = scene_wind(scene)
    if w is None:
        return None
    g = w["gusts"]
    return GustSignal(loop_s, float(g.get("rate", 0.12)), int(g.get("seed", 1)))


def scene_uses_links(scene: dict | None) -> bool:
    """True when the scene drives effects and sound together (wind and/or linked event schedules)."""
    from app.media.events import scene_events
    return bool(scene_wind(scene) or scene_events(scene) or (scene or {}).get("weather"))


def with_scene(cfg: dict, data: dict) -> dict:
    """Animation or audio config with the project's scene attached (as "_scene"), for renderers and hashes.
    Projects without a scene get their config back unchanged, so their hashes don't change."""
    scene = (data or {}).get("scene")
    if not scene_uses_links(scene):
        return cfg
    loop_s = ((data or {}).get("render") or {}).get("loop_seconds")
    scene = {k: v for k, v in scene.items() if k != "daylight"}  # laid over the finished loop: no effect or sound reads it
    return {**cfg, "_scene": {**copy.deepcopy(scene), "loop_seconds": loop_s}}
