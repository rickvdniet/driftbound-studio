"""Procedural ambient effects (spec 16).

Seamless-loop design: every time-varying quantity is periodic in the loop length T (frames):
- particles travel an integer number of wraps per loop,
- flicker/twinkle use exactly periodic spectra (integer cycles per loop),
- slow fields (fog, clouds, caustics, shimmer) use two-phase flow blending, which allows any slow speed
  while frame T equals frame 0.
So a master of T frames repeats with no visible jump and no reversal.
Frames are float32 BGR in [0, 1].
"""
import cv2
import numpy as np

TAU = 2 * np.pi


def tileable_noise(h, w, scale, rng, octaves=3):
    """Periodic (tileable) smooth noise via spectral synthesis, normalized to [0, 1]."""
    fy = np.fft.fftfreq(h)[:, None] * h
    fx = np.fft.fftfreq(w)[None, :] * w
    r = np.sqrt(fx ** 2 + fy ** 2) / max(scale, 1e-3)
    amp = np.exp(-(r ** 2)) + sum(0.5 ** o * np.exp(-((r / 2 ** o) ** 2)) for o in range(1, octaves))
    amp[0, 0] = 0
    spec = amp * np.exp(1j * rng.uniform(0, TAU, (h, w)))
    n = np.real(np.fft.ifft2(spec))
    n = (n - n.min()) / (np.ptp(n) + 1e-9)
    return n.astype(np.float32)


def periodic_signal(T, rng, low_cycles=1, high_cycles=None, slope=1.0):
    """1-D signal of length T, exactly periodic, energy between low and high cycles per loop, in [-1, 1]."""
    high = high_cycles or max(low_cycles + 1, T // 4)
    spec = np.zeros(T // 2 + 1, complex)
    k = np.arange(low_cycles, min(high, T // 2) + 1)
    spec[k] = (1 / k ** slope) * np.exp(1j * rng.uniform(0, TAU, len(k)))
    s = np.fft.irfft(spec, n=T)
    return (s / (np.abs(s).max() + 1e-9)).astype(np.float32)


def flow_sample(field, f, T, vx, vy, out_wh):
    """Two-phase flow: seamless loop of a field drifting at (vx, vy) px/frame (in field pixels)."""
    p1 = (f / T) % 1.0
    p2 = (p1 + 0.5) % 1.0
    w1, w2 = 1 - abs(2 * p1 - 1), 1 - abs(2 * p2 - 1)
    h, w = field.shape
    acc = 0
    for p, wt in ((p1, w1), (p2, w2)):
        off = (p - 0.5) * T  # frames of travel in this phase (centered => no seam)
        M = np.float32([[1, 0, vx * off], [0, 1, vy * off]])
        acc = acc + wt * cv2.warpAffine(field, M, (w, h), borderMode=cv2.BORDER_WRAP)
    mean = field.mean()
    out = mean + (acc - mean) / np.sqrt(w1 ** 2 + w2 ** 2)  # keep contrast constant across phases
    return cv2.resize(out.astype(np.float32), out_wh, interpolation=cv2.INTER_LINEAR)


def hex2bgr(c, default=(1, 1, 1)):
    if not c:
        return np.array(default, np.float32)
    c = c.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return np.array([b, g, r], np.float32)


REFERENCE_WIDTH = 1920  # legacy pixel values (no "units") are read as pixels of a 1920-wide frame

# Length-like params per effect type, with their defaults in px of a 1920-wide frame. With "units": "frac" the
# stored values are fractions of the frame width; without it they are read as px @1920. Either way the motion
# and sizes scale with the frame, so the 960 px preview, the half-resolution QA and the final look the same.
LENGTH_PARAMS = {
    "particles": {"size": (1.0, 4.0), "speed": (20.0, 80.0), "wind": 0.0, "sway": 6.0},
    "fog": {"speed": 6.0, "speed_y": 0.0},
    "caustics": {"speed": 10.0},
    "stars": {"radius": (0.4, 1.4)},
    "window_droplets": {"radius": (1.5, 6.0), "slide_speed": (25.0, 70.0)},
    "shimmer": {"amplitude": 3.0, "speed": 8.0},
    "sway": {"amplitude": 2.5, "flutter": 0.5, "edge_soft": 3.0},
    "living_detail": {"amplitude": 5.0, "edge_soft": 3.0},
}


def nonzero_box(a: np.ndarray, pad: int = 0):
    """(x0, y0, x1, y1) of the pixels of a 2-D array that are not zero (+ pad, clipped), or None if all zero."""
    rows, cols = np.flatnonzero(a.any(axis=1)), np.flatnonzero(a.any(axis=0))
    if not len(rows):
        return None
    h, w = a.shape
    return (max(0, int(cols[0]) - pad), max(0, int(rows[0]) - pad), min(w, int(cols[-1]) + 1 + pad), min(h, int(rows[-1]) + 1 + pad))


def blend_into(region: np.ndarray, layer: np.ndarray, color: np.ndarray, occlusion: float = 0.15, tile: int = 64) -> np.ndarray:
    """region * (1 - layer * occlusion) + layer * color, per channel (same arithmetic as the broadcast form, but
    without the slow (h, w, 1) x (h, w, 3) broadcast), and only in tiles where the layer has anything: where it is
    0 the result is the region itself, bit for bit."""
    h, w = layer.shape
    ty, tx = -(-h // tile), -(-w // tile)
    pad = np.zeros((ty * tile, tx * tile), bool)
    pad[:h, :w] = layer != 0
    occ = pad.reshape(ty, tile, tx, tile).any(axis=(1, 3))
    out = region.copy()
    for i, j in zip(*np.nonzero(occ)):
        y0, x0 = i * tile, j * tile
        L = layer[y0:y0 + tile, x0:x0 + tile]
        k = 1 - L * occlusion
        r = region[y0:y0 + tile, x0:x0 + tile]
        o = out[y0:y0 + tile, x0:x0 + tile]
        for ch in range(3):
            o[..., ch] = r[..., ch] * k + L * color[ch]
    return out


class Effect:
    TYPE = None

    # Parameter schema (GET /api/effects and config validation are built from these; see catalog.py).
    # Every key the renderer reads is listed; "set_by": "import" marks keys written by an import route.
    PARAMS: dict = {}
    NOT_SUPPORTED: list = []
    NEEDS_MASK = False

    def __init__(self, w, h, T, fps, params, mask, seed, base):
        self.w, self.h, self.T, self.fps, self.p = w, h, T, fps, params
        # Effects attached to a pan layer run on the strip canvas; their lengths still refer to the output frame.
        self.frame_w = int(params.get("_frame_w", w))
        self.ref = self.frame_w / REFERENCE_WIDTH  # built-in pixel constants are defined on a 1920-wide frame
        self.mask = mask
        self.m3 = mask[..., None]
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.base = base
        self.intensity = float(params.get("intensity", 1.0))
        self.setup()

    def setup(self):
        pass

    def length(self, name):
        """A LENGTH_PARAMS value in pixels of this frame (float, or tuple for [min, max] params)."""
        v = self.p.get(name)
        if v is None:
            v, k = LENGTH_PARAMS[self.TYPE][name], self.ref
        else:
            k = self.frame_w if self.p.get("units") == "frac" else self.ref
        return tuple(float(x) * k for x in v) if isinstance(v, (list, tuple)) else float(v) * k

    def cycles(self, px_per_s, span):
        """Integer number of wraps per loop closest to the requested speed (>=1)."""
        return max(1, int(round(px_per_s * self.T / self.fps / span)))


class Particles(Effect):
    """Snow, rain, embers, dust, bubbles, underwater particles.

    params: kind(snow|rain|embers|dust|bubbles), count, size=[min,max], speed=[min,max] per s,
            direction(down|up), wind per s (+ = to the right, - = to the left; with scene wind the scene's
            direction wins and wind sets only the drift speed, unless wind_source: "own"), sway, color, opacity,
            depth_blur, streak (0 = round particles; > 0 stretches each particle along its velocity into a tail
            of streak x its speed in px/frame, fading to nothing at the end; rain keeps its own fixed streaks).
            Lengths: fractions of frame width with "units": "frac", else px @1920 (see LENGTH_PARAMS).
    """
    TYPE = "particles"

    PARAMS = {
        "kind": {"type": "string", "enum": ["snow", "rain", "embers", "dust", "bubbles"], "default": "snow",
                 "description": "Look and motion: snow/dust/embers are soft dots, rain short lines, bubbles rings"},
        "count": {"type": "integer", "default": 400, "min": 0, "max": 20000, "unit": "count",
                  "description": "Particles in the mask's bounding box"},
        "size": {"type": "range", "default": [1.0, 4.0], "min": 0, "unit": "length",
                 "description": "Particle radius [far, near]"},
        "speed": {"type": "range", "default": [20.0, 80.0], "min": 0, "unit": "length/s",
                  "description": "Fall/rise speed [far, near]; rounded so each particle wraps a whole number of times per loop"},
        "wind": {"type": "number", "default": 0.0, "unit": "length/s",
                 "description": "Sideways drift (+ right, - left); with scene wind only its size is used"},
        "wind_source": {"type": "string", "enum": ["scene", "own"], "default": "scene",
                        "description": "\"own\": ignore the scene wind's direction"},
        "sway": {"type": "number", "default": 6.0, "min": 0, "unit": "length", "description": "Side-to-side wobble"},
        "direction": {"type": "string", "enum": ["down", "up"], "default": "down (up for embers and bubbles)",
                      "description": "Travel direction"},
        "color": {"type": "color", "default": "#FFFFFF"},
        "opacity": {"type": "number", "default": 0.8, "min": 0, "max": 1, "unit": "alpha"},
        "depth_blur": {"type": "number", "default": 1.2, "min": 0, "max": 20, "unit": "px @1920",
                       "description": "Extra blur for far particles"},
        "angle": {"type": "number", "default": 8, "min": -90, "max": 90, "unit": "degrees",
                  "description": "Rain only: slant of the rain lines"},
        "streak": {"type": "number", "default": 0.0, "min": 0, "max": 20, "unit": "x speed per frame",
                   "description": "0 = round; > 0 stretches each particle backwards along its velocity, fading out (not for rain)"},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width; omitted: px of a 1920-wide frame"},
        "lit_by": {"type": "string", "description": "Particles only show where light falls: a mask name, \"glow\" for "
                                                   "the light areas of the glow effects (dust sparkling in firelight), "
                                                   "or \"lights\" for the glows and the light rays together"},
        "light_tint": {"type": "number", "default": 0.0, "min": 0, "max": 1,
                       "description": "Particles take the colour of the light they are in (fire glow, light rays, a flash); 0 = own colour"},
        "weather": {"type": "number", "default": 0.0, "min": 0, "max": 1,
                    "description": "Follows scene.weather: fewer particles in the loops where the weather is lighter (0 = always the same)"},
        "flash": {"type": "number", "default": 0.0, "min": 0, "max": 4,
                  "description": "Particles light up during a lightning flash, where the flash reaches (0 = off; 1 = twice as bright)"},
        "lit_min": {"type": "number", "default": 0.15, "min": 0, "max": 1,
                    "description": "With lit_by: how visible particles stay outside the light"},
    }
    NOT_SUPPORTED = ["per-particle colours", "collision with objects", "particles in front of some objects and behind others (one mask)",
                     "streaks for rain (rain has fixed-angle lines)"]
    NEEDS_MASK = False  # full frame is fine for snow over a whole outdoor scene

    def setup(self):
        self.lit = None
        self.lights = None  # set by link_effects when light_tint or flash is on
        if self.p.get("_mask_lit_by") is not None:
            self._set_light(cv2.GaussianBlur(self.p["_mask_lit_by"].astype(np.float32), (0, 0), max(1.0, 0.01 * self.frame_w)))
        self.streak = max(0.0, float(self.p.get("streak", 0.0))) if self.p.get("kind", "snow") != "rain" else 0.0
        self.shown = None  # with weather: the share of particles shown per frame, and each particle's place in line
        amt, scene = float(self.p.get("weather", 0) or 0), self.p.get("_scene")
        from app.media import events as ev
        if amt > 0 and ev.weather_levels(scene):
            loop_s = self.T / self.fps
            t = int((scene or {}).get("_variant") or 0) * loop_s + np.arange(self.T) / self.fps
            self.shown = 1 - amt * (1 - ev.weather_at(scene, t, loop_s))
            self.rank = np.random.default_rng([self.seed, 4242]).uniform(0, 1, int(self.p.get("count", 400)))
        self.tail_pad = 0.0  # off-frame room for tails, so a tail never vanishes while still in view
        self._layout()
        if self.streak > 0:
            # the room needed depends on the final (integer-wrap) speeds: lay out again once with that room
            self.tail_pad = 1.1 * self.streak * float(np.hypot(*self.max_velocity()))
            self._layout()

    def _layout(self):
        p, w, h = self.p, self.w, self.h
        self.kind = p.get("kind", "snow")
        n = int(p.get("count", 400))
        # Spawn and travel only within the mask's bounding box, so `count` = particles you actually see.
        ys, xs = np.nonzero(self.mask > 0.05)
        if len(xs):
            self.bx0, self.bx1, self.by0, self.by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        else:
            self.bx0, self.bx1, self.by0, self.by1 = 0, w, 0, h
        r = self.ref
        self.margin = 30 * r + self.tail_pad
        self.span = (self.by1 - self.by0) + 2 * self.margin
        self.xpad = 40 * r + self.tail_pad
        self.wspan = (self.bx1 - self.bx0) + 2 * self.xpad
        depth = self.rng.uniform(0, 1, n) ** 1.5  # many far, few near
        smin, smax = self.length("size")
        vmin, vmax = self.length("speed")
        self.size = smin + (smax - smin) * depth
        speeds = vmin + (vmax - vmin) * depth
        self.k = np.array([self.cycles(v, self.span) for v in speeds])
        self.y0 = self.rng.uniform(0, self.span, n)
        self.x0 = self.rng.uniform(self.bx0 - self.xpad, self.bx1 + self.xpad, n)
        self.sway_m = self.rng.integers(1, 6, n)
        self.sway_ph = self.rng.uniform(0, TAU, n)
        self.sway = self.length("sway") * (0.4 + depth)
        wind = self.length("wind")
        sw = (p.get("_scene") or {}).get("wind") if p.get("wind_source", "scene") == "scene" else None
        if sw and abs(float((sw.get("direction") or [1, 0])[0])) > 1e-6:
            # scene wind sets the direction; the particle's own "wind" keeps setting how strongly it drifts
            wind = abs(wind) * float(np.sign(sw["direction"][0]))
        self.wind_k = np.round(wind * self.T / self.fps * depth / self.wspan)  # integer wraps horizontally
        self.alpha = (0.35 + 0.65 * depth) * float(p.get("opacity", 0.8))
        self.depth = depth
        self.flick_ph = self.rng.uniform(0, TAU, n)
        self.flick_k = self.rng.integers(3, 12, n) * max(1, self.T // (self.fps * 4))
        self.color = hex2bgr(p.get("color"), (1, 1, 1))
        self.down = p.get("direction", "up" if self.kind in ("embers", "bubbles") else "down") == "down"
        self.groups = np.digitize(depth, [0.33, 0.66])  # 3 blur layers
        self.angle = np.deg2rad(float(p.get("angle", 8)))

    def _set_light(self, light: np.ndarray):
        lm = float(self.p.get("lit_min", 0.15))
        self.lit = (lm + (1 - lm) * np.clip(light / (light.max() + 1e-6), 0, 1)).astype(np.float32)

    def light_from(self, glows: list, rays: list = ()):
        """lit_by "glow": the light areas (with spill) of the glow effects, brightest where the light is.
        lit_by "lights": the same plus the light rays."""
        maps = [g.area * g.amount for g in glows if g.kind != "ambient"] + [r.area * min(1.0, r.strength * 4) for r in rays]
        if maps or glows:
            self._set_light(np.maximum.reduce(maps or [glows[0].area]))

    def lights_from(self, glows: list, rays: list, flashes: list):
        """The light the particles are in: steady lights (glows, light rays) give a colour per place, lightning a
        flash map with its level per frame. Used by light_tint and flash."""
        steady = [(g.area * g.amount, g.color) for g in glows if g.kind != "ambient"] + \
                 [(r.area * min(1.0, r.strength * 4), r.color) for r in rays]
        w = np.zeros((self.h, self.w), np.float32)
        c = np.zeros((self.h, self.w, 3), np.float32)
        for m, col in steady:
            w += m
            c += m[..., None] * np.asarray(col, np.float32)
        self.lights = {"w": np.clip(w / max(float(w.max()), 1e-6), 0, 1) if steady else w, "c": c / (w[..., None] + 1e-6),
                       "flashes": [(x.area.astype(np.float32), np.asarray(x.color, np.float32), x.curve) for x in flashes]}

    def _lit_layer(self, reg, layer, box, f):
        """Blend like blend_into, with a colour per place (pulled towards the light there) and the flash on top."""
        bx0, by0, bx1, by1 = box
        L = self.lights
        tint, boost = float(self.p.get("light_tint", 0.0)), float(self.p.get("flash", 0.0))
        w = L["w"][by0:by1, bx0:bx1, None] * tint
        col = self.color * (1 - w) + L["c"][by0:by1, bx0:bx1] * w
        for area, fc, curve in L["flashes"]:
            lv = float(curve[f % self.T])
            if lv > 1e-3 and boost > 0:
                a = area[by0:by1, bx0:bx1] * lv
                col = col + (fc - col) * np.clip(a, 0, 1)[..., None] * min(1.0, tint + 0.5)
                layer = layer * (1 + boost * a)
        return reg * (1 - layer[..., None] * 0.15) + layer[..., None] * col

    def positions(self, f):
        ph = f / self.T
        travel = (self.y0 + self.k * self.span * ph) % self.span
        y = self.by0 + (travel if self.down else self.span - travel) - self.margin
        x = (self.x0 + self.wind_k * self.wspan * ph + self.sway * np.sin(TAU * self.sway_m * ph + self.sway_ph))
        x = (x - self.bx0 + self.xpad) % self.wspan + self.bx0 - self.xpad
        return x, y

    def velocities(self, f):
        """Exact per-particle velocity (px/frame) at frame f: the time derivative of positions()."""
        ph = f / self.T
        vy = self.k * self.span / self.T * (1 if self.down else -1)
        vx = (self.wind_k * self.wspan + self.sway * TAU * self.sway_m * np.cos(TAU * self.sway_m * ph + self.sway_ph)) / self.T
        return vx, np.broadcast_to(vy, vx.shape)

    def max_velocity(self):
        """Upper bound of |vx| and |vy| (px/frame) over the loop."""
        return (float(np.max(np.abs(self.wind_k * self.wspan) + self.sway * TAU * self.sway_m)) / self.T,
                float(np.max(self.k * self.span)) / self.T)

    def _box(self):
        """Where this effect can change pixels (the mask's non-zero area), and the larger canvas the particles are
        drawn on so the blur inside the box is exactly the full-frame blur (kernel radius 4 sigma + 2 px)."""
        if not hasattr(self, "_boxes"):
            box = nonzero_box(self.mask)
            sig = ((2 * float(self.p.get("depth_blur", 1.2))) + 0.6) * self.ref
            pad = int(np.ceil(4 * sig)) + 3
            if box is None:
                self._boxes = (None, None)
                return self._boxes
            # Canvas = everywhere a particle (with its rain line, tail or sway) can be, plus the blur kernel, so no
            # shape is ever clipped at a canvas edge that the full frame doesn't have: identical pixels.
            vx, vy = self.max_velocity()
            reach = max(self.size.max(initial=0) * 2, 6 * self.ref + self.size.max(initial=0) * 10,
                        self.streak * float(np.hypot(vx, vy))) + float(np.max(self.sway, initial=0)) + 4
            tx0, tx1 = self.bx0 - self.xpad - reach - pad, self.bx1 + self.xpad + reach + pad
            ty0, ty1 = self.by0 - self.margin - reach - pad, self.by1 + self.margin + reach + pad
            ext = (max(0, min(box[0] - pad, int(tx0))), max(0, min(box[1] - pad, int(ty0))),
                   min(self.w, max(box[2] + pad, int(np.ceil(tx1)))), min(self.h, max(box[3] + pad, int(np.ceil(ty1)))))
            self._boxes = (box, ext)
        return self._boxes

    def __call__(self, frame, f):
        box, ext = self._box()
        if box is None:
            return frame
        x, y = self.positions(f)
        if self.streak > 0:
            vx, vy = self.velocities(f)
        ph = f / self.T
        ex0, ey0, ex1, ey1 = ext
        bx0, by0, bx1, by1 = box
        ox, oy = ex0 * 4, ey0 * 4  # draw on the extended box's canvas: whole-pixel offset in fixed point
        out = frame.copy()
        reg = out[by0:by1, bx0:bx1]
        m = self.mask[by0:by1, bx0:bx1]
        for g in range(3):
            sel = self.groups == g
            if not sel.any():
                continue
            layer = np.zeros((ey1 - ey0, ex1 - ex0), np.float32)
            a = self.alpha[sel] * self.intensity
            if self.shown is not None:  # lighter weather: the last in line fade out
                a = a * np.clip((self.shown[f % self.T] - self.rank[sel]) / 0.08 + 1, 0, 1)
            if self.lit is not None:  # dust only sparkles where light falls on it
                a = a * self.lit[np.clip(y[sel].astype(int), 0, self.h - 1), np.clip(x[sel].astype(int), 0, self.w - 1)]
            if self.kind == "embers":
                a = a * (0.6 + 0.4 * np.sin(TAU * self.flick_k[sel] * ph + self.flick_ph[sel]))
                a = a * np.clip((y[sel] - self.by0) / (self.span * 0.6), 0, 1)  # fade out while rising
            vsel = zip(vx[sel], vy[sel]) if self.streak > 0 else iter(lambda: (0.0, 0.0), None)
            for xi, yi, si, ai, (vxi, vyi) in zip(x[sel], y[sel], self.size[sel], a, vsel):
                if self.kind == "rain":
                    L = 6 * self.ref + si * 10
                    dx, dy = np.sin(self.angle) * L, np.cos(self.angle) * L
                    cv2.line(layer, (int(xi * 4) - ox, int(yi * 4) - oy), (int((xi + dx) * 4) - ox, int((yi + dy) * 4) - oy),
                             float(ai), max(1, int(si * 0.6)), cv2.LINE_AA, shift=2)
                elif self.kind == "bubbles":
                    cv2.circle(layer, (int(xi * 4) - ox, int(yi * 4) - oy), int(si * 4), float(ai), 1, cv2.LINE_AA, shift=2)
                elif self.streak > 0:
                    self._tail(layer, xi, yi, si, ai, vxi, vyi, ox, oy)
                else:
                    cv2.circle(layer, (int(xi * 4) - ox, int(yi * 4) - oy), max(1, int(si * 2)), float(ai), -1, cv2.LINE_AA, shift=2)
            blur = ((2 - g) * float(self.p.get("depth_blur", 1.2)) + 0.6) * self.ref
            layer = cv2.GaussianBlur(layer, (0, 0), blur)[by0 - ey0:by1 - ey0, bx0 - ex0:bx1 - ex0]
            layer *= m
            if self.lights is not None:
                reg = self._lit_layer(reg, layer, box, f)
            else:
                reg = blend_into(reg, layer, self.color)  # light occlusion + add
        out[by0:by1, bx0:bx1] = reg
        return out


    def _tail(self, layer, x, y, size, alpha, vx, vy, ox=0, oy=0):
        """Particle stretched backwards along its velocity: streak x speed px long, alpha falling to 0 at the end.
        Drawn from the tail end to the head, so the brighter part always lies on top."""
        L = self.streak * float(np.hypot(vx, vy))
        r = max(1, int(size * 2))
        if L < 0.5:
            cv2.circle(layer, (int(x * 4) - ox, int(y * 4) - oy), r, float(alpha), -1, cv2.LINE_AA, shift=2)
            return
        ux, uy = vx / np.hypot(vx, vy), vy / np.hypot(vx, vy)
        n = int(min(24, max(2, np.ceil(L / max(size * 0.5, 0.5)))))  # steps no longer than ~half a particle
        for i in range(n, -1, -1):
            t = i / n
            px, py = x - ux * L * t, y - uy * L * t
            cv2.circle(layer, (int(px * 4) - ox, int(py * 4) - oy), r, float(alpha * (1 - t)), -1, cv2.LINE_AA, shift=2)


class Stars(Effect):
    """Twinkling stars (new points + existing bright points in the masked sky), optional slow drift.
    params: count, brightness, twinkle, drift_wraps, color, radius=[min,max] (frac or px @1920)"""
    TYPE = "stars"

    PARAMS = {
        "count": {"type": "integer", "default": 350, "min": 0, "max": 20000, "unit": "count",
                  "description": "Scaled by how much of the frame the mask covers"},
        "brightness": {"type": "number", "default": 0.9, "min": 0, "max": 5},
        "twinkle": {"type": "number", "default": 0.35, "min": 0, "max": 1, "description": "Depth of the brightness flicker"},
        "drift_wraps": {"type": "integer", "default": 0, "min": -20, "max": 20,
                        "description": "Whole sideways wraps per loop (0 = still sky)"},
        "color": {"type": "color", "default": "#FFFFFF"},
        "radius": {"type": "range", "default": [0.4, 1.4], "min": 0, "unit": "length"},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width"},
    }
    NOT_SUPPORTED = ["shooting stars", "constellations"]
    NEEDS_MASK = True

    def setup(self):
        p, w, h = self.p, self.w, self.h
        n = int(p.get("count", 350) * float(self.mask.mean() + 0.05))
        self.k_drift = int(p.get("drift_wraps", 0))
        self.x0 = self.rng.uniform(0, w, n)
        self.y = self.rng.uniform(0, h, n)
        self.b = self.rng.uniform(0.2, 1.0, n) ** 2 * float(p.get("brightness", 0.9))
        self.r = self.rng.uniform(*self.length("radius"), n)
        self.tw_k = self.rng.integers(1, 8, n) * max(1, self.T // (self.fps * 6))
        self.tw_ph = self.rng.uniform(0, TAU, n)
        self.depth = float(p.get("twinkle", 0.35))
        gray = cv2.cvtColor((self.base * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8))
        self.existing = np.clip((tophat - 0.08) * 4, 0, 1) * self.mask  # small bright points already in the art
        self.ex_mod = tileable_noise(max(8, h // 16), max(8, w // 16), 6, self.rng)
        self.color = hex2bgr(p.get("color", "#E8EEFF"))

    def __call__(self, frame, f):
        ph = f / self.T
        layer = np.zeros((self.h, self.w), np.float32)
        x = (self.x0 + self.k_drift * self.w * ph) % self.w
        a = self.b * (1 - self.depth + self.depth * (0.5 + 0.5 * np.sin(TAU * self.tw_k * ph + self.tw_ph)))
        for xi, yi, ri, ai in zip(x, self.y, self.r, a):
            cv2.circle(layer, (int(xi * 4), int(yi * 4)), max(1, int(ri * 4)), float(ai), -1, cv2.LINE_AA, shift=2)
        layer = cv2.GaussianBlur(layer, (0, 0), 0.8 * self.ref) * self.mask
        mod = flow_sample(self.ex_mod, f, self.T, 0.02, 0.0, (self.w, self.h))
        ex = self.existing * (mod - 0.5) * 2 * self.depth
        return frame + (layer[..., None] * self.color + ex[..., None] * frame) * self.intensity


class Fog(Effect):
    """Fog / mist / slowly moving clouds: drifting tileable noise blended toward a color inside the mask.
    params: kind(fog|clouds), density, scale, speed/speed_y per s (frac or px @1920), color, softness"""
    TYPE = "fog"

    PARAMS = {
        "kind": {"type": "string", "enum": ["fog", "clouds"], "default": "fog", "description": "clouds = higher threshold, sparser"},
        "density": {"type": "number", "default": 0.35, "min": 0, "max": 1, "unit": "alpha"},
        "scale": {"type": "number", "default": 4, "min": 0.1, "max": 200, "description": "Noise detail"},
        "speed": {"type": "number", "default": 6.0, "unit": "length/s", "description": "Horizontal drift"},
        "speed_y": {"type": "number", "default": 0.0, "unit": "length/s", "description": "Vertical drift"},
        "color": {"type": "color", "default": "#C8D2DC"},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width"},
    }
    NOT_SUPPORTED = ["a softness setting (edges follow the noise)", "depth/parallax between fog layers within one effect"]

    def setup(self):
        self.ds = 4
        fh, fw = self.h // self.ds, self.w // self.ds
        self.field = tileable_noise(fh, fw, float(self.p.get("scale", 4)), self.rng, octaves=4)
        self.vx = self.length("speed") / self.fps / self.ds
        self.vy = self.length("speed_y") / self.fps / self.ds
        self.color = hex2bgr(self.p.get("color", "#C8D2DC"))
        self.density = float(self.p.get("density", 0.35))
        self.clouds = self.p.get("kind", "fog") == "clouds"

    def __call__(self, frame, f):
        if not hasattr(self, "box"):
            self.box = nonzero_box(self.mask)
        if self.box is None:
            return frame
        x0, y0, x1, y1 = self.box
        n = flow_sample(self.field, f, self.T, self.vx, self.vy, (self.w, self.h))[y0:y1, x0:x1]
        lo, hi = (0.45, 0.8) if self.clouds else (0.2, 0.9)
        a = np.clip((n - lo) / (hi - lo), 0, 1)
        a = a * a * (3 - 2 * a) * self.density * self.intensity * self.mask[y0:y1, x0:x1]
        out = frame.copy()
        out[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1 - a[..., None]) + self.color * a[..., None]
        return out


SHAPE_STEADY = 0.35  # glow "shape": strongest steady brightening/darkening of a surface, at shape 1
RELIEF = 0.35  # how deep the scene is, relative to its width (depth maps have no real scale)


def facing_light(depth: np.ndarray, source: np.ndarray, area: np.ndarray, relief: bool = False):
    """How much each surface faces a light source (the centre of `source`, at its depth), from the depth map.

    The depth map is read as a relief: its slopes give the surface directions. Result: 0 for surfaces turned away,
    scaled so the light over `area` keeps its total (the glow gets a shape, not another strength), at most 2.5.
    relief=True: also return how much more (+) or less (-) each surface faces the light than a flat wall at that
    spot would: the furniture and mouldings only, without the fall-off with distance."""
    h, w = depth.shape
    ht = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), max(1.0, 0.008 * w)) * (RELIEF * w)
    gx, gy = cv2.Sobel(ht, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(ht, cv2.CV_32F, 0, 1, ksize=3) / 8
    inv = 1 / np.sqrt(gx * gx + gy * gy + 1)
    m = float(source.sum())
    if m <= 0:
        one = np.ones((h, w), np.float32)
        return (one, one * 0) if relief else one
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    sx, sy = float((xs * source).sum() / m), float((ys * source).sum() / m)
    sz = float((ht * source).sum() / m) + 0.04 * w  # a flame burns a little in front of what is behind it
    lx, ly, lz = sx - xs, sy - ys, sz - ht
    ln = np.sqrt(lx * lx + ly * ly + lz * lz) + 1e-6
    facing = np.clip((-gx * lx - gy * ly + lz) * inv / ln, 0, 1)
    # A jump in depth (the edge of an object in front of a wall) is not a surface: there the light falls as on
    # a flat wall, or every object would get an embossed outline.
    trust = 1 / (1 + (gx * gx + gy * gy) / 0.6 ** 2)
    flat = np.clip(lz / ln, 0, 1)
    facing = trust * facing + (1 - trust) * flat
    facing = cv2.GaussianBlur(facing, (0, 0), max(1.0, 0.002 * w))
    mean = float((facing * area).sum() / (area.sum() + 1e-6))
    out = np.minimum(facing / max(mean, 0.05), 2.5).astype(np.float32)
    if not relief:
        return out
    return out, (facing - cv2.GaussianBlur(flat, (0, 0), max(1.0, 0.002 * w))).astype(np.float32)


class Glow(Effect):
    """Fireplace glow / candle flicker / subtle lighting variation inside the (blurred) mask.
    params: kind(fire|candle|ambient), amount, color, radius (fraction of width; light spill around the mask for
    fire/candle). An ambient glow stays inside its mask.
    link: name(s) of scene event schedules, comma separated (e.g. "fire" or "fire, log_pop"). Each event gives a
    short brightening (bump), at the same moments the linked sounds play. A "fire" schedule also replaces the
    glow's own flicker with the shared flicker curve the fire sound uses, so loud and bright go together."""

    PARAMS = {
        "kind": {"type": "string", "enum": ["fire", "candle", "ambient"], "default": "fire",
                 "description": "fire/candle flicker and spill light around the mask; ambient slowly breathes inside it"},
        "amount": {"type": "number", "default": "0.18 fire, 0.12 candle, 0.03 ambient", "min": 0, "max": 2,
                   "description": "Brightness swing"},
        "color": {"type": "color", "default": "#FF9A40 fire, #FFC070 candle, #FFFFFF ambient"},
        "radius": {"type": "number", "default": 0.06, "min": 0, "max": 1, "unit": "frac",
                   "description": "Light spill around the mask (fire/candle), fraction of the frame width"},
        "link": {"type": "string", "description": "Scene event schedule(s) to follow, comma separated (e.g. \"fire\")"},
        "bump": {"type": "number", "default": 0.6, "min": 0, "max": 3,
                 "description": "Extra brightness at each linked event, relative to amount"},
        "bump_fade_s": {"type": "number", "default": 0.35, "min": 0.02, "max": 5, "unit": "s"},
        "follows": {"type": "string", "description": "Id of a footage overlay (e.g. \"footage_12\"): the glow brightens "
                                                    "and dims with the clip's real brightness instead of its own flicker"},
        "follow_smooth_s": {"type": "number", "default": 0.15, "min": 0, "max": 5, "unit": "s",
                            "description": "Smoothing of the followed brightness (light reacts a little softer than the flame)"},
        "shape": {"type": "number", "default": 0, "min": 0, "max": 1,
                  "description": "Fire/candle: how much the room's shape (from the depth map) shapes the light, the steady light and the flicker. Surfaces "
                                 "facing the flame get more of it, surfaces facing away less. Needs a depth map"},
    }
    NOT_SUPPORTED = ["moving light sources", "cast shadows", "colour temperature shifts over time"]
    NEEDS_MASK = True

    def setup(self):
        kind = self.p.get("kind", "fire")
        secs = self.T / self.fps
        hi_hz = {"fire": 4.0, "candle": 7.0, "ambient": 0.05}[kind]
        lo_hz = {"fire": 0.05, "candle": 0.1, "ambient": 1 / secs}[kind]
        self.sig = periodic_signal(self.T, self.rng, max(1, int(lo_hz * secs)), max(2, int(hi_hz * secs)),
                                   slope=0.7 if kind != "ambient" else 1.5)
        if kind == "ambient":  # light breathing of an area: stays inside its (feathered) mask, no spill
            self.area = self.mask.astype(np.float32).copy()
        else:  # fire/candle light is cast around the source
            rad = float(self.p.get("radius", 0.06)) * self.w
            self.area = cv2.GaussianBlur(self.mask, (0, 0), max(1, rad))
        self.area /= self.area.max() + 1e-6
        shape = float(self.p.get("shape", 0) or 0)
        self.steady = None
        if shape > 0 and kind != "ambient" and self.p.get("_depth") is not None:
            facing, relief = facing_light(self.p["_depth"], self.mask, self.area, relief=True)
            # The flicker alone is a few brightness levels, so shaping only that is not seen. The shape also models
            # the light that is always there: surfaces turned towards the flame a little brighter, those turned away
            # a little darker, up to SHAPE_STEADY at shape 1. Flat walls stay as painted.
            self.steady = (shape * SHAPE_STEADY * self.intensity * self.area * np.clip(relief * 3, -1, 1)).astype(np.float32)
            self.area = (self.area * ((1 - shape) + shape * facing)).astype(np.float32)
        self.color = hex2bgr(self.p.get("color", {"fire": "#FF9A40", "candle": "#FFC070", "ambient": "#FFFFFF"}[kind]))
        self.amount = float(self.p.get("amount", {"fire": 0.18, "candle": 0.12, "ambient": 0.03}[kind]))
        self.kind = kind
        self.links, self.bumps = self._linked(secs)

    def _linked(self, secs):
        """Linked schedules: per-frame bump curve (and the shared fire flicker instead of the own one)."""
        names = [n.strip() for n in str(self.p.get("link") or "").split(",") if n.strip()]
        if not names:
            return [], None
        from app.media import events as ev
        t = np.arange(self.T) / self.fps
        bumps = np.zeros(self.T)
        times = []
        for name in names:
            spec, evs, loop_s = ev.get(self.p.get("_scene"), name, secs)
            if ev.kind_of(name, spec) == "fire":
                self.sig = ev.Flicker(spec, loop_s)(t).astype(np.float32)
            for e in evs:
                bumps += e["strength"] * ev.bump(ev.circ(t, e["t"], loop_s), 0.03, float(self.p.get("bump_fade_s", 0.35)))
                times.append(e["t"])
        return sorted(times), np.minimum(bumps, 1.5).astype(np.float32)

    def follow(self, overlay):
        """Take the flicker from a footage overlay's brightness (circularly smoothed, normalised to [-1, 1]).
        Linked event bumps (crackles) still add on top."""
        lum = overlay.luminance_curve().astype(np.float64)
        k = int(round(float(self.p.get("follow_smooth_s", 0.15)) * self.fps))
        if k > 1:  # circular moving average: stays periodic in the loop
            lum = np.real(np.fft.ifft(np.fft.fft(lum) * np.fft.fft(np.r_[np.ones(k), np.zeros(len(lum) - k)] / k)))
            lum = np.roll(lum, -(k // 2))
        sig = lum - lum.mean()
        self.sig = (sig / (np.abs(sig).max() + 1e-9)).astype(np.float32)
        self.followed = overlay.cfg.get("id")

    def bump_onsets(self, thr: float = 0.25) -> list[int]:
        """Frames where a linked bump starts, read from the drawn curve (a rise may span two frames)."""
        if self.bumps is None:
            return []
        up = np.diff(np.r_[self.bumps[-1], self.bumps]) > thr
        return [int(f) for f in np.nonzero(up & ~np.roll(up, 1))[0]]

    def __call__(self, frame, f):
        s = self.sig[f % self.T] * self.amount * self.intensity
        if self.bumps is not None:
            s = s + self.bumps[f % self.T] * float(self.p.get("bump", 0.6)) * self.amount * self.intensity
        if not hasattr(self, "box"):
            self.box = nonzero_box(self.area)
        if self.box is None:
            return frame
        x0, y0, x1, y1 = self.box  # outside its light area a glow changes nothing (a = 0 there)
        a = (s * self.area[y0:y1, x0:x1])[..., None]
        reg = frame[y0:y1, x0:x1]
        out = frame.copy()
        a = a[..., 0]
        if self.steady is not None:
            a = a + self.steady[y0:y1, x0:x1]
        o = out[y0:y1, x0:x1]
        if self.kind == "ambient":
            for ch in range(3):  # per channel: same arithmetic as reg * (1 + a[..., None]), without the slow broadcast
                o[..., ch] = reg[..., ch] * (1 + a)
        else:
            ap = np.maximum(a, 0)
            for ch in range(3):
                o[..., ch] = reg[..., ch] * (1 + a) + ap * self.color[ch] * 0.35
        return out


class Caustics(Effect):
    """Underwater light patterns: bright ridges where two drifting noise fields cross.
    params: scale, speed per s (frac or px @1920), color, strength, sharpness"""
    TYPE = "caustics"

    PARAMS = {
        "scale": {"type": "number", "default": 10, "min": 0.1, "max": 200, "description": "Pattern detail"},
        "speed": {"type": "number", "default": 10.0, "unit": "length/s"},
        "color": {"type": "color", "default": "#BDF4FF"},
        "strength": {"type": "number", "default": 0.12, "min": 0, "max": 2},
        "sharpness": {"type": "number", "default": 9, "min": 0.1, "max": 100},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width"},
    }
    NEEDS_MASK = True

    def setup(self):
        self.ds = 3
        fh, fw = self.h // self.ds, self.w // self.ds
        sc = float(self.p.get("scale", 10))
        self.a = tileable_noise(fh, fw, sc, self.rng, 2)
        self.b = tileable_noise(fh, fw, sc * 1.3, self.rng, 2)
        v = self.length("speed") / self.fps / self.ds
        self.va, self.vb = (v, v * 0.4), (-v * 0.6, v * 0.8)
        self.color = hex2bgr(self.p.get("color", "#BDF4FF"))
        self.strength = float(self.p.get("strength", 0.12))

    def __call__(self, frame, f):
        a = flow_sample(self.a, f, self.T, *self.va, (self.w, self.h))
        b = flow_sample(self.b, f, self.T, *self.vb, (self.w, self.h))
        c = np.clip(1 - np.abs(a - b) * float(self.p.get("sharpness", 9)), 0, 1) ** 3
        return frame + (c * self.mask * self.strength * self.intensity)[..., None] * self.color


class Shimmer(Effect):
    """Water reflections / gentle vegetation sway / flame wobble: noise-driven displacement inside the mask.

    Resolution-independent (like Plume): params with "units": "frac" are fractions of the frame width, so the
    960 px frame preview, the half-resolution QA and the 1440p/4K render all show the same motion.
    params: amplitude (fraction of width; default 3/1920), speed (fraction of width per second; default 8/1920),
            scale (noise detail, already resolution-independent), axis (x|y|both), units ("frac")
    """
    TYPE = "shimmer"
    DEFAULT_AMPLITUDE = 3.0 / REFERENCE_WIDTH
    DEFAULT_SPEED = 8.0 / REFERENCE_WIDTH

    PARAMS = {
        "amplitude": {"type": "number", "default": 3.0, "min": 0, "unit": "length",
                      "description": "Warp size (frac default 0.0015625)"},
        "speed": {"type": "number", "default": 8.0, "min": 0, "unit": "length/s"},
        "scale": {"type": "number", "default": 12, "min": 0.1, "max": 200, "description": "Noise detail"},
        "axis": {"type": "string", "enum": ["x", "y", "both"], "default": "both"},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width"},
    }
    NOT_SUPPORTED = ["coherent bending of plants (use sway)"]
    NEEDS_MASK = True

    @staticmethod
    def fractions(params: dict) -> tuple[float, float]:
        """(amplitude, speed) as fractions of the frame width, whatever the stored units."""
        if params.get("units") == "frac":
            return (float(params.get("amplitude", Shimmer.DEFAULT_AMPLITUDE)),
                    float(params.get("speed", Shimmer.DEFAULT_SPEED)))
        return (float(params.get("amplitude", 3.0)) / REFERENCE_WIDTH, float(params.get("speed", 8.0)) / REFERENCE_WIDTH)

    def setup(self):
        self.ds = 4
        fh, fw = self.h // self.ds, self.w // self.ds
        sc = float(self.p.get("scale", 12))
        self.nx = tileable_noise(fh, fw, sc, self.rng, 2)
        self.ny = tileable_noise(fh, fw, sc, self.rng, 2)
        amp_f, speed_f = self.fractions(self.p)
        self.v = speed_f * self.w / self.fps / self.ds
        self.amp = amp_f * self.w
        axis = self.p.get("axis", "both")
        self.ax, self.ay = (1.0 if axis in ("x", "both") else 0.0), (1.0 if axis in ("y", "both") else 0.0)
        gx, gy = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        self.gx, self.gy = gx, gy

    def displacement(self, f):
        """Per-pixel displacement field (dx, dy) in pixels of this frame, before masking."""
        dx = (flow_sample(self.nx, f, self.T, self.v, 0.1 * self.v, (self.w, self.h)) - 0.5) * 2 * self.amp * self.ax
        dy = (flow_sample(self.ny, f, self.T, -0.3 * self.v, self.v, (self.w, self.h)) - 0.5) * 2 * self.amp * self.ay
        return dx, dy

    def __call__(self, frame, f):
        dx, dy = self.displacement(f)
        m = self.mask * self.intensity
        warped = cv2.remap(frame, self.gx + dx * m, self.gy + dy * m, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return warped


class WindowDroplets(Effect):
    """Rain on glass: static refractive droplets + a few drops sliding down (integer wraps per loop).
    params: count, sliders, radius=[min,max], slide_speed=[min,max] per s (frac or px @1920)"""
    TYPE = "window_droplets"

    PARAMS = {
        "count": {"type": "integer", "default": 260, "min": 0, "max": 20000, "unit": "count", "description": "Static droplets"},
        "sliders": {"type": "integer", "default": 10, "min": 0, "max": 500, "unit": "count", "description": "Drops sliding down"},
        "radius": {"type": "range", "default": [1.5, 6.0], "min": 0, "unit": "length"},
        "slide_speed": {"type": "range", "default": [25.0, 70.0], "min": 0, "unit": "length/s"},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width"},
    }
    NOT_SUPPORTED = ["droplets merging", "new droplets appearing over time"]
    NEEDS_MASK = True

    def setup(self):
        w, h = self.w, self.h
        n = int(self.p.get("count", 260))
        dx = np.zeros((h, w), np.float32)
        dy = np.zeros((h, w), np.float32)
        hl = np.zeros((h, w), np.float32)
        ys, xs = np.nonzero(self.mask > 0.5)
        if len(xs):
            pick = self.rng.integers(0, len(xs), n)
            for x, y, r in zip(xs[pick], ys[pick], self.rng.uniform(*self.length("radius"), n)):
                ri = int(np.ceil(r))
                y0, y1, x0, x1 = max(0, y - ri), min(h, y + ri + 1), max(0, x - ri), min(w, x + ri + 1)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r
                inside = d < 1
                lens = np.where(inside, (1 - d ** 2), 0)
                dx[y0:y1, x0:x1] += (xx - x) * lens * 0.9
                dy[y0:y1, x0:x1] += (yy - y) * lens * 0.9
                hl[y0:y1, x0:x1] += np.where(inside, np.clip(1 - np.hypot(xx - (x - r * 0.35), yy - (y - r * 0.35)) / (r * 0.4), 0, 1), 0)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.mx, self.my = gx + dx, gy + dy
        self.hl = np.clip(hl, 0, 1) * 0.35
        k = int(self.p.get("sliders", 10))
        self.sx = self.rng.uniform(0, w, k)
        self.sy0 = self.rng.uniform(0, h, k)
        self.sk = np.array([self.cycles(v, h) for v in self.rng.uniform(*self.length("slide_speed"), k)])
        self.sr = self.rng.uniform(2.5, 4.5, k) * self.ref

    def __call__(self, frame, f):
        if not hasattr(self, "box"):
            self.box = nonzero_box(self.mask)
            pad = int(np.ceil(4 * self.ref)) + 3
            b = self.box
            self.ext = None if b is None else (max(0, b[0] - pad), max(0, b[1] - pad), min(self.w, b[2] + pad), min(self.h, b[3] + pad))
        if self.box is None:
            return frame
        # Outside the mask nothing changes; inside, the same arithmetic as on the full frame.
        x0, y0, x1, y1 = self.box
        ex0, ey0, ex1, ey1 = self.ext
        m3 = self.m3[y0:y1, x0:x1]
        lensed = cv2.remap(frame, self.mx[y0:y1, x0:x1], self.my[y0:y1, x0:x1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        reg = frame[y0:y1, x0:x1] * (1 - m3) + lensed * m3 + (self.hl[y0:y1, x0:x1] * self.mask[y0:y1, x0:x1])[..., None]
        slide = np.zeros((ey1 - ey0, ex1 - ex0), np.float32)
        ph = f / self.T
        ox, oy = ex0 * 4, ey0 * 4
        for x, y0_, k, r in zip(self.sx, self.sy0, self.sk, self.sr):
            y = (y0_ + k * self.h * ph) % self.h
            cv2.ellipse(slide, (int(x * 4) - ox, int(y * 4) - oy), (int(r * 4), int(r * 5)), 0, 0, 360, 0.25, -1, cv2.LINE_AA, shift=2)
            cv2.line(slide, (int(x * 4) - ox, int((y - 40 * self.ref) * 4) - oy), (int(x * 4) - ox, int(y * 4) - oy), 0.06, 2, cv2.LINE_AA, shift=2)
        slide = cv2.GaussianBlur(slide, (0, 0), 1.0 * self.ref)[y0 - ey0:y1 - ey0, x0 - ex0:x1 - ex0] * self.mask[y0:y1, x0:x1]
        out = frame.copy()
        out[y0:y1, x0:x1] = reg + slide[..., None] * self.intensity
        return out


class WindowDrops(Effect):
    """Water drops on window glass with a life cycle: drops form at random places, slowly grow, some trickle a
    short way down on a slightly wobbly path (absorbing drops they touch) leaving a thin wet trail, then fade.
    Each drop shows a blurred, shifted and inverted copy of what is behind it (like a small lens), not a dot.

    Seamless by construction: every drop has a birth time and lifetime inside the loop and its state is a
    function of its circular age, so frame T equals frame 0. Calm by design: slow growth, slow slides.
    params: drops_per_minute, lifetime_s [min, max], slide_chance, slide_speed [min, max] (frac of frame width
            per s), slide_distance [min, max] (frac of width), trail_length (frac of width), trail_fade_s,
            size [min, max] (drop radius, frac of width), refraction (0..1), highlight (0..1)
    """
    TYPE = "window_drops"

    PARAMS = {
        "drops_per_minute": {"type": "number", "default": 60, "min": 0, "max": 2000,
                             "description": "New drops forming per minute (inside the mask)"},
        "lifetime_s": {"type": "range", "default": [12.0, 40.0], "min": 1, "unit": "s",
                       "description": "How long a drop lives, from forming to fading [min, max]"},
        "slide_chance": {"type": "number", "default": 0.3, "min": 0, "max": 1,
                         "description": "Share of drops that trickle down once they are big enough"},
        "slide_speed": {"type": "range", "default": [0.004, 0.012], "min": 0, "unit": "frac/s",
                        "description": "Trickle speed, fraction of the frame width per second"},
        "slide_distance": {"type": "range", "default": [0.02, 0.07], "min": 0, "unit": "frac",
                           "description": "How far a drop trickles, fraction of the frame width"},
        "trail_length": {"type": "number", "default": 0.05, "min": 0, "max": 1, "unit": "frac",
                         "description": "Longest wet trail behind a trickling drop, fraction of the frame width"},
        "trail_fade_s": {"type": "number", "default": 6.0, "min": 0.1, "max": 120, "unit": "s",
                         "description": "How long a trail stays visible"},
        "size": {"type": "range", "default": [0.002, 0.005], "min": 0, "max": 0.05, "unit": "frac",
                 "description": "Drop radius [min, max], fraction of the frame width"},
        "refraction": {"type": "number", "default": 0.7, "min": 0, "max": 1,
                       "description": "How strongly a drop bends the view behind it (0 = clear glass dots)"},
        "highlight": {"type": "number", "default": 0.5, "min": 0, "max": 1,
                      "description": "Glint and bright lower edge of each drop (drops focus the room light)"},
    }
    NOT_SUPPORTED = ["drops merging with each other while standing still (only a trickling drop absorbs others)",
                     "rain splashes", "fog/condensation on the glass"]
    NEEDS_MASK = True

    def setup(self):
        p, w, h = self.p, self.w, self.h
        self.secs = self.T / self.fps
        ys, xs = np.nonzero(self.mask > 0.5)
        self.roi = None
        self.drops = []
        if not len(xs):
            return
        pad = int(np.ceil(0.02 * self.frame_w))
        self.roi = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad),
                    min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad))
        W = self.frame_w
        n = int(round(float(p.get("drops_per_minute", 60)) * self.secs / 60))
        lmin, lmax = (float(v) for v in p.get("lifetime_s", [12.0, 40.0]))
        lmax = min(lmax, 0.95 * self.secs)
        lmin = min(lmin, lmax)
        smin, smax = (float(v) * W for v in p.get("size", [0.002, 0.005]))
        vmin, vmax = (float(v) * W for v in p.get("slide_speed", [0.004, 0.012]))
        dmin, dmax = (float(v) * W for v in p.get("slide_distance", [0.02, 0.07]))
        chance = float(p.get("slide_chance", 0.3))
        rng = self.rng
        pick = rng.integers(0, len(xs), n)
        births = (np.arange(n) + rng.uniform(0, 1, n)) / max(n, 1) * self.secs  # spread over the loop
        rng.shuffle(births)
        for i in range(n):
            r = float(rng.uniform(smin, smax))
            life = float(rng.uniform(lmin, lmax))
            d = {"x": float(xs[pick[i]]), "y": float(ys[pick[i]]), "r": r, "birth": float(births[i]), "life": life,
                 "grow": float(rng.uniform(0.3, 0.5)), "slide": False, "end": life, "merged": [],
                 "hl": float(rng.uniform(0.6, 1.0))}
            if rng.uniform() < chance and vmax > 0 and dmax > 0:
                v = float(rng.uniform(vmin, vmax)) * (0.7 + 0.6 * (r - smin) / max(smax - smin, 1e-6))  # big drops faster
                dist = float(rng.uniform(dmin, dmax))
                ts = life * float(rng.uniform(0.35, 0.55))
                dur = dist / max(v, 1e-6)
                if ts + dur < life * 0.85:  # the slide must end before the drop fades
                    d.update(slide=True, ts=ts, dur=dur, dist=dist, wob_a=float(rng.uniform(0.15, 0.45)) * r,
                             wob_l=float(rng.uniform(8, 16)) * r, wob_ph=float(rng.uniform(0, TAU)),
                             lean=float(rng.uniform(-0.15, 0.15)))
            self.drops.append(d)
        self._merge()
        self.refr = float(p.get("refraction", 0.7))
        self.hl = float(p.get("highlight", 0.5))
        self.trail_len = float(p.get("trail_length", 0.05)) * W
        self.trail_fade = float(p.get("trail_fade_s", 6.0))
        self.glint = None  # (frame, map over roi): lightning reads it for a highlight on the drops

    # ---- motion of one drop as a function of its age (s); all closed-form, so the loop is exact
    def _slid(self, d, age):
        if not d["slide"] or age <= d["ts"]:
            return 0.0
        u = min(1.0, (age - d["ts"]) / d["dur"])
        return d["dist"] * (u * u * (3 - 2 * u))  # eases in and out: calm, no sudden jumps

    def _pos(self, d, s):
        """(x, y) after sliding s px."""
        if s <= 0:
            return d["x"], d["y"]
        x = d["x"] + d["wob_a"] * (np.sin(TAU * s / d["wob_l"] + d["wob_ph"]) - np.sin(d["wob_ph"])) + d["lean"] * s
        return float(x), d["y"] + s

    def _age(self, d, t):
        return (t - d["birth"]) % self.secs

    def _merge(self):
        """A trickling drop absorbs the standing drops on its path: they vanish, it grows (area adds up)."""
        for d in self.drops:
            if not d["slide"]:
                continue
            for o in self.drops:
                if o.get("absorbed_by") is not None or o is d:
                    continue
                dy = o["y"] - d["y"]
                if not 0 < dy < d["dist"]:
                    continue
                # when does d reach o's height? invert the eased slide numerically (monotonic)
                lo, hi = d["ts"], d["ts"] + d["dur"]
                for _ in range(30):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if self._slid(d, mid) < dy else (lo, mid)
                x, _ = self._pos(d, dy)
                if abs(x - o["x"]) > d["r"] + o["r"]:
                    continue
                tp = (d["birth"] + hi) % self.secs
                ao = (tp - o["birth"]) % self.secs
                if ao < o["life"] * o["grow"] * 0.5 or ao >= o["end"]:
                    continue  # not there (yet / anymore) when d passes
                o["end"] = ao
                o["absorbed_by"] = id(d)
                d["merged"].append((hi, o["r"]))

    def _radius(self, d, age):
        g = min(1.0, age / max(d["life"] * d["grow"], 1e-3))
        r = d["r"] * (0.35 + 0.65 * np.sqrt(g))  # forms small, grows slowly
        area = r * r + sum(ro * ro for at, ro in d["merged"] if age >= at)
        return float(np.sqrt(area))

    def _alpha(self, d, age):
        if age >= d["end"]:
            return 0.0
        fade_in = min(1.0, age / max(0.08 * d["life"], 0.3))
        if d.get("absorbed_by") is not None:
            return fade_in * min(1.0, (d["end"] - age) / 0.15)  # swallowed quickly when touched
        return fade_in * min(1.0, (d["life"] - age) / max(0.2 * d["life"], 0.5))

    def state(self, f):
        """[(x, y, r, alpha, drop, age)] of the drops visible at frame f (for drawing and tests)."""
        t = (f % self.T) / self.fps
        out = []
        for d in self.drops:
            age = self._age(d, t)
            a = self._alpha(d, age)
            if a <= 1e-3:
                continue
            x, y = self._pos(d, self._slid(d, age))
            out.append((x, y, self._radius(d, age), a, d, age))
        return out

    def positions(self, f):
        """Centres (x, y) of the clearly visible drops at frame f, and their radii (for the QA visibility check)."""
        st = [(x, y, r) for x, y, r, a, d, age in self.state(f) if a > 0.5]
        return np.array([s[0] for s in st]), np.array([s[1] for s in st]), np.array([s[2] for s in st])

    def __call__(self, frame, f):
        if self.roi is None or not self.drops:
            return frame
        x0, y0, x1, y1 = self.roi
        reg = frame[y0:y1, x0:x1]
        rh, rw = reg.shape[:2]
        # what the drops show: a blurred copy of the scene behind the glass (blurred at quarter size: cheap)
        k = 4
        small = cv2.resize(reg, (max(2, rw // k), max(2, rh // k)), interpolation=cv2.INTER_AREA)
        blur = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.2 + 0.0015 * self.frame_w / k),
                          (rw, rh), interpolation=cv2.INTER_LINEAR)
        gx, gy = np.meshgrid(np.arange(rw, dtype=np.float32), np.arange(rh, dtype=np.float32))
        mx, my = gx.copy(), gy.copy()
        cov = np.zeros((rh, rw), np.float32)
        rim = np.zeros((rh, rw), np.float32)
        spec = np.zeros((rh, rw), np.float32)
        lit = np.zeros((rh, rw), np.float32)  # bright crescent on the lower edge: the drop focuses light from the room
        trail = np.zeros((rh, rw), np.float32)
        t = (f % self.T) / self.fps
        for x, y, r, a, d, age in self.state(f):
            if d["slide"] and age > d["ts"] and self.trail_len > 0:
                s_now = self._slid(d, age)
                pts = []
                for s in np.linspace(max(0.0, s_now - self.trail_len), s_now, 24):
                    # time since the drop passed this point: older parts of the trail have dried more
                    passed = age - (d["ts"] + d["dur"] * (s / max(d["dist"], 1e-6)))
                    px, py = self._pos(d, s)
                    pts.append((px - x0, py - y0, max(0.0, 1 - max(passed, 0) / self.trail_fade)))
                for (ax, ay, aa), (bx, by, ba) in zip(pts[:-1], pts[1:]):
                    v = 0.55 * a * min(aa, ba)
                    if v > 0.01:
                        cv2.line(trail, (int(ax * 4), int(ay * 4)), (int(bx * 4), int(by * 4)), float(v),
                                 max(1, int(r * 0.45)), cv2.LINE_AA, shift=2)
            el = 1.0 + 0.25 * (d["slide"] and d["ts"] < age < d["ts"] + d["dur"])  # elongated while moving
            R = int(np.ceil(r * el)) + 2
            bx0, by0 = max(0, int(x) - x0 - R), max(0, int(y) - y0 - R)
            bx1, by1 = min(rw, int(x) - x0 + R + 1), min(rh, int(y) - y0 + R + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            px, py = gx[by0:by1, bx0:bx1] - (x - x0), gy[by0:by1, bx0:bx1] - (y - y0)
            dd = np.sqrt((px / r) ** 2 + (py / (r * el)) ** 2)
            c = np.clip((1.0 - dd) * r * 0.9, 0, 1) * a  # soft 1 px edge
            take = c > cov[by0:by1, bx0:bx1]
            # lens: an inverted, smaller view of what is behind, shifted up a little
            fac = 1 - 2 * self.refr * (0.75 + 0.25 * np.sqrt(np.clip(1 - dd * dd, 0, 1)))
            sx = (x - x0) + px * fac
            sy = (y - y0) + py * fac - 0.6 * r * self.refr
            mx[by0:by1, bx0:bx1] = np.where(take, sx, mx[by0:by1, bx0:bx1])
            my[by0:by1, bx0:bx1] = np.where(take, sy, my[by0:by1, bx0:bx1])
            cov[by0:by1, bx0:bx1] = np.maximum(cov[by0:by1, bx0:bx1], c)
            ring = np.clip(1 - np.abs(dd - 0.85) / 0.18, 0, 1) * a
            rim[by0:by1, bx0:bx1] = np.maximum(rim[by0:by1, bx0:bx1], ring)
            g = np.clip(1 - np.hypot(px + 0.35 * r, py + 0.4 * r * el) / max(0.32 * r, 1.3), 0, 1) * a * d["hl"]
            spec[by0:by1, bx0:bx1] = np.maximum(spec[by0:by1, bx0:bx1], g)
            cres = np.clip(1 - np.abs(dd - 0.72) / 0.25, 0, 1) * np.clip(py / (r * el), 0, 1) * a
            lit[by0:by1, bx0:bx1] = np.maximum(lit[by0:by1, bx0:bx1], cres)
        m = self.mask[y0:y1, x0:x1]
        cov *= m
        trail = cv2.GaussianBlur(trail, (0, 0), 0.6) * m
        lens = cv2.remap(blur, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        k3 = (cov * self.intensity)[..., None]
        out_r = reg * (1 - k3) + (lens * (1 - 0.25 * rim[..., None])) * k3  # dark edge like real drops
        tr = (trail * self.intensity)[..., None]
        out_r = out_r * (1 - 0.5 * tr) + blur * (0.5 * tr) + 0.025 * tr  # a wet line: clearer, faintly bright
        out_r = out_r + (spec * m * self.hl * self.intensity)[..., None]
        lum = lens.mean(axis=2, keepdims=True)
        out_r = out_r + (lit * m * self.hl * self.intensity)[..., None] * (0.12 + 0.6 * lum)
        self.glint = (f % self.T, (np.maximum(np.maximum(rim, spec), lit) * m + 0.6 * trail).astype(np.float32))
        out = frame.copy()
        out[y0:y1, x0:x1] = out_r
        return out


def _publish_cache_file(tmp, out, tries: int = 5):
    """Move a finished cache file into place. Identical content is cached under the same name, so if another
    process (a parallel frame-preview) already wrote it, keep that one: on Windows a file another process has
    open or memory-mapped can't be replaced. Other PermissionErrors (antivirus, indexer) are retried briefly."""
    import os
    import time
    for i in range(tries):
        if out.exists():
            return
        try:
            os.replace(tmp, out)
            return
        except PermissionError:
            if i == tries - 1:
                if out.exists():
                    return
                raise
            time.sleep(0.2 * (i + 1))


class VideoOverlay(Effect):
    """Real footage (e.g. a fire clip) blended into a masked region of the artwork.

    The clip is decoded once at the project fps and scaled to *cover* the mask's bounding box (never
    stretched). It loops seamlessly in one of two ways:
    - crossfade (default): a loop period P that divides the master length T, with the clip's tail crossfaded
      into its head, so frame T wraps to frame 0 without a jump;
    - pingpong: forward, then backward, a whole number of round trips per loop (always seamless, no crossfade).
    params: _abs_path (set by the renderer), blend (screen|add|normal), opacity, suppress (0..1, dims
    the painted original under the clip), black_point (lifts the clip's dark background away),
    brightness, crossfade_s, rect [x0,y0,x1,y1] (normalized; default = mask bounding box),
    crop [x0,y0,x1,y1] (part of the source clip, applied first), trim [start_s, end_s], speed,
    loop_mode (crossfade|pingpong), fps_mode (repeat|blend: how a clip at another frame rate is converted)
    """

    PARAMS = {
        "path": {"type": "string", "set_by": "import", "description": "Workspace-relative clip path"},
        "asset_id": {"type": "integer", "set_by": "import"},
        "blend": {"type": "string", "enum": ["screen", "add", "normal"], "default": "screen"},
        "opacity": {"type": "number", "default": 1.0, "min": 0, "max": 1, "unit": "alpha"},
        "suppress": {"type": "number", "default": 0.5, "min": 0, "max": 1, "description": "Dims the painted original under the clip"},
        "black_point": {"type": "number", "default": 0.06, "min": 0, "max": 1, "description": "Lifts the clip's dark background away"},
        "brightness": {"type": "number", "default": 1.0, "min": 0, "max": 10},
        "crossfade_s": {"type": "number", "default": 1.0, "min": 0, "max": 30, "unit": "s",
                        "description": "Tail-to-head crossfade; 0 = clip already loops by itself"},
        "rect": {"type": "rect", "description": "[x0, y0, x1, y1] fractions of the frame; default: the mask's bounding box"},
        "crop": {"type": "rect", "min": 0, "max": 1,
                 "description": "[x0, y0, x1, y1] fractions of the SOURCE clip to use (applied before rect), e.g. to centre a flame"},
        "trim": {"type": "range", "min": 0, "unit": "s", "description": "[start_s, end_s]: use only this part of the clip"},
        "speed": {"type": "number", "default": 1.0, "min": 0.25, "max": 4,
                  "description": "Playback rate (0.8 = calmer, 20% slower)"},
        "loop_mode": {"type": "string", "enum": ["crossfade", "pingpong"], "default": "crossfade",
                      "description": "pingpong: forward then backward, a whole number of times per loop (always seamless)"},
        "fps_mode": {"type": "string", "enum": ["repeat", "blend"], "default": "repeat (blend for clips imported from now on)",
                     "description": "Clip at another frame rate (25 fps in a 30 fps render): blend neighbouring frames "
                                    "(smooth) or repeat frames (stutters)"},
    }
    NOT_SUPPORTED = ["colour grading of the clip", "motion-compensated frame interpolation (blend mixes neighbouring frames)"]
    NEEDS_MASK = True

    def setup(self):
        p, w, h = self.p, self.w, self.h
        if p.get("rect"):
            x0, y0, x1, y1 = p["rect"]
            x0, x1, y0, y1 = int(x0 * w), int(x1 * w), int(y0 * h), int(y1 * h)
        else:
            ys, xs = np.nonzero(self.mask > 0.05)
            if not len(xs):
                raise ValueError("video_overlay needs a mask (or a rect) to place the clip")
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        rw, rh = max(2, (x1 - x0) // 2 * 2), max(2, (y1 - y0) // 2 * 2)
        # A rect may reach past the frame edge: the clip keeps its full size (same framing), and only the part
        # inside the frame is drawn. self.box is the visible part, self.crop where that part sits in the clip.
        vx0, vy0, vx1, vy1 = max(0, x0), max(0, y0), min(w, x0 + rw), min(h, y0 + rh)
        if vx1 <= vx0 or vy1 <= vy0:
            raise ValueError("video_overlay: its rect lies entirely outside the frame")
        self.box = (vx0, vy0, vx1, vy1)
        self.crop = (vy0 - y0, vy1 - y0, vx0 - x0, vx1 - x0)
        self.pingpong = p.get("loop_mode", "crossfade") == "pingpong"
        # crossfade_s > 0: stitch the clip's tail into its head (for ordinary clips).
        # crossfade_s == 0: "native loop" mode for clips made to loop by themselves (e.g. a 60 s overlay
        # rendered with loop-periodic motion): the clip plays unaltered, one pass per loop period.
        X = 0 if self.pingpong else int(round(float(p.get("crossfade_s", 1.0)) * self.fps))
        max_s = self.T / self.fps + X / self.fps + 1  # decode up to one full loop (+ crossfade); disk-cached
        # Decoded frames live as uint8 in a disk cache (memory-mapped), never as one big float array:
        # RAM stays bounded no matter how long the clip or how large the mask box is.
        frames = self._decoded_frames(p["_abs_path"], rw, rh, max_s)
        L = len(frames)
        self.frames, self.X = frames, X
        if self.pingpong:
            if L < 4:
                raise ValueError(f"clip too short for pingpong ({L} frames)")
            # The decoder's last frame is cut short (it lies less than one frame step after the one before, e.g. a
            # frame-rate conversion or trim ending between source frames). Turning on it would hold the motion for a
            # moment, so the trip turns one frame earlier: ... f(n-2), f(n-1), f(n-2) ... with even steps.
            self.Lp = L - 1
            # Frame blending (ffmpeg's framerate filter) starts with two unblended source frames: the first step of
            # the clip is a whole source frame in one output frame, and frame 0 is sharper than its neighbours. The
            # trip would turn on exactly that step at every loop point, so it starts one frame later.
            self.first = 1 if p.get("fps_mode") == "blend" else 0
            self.Lp -= self.first
            self.reps, self.P = pingpong_reps(self.Lp, self.T), self.T
            # Nearly the clip's own speed (within 2 %): play whole clip frames. A stretch of a fraction of a percent
            # would blend neighbouring frames half-way through each trip and none at the loop point and turnaround,
            # so the grain is soft in between and sharp there, which reads as a jump (measured 2.1-2.3x).
            half = self.T / (2 * self.reps)
            self.whole = abs((self.Lp - 1) / half - 1) <= 0.02
            if self.whole and self.Lp - 1 >= half and half == int(half):
                self.Lp = int(half) + 1  # the clip is a few frames longer than the trip: leave its tail out
        else:
            if L < 2 * X + 2:
                raise ValueError(f"clip too short ({L} frames); need at least {2 * X + 2}")
            P = crossfade_period(L, X, self.T)
            if X == 0 and P != len(frames) and L < self.T:
                # A native loop must cover the whole loop period, or it would be cut at P and pop.
                raise ValueError(f"crossfade_s is 0 (native loop) but the clip has {L} frames and the loop needs "
                                 f"{self.T}; render the overlay at the full loop length or use a crossfade")
            self.P = P
        self.bp = float(p.get("black_point", 0.06))
        self.brightness = float(p.get("brightness", 1.0))
        self.m = self.mask[vy0:vy1, vx0:vx1][..., None]
        self.opacity = float(p.get("opacity", 1.0)) * self.intensity
        self.suppress = float(p.get("suppress", 0.5))
        self.blend = p.get("blend", "screen")

    def ffmpeg_args(self, path: str, rw: int, rh: int, max_s: float) -> tuple[list[str], str, str]:
        """(input args, filter chain) for decoding: trim -> crop -> speed -> frame rate -> cover-fit the rect.
        Without crop/trim/speed/fps_mode the chain is exactly the one used before these params existed."""
        return overlay_decode_args(self.p, path, self.fps, rw, rh, max_s)

    def _decoded_frames(self, path: str, rw: int, rh: int, max_s: float) -> np.ndarray:
        import hashlib
        import os
        import subprocess
        from pathlib import Path

        from app.config.settings import get_settings
        st = Path(path).stat()
        inp, vf, extra = self.ffmpeg_args(path, rw, rh, max_s)
        key = hashlib.sha256(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{self.fps}|{rw}|{rh}|{max_s:.2f}{extra}".encode()).hexdigest()[:24]
        cache = get_settings().workspace / "cache" / "overlays"
        cache.mkdir(parents=True, exist_ok=True)
        out = cache / f"{key}_{rw}x{rh}.u8"
        frame_bytes = rw * rh * 3
        if not out.exists():
            import time
            for old in cache.glob("*.part"):  # leftovers of cancelled jobs (best effort; may still be locked)
                try:
                    if time.time() - old.stat().st_mtime > 86400:
                        old.unlink()
                except OSError:
                    pass
            for old in cache.glob("*.u8"):  # best effort: drop cached clips unused for a week
                try:
                    if time.time() - old.stat().st_atime > 7 * 86400 and time.time() - old.stat().st_mtime > 7 * 86400:
                        old.unlink()
                except OSError:
                    pass
            cmd = [get_settings().ffmpeg, "-v", "error", *inp, "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
            import uuid
            # unique per writer: a cancelled job's leftover or a parallel frame-preview never shares this name
            tmp = out.with_name(out.name + f".{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                with open(tmp, "wb") as fh:
                    while True:  # stream ~30 frames at a time straight to disk
                        buf = proc.stdout.read(frame_bytes * 30)
                        if not buf:
                            break
                        fh.write(buf)
                err = proc.stderr.read().decode(errors="ignore")
                if proc.wait(timeout=600) != 0:
                    raise ValueError(f"cannot decode clip: {err[-300:]}")
                _publish_cache_file(tmp, out)
            finally:
                proc.kill()
                proc.wait()
                for s in (proc.stdout, proc.stderr):
                    s.close()  # release the pipe handles right away (a cancelled job must not hold anything)
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:  # Windows: still locked; it is cleaned up with the other stale .part files
                    pass
        n = out.stat().st_size // frame_bytes
        if n == 0:
            raise ValueError("cannot decode clip: no frames")
        return np.memmap(out, dtype=np.uint8, mode="r", shape=(n, rh, rw, 3))

    def _frame(self, i, step: int = 1) -> np.ndarray:
        return self.frames[i, ::step, ::step].astype(np.float32) / 255

    def _at(self, pos: float, step: int = 1) -> np.ndarray:
        """Clip frame at a fractional position: linear blend of the two neighbours."""
        i = int(np.floor(pos))
        a = pos - i
        if a < 1e-4 or i + 1 >= len(self.frames):
            return self._frame(min(i, len(self.frames) - 1), step)
        return self._frame(i, step) * np.float32(1 - a) + self._frame(i + 1, step) * np.float32(a)

    def source_pos(self, f: int) -> float:
        """Pingpong: position in the clip (frames, fractional) at loop frame f; periodic in T."""
        pos = pingpong_pos(f, self.T, self.reps, self.Lp)
        # whole frames: a trip a few frames longer than the clip shows that many frames twice, spread over the trip
        return self.first + (float(np.floor(pos + 0.5)) if self.whole else pos)

    def _loop_frame(self, i: int, step: int = 1) -> np.ndarray:
        """Frame i of the seamless loop, computed on demand with the same arithmetic as a precomputed loop.
        step > 1: every step-th pixel only (for measuring, e.g. the brightness a glow follows)."""
        if self.pingpong:
            x = self._at(self.source_pos(i), step)
        else:
            x = self.frames[i, ::step, ::step].astype(np.float32) / 255
            if 0 < self.X and i < self.X:
                a = ((np.arange(self.X) + 0.5) / self.X)[i:i + 1]  # 1-element float64 array: same math as the vectorized version
                x = (x * a + self.frames[self.P + i, ::step, ::step].astype(np.float32) / 255 * (1 - a)).astype(np.float32)
        return np.clip((x - self.bp) / (1 - self.bp), 0, 1) * self.brightness

    def luminance_curve(self) -> np.ndarray:
        """Mean brightness of the clip as drawn (inside its mask), per loop frame: what a glow can follow."""
        if getattr(self, "_lum", None) is None:
            k = 4
            cy0, cy1, cx0, cx1 = self.crop
            m = self.m[::k, ::k, 0]
            wsum = float(m.sum()) + 1e-6
            vals = np.empty(self.P, np.float32)  # periodic in P; P divides T
            for f in range(self.P):
                fr = self._loop_frame(f, k).mean(axis=2)[cy0 // k:, cx0 // k:]
                hh, ww = min(fr.shape[0], m.shape[0]), min(fr.shape[1], m.shape[1])
                vals[f] = float((fr[:hh, :ww] * m[:hh, :ww]).sum()) / wsum
            self._lum = np.resize(vals, self.T) if self.P != self.T else vals
        return self._lum

    def __call__(self, frame, f):
        x0, y0, x1, y1 = self.box
        cy0, cy1, cx0, cx1 = self.crop
        clip = self._loop_frame(f % self.P)[cy0:cy1, cx0:cx1] * self.opacity
        region = frame[y0:y1, x0:x1]
        base = region * (1 - self.suppress * self.m)
        if self.blend == "add":
            mixed = base + clip
        elif self.blend == "normal":
            mixed = base * (1 - self.opacity) + clip
        else:  # screen: black in the clip leaves the scene untouched
            mixed = 1 - (1 - base) * (1 - clip)
        out = frame.copy()
        out[y0:y1, x0:x1] = region * (1 - self.m) + mixed * self.m
        return out


def crossfade_period(L: int, X: int, T: int) -> int:
    """Loop period P (frames) of a crossfaded clip: the largest divisor of T with P + X <= L, so a whole number
    of clip cycles fits the loop and the seam at T is a normal crossfade step."""
    reps = int(np.ceil(T / max(1, L - X)))
    while T % reps:
        reps += 1
    return T // reps


def pingpong_reps(L: int, T: int) -> int:
    """Whole forward+backward trips per loop, as close as possible to the clip's own speed."""
    return max(1, int(round(T / (2 * (L - 1)))))


def pingpong_pos(f: int, T: int, reps: int, L: int) -> float:
    """Triangle wave over the clip: 0 -> L-1 -> 0, `reps` times per loop; exactly periodic in T."""
    u = (f * reps / T) % 1.0
    return (L - 1) * (1 - abs(1 - 2 * u))


def overlay_decode_args(p: dict, path: str, fps: int, rw: int, rh: int, max_s: float) -> tuple[list[str], str, str]:
    """(ffmpeg input args, -vf chain, cache-key suffix). Order: trim -> crop -> speed -> frame rate -> fit.
    A config without the newer params gives exactly the old arguments and cache key."""
    speed = float(p.get("speed", 1.0))
    trim = p.get("trim")
    inp = []
    if trim:  # input options (source time): start at trim[0], read at most until trim[1]
        a, b = float(trim[0]), float(trim[1])
        if b <= a:
            raise ValueError(f"video_overlay trim must be [start_s, end_s] with end > start (got {trim})")
        inp += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}"]
    inp += ["-i", path, "-t", f"{max_s:.2f}"]  # output time (after the speed change)
    vf = []
    if p.get("crop"):
        x0, y0, x1, y1 = (float(v) for v in p["crop"])
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"video_overlay crop must be [x0, y0, x1, y1] fractions of the clip, x0 < x1, y0 < y1 (got {p['crop']})")
        vf.append(f"crop=trunc(iw*{x1 - x0:.5f}/2)*2:trunc(ih*{y1 - y0:.5f}/2)*2:trunc(iw*{x0:.5f}):trunc(ih*{y0:.5f})")
    if speed != 1.0:
        vf.append(f"setpts=PTS/{speed:.5f}")
    vf.append(f"framerate=fps={fps}" if p.get("fps_mode") == "blend" else f"fps={fps}")
    vf.append(f"scale={rw}:{rh}:force_original_aspect_ratio=increase,crop={rw}:{rh}")
    extra = "".join(f"|{k}={p[k]}" for k in ("crop", "trim", "speed", "fps_mode") if p.get(k) not in (None, 1.0, "repeat"))
    return inp, ",".join(vf), extra


class Plume(Effect):
    """Chimney smoke / drink steam: a thin, semi-transparent wisp that is ALWAYS attached to its source.

    Model (screen space, computed only inside the plume's bounding box):
    - a centerline rising from the source and bending sideways with height (bend), with a gentle wave that
      travels upward (integer cycles per loop),
    - a soft Gaussian cross-section that widens with height,
    - continuous emission: density near the source never drops out (texture modulation fades in with height),
    - fade-out towards `height`, so it never reaches what's above,
    - tileable noise texture scrolling upward an integer number of tile heights per loop.
    Everything is periodic in the loop length, so frame T == frame 0 (seamless by construction).

    params (sizes are fractions of the frame; speeds fractions of frame height per second):
      source [x, y] (default: bottom-centre of the mask), height, width [base, top], bend, rise, opacity,
      color, turbulence, wiggle, wavelength (x height), wisps, fade_start (x height), clip_to_mask
    """
    DEFAULTS = {
        "smoke": {"height": 0.13, "width": [0.006, 0.03], "bend": 0.035, "rise": 0.02, "opacity": 0.32,
                  "color": "#B8C0CC", "turbulence": 0.65, "wiggle": 0.004, "wavelength": 0.5, "wisps": 1,
                  "fade_start": 0.45, "wiggle_period_s": 6.0},
        "steam": {"height": 0.05, "width": [0.005, 0.022], "bend": 0.0, "rise": 0.03, "opacity": 0.22,
                  "color": "#FFF1DE", "turbulence": 0.75, "wiggle": 0.006, "wavelength": 0.35, "wisps": 2,
                  "fade_start": 0.3, "wiggle_period_s": 3.0},
    }
    kind = "smoke"

    PARAMS = {
        "source": {"type": "point", "description": "[x, y] fractions of the frame; default: bottom-centre of the mask"},
        "height": {"type": "number", "default": "0.13 smoke, 0.05 steam", "min": 0, "max": 1, "unit": "frac_h"},
        "width": {"type": "range", "default": "[0.006, 0.03] smoke, [0.005, 0.022] steam", "min": 0, "unit": "frac",
                  "description": "[at the source, at the top], fractions of the frame width"},
        "bend": {"type": "number", "default": "0.035 smoke, 0 steam", "unit": "frac", "description": "Sideways bend (+ right)"},
        "rise": {"type": "number", "default": "0.02 smoke, 0.03 steam", "min": 0, "unit": "frac_h/s"},
        "opacity": {"type": "number", "default": "0.32 smoke, 0.22 steam", "min": 0, "max": 1, "unit": "alpha"},
        "color": {"type": "color", "default": "#B8C0CC smoke, #FFF1DE steam"},
        "turbulence": {"type": "number", "default": "0.65 smoke, 0.75 steam", "min": 0, "max": 5},
        "wiggle": {"type": "number", "default": "0.004 smoke, 0.006 steam", "min": 0, "unit": "frac"},
        "wiggle_period_s": {"type": "number", "default": "6 smoke, 3 steam", "min": 0.1, "unit": "s"},
        "wavelength": {"type": "number", "default": "0.5 smoke, 0.35 steam", "min": 0.01, "unit": "x height"},
        "wisps": {"type": "integer", "default": "1 smoke, 2 steam", "min": 1, "max": 20, "unit": "count"},
        "fade_start": {"type": "number", "default": "0.45 smoke, 0.3 steam", "min": 0, "max": 0.99, "unit": "x height"},
        "clip_to_mask": {"type": "boolean", "default": True},
    }
    NOT_SUPPORTED = ["wind gusts from the scene wind", "plumes casting light or shadow"]

    def setup(self):
        p = {**self.DEFAULTS[self.kind], **self.p}
        W, H, secs = self.w, self.h, self.T / self.fps
        full_mask = float(self.mask.min()) > 0.99
        if p.get("source"):
            sx, sy = p["source"][0] * W, p["source"][1] * H
        else:
            ys, xs = np.nonzero(self.mask > 0.05)
            if full_mask or not len(xs):
                raise ValueError(f"{self.kind} needs a 'source' point or a mask drawn just above the source")
            sx, sy = (xs.min() + xs.max()) / 2, float(ys.max())
        self.Hp = float(p["height"]) * H
        self.w0, self.w1 = float(p["width"][0]) * W, float(p["width"][1]) * W
        bend, wig = float(p["bend"]) * W, float(p["wiggle"]) * W
        margin = self.w1 * 2.2 + wig * 2 + self.w0 * 2
        x0 = int(max(0, np.floor(sx - margin + min(bend, 0))))
        x1 = int(min(W, np.ceil(sx + margin + max(bend, 0))))
        y0 = int(max(0, np.floor(sy - self.Hp * 1.05)))
        y1 = int(min(H, np.ceil(sy + self.w0 * 2 + 2)))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"{self.kind} source is outside the frame")
        self.roi = (x0, y0, x1, y1)
        X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        d = sy - Y  # height above the source (px)
        dn = np.clip(d / self.Hp, 0, 1)
        self.X, self.d, self.dn = X, d, dn
        self.width = self.w0 + (self.w1 - self.w0) * dn ** 0.8
        start = np.clip((d + self.w0 * 0.5) / (self.w0 * 0.8 + 1e-6), 0, 1)  # soft bottom just below the cap
        fade = 1 - np.clip((dn - p["fade_start"]) / (1 - p["fade_start"]), 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        self.env = start * fade * np.sqrt(self.w0 / self.width)  # thins out as it widens
        self.turb = float(p["turbulence"]) * np.clip(dn / 0.25, 0, 1)  # no gaps right at the source
        self.color = hex2bgr(p["color"])
        self.opacity = float(p["opacity"]) * self.intensity
        self.m = None if full_mask or not p.get("clip_to_mask", True) else self.mask[y0:y1, x0:x1]
        # wisps: each with its own offset, texture, wave phase and integer cycle counts per loop
        self.wisps = []
        th, tw = 256, 128
        sv = th / max(self.Hp * 0.8, 1.0)  # texture px per plume px vertically
        for i in range(int(p["wisps"])):
            rng = np.random.default_rng(self.rng.integers(1 << 31))
            tex = tileable_noise(th, tw, 5.0, rng, octaves=3)
            rise_px_s = float(p["rise"]) * H * (1 + 0.15 * i)
            k = max(1, int(round(rise_px_s * sv * secs / th)))  # integer texture wraps per loop
            m1 = max(1, int(round(secs / (float(p["wiggle_period_s"]) * (1 + 0.3 * i)))))  # integer wave cycles
            off = (i - (int(p["wisps"]) - 1) / 2) * self.w0 * 0.9
            self.wisps.append({"tex": tex, "k": k, "m1": m1, "sv": sv, "th": th, "tw": tw, "off": off,
                               "ph": float(rng.uniform(0, TAU)), "lam": float(p["wavelength"]) * self.Hp * (1 + 0.2 * i),
                               "xc": sx + off + bend * dn ** 1.6, "wig": wig})

    def density(self, f: int) -> np.ndarray:
        t = (f % self.T) / self.T
        dens = np.zeros_like(self.X)
        for wp in self.wisps:
            wave = np.sin(TAU * wp["m1"] * t - TAU * self.d / wp["lam"] + wp["ph"])
            xc = wp["xc"] + wp["wig"] * self.dn ** 1.2 * wave
            u = (self.X - xc) / self.width
            profile = np.exp(-0.5 * (u / 0.45) ** 2)
            tu = (u * wp["tw"] * 0.25 + wp["tw"] / 2).astype(np.float32)
            tv = (self.d * wp["sv"] - wp["k"] * wp["th"] * t).astype(np.float32)
            tex = cv2.remap(wp["tex"], tu, tv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            detail = np.clip((tex - 0.3) / 0.5, 0, 1)
            dens = np.maximum(dens, profile * (1 - self.turb + self.turb * detail))
        a = np.clip(dens * self.env * self.opacity, 0, 1)
        return a if self.m is None else a * self.m

    def __call__(self, frame, f):
        x0, y0, x1, y1 = self.roi
        a = self.density(f)[..., None]
        out = frame.copy()
        out[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1 - a) + self.color * a
        return out


class WindowLights(Effect):
    """Distant house windows that light up one by one: each separate shape in the mask (one polygon per
    window) gets its own random, staggered schedule of soft glows. Slow rise, hold, slower fade; events are
    spread over the loop with jitter so windows are never all lit at once and there is no regular rhythm.
    Time wraps around the loop, so the effect is seamless.

    params: rise_s (3), fade_s (4), hold_s [min, max] (2-10), events [min, max] per window per loop (1-2),
            amount (brightness boost, 0.35), color (warm), min_area_px (ignore specks)
    """

    PARAMS = {
        "rise_s": {"type": "number", "default": 3.0, "min": 0.01, "unit": "s"},
        "fade_s": {"type": "number", "default": 4.0, "min": 0.01, "unit": "s"},
        "hold_s": {"type": "range", "default": [2.0, 10.0], "min": 0, "unit": "s"},
        "events": {"type": "range", "default": [1, 2], "min": 0, "unit": "count", "integer": True,
                   "description": "Lit periods per window per loop [min, max]"},
        "amount": {"type": "number", "default": 0.35, "min": 0, "max": 5, "description": "Brightness boost"},
        "color": {"type": "color", "default": "#FFC27A"},
        "min_area_px": {"type": "integer", "default": 12, "min": 0, "unit": "px", "description": "Ignore smaller specks in the mask"},
    }
    NOT_SUPPORTED = ["flicker (TV light)", "windows switching off for good"]
    NEEDS_MASK = True

    def setup(self):
        p = self.p
        secs = self.T / self.fps
        n_lab, labels = cv2.connectedComponents((self.mask > 0.05).astype(np.uint8))
        areas = np.bincount(labels.ravel(), minlength=n_lab)
        keep = [i for i in range(1, n_lab) if areas[i] >= int(p.get("min_area_px", 12))]
        if not keep:
            raise ValueError("window_lights needs a mask with one small polygon per window")
        remap = np.zeros(n_lab, np.int32)
        for k, i in enumerate(keep, start=1):
            remap[i] = k
        self.labels = remap[labels]
        self.n = len(keep)
        rise, fade = float(p.get("rise_s", 3.0)), float(p.get("fade_s", 4.0))
        hmin, hmax = p.get("hold_s", [2.0, 10.0])
        emin, emax = p.get("events", [1, 2])
        # schedule: all events of all windows spread over the loop (stratified + jitter), then shuffled over windows
        counts = self.rng.integers(int(emin), int(emax) + 1, self.n)
        total = int(counts.sum())
        slots = (np.arange(total) + self.rng.uniform(0.15, 0.85, total)) / total * secs
        self.rng.shuffle(slots)
        self.events = []  # per window: list of (start, hold)
        k = 0
        for c in counts:
            self.events.append([(float(slots[k + j]), float(self.rng.uniform(hmin, hmax))) for j in range(c)])
            k += c
        self.rise, self.fade, self.secs = rise, fade, secs
        self.amount = float(p.get("amount", 0.35)) * self.intensity
        self.color = hex2bgr(p.get("color", "#FFC27A"))
        ys, xs = np.nonzero(self.labels)
        self.box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        x0, y0, x1, y1 = self.box
        self.lab_roi = self.labels[y0:y1, x0:x1]
        self.m_roi = self.mask[y0:y1, x0:x1]

    def _pulse(self, t: float, start: float, hold: float) -> float:
        dt = (t - start) % self.secs  # circular time since the event started: seamless over the loop
        if dt < self.rise:
            x = dt / self.rise
            return x * x * (3 - 2 * x)
        dt -= self.rise
        if dt < hold:
            return 1.0
        dt -= hold
        if dt < self.fade:
            x = 1 - dt / self.fade
            return x * x * (3 - 2 * x)
        return 0.0

    def levels(self, f: int) -> np.ndarray:
        t = (f % self.T) / self.fps
        return np.array([min(1.0, sum(self._pulse(t, s, h) for s, h in ev)) for ev in self.events], np.float32)

    def __call__(self, frame, f):
        lv = np.concatenate([[0.0], self.levels(f)]).astype(np.float32)
        x0, y0, x1, y1 = self.box
        a = (lv[self.lab_roi] * self.m_roi * self.amount)[..., None]
        out = frame.copy()
        reg = frame[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = reg * (1 + a) + self.color * a * 0.5
        return out


class Smoke(Plume):
    kind = "smoke"


class Steam(Plume):
    kind = "steam"


class Sway(Effect):
    """Trees, bushes and plants bending in the wind, as one piece around a pivot (the trunk base).

    Unlike shimmer (a noise field where neighbouring spots move in different directions), the whole crown gets
    ONE coherent displacement, growing with the distance from the pivot (power curve), so the trunk stays still
    and the tips move most. A small, faster flutter adds twig motion. With scene wind (data.scene.wind) the sway
    leans downwind, its size follows the wind strength and it pulses with the shared gust signal, the same one
    wind audio layers use (gust_source: "scene"). Every signal has whole cycles per loop: frame T == frame 0.
    params: pivot [x, y] (fractions of the frame), axis [dx, dy] up the trunk (default [0, -1]),
            amplitude (tip displacement, default 2.5 px @1920), flutter (default 0.5 px @1920),
            period_s (main sway, ~4.5), flutter_period_s (~1.0), curve (1.5), edge_soft (mask-edge falloff),
            wind ("scene" | "none"), units ("frac": lengths as fractions of the frame width)
    """
    TYPE = "sway"

    PARAMS = {
        "pivot": {"type": "point", "default": [0.5, 1.0], "description": "Trunk base [x, y], fractions of the frame"},
        "axis": {"type": "point", "default": [0, -1], "description": "Direction up the trunk [dx, dy]", "bounded": False},
        "amplitude": {"type": "number", "default": 2.5, "min": 0, "unit": "length", "description": "Tip displacement"},
        "flutter": {"type": "number", "default": 0.5, "min": 0, "unit": "length", "description": "Small, faster twig motion"},
        "period_s": {"type": "number", "default": 4.5, "min": 0.1, "unit": "s"},
        "flutter_period_s": {"type": "number", "default": 1.0, "min": 0.05, "unit": "s"},
        "curve": {"type": "number", "default": 1.5, "min": 0.1, "max": 10, "description": "How fast motion grows from pivot to tips"},
        "edge_soft": {"type": "number", "default": 3.0, "min": 0, "unit": "length", "description": "Mask-edge falloff"},
        "wind": {"type": "string", "enum": ["scene", "none"], "default": "scene"},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width"},
    }
    NOT_SUPPORTED = ["several pivots in one effect (use one sway per tree)", "leaves falling off"]
    NEEDS_MASK = True

    def setup(self):
        from app.media.wind import WIND_REF, gust_for, scene_wind
        p, w, h = self.p, self.w, self.h
        self.phs = self.rng.uniform(0, TAU, 2)  # time phases first: same timing at every resolution
        px, py = p.get("pivot", [0.5, 1.0])
        self.pivot = np.array([float(px) * w, float(py) * h])
        ax = np.asarray(p.get("axis", [0.0, -1.0]), float)
        self.axis = ax / max(np.hypot(*ax), 1e-9)
        self.perp = np.array([-self.axis[1], self.axis[0]])  # bend direction; for an upright tree: +x
        if self.perp[0] < 0 or (self.perp[0] == 0 and self.perp[1] < 0):
            self.perp = -self.perp
        self.amp, self.flut = self.length("amplitude"), self.length("flutter")
        # soft falloff at the mask edge: nothing at or outside the edge moves
        soft = max(0.5, self.length("edge_soft"))
        m = self.mask.astype(np.float32)
        inner = cv2.GaussianBlur((m > 0.5).astype(np.float32), (0, 0), soft)
        m_soft = m * np.clip((inner - 0.5) * 2, 0, 1)
        ys, xs = np.nonzero(m_soft > 1e-3)
        if not len(xs):
            self.roi = None
            return
        pad = int(np.ceil(self.amp * 2.5 + self.flut * 2 + 4))
        x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
        y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
        self.roi = (x0, y0, x1, y1)
        gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        self.gx, self.gy = gx, gy
        along = (gx - self.pivot[0]) * self.axis[0] + (gy - self.pivot[1]) * self.axis[1]
        mr = m_soft[y0:y1, x0:x1]
        L = float(along[mr > 0.05].max(initial=1.0))
        self.reach = max(L, 1.0)
        rel = np.clip(along / self.reach, 0, 1)
        self.w_main = (rel ** float(p.get("curve", 1.5)) * mr).astype(np.float32)
        self.w_flut = (rel ** 0.75 * mr).astype(np.float32)
        fh, fw = max(4, (y1 - y0) // 8), max(4, (x1 - x0) // 8)
        self.ph1 = cv2.resize(tileable_noise(fh, fw, 3, self.rng, 2), (x1 - x0, y1 - y0)).astype(np.float32) * TAU * 2
        self.ph2 = cv2.resize(tileable_noise(fh, fw, 3, self.rng, 2), (x1 - x0, y1 - y0)).astype(np.float32) * TAU * 2
        # time signals, all with whole cycles per loop
        loop_s = self.T / self.fps
        cyc = lambda period: max(1, int(round(loop_s / max(period, 1e-3))))
        per = float(p.get("period_s", 4.5))
        self.k1, self.k1b = cyc(per), cyc(per * 1.7)
        self.kf1, self.kf2 = cyc(float(p.get("flutter_period_s", 1.0))), cyc(float(p.get("flutter_period_s", 1.0)) * 1.3)
        scene = (p.get("_scene") or {}) if p.get("wind", "scene") == "scene" else {}
        wind = scene_wind(scene)
        self.gust = gust_for(scene, loop_s) if wind else None
        self.lean = float(np.dot(wind["direction"], self.perp)) if wind else 0.0  # + = wind blows to +perp
        self.force = float(np.clip(wind["strength"] / WIND_REF, 0.3, 2.0)) if wind else 1.0
        t = np.arange(self.T) / self.fps
        self.D = self._main(t)
        self.D = self.D / max(float(np.abs(self.D).max()), 1e-9)  # tips peak at exactly `amplitude` (x force)

    def _swing(self, t):
        ph = TAU * np.asarray(t) / (self.T / self.fps)
        return 0.75 * np.sin(self.k1 * ph + self.phs[0]) + 0.25 * np.sin(self.k1b * ph + self.phs[1])

    def gust_at(self, t):
        return self.gust(t) if self.gust is not None else np.zeros_like(np.asarray(t, float))

    def _main(self, t):
        """Coherent bend over time (before normalisation): sign + = towards +perp."""
        s = self._swing(t)
        if self.gust is None or abs(self.lean) < 1e-6:
            return s
        g = self.gust_at(t)
        side = np.sign(self.lean)
        return side * abs(self.lean) * (0.1 + 0.6 * g) + 0.5 * s * (0.7 + 0.6 * g)

    def bend(self, f):
        """Tip displacement (px of this frame) along the bend direction at frame f; same for the whole crown."""
        return float(self.D[f % self.T]) * self.amp * self.force

    def displacement(self, f):
        """(dx, dy) fields over the ROI in px of this frame, mask falloff included."""
        f = f % self.T
        t = f / self.fps
        ph = TAU * f / self.T
        main = self.bend(f) * self.w_main
        g = float(self.gust_at(t)) if self.gust is not None else 0.0
        fl = self.flut * self.force * (0.7 + 0.6 * g) * self.w_flut
        fx = fl * np.sin(self.kf1 * ph + self.ph1)
        fy = 0.5 * fl * np.cos(self.kf2 * ph + self.ph2)
        dx = main * self.perp[0] + fx
        dy = main * self.perp[1] + fy
        return dx, dy

    def __call__(self, frame, f):
        if self.roi is None:
            return frame
        x0, y0, x1, y1 = self.roi
        dx, dy = self.displacement(f)
        k = self.intensity
        crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
        mx = (self.gx - x0 - dx * k).astype(np.float32)
        my = (self.gy - y0 - dy * k).astype(np.float32)
        out = frame.copy()
        out[y0:y1, x0:x1] = cv2.remap(crop, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return out


def load_strip(path: str, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Read an RGBA strip and scale it to `height` rows, wrap-aware (the left edge continues the right edge).
    Returns (premultiplied BGR float32 (Hs, Ws, 3), alpha float32 (Hs, Ws))."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"pan layer strip not readable: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
    sh, sw = img.shape[:2]
    hs = max(2, int(height))
    ws = max(2, int(round(sw * hs / sh)))
    a = img[..., 3:4]
    prem = np.concatenate([img[..., :3] * a, a], axis=2)  # premultiplied: no dark fringes when scaling
    tiled = np.concatenate([prem, prem, prem], axis=1)  # resize three copies, keep the middle: seamless wrap
    interp = cv2.INTER_AREA if hs < sh else cv2.INTER_CUBIC
    big = cv2.resize(tiled, (3 * ws, hs), interpolation=interp)[:, ws:2 * ws]
    return np.ascontiguousarray(big[..., :3]), np.ascontiguousarray(np.clip(big[..., 3], 0, 1))


class PanLayer(Effect):
    """A horizontally seamless RGBA strip (e.g. a far valley, mountains, a passing landscape) that slides
    behind a mask such as a window: parallax for window views.

    Speed is derived, never free: in one loop the strip travels exactly tiles_per_loop x its rendered width,
    so the picture at the end of the loop equals the start (seamless by construction). The strip wraps around
    horizontally and is sampled with sub-pixel (cubic) interpolation, so slow layers glide instead of stepping
    1 px at a time. Drawn right after the base image (lower z first), below every other effect.

    params: path (workspace-relative RGBA PNG, set by the import), tiles_per_loop (int >= 1, default 1),
            direction (+1 = moves right on screen, -1 = left), y_offset (top of the strip, fraction of the
            frame height), scale (strip height, fraction of the frame height), opacity (0..1), z (order among
            pan layers). Effects with "attach_to": <this id> are drawn on the strip and move with it.
    """
    TYPE = "pan_layer"

    PARAMS = {
        "path": {"type": "string", "set_by": "import", "description": "Workspace-relative RGBA strip"},
        "asset_id": {"type": "integer", "set_by": "import"},
        "strip_aspect": {"type": "number", "set_by": "import", "min": 0, "description": "Strip width / height, for the editor's speed readout"},
        "tiles_per_loop": {"type": "integer", "default": 1, "min": 1, "max": 1000,
                           "description": "Travel per loop = tiles x rendered strip width (speed is derived, not set)"},
        "direction": {"type": "integer", "enum": [1, -1], "default": -1, "description": "+1 moves right, -1 moves left"},
        "y_offset": {"type": "number", "default": 0.0, "min": -2, "max": 2, "unit": "frac_h", "description": "Top of the strip"},
        "scale": {"type": "number", "default": 0.5, "min": 0.001, "max": 10, "unit": "frac_h", "description": "Strip height"},
        "opacity": {"type": "number", "default": 1.0, "min": 0, "max": 1, "unit": "alpha"},
        "z": {"type": "number", "default": 0, "description": "Order among pan layers: lower z is drawn first (further away)"},
    }
    NOT_SUPPORTED = ["vertical motion", "speed set directly (it is derived from tiles and strip width)",
                     "non-integer tiles per loop", "colour tint or haze on the strip"]
    NEEDS_MASK = True

    def setup(self):
        p, w, h = self.p, self.w, self.h
        tiles = p.get("tiles_per_loop", 1)
        if int(tiles) != tiles or int(tiles) < 1:
            raise ValueError(f"pan_layer: tiles_per_loop must be a whole number >= 1 (got {tiles}); "
                             "a fraction would make the loop jump")
        d = p.get("direction", -1)
        if d not in (1, -1):
            raise ValueError(f"pan_layer: direction must be +1 (moves right) or -1 (moves left), got {d}")
        self.tiles, self.dir = int(tiles), int(d)
        self.opacity = float(p.get("opacity", 1.0)) * self.intensity
        self.y0 = int(round(float(p.get("y_offset", 0.0)) * h))
        self.prem, self.alpha = load_strip(p["_abs_path"], round(float(p.get("scale", 0.5)) * h))
        self.hs, self.ws = self.alpha.shape
        self.children = []  # effects attached to this layer, set by the renderer (strip coordinates)
        # where the layer can show: mask bounding box ∩ strip rows
        ys, xs = np.nonzero(self.mask > 0.02)
        r0, r1 = max(0, self.y0), min(h, self.y0 + self.hs)
        if not len(xs) or r1 <= r0:
            self.roi = None
            return
        y0m, y1m = max(int(ys.min()), r0), min(int(ys.max()) + 1, r1)
        if y1m <= y0m:
            self.roi = None
            return
        self.roi = (int(xs.min()), y0m, int(xs.max()) + 1, y1m)

    # px per loop at this resolution, and the same expressed in px/s on a 1920-wide frame
    def travel_px(self) -> float:
        return float(self.tiles * self.ws)

    def speed_1920(self) -> float:
        return self.dir * self.travel_px() * REFERENCE_WIDTH / self.w / (self.T / self.fps)

    def offset(self, f: int) -> float:
        """Screen shift (px, float) of the strip at frame f; exactly 0 modulo the strip width at f = T."""
        return self.dir * self.travel_px() * ((f % self.T) / self.T)

    def strip_at(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """The strip at frame f with attached effects applied (premultiplied BGR, alpha)."""
        if not self.children:
            return self.prem, self.alpha
        a = self.alpha[..., None]
        rgb = np.where(a > 1e-4, self.prem / np.maximum(a, 1e-4), 0.0).astype(np.float32)
        for c in self.children:
            rgb = c(rgb, f)
        return (rgb * a).astype(np.float32), self.alpha

    def band(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """Premultiplied BGR and alpha of the strip as placed on screen at frame f, over the roi."""
        x0, y0, x1, y1 = self.roi
        prem, alpha = self.strip_at(f)
        rgba = np.concatenate([prem, alpha[..., None]], axis=2)
        xs = (np.arange(x0, x1, dtype=np.float64) - self.offset(f)) % self.ws
        map_x = np.broadcast_to(xs.astype(np.float32), (y1 - y0, x1 - x0))
        map_y = np.broadcast_to(np.arange(y0 - self.y0, y1 - self.y0, dtype=np.float32)[:, None], (y1 - y0, x1 - x0))
        # BORDER_WRAP closes the strip into a ring; rows are integer, so the vertical wrap gets weight 0
        out = cv2.remap(rgba, np.ascontiguousarray(map_x), np.ascontiguousarray(map_y), cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_WRAP)
        a = np.clip(out[..., 3], 0, 1)
        return np.clip(out[..., :3], 0, a[..., None]), a  # cubic overshoot must not exceed the alpha

    def __call__(self, frame, f):
        if self.roi is None:
            return frame
        x0, y0, x1, y1 = self.roi
        prem, a = self.band(f)
        k = (self.mask[y0:y1, x0:x1] * self.opacity)
        out = frame.copy()
        reg = frame[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = reg * (1 - (a * k)[..., None]) + prem * k[..., None]
        return out


class GlassReflection(Effect):
    """A faint, soft mirror image of the room on window glass: the base image flipped horizontally, blurred,
    and screen-blended into the mask. Static (it reflects the room, so it does not move with pan layers) and
    always drawn on top of every other effect, so it lies over the landscape, snow and rain behind the glass.

    params: radius (blur, gaussian sigma as a fraction of the frame width, default 0.025 = 48 px @1920),
            opacity (0.10), tint (optional colour, e.g. "#FFB070" for a warm room), tint_amount (0.35)
    """
    TYPE = "glass_reflection"
    STATIC = True  # QA: does not change over time, so it does not hide motion elsewhere

    PARAMS = {
        "radius": {"type": "number", "default": 0.025, "min": 0, "max": 0.5, "unit": "frac",
                   "description": "Blur (gaussian sigma), fraction of the frame width"},
        "opacity": {"type": "number", "default": 0.10, "min": 0, "max": 1, "unit": "alpha"},
        "tint": {"type": "color", "description": "Optional colour, e.g. #FFB070 for a warm room"},
        "tint_amount": {"type": "number", "default": 0.35, "min": 0, "max": 1},
    }
    NOT_SUPPORTED = ["a ghost layer of the room other than the flipped base image", "per-region opacity",
                     "moving with pan layers (it is static by design)", "blend modes other than screen"]
    NEEDS_MASK = True

    def setup(self):
        p, w, h = self.p, self.w, self.h
        sigma = float(p.get("radius", 0.025)) * self.frame_w
        src = np.ascontiguousarray(self.base[:, ::-1]).astype(np.float32)
        # blur at reduced size (sigma ~8 px there): same look, a fraction of the cost of a 50-100 px kernel
        f = max(1.0, sigma / 8.0)
        small = cv2.resize(src, (max(2, int(round(w / f))), max(2, int(round(h / f)))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / f) if sigma > 0 else small
        src = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        if p.get("tint"):
            t = float(p.get("tint_amount", 0.35))
            src = src * ((1 - t) + t * hex2bgr(p["tint"]))
        k = (self.mask * float(p.get("opacity", 0.10)) * self.intensity)[..., None]
        self.contrib = np.clip(src, 0, 1) * k  # cached once: the effect is static
        ys, xs = np.nonzero(self.mask > 0.01)
        self.roi = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None

    def __call__(self, frame, f):
        if self.roi is None:
            return frame
        x0, y0, x1, y1 = self.roi
        out = frame.copy()
        reg, c = frame[y0:y1, x0:x1], self.contrib[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = reg + c - reg * c  # screen: 1 - (1 - frame)(1 - reflection)
        return out


class SurfaceReflection(Effect):
    """Moving light mirrored on a shiny surface (polished floor, table top, wet street). The mask is the surface.
    Whatever the other effects add to the picture above it (the fire's flicker, flames, a lightning flash in the
    window) is mirrored downwards about the surface's far edge, blurred, stretched and added inside the mask.
    The painted picture itself is not mirrored unless `image` > 0, so the surface only gets the light that moves.
    Drawn after the lightning, so a flash is mirrored too."""
    TYPE = "surface_reflection"

    PARAMS = {
        "strength": {"type": "number", "default": 0.5, "min": 0, "max": 2, "description": "How shiny the surface is (wood 0.2-0.4, wet stone 0.6-1)"},
        "blur": {"type": "number", "default": 0.006, "min": 0, "max": 0.1, "unit": "frac",
                 "description": "Softness of the mirror image, fraction of the frame width (rough surface: more)"},
        "stretch": {"type": "number", "default": 3.0, "min": 1, "max": 12, "description": "Reflections are drawn out towards the viewer by this factor"},
        "fade": {"type": "number", "default": 0.5, "min": 0, "max": 1, "description": "How much weaker the reflection gets towards the viewer"},
        "image": {"type": "number", "default": 0.0, "min": 0, "max": 1,
                  "description": "Also mirror the painted picture itself (a polished look); 0 = only the moving light"},
        "mirror_y": {"type": "number", "min": 0, "max": 1,
                     "description": "Height of the mirror line as a fraction of the frame height; default: the far (upper) edge of the mask"},
    }
    NOT_SUPPORTED = ["ripples", "mirroring sideways (walls, windows: use glass_reflection)", "reflections of things beside the surface"]
    NEEDS_MASK = True

    def setup(self):
        p, w, h, m = self.p, self.w, self.h, self.mask
        self.roi = None
        cols = np.nonzero((m > 0.3).any(axis=0))[0]
        ys, xs = np.nonzero(m > 0.01)
        if not len(cols) or not len(xs):
            return
        top = np.argmax(m > 0.3, axis=0).astype(np.float32)  # the far edge of the surface, per column
        top = np.interp(np.arange(w), cols, top[cols]).astype(np.float32)
        top = cv2.GaussianBlur(top[None, :], (0, 0), max(1.0, 0.01 * self.frame_w), borderType=cv2.BORDER_REPLICATE)[0]
        if p.get("mirror_y") is not None:
            top[:] = float(p["mirror_y"]) * h
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        sigma = max(0.5, float(p.get("blur", 0.006)) * self.frame_w)
        s = float(np.clip(sigma / 3.0, 1.0, 4.0))  # it is blurred anyway: work at reduced size
        gw, gh = max(2, int(round((x1 - x0) / s))), max(2, int(round((y1 - y0) / s)))
        gx = x0 + (np.arange(gw) + 0.5) * (x1 - x0) / gw - 0.5
        gy = y0 + (np.arange(gh) + 0.5) * (y1 - y0) / gh - 0.5
        line = np.interp(gx, np.arange(w), top)
        srcy = 2 * line[None, :] - gy[:, None]  # the row above the mirror line that shows at each surface pixel
        sy0, sy1 = int(max(0, np.floor(srcy.min()))), int(min(h, np.ceil(float(top[x0:x1].max())) + 1))
        if sy1 - sy0 < 2:
            return
        self.src_rows, self.small = (sy0, sy1), (gw, max(2, int(round((sy1 - sy0) / s))))
        self.mapx = np.ascontiguousarray(np.broadcast_to(np.arange(gw, dtype=np.float32)[None, :], (gh, gw)))
        mapy = (srcy - sy0 + 0.5) * self.small[1] / (sy1 - sy0) - 0.5
        self.mapy = np.where(srcy < 0, -10.0, mapy).astype(np.float32)
        d = (gy[:, None] - line[None, :]) / max(1.0, y1 - float(top[x0:x1].min()))
        self.fade = (np.clip(1 - float(p.get("fade", 0.5)) * np.clip(d, 0, 1), 0, 1) * (d >= 0)).astype(np.float32)[..., None]
        self.sig = (sigma / s, sigma * float(p.get("stretch", 3.0)) / s)
        self.weight = (m[y0:y1, x0:x1] * float(p.get("strength", 0.5)) * self.intensity).astype(np.float32)[..., None]
        img = float(p.get("image", 0.0) or 0)
        self.still = cv2.resize(self.base[sy0:sy1, x0:x1], self.small, interpolation=cv2.INTER_AREA) * img if img > 0 else None
        self.roi = (x0, y0, x1, y1)

    def __call__(self, frame, f):
        if self.roi is None:
            return frame
        x0, y0, x1, y1 = self.roi
        sy0, sy1 = self.src_rows
        src = np.maximum(frame[sy0:sy1, x0:x1] - self.base[sy0:sy1, x0:x1], 0)  # the light the effects added
        small = cv2.resize(src, self.small, interpolation=cv2.INTER_AREA)
        if self.still is not None:
            small = small + self.still
        refl = cv2.remap(small, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if not refl.any():
            return frame
        refl = cv2.GaussianBlur(refl, (0, 0), sigmaX=self.sig[0], sigmaY=self.sig[1]) * self.fade
        out = frame.copy()
        out[y0:y1, x0:x1] += cv2.resize(refl, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) * self.weight
        return out


class LightRays(Effect):
    """Soft shafts of light falling into the room from a window (moonlight, daylight, a street lamp): the mask
    is the window, the light leaves it in `angle` direction and fades over `length`. The shafts breathe slowly
    and are streaked, like light through dusty air. Dust with "lit_by": "<the same window mask>" pairs well.

    params: angle (degrees; 0 = to the right, 90 = straight down, 135 = down and to the left), length (fraction
            of the frame width), strength, color, spread (how much the shafts widen), streaks (0-1), breathe (0-1)
    """
    TYPE = "light_rays"

    PARAMS = {
        "angle": {"type": "number", "default": 60, "min": -180, "max": 180,
                  "description": "Direction the light travels, degrees: 0 = right, 90 = down, 180 = left"},
        "length": {"type": "number", "default": 0.35, "min": 0.02, "max": 1.5, "unit": "frac"},
        "strength": {"type": "number", "default": 0.12, "min": 0, "max": 1},
        "color": {"type": "color", "default": "#C9D8FF (moonlight); try #FFE2B0 for sun"},
        "spread": {"type": "number", "default": 0.25, "min": 0, "max": 1, "description": "How much the shafts widen and soften"},
        "streaks": {"type": "number", "default": 0.5, "min": 0, "max": 1, "description": "Bright and dim bands inside the light"},
        "breathe": {"type": "number", "default": 0.15, "min": 0, "max": 1, "description": "Slow brightness change over the loop"},
        "link": {"type": "string", "description": "Scene event schedule (e.g. \"lightning\"): the light rises for a moment "
                                                  "at every flash of that schedule. Omitted: no reaction"},
        "flash": {"type": "number", "default": 0.8, "min": 0, "max": 4,
                  "description": "With link: strength of the reaction (0.8 = 1.8 times the normal light at the peak). "
                                 "Keep it soft: it counts in the brightness pumping check"},
        "flash_fade_s": {"type": "number", "default": 1.0, "min": 0.05, "max": 5, "unit": "s",
                         "description": "With link: how slowly the extra light fades after the flash"},
    }
    NOT_SUPPORTED = ["shadows of objects inside the light", "rays that move across the room"]
    NEEDS_MASK = True

    def setup(self):
        p, w, h = self.p, self.w, self.h
        ds = max(1, int(round(self.frame_w / 480)))  # the light is soft: built small, scaled up once
        sw, sh = max(8, w // ds), max(8, h // ds)
        src = cv2.resize(self.mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        ang = np.deg2rad(float(p.get("angle", 60)))
        dx, dy = float(np.cos(ang)), float(np.sin(ang))
        steps = max(4, int(float(p.get("length", 0.35)) * self.frame_w / ds))
        spread = float(p.get("spread", 0.25))
        # streaks: bands across the travel direction, fixed in the glass they come through
        ys, xs = np.mgrid[0:sh, 0:sw].astype(np.float32)
        across = (-dy * xs + dx * ys) / sw
        band = np.zeros_like(across)
        for k in range(1, 7):
            band += self.rng.uniform(0.4, 1.0) / k * np.sin(TAU * (k * 6.3 * across + self.rng.uniform()))
        band = np.clip(1 + float(p.get("streaks", 0.5)) * 1.6 * band / (np.abs(band).max() + 1e-6), 0.05, None)
        src = src * band
        acc = np.zeros((sh, sw), np.float32)
        for k in range(steps):
            fade = (1 - k / steps) ** 1.5
            M = np.float32([[1, 0, dx * k], [0, 1, dy * k]])
            acc += cv2.warpAffine(src, M, (sw, sh), flags=cv2.INTER_LINEAR) * fade
        acc *= 1 - np.clip(cv2.resize(self.mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA), 0, 1)  # the glass keeps its own look
        acc /= acc.max() + 1e-6
        soft = cv2.GaussianBlur(acc, (0, 0), 0.6 + spread * 0.02 * sw)
        self.area = cv2.resize(np.clip(soft, 0, 1), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        self.box = nonzero_box(self.area > 0.004)
        self.color = hex2bgr(p.get("color", "#C9D8FF"))
        secs = self.T / self.fps
        self.sig = periodic_signal(self.T, self.rng, 1, max(2, int(0.08 * secs)), slope=1.2)
        self.strength = float(p.get("strength", 0.12)) * self.intensity
        self.breathe = float(p.get("breathe", 0.15))
        if self.box:
            x0, y0, x1, y1 = self.box
            self.light = self.area[y0:y1, x0:x1, None] * self.color * self.strength
        # linked to a flash schedule: the same moments as the lightning effect and the thunder, in every loop cycle
        self.flash = None
        if p.get("link"):
            from app.media import events as ev
            _, events, _ = ev.get(p.get("_scene"), p["link"], secs)
            t, lv = np.arange(self.T) / self.fps, np.zeros(self.T)
            fade = float(p.get("flash_fade_s", 1.0))
            for e in events:
                dt = ev.circ(t, e["t"], secs)
                for off, st in e["pulses"]:
                    lv = np.maximum(lv, e["strength"] * st * ev.bump(dt - off, 0.05, fade))
            self.flash = (float(p.get("flash", 0.8)) * np.clip(lv, 0, 1)).astype(np.float32)

    def __call__(self, frame, f):
        if self.box is None:
            return frame
        x0, y0, x1, y1 = self.box
        gain = 1 + self.breathe * float(self.sig[f % self.T])
        c = self.light * gain
        if self.flash is not None:  # rises with the flash, never burns out
            c = np.minimum(self.light * (gain + float(self.flash[f % self.T])), 0.9)
        out = frame.copy()
        reg = frame[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = reg + c - reg * c  # screen: light adds up without burning out
        return out


class LivingDetail(Effect):
    """One small thing that moves only now and then: a curtain that stirs, a hanging lantern that swings a little,
    a page corner that lifts, a clump of snow that falls from a branch. Between its moments the picture is left
    exactly as it is; every moment starts and ends in the resting position and lies inside the loop.

    When: `per_loop` own seeded moments, or the moments of a scene event schedule (`link`), or the strongest
    wind gusts of the scene (`wind: "gust"`). With loop variations (scene.variations) it happens in the first
    loop and in about `share` of the others, so it does not come back every loop.

    The mask is the thing that moves (for snow_from_branch: the branch tip plus the space the snow falls through).
    Not for flames: footage of a real flame already moves by itself.
    params: kind, pivot [x, y] (where it hangs / is attached), axis [dx, dy] (direction of the free end),
            amplitude (px @1920: tip displacement), swing_deg (lantern), duration_s, per_loop, share, link,
            wind, color + amount (snow)"""
    TYPE = "living_detail"
    KINDS = ("curtain", "lantern", "page_corner", "snow_from_branch")
    DURATION = {"curtain": 7.0, "lantern": 9.0, "page_corner": 3.0, "snow_from_branch": 4.0}

    PARAMS = {
        "kind": {"type": "string", "enum": list(KINDS), "default": "curtain"},
        "pivot": {"type": "point", "default": [0.5, 0.0], "description": "Where it hangs or is attached [x, y], fractions "
                                                                       "of the frame; snow: where the snow leaves the branch"},
        "axis": {"type": "point", "default": [0, 1], "bounded": False,
                 "description": "From the pivot towards the free end [dx, dy]: [0, 1] hangs down"},
        "amplitude": {"type": "number", "default": 5.0, "min": 0, "unit": "length",
                      "description": "Largest movement of the free end (curtain, page corner, branch)"},
        "swing_deg": {"type": "number", "default": 0.6, "min": 0, "max": 5, "description": "lantern: largest swing in degrees"},
        "duration_s": {"type": "number", "min": 0.5, "max": 60, "unit": "s", "description": "Length of one moment"},
        "per_loop": {"type": "integer", "default": 1, "min": 0, "max": 20, "description": "Own moments per loop (without link)"},
        "share": {"type": "number", "default": 0.5, "min": 0, "max": 1,
                  "description": "With loop variations: the part of the other loops in which it happens (the first always)"},
        "link": {"type": "string", "description": "Scene event schedule that gives the moments (e.g. for a sound with it)"},
        "wind": {"type": "string", "enum": ["none", "gust"], "default": "none",
                 "description": "\"gust\": at the strongest gusts of the scene wind"},
        "edge_soft": {"type": "number", "default": 3.0, "min": 0, "unit": "length", "description": "Mask-edge falloff"},
        "amount": {"type": "integer", "default": 60, "min": 1, "max": 400, "description": "snow_from_branch: number of flakes"},
        "color": {"type": "color", "default": "#EEF3FF", "description": "snow_from_branch: colour of the snow"},
        "units": {"type": "string", "enum": ["frac"], "description": "\"frac\": lengths are fractions of the frame width"},
    }
    NOT_SUPPORTED = ["candle or fire footage (it already moves)", "objects that leave their mask", "a moment across the loop point"]
    NEEDS_MASK = True
    RARE = True  # QA: only visible during its moments (see peak_frames)

    def setup(self):
        from app.media import events as ev
        from app.media.wind import gust_for
        p, w, h = self.p, self.w, self.h
        self.kind = p.get("kind", "curtain")
        secs = self.T / self.fps
        self.dur = min(float(p.get("duration_s") or self.DURATION[self.kind]), secs)
        scene = p.get("_scene")
        variant = int((scene or {}).get("_variant") or 0)
        # the same draws at every resolution: moments first
        n = int(p.get("per_loop", 1))
        r = np.random.default_rng([self.seed, variant, 733])
        span = max(0.0, secs - self.dur)
        own = [float((k + r.uniform(0.15, 0.85)) / max(n, 1) * span) for k in range(n)]
        if p.get("link"):
            own = [e["t"] for e in ev.get(scene, p["link"], secs)[1]]
        elif p.get("wind") == "gust" and gust_for(scene, secs) is not None:
            g = gust_for(scene, secs)(np.arange(self.T) / self.fps)
            own, taken = [], np.zeros(self.T, bool)
            for _ in range(n):  # the n strongest gusts that do not overlap; the detail starts as the gust builds
                f = int(np.argmax(np.where(taken, -1.0, g)))
                if taken[f]:
                    break
                own.append(f / self.fps - 0.3 * self.dur)
                lo, hi = int(f - self.dur * self.fps), int(f + self.dur * self.fps)
                taken[max(0, lo):hi] = True
                if lo < 0:
                    taken[lo:] = True
        self.starts = sorted(float(np.clip(t, 0.0, span)) for t in own)
        if variant and np.random.default_rng([self.seed, variant, 911]).random() >= float(p.get("share", 0.5)):
            self.starts = []  # not in this loop variation
        self.swings = [np.random.default_rng([self.seed, variant, k, 17]).uniform(0, 1, 4) for k in range(len(self.starts))]
        px, py = p.get("pivot", [0.5, 0.0])
        self.pivot = np.array([float(px) * w, float(py) * h])
        ax = np.asarray(p.get("axis", [0.0, 1.0]), float)
        self.axis = ax / max(np.hypot(*ax), 1e-9)
        self.perp = np.array([-self.axis[1], self.axis[0]])
        self.amp = self.length("amplitude") * self.intensity
        soft = max(0.5, self.length("edge_soft"))
        m = self.mask.astype(np.float32)
        inner = cv2.GaussianBlur((m > 0.5).astype(np.float32), (0, 0), soft)
        m_soft = m * np.clip((inner - 0.5) * 2, 0, 1)
        self.swing = np.deg2rad(float(p.get("swing_deg", 0.6))) * self.intensity
        pad = self.swing * 0.5 * max(w, h) if self.kind == "lantern" else self.amp * 2
        box = nonzero_box(m_soft > 1e-3, pad=int(np.ceil(pad + 4)))
        self.roi = box if self.starts else None
        if self.roi is None:
            return
        x0, y0, x1, y1 = box
        self.gx, self.gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        self.mr = m_soft[y0:y1, x0:x1]
        along = (self.gx - self.pivot[0]) * self.axis[0] + (self.gy - self.pivot[1]) * self.axis[1]
        self.rel = np.clip(along / max(float(along[self.mr > 0.05].max(initial=1.0)), 1.0), 0, 1).astype(np.float32)
        if self.kind == "snow_from_branch":
            q = np.random.default_rng([self.seed, 4421])  # flakes: fractions of the frame width / of the moment
            k = int(p.get("amount", 60))
            self.fl = {"x": q.normal(0, 0.012, k), "y": q.uniform(-0.004, 0.006, k), "t0": q.uniform(0, 0.25, k) ** 1.5,
                       "v": q.uniform(0.025, 0.06, k), "dx": q.normal(0, 0.006, k), "r": q.uniform(1.2, 3.5, k),
                       "a": q.uniform(0.45, 1.0, k)}
            self.color = hex2bgr(p.get("color", "#EEF3FF"))

    def moment(self, f):
        """(index, u) of the moment that covers frame f, u = 0..1 through it; None between moments."""
        t = (f % self.T) / self.fps
        for k, t0 in enumerate(self.starts):
            if t0 < t < t0 + self.dur:
                return k, (t - t0) / self.dur
        return None

    def peak_frames(self) -> list[int]:
        """Frames where each moment is strongest (QA looks there; elsewhere this effect draws nothing)."""
        at = {"page_corner": 0.3, "snow_from_branch": 0.35}.get(self.kind, 0.4)
        return [int((t0 + at * self.dur) * self.fps) % self.T for t0 in self.starts] if self.roi else []

    def displacement(self, k, u):
        """(dx, dy) over the ROI in px. Every term carries win(u), which is 0 with zero slope at u = 0 and 1."""
        win = np.sin(np.pi * u) ** 2
        a, b, c, d = self.swings[k]
        if self.kind == "curtain":  # a slow billow that runs down to the hem
            n = max(1.0, round(self.dur / (2.6 + 1.2 * a)))
            s = np.sin(TAU * (n * u - 0.3 * self.rel) + TAU * b)
            m = self.amp * win * (0.6 + 0.4 * c) * s * self.rel ** 1.3 * self.mr
            return m * self.perp[0], m * self.perp[1]
        if self.kind == "lantern":  # a pendulum: the whole thing turns a little around where it hangs
            n = max(1.0, round(self.dur / (2.2 + 0.8 * a)))
            th = self.swing * win * (0.6 + 0.4 * c) * np.sin(TAU * n * u + TAU * b)
            rx, ry = self.gx - self.pivot[0], self.gy - self.pivot[1]
            return ((np.cos(th) - 1) * rx - np.sin(th) * ry) * self.mr, (np.sin(th) * rx + (np.cos(th) - 1) * ry) * self.mr
        if self.kind == "page_corner":  # lifts quickly, settles slowly, with a small tremble on the way down
            lift = np.sin(np.pi * u ** 0.55) ** 2 * (1 + 0.12 * win * np.sin(TAU * (5 + 3 * a) * u))
            m = self.amp * (0.7 + 0.3 * c) * lift * self.rel ** 2 * self.mr
            return m * self.perp[0], m * self.perp[1]
        # snow_from_branch: relieved of the weight, the branch springs back and comes to rest
        m = -self.amp * win * np.exp(-4 * u) * np.sin(TAU * 3 * u) * 2.2 * (1 - self.rel) ** 2 * self.mr
        return m * self.axis[0], m * self.axis[1]

    def snow(self, reg, u, x0, y0):
        fw, fl = self.frame_w, self.fl
        tau = (u - fl["t0"]) * self.dur  # seconds since each flake let go
        life = (1 - fl["t0"]) * self.dur
        on = (tau > 0) & (tau < life)
        if not on.any():
            return reg
        canvas = np.zeros(reg.shape[:2], np.uint8)
        fall = fl["v"] * fw * (tau + 0.5 * tau ** 2)  # speeding up, like a clump breaking apart
        xs = self.pivot[0] + fl["x"] * fw + fl["dx"] * fw * tau - x0 + fall * self.axis[0]
        ys = self.pivot[1] + fl["y"] * fw - y0 + fall * self.axis[1]
        # appears over a quarter second, thins out over the second half of its fall: nothing at either end
        alpha = fl["a"] * np.clip(tau / 0.25, 0, 1) ** 2 * np.sin(np.pi / 2 * np.clip((life - tau) / (0.5 * life), 0, 1)) ** 2
        for i in np.flatnonzero(on):
            cv2.circle(canvas, (int(round(xs[i] * 16)), int(round(ys[i] * 16))), max(8, int(fl["r"][i] * self.ref * 16)),
                       int(255 * alpha[i]), -1, cv2.LINE_AA, 4)
        canvas = cv2.GaussianBlur(canvas, (0, 0), max(0.4, 0.7 * self.ref))  # soft clumps, not hard dots
        canvas = (canvas.astype(np.float32) / 255 * (self.mask[y0:y0 + reg.shape[0], x0:x0 + reg.shape[1]] > 0.02))[..., None] * self.intensity
        return reg + (self.color - reg) * np.clip(canvas, 0, 1)

    def __call__(self, frame, f):
        now = self.moment(f) if self.roi is not None else None
        if now is None:
            return frame  # at rest: the picture exactly as it is
        k, u = now
        x0, y0, x1, y1 = self.roi
        dx, dy = self.displacement(k, u)
        crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
        out = frame.copy()
        reg = cv2.remap(crop, (self.gx - x0 - dx).astype(np.float32), (self.gy - y0 - dy).astype(np.float32),
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out[y0:y1, x0:x1] = self.snow(reg, u, x0, y0) if self.kind == "snow_from_branch" else reg
        return out


class Lightning(Effect):
    """Lightning flashes in a window: the masked area brightens with a fast rise and a slower fade, sometimes as a
    double or triple flicker, at the moments of a scene event schedule ("lightning"). Thunder layers linked to
    the same schedule rumble after each flash (the delay is part of the schedule), in every loop cycle.

    The flash is a screen blend towards the flash colour with a soft ceiling (peak): it brightens dark sky a lot
    and bright areas little, and never pushes a pixel above `peak` (no blown-out frame). Pixels that were already
    brighter stay as they were. Optional spill: a faint, wide light on the room around the window.

    params: link (schedule name, default "lightning"), amount (0.55), color ("#DDE6FF"), rise_s (0.04),
            fade_s (0.45), peak (0.92, 0..1), spill (0 = off; 0.1-0.25 for a soft room light), spill_radius (0.2)
    """
    TYPE = "lightning"

    PARAMS = {
        "link": {"type": "string", "default": "lightning", "description": "Scene event schedule with the flash times"},
        "amount": {"type": "number", "default": 0.55, "min": 0, "max": 1, "description": "Flash strength in the window"},
        "color": {"type": "color", "default": "#DDE6FF"},
        "rise_s": {"type": "number", "default": 0.04, "min": 0.005, "max": 1, "unit": "s"},
        "fade_s": {"type": "number", "default": 0.45, "min": 0.02, "max": 5, "unit": "s"},
        "peak": {"type": "number", "default": 0.92, "min": 0.3, "max": 1, "unit": "alpha",
                 "description": "Brightest a flash may make any pixel (0..1); keeps flashes from blowing out"},
        "spill": {"type": "number", "default": 0.0, "min": 0, "max": 1, "description": "Soft light on the room (0 = off)"},
        "spill_radius": {"type": "number", "default": 0.2, "min": 0.01, "max": 1, "unit": "frac",
                         "description": "How far the room light reaches from the window, fraction of the frame width"},
        "spill_mask": {"type": "string", "description": "Mask that receives the room light (curtains, sill, floor near the "
                                                       "window); it fades with distance from the window. Omitted: an even glow"},
        "shape": {"type": "number", "default": 0.0, "min": 0, "max": 1,
                  "description": "Uneven flash: brighter towards one side or the top, a new direction per flash (0 = even)"},
        "clouds": {"type": "number", "default": 0.0, "min": 0, "max": 1,
                   "description": "Cloud texture that lights up during a flash (0 = none)"},
        "min_pulses": {"type": "integer", "default": 1, "min": 1, "max": 4,
                       "description": "At least this many quick flickers per flash (2-3 = a double or triple flicker)"},
        "glint": {"type": "number", "default": 0.0, "min": 0, "max": 2,
                  "description": "Short highlight on the window drops and glass during a flash (0 = off)"},
        "room_shape": {"type": "number", "default": 0.0, "min": 0, "max": 1,
                       "description": "With spill: the flash lights the surfaces that face the window more and those "
                                      "turned away less (needs a depth map; 0 = even)"},
    }
    NOT_SUPPORTED = ["visible lightning bolts", "shadows cast by the flash", "random flashes outside the schedule"]
    NEEDS_MASK = True
    LIGHT = True  # QA: a brief light change by design (not motion; excluded from the brightness-pumping check)

    def setup(self):
        from app.media import events as ev
        p = self.p
        self.secs = self.T / self.fps
        self.spec, self.events, _ = ev.get(p.get("_scene"), p.get("link", "lightning"), self.secs)
        self.rise, self.fade = float(p.get("rise_s", 0.04)), float(p.get("fade_s", 0.45))
        self.amount = float(p.get("amount", 0.55)) * self.intensity
        self.color = hex2bgr(p.get("color", "#DDE6FF"))
        self.peak = float(p.get("peak", 0.92))
        area = self.mask.astype(np.float32)
        spill = float(p.get("spill", 0.0))
        self.room = None
        if spill > 0:
            sigma = max(1.0, float(p.get("spill_radius", 0.2)) * self.frame_w)
            if p.get("_mask_spill_mask") is not None:
                # light from the window direction: only on the given surfaces, fading with distance from the glass
                outside = (self.mask < 0.5).astype(np.uint8)
                dist = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
                room = p["_mask_spill_mask"].astype(np.float32) * np.exp(-dist / sigma)
                room = cv2.GaussianBlur(room, (0, 0), max(1.0, 0.01 * self.frame_w))
            else:
                room = cv2.GaussianBlur(self.mask.astype(np.float32), (0, 0), sigma)
            room /= room.max() + 1e-6
            rs = float(p.get("room_shape", 0.0) or 0)
            if rs > 0 and p.get("_depth") is not None:  # light from the window falls on what faces the window
                room = room * ((1 - rs) + rs * facing_light(p["_depth"], self.mask.astype(np.float32), room))
                room = np.clip(room, 0, 1)
            self.room = spill * room
            area = np.maximum(area, self.room)
        self.area = area
        ys, xs = np.nonzero(area > 1e-3)
        self.roi = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None
        mp = int(p.get("min_pulses", 1))
        if mp > 1:  # extra quick flickers (visual only: the schedule and the thunder stay the same)
            evs = []
            for e in self.events:
                pulses, r = list(e["pulses"]), np.random.default_rng([int(self.seed), e["k"], 811])
                while len(pulses) < mp:
                    pulses.append((round(pulses[-1][0] + float(r.uniform(0.08, 0.2)), 4), round(float(r.uniform(0.45, 0.85)), 4)))
                evs.append({**e, "pulses": pulses})
            self.events = evs
        self.curve = self.levels(np.arange(self.T) / self.fps).astype(np.float32)
        self.shape_amt, self.clouds = float(p.get("shape", 0.0)), float(p.get("clouds", 0.0))
        self.glint_amt = float(p.get("glint", 0.0))
        self.glass = []  # window drops / droplets the flash glints on (set by build_effects)
        self.shaped = None
        if (self.shape_amt > 0 or self.clouds > 0) and self.roi is not None:
            self._shape_maps()

    def _shape_maps(self):
        """Per flash: a brightness map over the window (tilted towards a random side, optional cloud texture),
        and its own level curve, so each flash lights the sky differently."""
        x0, y0, x1, y1 = self.roi
        ys, xs = np.nonzero(self.mask > 0.5)
        cx, cy = (xs.mean(), ys.mean()) if len(xs) else ((x0 + x1) / 2, (y0 + y1) / 2)
        R = max(x1 - x0, y1 - y0) / 2 + 1
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        t = np.arange(self.T) / self.fps
        from app.media.events import circ
        self.shaped = []
        for e in self.events:
            r = np.random.default_rng([int(self.seed), e["k"], 977])
            th = float(r.uniform(-np.pi, 0))  # towards a side or the top (lightning is above the horizon)
            u = ((gx - cx) * np.cos(th) + (gy - cy) * np.sin(th)) / R
            g = (1 - self.shape_amt) + self.shape_amt * np.clip(0.5 + 0.5 * u, 0, 1) ** 1.5
            if self.clouds > 0:
                hn, wn = max(8, (y1 - y0) // 8), max(8, (x1 - x0) // 8)
                n = cv2.resize(tileable_noise(hn, wn, 3.0, r, octaves=4), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
                g = g * ((1 - self.clouds) + self.clouds * np.clip(0.25 + 1.5 * n, 0, 1.6))
            g = g / (g.max() + 1e-6)
            win = self.mask[y0:y1, x0:x1] * g
            room = self.room[y0:y1, x0:x1] if self.room is not None else 0
            lv = np.zeros(self.T)
            dt = circ(t, e["t"], self.secs)
            for off, st in e["pulses"]:
                lv = np.maximum(lv, e["strength"] * st * self._pulse(dt - off))
            self.shaped.append((np.clip(lv, 0, 1).astype(np.float32), np.maximum(win, room).astype(np.float32)))

    def _pulse(self, dt):
        up = np.clip(dt / self.rise, 0, 1)
        return np.where(dt < 0, 0.0, np.where(dt < self.rise, up * up * (3 - 2 * up), np.exp(-(dt - self.rise) / self.fade)))

    def levels(self, t):
        """Flash level 0..1 at times t (s), circular in the loop (seamless)."""
        from app.media.events import circ
        out = np.zeros_like(np.asarray(t, np.float64))
        for e in self.events:
            dt = circ(t, e["t"], self.secs)
            for off, st in e["pulses"]:
                out = np.maximum(out, e["strength"] * st * self._pulse(dt - off))
        return np.clip(out, 0, 1)

    def flashes(self, thr: float = 0.05) -> list[tuple[int, int]]:
        """(first frame, brightest frame) of every flash as drawn, from the per-frame level curve."""
        lv, on, out, f = self.curve, self.curve > thr, [], 0
        while f < self.T:
            if on[f]:
                g = f
                while g < self.T and on[g]:
                    g += 1
                out.append((f, int(f + np.argmax(lv[f:g]))))
                f = g
            else:
                f += 1
        return out

    def __call__(self, frame, f):
        lv = float(self.curve[f % self.T])
        if lv < 1e-4 or self.roi is None:
            return frame
        x0, y0, x1, y1 = self.roi
        reg = frame[y0:y1, x0:x1]
        if self.shaped is None:
            a = (self.area[y0:y1, x0:x1] * lv * self.amount)[..., None]
        else:  # each flash with its own uneven brightness over the sky
            fi = f % self.T
            a = np.zeros((y1 - y0, x1 - x0), np.float32)
            for cv_, mp in self.shaped:
                if cv_[fi] > 1e-4:
                    a = np.maximum(a, mp * cv_[fi])
            a = (a * self.amount)[..., None]
        lit = 1 - (1 - reg) * (1 - self.color * a)  # screen towards the flash colour
        if self.glint_amt > 0:
            lit = lit + self._glint(f, lv)[..., None] * self.color
        knee = self.peak - 0.12
        soft = np.where(lit > knee, knee + (self.peak - knee) * np.tanh((lit - knee) / (self.peak - knee)), lit)
        out = frame.copy()
        out[y0:y1, x0:x1] = np.maximum(reg, soft)  # never darker; never above peak unless it already was
        return out

    def _glint(self, f, lv) -> np.ndarray:
        """Highlight on drop edges, trails and glass for this flash level, over the lightning's roi."""
        x0, y0, x1, y1 = self.roi
        g = np.zeros((y1 - y0, x1 - x0), np.float32)
        for e in self.glass:
            if getattr(e, "glint", None) is not None and e.glint[0] == f % self.T:  # window_drops: this frame's drops
                (ex0, ey0, ex1, ey1), m = e.roi, e.glint[1]
            elif getattr(e, "hl", None) is not None and np.ndim(e.hl) == 2:  # window_droplets: static highlights
                ex0, ey0, ex1, ey1 = 0, 0, e.w, e.h
                m = e.hl * e.mask * 3
            else:
                continue
            ix0, iy0, ix1, iy1 = max(x0, ex0), max(y0, ey0), min(x1, ex1), min(y1, ey1)
            if ix1 > ix0 and iy1 > iy0:
                g[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = np.maximum(
                    g[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0], m[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0])
        return g * lv * self.glint_amt * self.amount


EFFECTS = {
    "video_overlay": VideoOverlay,
    "smoke": Smoke,
    "steam": Steam,
    "window_lights": WindowLights,
    "particles": Particles, "stars": Stars, "fog": Fog, "glow": Glow, "caustics": Caustics,
    "shimmer": Shimmer, "window_droplets": WindowDroplets, "sway": Sway,
    "pan_layer": PanLayer, "glass_reflection": GlassReflection, "lightning": Lightning,
    "window_drops": WindowDrops, "light_rays": LightRays, "living_detail": LivingDetail,
    "surface_reflection": SurfaceReflection,
}
