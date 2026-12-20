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
}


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
    }
    NOT_SUPPORTED = ["per-particle colours", "collision with objects", "particles in front of some objects and behind others (one mask)",
                     "streaks for rain (rain has fixed-angle lines)"]
    NEEDS_MASK = False  # full frame is fine for snow over a whole outdoor scene

    def setup(self):
        self.streak = max(0.0, float(self.p.get("streak", 0.0))) if self.p.get("kind", "snow") != "rain" else 0.0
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

    def __call__(self, frame, f):
        x, y = self.positions(f)
        if self.streak > 0:
            vx, vy = self.velocities(f)
        ph = f / self.T
        out = frame
        for g in range(3):
            sel = self.groups == g
            if not sel.any():
                continue
            layer = np.zeros((self.h, self.w), np.float32)
            a = self.alpha[sel] * self.intensity
            if self.kind == "embers":
                a = a * (0.6 + 0.4 * np.sin(TAU * self.flick_k[sel] * ph + self.flick_ph[sel]))
                a = a * np.clip((y[sel] - self.by0) / (self.span * 0.6), 0, 1)  # fade out while rising
            vsel = zip(vx[sel], vy[sel]) if self.streak > 0 else iter(lambda: (0.0, 0.0), None)
            for xi, yi, si, ai, (vxi, vyi) in zip(x[sel], y[sel], self.size[sel], a, vsel):
                if self.kind == "rain":
                    L = 6 * self.ref + si * 10
                    dx, dy = np.sin(self.angle) * L, np.cos(self.angle) * L
                    cv2.line(layer, (int(xi * 4), int(yi * 4)), (int((xi + dx) * 4), int((yi + dy) * 4)),
                             float(ai), max(1, int(si * 0.6)), cv2.LINE_AA, shift=2)
                elif self.kind == "bubbles":
                    cv2.circle(layer, (int(xi * 4), int(yi * 4)), int(si * 4), float(ai), 1, cv2.LINE_AA, shift=2)
                elif self.streak > 0:
                    self._tail(layer, xi, yi, si, ai, vxi, vyi)
                else:
                    cv2.circle(layer, (int(xi * 4), int(yi * 4)), max(1, int(si * 2)), float(ai), -1, cv2.LINE_AA, shift=2)
            blur = ((2 - g) * float(self.p.get("depth_blur", 1.2)) + 0.6) * self.ref
            layer = cv2.GaussianBlur(layer, (0, 0), blur)
            layer *= self.mask
            out = out * (1 - layer[..., None] * 0.15) + layer[..., None] * self.color  # light occlusion + add
        return out


    def _tail(self, layer, x, y, size, alpha, vx, vy):
        """Particle stretched backwards along its velocity: streak x speed px long, alpha falling to 0 at the end.
        Drawn from the tail end to the head, so the brighter part always lies on top."""
        L = self.streak * float(np.hypot(vx, vy))
        r = max(1, int(size * 2))
        if L < 0.5:
            cv2.circle(layer, (int(x * 4), int(y * 4)), r, float(alpha), -1, cv2.LINE_AA, shift=2)
            return
        ux, uy = vx / np.hypot(vx, vy), vy / np.hypot(vx, vy)
        n = int(min(24, max(2, np.ceil(L / max(size * 0.5, 0.5)))))  # steps no longer than ~half a particle
        for i in range(n, -1, -1):
            t = i / n
            px, py = x - ux * L * t, y - uy * L * t
            cv2.circle(layer, (int(px * 4), int(py * 4)), r, float(alpha * (1 - t)), -1, cv2.LINE_AA, shift=2)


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
        n = flow_sample(self.field, f, self.T, self.vx, self.vy, (self.w, self.h))
        lo, hi = (0.45, 0.8) if self.clouds else (0.2, 0.9)
        a = np.clip((n - lo) / (hi - lo), 0, 1)
        a = a * a * (3 - 2 * a) * self.density * self.intensity * self.mask
        return frame * (1 - a[..., None]) + self.color * a[..., None]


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
    }
    NOT_SUPPORTED = ["moving light sources", "shadows", "colour temperature shifts over time"]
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
        a = (s * self.area)[..., None]
        if self.kind == "ambient":
            return frame * (1 + a)
        return frame * (1 + a) + np.maximum(a, 0) * self.color * 0.35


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
        lensed = cv2.remap(frame, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = frame * (1 - self.m3) + lensed * self.m3 + (self.hl * self.mask)[..., None]
        slide = np.zeros((self.h, self.w), np.float32)
        ph = f / self.T
        for x, y0, k, r in zip(self.sx, self.sy0, self.sk, self.sr):
            y = (y0 + k * self.h * ph) % self.h
            cv2.ellipse(slide, (int(x * 4), int(y * 4)), (int(r * 4), int(r * 5)), 0, 0, 360, 0.25, -1, cv2.LINE_AA, shift=2)
            cv2.line(slide, (int(x * 4), int((y - 40 * self.ref) * 4)), (int(x * 4), int(y * 4)), 0.06, 2, cv2.LINE_AA, shift=2)
        slide = cv2.GaussianBlur(slide, (0, 0), 1.0 * self.ref) * self.mask
        return out + slide[..., None] * self.intensity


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
    stretched). It loops seamlessly: we pick a loop period P that divides the master length T and
    crossfade the clip's tail into its head, so frame T wraps to frame 0 without a jump.
    params: _abs_path (set by the renderer), blend (screen|add|normal), opacity, suppress (0..1, dims
    the painted original under the clip), black_point (lifts the clip's dark background away),
    brightness, crossfade_s, rect [x0,y0,x1,y1] (normalized; default = mask bounding box)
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
    }
    NOT_SUPPORTED = ["colour grading of the clip", "speed changes"]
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
            raise ValueError(f"video_overlay '{p.get('id', 'overlay')}': its rect lies entirely outside the frame")
        self.box = (vx0, vy0, vx1, vy1)
        self.crop = (vy0 - y0, vy1 - y0, vx0 - x0, vx1 - x0)
        # crossfade_s > 0: stitch the clip's tail into its head (for ordinary clips).
        # crossfade_s == 0: "native loop" mode for clips made to loop by themselves (e.g. a 60 s overlay
        # rendered with loop-periodic motion): the clip plays unaltered, one pass per loop period.
        X = int(round(float(p.get("crossfade_s", 1.0)) * self.fps))
        max_s = self.T / self.fps + X / self.fps + 1  # decode up to one full loop (+ crossfade); disk-cached
        # Decoded frames live as uint8 in a disk cache (memory-mapped), never as one big float array:
        # RAM stays bounded no matter how long the clip or how large the mask box is.
        frames = self._decoded_frames(p["_abs_path"], rw, rh, max_s)
        L = len(frames)
        if L < 2 * X + 2:
            raise ValueError(f"clip too short ({L} frames); need at least {2 * X + 2}")
        # loop period P: the largest divisor of T that the clip covers (P + X <= L)
        reps = int(np.ceil(self.T / (L - X)))
        while self.T % reps:
            reps += 1
        P = self.T // reps
        if X == 0 and P != len(frames) and L < self.T:
            # A native loop must cover the whole loop period, or it would be cut at P and pop.
            raise ValueError(f"crossfade_s is 0 (native loop) but the clip has {L} frames and the loop needs "
                             f"{self.T}; render the overlay at the full loop length or use a crossfade")
        self.frames, self.P, self.X = frames, P, X
        self.bp = float(p.get("black_point", 0.06))
        self.brightness = float(p.get("brightness", 1.0))
        self.m = self.mask[vy0:vy1, vx0:vx1][..., None]
        self.opacity = float(p.get("opacity", 1.0)) * self.intensity
        self.suppress = float(p.get("suppress", 0.5))
        self.blend = p.get("blend", "screen")

    def _decoded_frames(self, path: str, rw: int, rh: int, max_s: float) -> np.ndarray:
        import hashlib
        import os
        import subprocess
        from pathlib import Path

        from app.config.settings import get_settings
        st = Path(path).stat()
        key = hashlib.sha256(f"{Path(path).resolve()}|{st.st_size}|{st.st_mtime_ns}|{self.fps}|{rw}|{rh}|{max_s:.2f}".encode()).hexdigest()[:24]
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
            cmd = [get_settings().ffmpeg, "-v", "error", "-i", path, "-t", f"{max_s:.2f}", "-an",
                   "-vf", f"fps={self.fps},scale={rw}:{rh}:force_original_aspect_ratio=increase,crop={rw}:{rh}",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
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
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:  # Windows: still locked; it is cleaned up with the other stale .part files
                    pass
        n = out.stat().st_size // frame_bytes
        if n == 0:
            raise ValueError("cannot decode clip: no frames")
        return np.memmap(out, dtype=np.uint8, mode="r", shape=(n, rh, rw, 3))

    def _loop_frame(self, i: int) -> np.ndarray:
        """Frame i of the seamless loop, computed on demand with the same arithmetic as a precomputed loop."""
        x = self.frames[i].astype(np.float32) / 255
        if 0 < self.X and i < self.X:
            a = ((np.arange(self.X) + 0.5) / self.X)[i:i + 1]  # 1-element float64 array: same math as the vectorized version
            x = (x * a + self.frames[self.P + i].astype(np.float32) / 255 * (1 - a)).astype(np.float32)
        return np.clip((x - self.bp) / (1 - self.bp), 0, 1) * self.brightness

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
        if spill > 0:
            sigma = max(1.0, float(p.get("spill_radius", 0.2)) * self.frame_w)
            room = cv2.GaussianBlur(self.mask.astype(np.float32), (0, 0), sigma)
            room /= room.max() + 1e-6
            area = np.maximum(area, spill * room)
        self.area = area
        ys, xs = np.nonzero(area > 1e-3)
        self.roi = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None
        self.curve = self.levels(np.arange(self.T) / self.fps).astype(np.float32)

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
        a = (self.area[y0:y1, x0:x1] * lv * self.amount)[..., None]
        lit = 1 - (1 - reg) * (1 - self.color * a)  # screen towards the flash colour
        knee = self.peak - 0.12
        soft = np.where(lit > knee, knee + (self.peak - knee) * np.tanh((lit - knee) / (self.peak - knee)), lit)
        out = frame.copy()
        out[y0:y1, x0:x1] = np.maximum(reg, soft)  # never darker; never above peak unless it already was
        return out


EFFECTS = {
    "video_overlay": VideoOverlay,
    "smoke": Smoke,
    "steam": Steam,
    "window_lights": WindowLights,
    "particles": Particles, "stars": Stars, "fog": Fog, "glow": Glow, "caustics": Caustics,
    "shimmer": Shimmer, "window_droplets": WindowDroplets, "sway": Sway,
    "pan_layer": PanLayer, "glass_reflection": GlassReflection, "lightning": Lightning,
}
