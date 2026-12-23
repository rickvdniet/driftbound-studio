"""Linked events: one seeded schedule per loop, shared by what you see and what you hear.

data.scene.events = {
    "lightning": {"per_loop": 3, "seed": 7, "distance": "distant"},   # flashes; thunder follows each flash
    "fire": {"per_loop": 16, "seed": 3},                              # loud crackles + the shared flicker curve
    "log_pop": {"per_loop": 2, "seed": 9},                            # any other name: a plain event list
}

The visual loop repeats by stream copy, but the audio is synthesized over the full length. A visible event can
only stay in sync with its sound if both come from the same schedule, so:

- schedule() turns a spec into event offsets inside ONE loop (seeded, deterministic). Visual effects (lightning,
  glow with "link") draw them at those offsets; the loop repeats them.
- Linked sound layers (thunder, fire, sparse samples with "link") play the same offsets in EVERY loop cycle,
  shifted by the event's fixed delay (thunder after its flash). What varies per cycle is how it sounds (gain,
  length, tail, timbre, pan), seeded by (layer seed, cycle, event), so repeats don't sound identical.
- Offsets are placed so that event + delay + its visual tail end inside the same cycle: a thunder never belongs
  to the next loop's picture, and the loop seam never cuts a flash.

Schedules only depend on (spec, loop length), never on fps or resolution, so the half-resolution QA, the
preview and the final render all see the same times.
"""
import numpy as np

# Thunder delay after the flash, by distance (sound travels ~340 m/s: 1 s ~ 340 m)
DISTANCE_DELAY_S = {"close": (0.6, 2.0), "near": (1.5, 4.0), "distant": (4.0, 9.0), "far": (7.0, 14.0)}
KINDS = ("lightning", "fire", "event")
FLICKER_RATE = 240.0  # control points per second of the shared fire flicker curve


def scene_events(scene: dict | None) -> dict:
    ev = (scene or {}).get("events")
    return ev if isinstance(ev, dict) else {}


def kind_of(name: str, spec: dict) -> str:
    k = spec.get("kind") or (name if name in ("lightning", "fire") else "event")
    if k not in KINDS:
        raise ValueError(f"Event schedule '{name}': kind must be one of {list(KINDS)} (got {k!r})")
    return k


def delay_range(spec: dict) -> tuple[float, float]:
    if spec.get("delay_s") is not None:
        lo, hi = (spec["delay_s"], spec["delay_s"]) if np.isscalar(spec["delay_s"]) else spec["delay_s"]
        return float(lo), float(hi)
    if spec.get("distance"):
        if spec["distance"] not in DISTANCE_DELAY_S:
            raise ValueError(f"distance must be one of {list(DISTANCE_DELAY_S)} (got {spec['distance']!r})")
        return DISTANCE_DELAY_S[spec["distance"]]
    return (0.0, 0.0)


MAX_VARIATIONS = 12


def variations(scene: dict | None) -> int:
    """How many different loops the picture has (scene.variations, default 1): each has its own event moments."""
    return max(1, min(MAX_VARIATIONS, int((scene or {}).get("variations") or 1)))


def weather_levels(scene: dict | None) -> list[float] | None:
    """scene.weather = {"low": 0.4, "seed": 1, "change_s": 12}: how heavy the weather is in each loop variation,
    1 = as configured. Variation 0 is always 1 (the preview starts with the heaviest state), the others are
    seeded between low and 1. None when the scene has no weather."""
    w = (scene or {}).get("weather")
    if not w:
        return None
    low = float(np.clip(w.get("low", 0.4), 0.0, 1.0))
    rng = np.random.default_rng([int(w.get("seed", 1)), 5519])
    return [1.0] + [float(low + (1 - low) * x) for x in rng.uniform(0, 0.8, variations(scene) - 1)]


def weather_at(scene: dict | None, t, loop_s: float):
    """Weather level at time t (s, any length: it repeats with the whole cycle of loop variations). Inside a
    variation the level is steady; in its last change_s seconds it moves to the level of the next one, so every
    join between two loops is continuous."""
    lv = weather_levels(scene)
    t = np.asarray(t, np.float64)
    if lv is None:
        return np.ones_like(t)
    lv = np.asarray(lv)
    ramp = min(float(scene["weather"].get("change_s", 12.0)), 0.5 * loop_s)
    v = np.floor(t / loop_s).astype(int) % len(lv)
    u = np.clip((t % loop_s - (loop_s - ramp)) / max(ramp, 1e-6), 0, 1)
    return lv[v] + (lv[(v + 1) % len(lv)] - lv[v]) * (u * u * (3 - 2 * u))


def for_variant(cfg: dict, variant: int) -> dict:
    """Animation config whose effects draw loop variation `variant` (0 = the config as it is)."""
    if not variant or not cfg.get("_scene"):
        return cfg
    return {**cfg, "_scene": {**cfg["_scene"], "_variant": int(variant)}}


def schedule(name: str, spec: dict, loop_s: float, variant: int = 0) -> list[dict]:
    """Events inside one loop: [{"k", "t", "strength", "delay", "pulses": [(dt, strength), ...]}], sorted by t.

    t: offset in the loop (s). delay: when the linked sound starts after t (thunder; 0 for other kinds).
    pulses: the visible flickers of one event relative to t (lightning: 1-3, a double flicker now and then).
    Random values are drawn in a fixed order, so the same spec + loop length always gives the same schedule."""
    kind = kind_of(name, spec)
    n = int(spec.get("per_loop", 3 if kind == "lightning" else 12 if kind == "fire" else 2))
    if n < 0:
        raise ValueError(f"Event schedule '{name}': per_loop must be 0 or more")
    rng = np.random.default_rng([int(spec.get("seed", 1)), 4099] + ([int(variant)] if variant else []))
    d_lo, d_hi = delay_range(spec) if kind == "lightning" else (0.0, 0.0)
    margin = float(spec.get("margin_s", 4.0 if kind == "lightning" else 1.0))
    tail = float(spec.get("tail_s", 2.0 if kind == "lightning" else 0.6))  # visual fade that must fit in the loop
    lo, hi = margin, float(loop_s) - margin - d_hi - tail
    if n and hi <= lo:
        raise ValueError(f"Event schedule '{name}': the loop ({loop_s:g} s) is too short for a delay of up to "
                         f"{d_hi:g} s plus margins; use a shorter delay or a longer loop")
    # stratified over [lo, hi] with jitter: spread out, no regular rhythm, never two events on top of each other
    slots = lo + (np.arange(n) + rng.uniform(0.15, 0.85, n)) / max(n, 1) * (hi - lo)
    if variant and n:
        # Other loops must not look like the first one shifted a little: place the events freely over the loop
        # (two close together, then a long quiet stretch), still never on top of each other.
        gap = 0.3 * (hi - lo) / n
        for _ in range(200):
            free = np.sort(rng.uniform(lo, hi, n))
            if n == 1 or np.diff(free).min() >= gap:
                slots = free
                break
    out = []
    for k, t in enumerate(slots):
        strength = float(rng.uniform(0.6, 1.0))
        delay = float(rng.uniform(d_lo, d_hi))
        npulse = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
        pulses, dt = [(0.0, 1.0)], 0.0
        for _ in range(npulse - 1):
            dt += float(rng.uniform(0.09, 0.26))
            pulses.append((round(dt, 4), round(float(rng.uniform(0.45, 0.9)), 4)))
        out.append({"k": k, "t": round(float(t), 4), "strength": round(strength, 4),
                    "delay": round(delay, 4), "pulses": pulses if kind == "lightning" else [(0.0, 1.0)]})
    return out


def get(scene: dict | None, name: str, loop_s: float | None = None) -> tuple[dict, list[dict], float]:
    """(spec, events, loop_s) of a named schedule from an attached scene ("_scene" carries loop_seconds)."""
    spec = scene_events(scene).get(name)
    if spec is None:
        have = sorted(scene_events(scene))
        raise ValueError(f"Linked to event schedule '{name}', but the scene has no such schedule "
                         f"(scene.events: {have or 'none'}). Add it under Linked events.")
    loop_s = float(loop_s or (scene or {}).get("loop_seconds") or 0)
    if loop_s <= 0:
        raise ValueError("Linked events need the loop length (render.loop_seconds)")
    return spec, schedule(name, spec, loop_s, int((scene or {}).get("_variant") or 0)), loop_s


def per_variant(scene: dict | None, name: str, loop_s: float) -> list[list[dict]]:
    """The schedule of every loop variation, in playing order: loop cycle c shows variation c % len(result)."""
    spec = scene_events(scene)[name]
    return [schedule(name, spec, loop_s, v) for v in range(variations(scene))]


def occurrences(events: list[dict], loop_s: float, t0: float, t1: float, with_delay: bool = True, variants=None):
    """Every (time_s, cycle, event) with time in [t0, t1): each event repeats once per loop cycle, at
    cycle * loop_s + t (+ its delay). Independent of how the caller chunks time.
    variants (from per_variant): cycle c plays variants[c % len(variants)] instead of `events`."""
    out = []
    for vi, evs in enumerate(variants if variants and len(variants) > 1 else [events]):
        nv = len(variants) if variants and len(variants) > 1 else 1
        for e in evs:
            off = e["t"] + (e["delay"] if with_delay else 0.0)
            c0 = int(np.floor((t0 - off) / loop_s))
            for c in range(max(0, c0), int(np.floor((t1 - off) / loop_s)) + 1):
                t = c * loop_s + off
                if t0 <= t < t1 and c % nv == vi:
                    out.append((t, c, e))
    return sorted(out, key=lambda x: x[0])


def cycle_rng(seed: int, cycle: int, k: int) -> np.random.Generator:
    """Per-cycle variation of one event's sound: the same in the preview and the final, different every cycle."""
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, int(cycle), int(k), 7717])


class Flicker:
    """The fire's shared flicker curve, f(t) in [-1, 1], periodic in the loop. Built from the fire schedule's
    seed, so the glow and the fire roar get brighter / louder together."""

    def __init__(self, spec: dict, loop_s: float):
        from app.media.animation.effects import periodic_signal
        self.loop_s = float(loop_s)
        n = int(round(self.loop_s * FLICKER_RATE))
        rng = np.random.default_rng([int(spec.get("seed", 1)), 6151])
        lo, hi = float(spec.get("flicker_hz", [0.05, 4.0])[0]), float(spec.get("flicker_hz", [0.05, 4.0])[1])
        sig = periodic_signal(n, rng, max(1, int(lo * self.loop_s)), max(2, int(hi * self.loop_s)), slope=0.7)
        self.table = np.append(sig, sig[0]).astype(np.float64)
        self.n = n

    def __call__(self, t):
        x = (np.asarray(t, np.float64) % self.loop_s) * (self.n / self.loop_s)
        return np.interp(x, np.arange(self.n + 1), self.table)


def bump(dt, rise_s: float = 0.03, fade_s: float = 0.35):
    """Brief brightening after an event (glow bump for a loud crackle): fast rise, exponential fade. dt in s."""
    dt = np.asarray(dt, np.float64)
    up = np.clip(dt / max(rise_s, 1e-4), 0, 1)
    return np.where(dt < 0, 0.0, np.where(dt < rise_s, up * up, np.exp(-(dt - rise_s) / max(fade_s, 1e-4))))


def circ(t, t0, loop_s):
    """Circular time since t0 within the loop, in [0, loop_s): keeps visual events seamless at the loop seam."""
    return (np.asarray(t, np.float64) - t0) % loop_s


SPEC_KEYS = {"kind", "per_loop", "seed", "distance", "delay_s", "margin_s", "tail_s", "flicker_hz"}


def validate(scene: dict | None, loop_s: float):
    """Raise ValueError with a plain message when scene.events can't produce a schedule for this loop."""
    nv = (scene or {}).get("variations")
    if nv is not None and (isinstance(nv, bool) or not isinstance(nv, int) or not 1 <= nv <= MAX_VARIATIONS):
        raise ValueError(f"scene.variations must be a whole number from 1 to {MAX_VARIATIONS} (got {nv!r})")
    evs = (scene or {}).get("events")
    wt = (scene or {}).get("weather")
    if wt is not None:
        if not isinstance(wt, dict) or set(wt) - {"low", "seed", "change_s"}:
            raise ValueError("scene.weather must be an object with: low (0-1), seed, change_s")
        if wt and (nv or 1) < 2:
            raise ValueError("Changing weather needs at least 2 loop variations (scene.variations): the weather differs from loop to loop")
    if (nv or 1) > 1 and not evs and not wt:
        raise ValueError("Loop variations only change linked events (lightning, crackles) and the weather: add one first, or set variations to 1")
    if evs is None:
        return
    if not isinstance(evs, dict):
        raise ValueError("scene.events must be an object: {\"lightning\": {...}, \"fire\": {...}}")
    for name, spec in evs.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Event schedule '{name}' must be an object")
        extra = sorted(set(spec) - SPEC_KEYS)
        if extra:
            raise ValueError(f"Event schedule '{name}': unknown setting(s) {extra}; allowed: {sorted(SPEC_KEYS)}")
        schedule(name, spec, loop_s)
