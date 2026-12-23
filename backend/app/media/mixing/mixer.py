"""Multilayer soundscape mixer (spec 23). Streams fixed-size chunks; never holds full-length audio in memory."""
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from app.config.settings import get_settings
from app.media.synthesis.generators import GENERATORS, EventLayer, Filter, Layer, SmoothRandom, sos

CHUNK_S = 1.0
REFERENCE_LUFS = -20.0  # imported recordings are leveled to this before their gain_db applies
MIX_VERSION = 3  # bump when mixer output changes for the same config (invalidates cached master gain)  # fixed chunk size => preview and final are sample-identical over the overlap


def _resample_speed(x: np.ndarray, speed: float) -> np.ndarray:
    """Play x at `speed` (0.98-1.02: pitch and tempo change together, like a slightly faster/slower tape)."""
    from fractions import Fraction
    speed = float(np.clip(speed, 0.98, 1.02))
    if abs(speed - 1) < 1e-6:
        return x
    fr = Fraction(1 / speed).limit_denominator(400)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=0)


def join_segments(clip: np.ndarray, sr: int, segments, crossfade_s: float = 0.5, speed: float = 1.0) -> np.ndarray:
    """Cut [start_s, end_s(, speed)] pieces out of a recording and join them with equal-power crossfades."""
    pieces = []
    for sg in segments:
        a, b = int(max(0, sg[0]) * sr), int(min(len(clip) / sr, sg[1]) * sr)
        if b - a < sr // 10:
            continue
        pieces.append(_resample_speed(clip[a:b], sg[2] if len(sg) > 2 else speed))
    if not pieces:
        raise ValueError("segments select nothing from the recording; use [start_s, end_s] pairs within its length")
    out = pieces[0]
    for nxt in pieces[1:]:
        x = int(min(crossfade_s * sr, len(out) // 2, len(nxt) // 2))
        if x < 1:
            out = np.concatenate([out, nxt])
            continue
        t = np.linspace(0, np.pi / 2, x)[:, None]
        out = np.concatenate([out[:-x], out[-x:] * np.cos(t) + nxt[:x] * np.sin(t), nxt[x:]])
    return out


def level_ride(clip: np.ndarray, sr: int, max_db: float, window_s: float = 8.0) -> np.ndarray:
    """Slow automatic level ride: evens out loudness changes over ~window_s, never more than +-max_db."""
    if max_db <= 0 or len(clip) < 2 * sr:
        return clip
    hop = sr // 2
    n = len(clip) // hop
    rms = np.sqrt(np.mean(clip[: n * hop].reshape(n, hop, -1) ** 2, axis=(1, 2)) + 1e-12)
    db = 20 * np.log10(rms)
    k = max(1, int(window_s * sr / hop))
    smooth = np.convolve(np.pad(db, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    gain_db = np.clip(np.median(db) - smooth, -max_db, max_db)
    g = 10 ** (np.interp(np.arange(len(clip)), np.arange(n) * hop + hop / 2, gain_db) / 20)
    return clip * g[:, None]


class FileLoopLayer(Layer):
    """Imported (licensed) recording, looped with an equal-power crossfade and a seeded start offset.

    params: path, crossfade_s (loop seam), segments [[start_s, end_s] or [start_s, end_s, speed], ...] to keep only
    clean parts (joined with equal-power crossfades of segment_crossfade_s), speed (0.98-1.02, default for all
    segments), level_ride_db (slow automatic level ride, max +-dB; 0 = off), norm_db (override auto-level).
    Stereo balance: the layer's "pan" (-1 left .. +1 right)."""

    def setup(self):
        path, xf = Path(self.p["path"]), self.p.get("crossfade_s", 3.0)
        raw = subprocess.run([get_settings().ffmpeg, "-v", "error", "-i", str(path), "-t", "900", "-f", "f32le",
                              "-ac", "2", "-ar", str(self.sr), "-"], capture_output=True, check=True).stdout
        clip = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
        # Auto-level: recordings arrive at wildly different levels (a crackling fire can sit at -45 LUFS).
        # Bring each one to REFERENCE_LUFS so a layer's gain_db means the same thing for every source.
        norm = self.p.get("norm_db")
        if norm is None:
            from app.media.rendering import ffmpeg as ff
            lufs = ff.loudness(path, duration=120)["integrated_lufs"]
            norm = 0.0 if lufs is None else float(np.clip(REFERENCE_LUFS - lufs, -12, 40))
        clip *= 10 ** (norm / 20)
        if self.p.get("segments"):
            clip = join_segments(clip, self.sr, self.p["segments"], float(self.p.get("segment_crossfade_s", 0.5)),
                                 float(self.p.get("speed", 1.0)))
        elif self.p.get("speed", 1.0) != 1.0:
            clip = _resample_speed(clip, float(self.p["speed"]))
        clip = level_ride(clip, self.sr, float(self.p.get("level_ride_db", 0)))
        x = int(min(xf * self.sr, len(clip) // 3))
        if x > 0:
            t = np.linspace(0, np.pi / 2, x)[:, None]
            seg = clip[:len(clip) - x].copy()
            seg[:x] = clip[:x] * np.sin(t) + clip[len(clip) - x:] * np.cos(t)
        else:
            seg = clip
        self.loop = seg
        self.pos = int(self.rng.integers(0, max(1, len(seg))))

    def gen(self, n):
        idx = (self.pos + np.arange(n)) % len(self.loop)
        self.pos = (self.pos + n) % len(self.loop)
        return self.loop[idx]


def _decode_short(path: Path, sr: int, max_s: float = 30.0) -> np.ndarray:
    raw = subprocess.run([get_settings().ffmpeg, "-v", "error", "-i", str(path), "-t", str(max_s), "-f", "f32le",
                          "-ac", "2", "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)


def _vary_speed(x: np.ndarray, speed: float) -> np.ndarray:
    """Play a one-shot at `speed` (pitch and tempo together, like a faster/slower tape)."""
    from fractions import Fraction
    if abs(speed - 1) < 1e-4:
        return x
    fr = Fraction(1 / speed).limit_denominator(200)
    return signal.resample_poly(x, fr.numerator, fr.denominator, axis=0)


class SparseLayer(EventLayer):
    """Occasional sounds: rare one-off samples (page turn, log pop, clock tick, creak, distant owl) at random
    moments, each with its own level, speed (pitch) and position in the stereo field.

    params: samples [{path, name, weight (1), gain_db (0), link (optional), asset_id}], per_hour (12) or
            gap_s [min, max] (time between sounds), min_gap_s (20), gain_db [min, max] ([-6, 0]),
            speed [min, max] ([0.95, 1.05]), pan [min, max] ([-0.6, 0.6]).
    Samples without "link" play at random times over the whole length (never the same pattern twice).
    Samples with "link": <schedule> play at that scene schedule's offsets in every loop cycle, so they line up with
    a visible cause (a glow bump for a log pop); per cycle the level, speed and pan still vary.
    Every sample is peak-normalised to -6 dBFS on load, so gain_db means the same for each file."""
    NORM_PEAK = 0.5

    def setup(self):
        super().setup()
        p = self.p
        self.samples = []
        for i, sp in enumerate(p.get("samples") or []):
            x = _decode_short(Path(sp["path"]), self.sr)
            pk = float(np.abs(x).max()) if len(x) else 0.0
            if pk <= 0:
                raise ValueError(f"Occasional sounds: sample {sp.get('name') or sp['path']} is silent")
            x *= self.NORM_PEAK / pk * 10 ** (float(sp.get("gain_db", 0)) / 20)
            self.samples.append({**sp, "i": i, "audio": x})
        if not self.samples:
            raise ValueError("Occasional sounds: add at least one sample")
        self.free = [s for s in self.samples if not s.get("link")]
        w = np.array([float(s.get("weight", 1)) for s in self.free])
        self.w = w / w.sum() if len(w) and w.sum() > 0 else None
        self.linked = self.setup_link([s["link"] for s in self.samples if s.get("link")])
        self.next = int(self._gap() * self.rng.uniform(0.3, 1.0) * self.sr) if self.free else None
        self.forced = []
        if p.get("_force_s") and self.free:  # preview: every random sound at least once (linked ones play every loop)
            from app.media.synthesis.generators import force_plan
            names = list(dict.fromkeys(s.get("name") or s["i"] for s in self.free))
            self.forced = force_plan(self, float(p["_force_s"]), names)

    def _gap(self) -> float:
        p = self.p
        if p.get("gap_s"):
            lo, hi = p["gap_s"]
            g = self.rng.uniform(float(lo), float(hi))
        else:
            g = self.rng.exponential(3600.0 / max(float(p.get("per_hour", 12)), 1e-3))
        return max(float(p.get("min_gap_s", 20)), g)

    def times(self, n):
        out = []
        while self.next is not None and self.next < self.t + n:
            out.append((self.next - self.t, None))
            self.next += int(self._gap() * self.sr)
        if self.linked:
            out += self.linked_times(n)
        if self.forced:
            from app.media.synthesis.generators import forced_in_chunk
            out += forced_in_chunk(self, n)
        out.sort(key=lambda x: x[0])
        self._ctx = [c for _, c in out]
        return [max(0, s) for s, _ in out]

    def pan_range(self, smp: dict) -> tuple[float, float]:
        """Where a sample sits left-right: its own "pan" (number or [lo, hi]), else its "position" (a mask: where
        the source is in the picture, +- 0.1), else the layer's pan range (default [-0.6, 0.6])."""
        if smp.get("pan") is not None:
            v = smp["pan"]
            return (float(v), float(v)) if np.isscalar(v) else (float(v[0]), float(v[1]))
        c = (self.p.get("_positions") or {}).get(smp.get("position"))
        if c is not None:
            return float(np.clip(c - 0.1, -1, 1)), float(np.clip(c + 0.1, -1, 1))
        lo, hi = self.p.get("pan", [-0.6, 0.6])
        return float(lo), float(hi)

    def forced_event(self, item):
        from app.media.events import cycle_rng
        from app.media.synthesis.generators import FORCED_CYCLE
        smp = next(s for s in self.free if (s.get("name") or s["i"]) == item["name"])
        self.played.append(item["name"])
        return self._play(smp, cycle_rng(self.seed, FORCED_CYCLE, 5000 + item["i"]))

    def _play(self, smp: dict, r: np.random.Generator, strength: float = 1.0) -> np.ndarray:
        p = self.p
        glo, ghi = p.get("gain_db", [-6, 0])
        slo, shi = p.get("speed", [0.95, 1.05])
        plo, phi = self.pan_range(smp)
        x = _vary_speed(smp["audio"], float(r.uniform(slo, shi))) * 10 ** (float(r.uniform(glo, ghi)) / 20) * strength
        th = (float(r.uniform(plo, phi)) + 1) * np.pi / 4
        return x * (np.array([np.cos(th), np.sin(th)]) * np.sqrt(2))[None, :]

    def event(self):
        smp = self.free[int(self.rng.choice(len(self.free), p=self.w))]
        self.played.append(smp.get("name") or smp["i"])
        return self._play(smp, self.rng)

    def linked_event(self, cycle, e, name):
        from app.media.events import cycle_rng
        r = cycle_rng(self.seed, cycle, e["k"] + 1000 * (1 + sorted(self.links).index(name)))
        cands = [s for s in self.samples if s.get("link") == name]
        smp = cands[int(r.integers(len(cands)))]
        self.played.append(smp.get("name") or smp["i"])
        return self._play(smp, r, 0.7 + 0.3 * e["strength"])

    @property
    def played(self):
        if not hasattr(self, "_played"):
            self._played = []
        return self._played


class Channel:
    NIGHT_EARLIEST_S = 900.0  # the night never starts changing before this: previews equal the start of the final

    def __init__(self, spec: dict, sr: int, base_seed: int, scene: dict | None = None, force_s: float | None = None,
                 positions: dict | None = None, total_s: float | None = None, dawn: tuple | None = None):
        cls = {"file": FileLoopLayer, "sparse": SparseLayer}.get(spec["type"]) or GENERATORS[spec["type"]]
        seed = int(spec.get("seed", 0)) + base_seed * 1000
        params = dict(spec.get("params", {}))
        if spec["type"] in ("thunder", "fire", "sparse"):  # linked event schedules (scene.events) need the scene
            params["_scene"] = scene
        if spec["type"] in ("thunder", "sparse"):
            if force_s:  # preview: rare sounds forced in at least once
                params["_force_s"] = force_s
            if positions:
                params["_positions"] = positions
        if params.get("gust_source") == "scene" and scene:
            from app.media.wind import gust_for
            params["_gust"] = gust_for(scene, float(scene.get("loop_seconds") or 60))
        self.layer = cls(sr=sr, seed=seed, **params)
        self.gain = 10 ** (spec.get("gain_db", 0.0) / 20)
        th = (float(spec.get("pan", 0.0)) + 1) * np.pi / 4
        self.pan = np.array([np.cos(th), np.sin(th)]) * np.sqrt(2)
        self.filters = []
        if spec.get("highpass_hz"):
            self.filters.append(Filter(sos("highpass", spec["highpass_hz"], sr)))
        if spec.get("lowpass_hz"):
            self.filters.append(Filter(sos("lowpass", spec["lowpass_hz"], sr)))
        self.var_db = spec.get("variation_db", 1.5)
        self.var = SmoothRandom(np.random.default_rng(seed + 7), 1 / spec.get("variation_period_s", 45), sr)
        # Slow ebb over the hours (the rain eases off and comes back). Full strength at the start, so the preview
        # shows the loudest state and the measured loudness is never exceeded later.
        self.arc_db = max(0.0, float(spec.get("arc_db", 0.0) or 0.0))
        self.arc_w = 2 * np.pi / (max(1.0, float(spec.get("arc_period_min", 40) or 40)) * 60 * sr)
        self.arc_ph = float(np.random.default_rng(seed + 11).uniform(0, 2 * np.pi))
        self.sr, self.pos = sr, 0
        # The night moves on (the storm passes, the fire settles): once, over the whole video, this layer goes
        # down to night_db between the fractions night_from and night_until of the full length, and stays there.
        self.night_db = min(0.0, float(spec.get("night_db", 0.0) or 0.0))
        if self.night_db and total_s:
            a = max(float(spec.get("night_from", 0.3)) * total_s, self.NIGHT_EARLIEST_S)
            self.night = (a * sr, max(float(spec.get("night_until", 0.8)) * total_s, a + 60.0) * sr)
        else:
            self.night_db = 0.0
        # Heard through a window: the highs are held back, the lows come through (0 = in the room, 1 = well outside)
        # Dawn with a second picture: this layer changes by morning_db while the picture changes (dawn = start, end in s)
        self.morning_db = float(np.clip(spec.get("morning_db", 0.0) or 0.0, -60, 24)) if dawn else 0.0
        self.dawn = (dawn[0] * sr, max(dawn[1], dawn[0] + 1.0) * sr) if dawn else None
        # Follows scene.weather (same curve as the picture: lighter rain in the loops where you see less of it)
        self.weather = float(np.clip(spec.get("weather", 0.0) or 0.0, 0, 1)) if scene and scene.get("weather") else 0.0
        self.scene = scene
        self.outside = float(np.clip(spec.get("outside", 0.0) or 0.0, 0, 1))
        self.glass = Filter(sos("lowpass", 900, sr, order=1)) if self.outside else None

    def night_gain(self, pos: np.ndarray) -> np.ndarray:
        u = np.clip((pos - self.night[0]) / (self.night[1] - self.night[0]), 0, 1)
        return 10 ** (self.night_db * (u * u * (3 - 2 * u)) / 20)

    def arc(self, pos: np.ndarray) -> np.ndarray:
        """Ebb depth, 0 (full strength) to 1 (quietest), at sample positions: back at 0 every period; how deep
        each ebb goes varies from one to the next."""
        return 0.5 * (1 - np.cos(self.arc_w * pos)) * (0.75 + 0.25 * np.sin(self.arc_w * pos / 2.618 + self.arc_ph))

    def render(self, n):
        y = self.layer.render(n)
        for f in self.filters:
            y = f(y)
        if self.glass is not None:
            y = (1 - self.outside) * y + self.outside * self.glass(y)
        g = self.gain * 10 ** (self.var_db * self.var(n) / 20)
        if self.arc_db:
            g = g * 10 ** (-self.arc_db * self.arc(self.pos + np.arange(n, dtype=np.float64)) / 20)
        if self.weather:
            from app.media.events import weather_at
            t = (self.pos + np.arange(n, dtype=np.float64)) / self.sr
            g = g * (1 - self.weather * (1 - weather_at(self.scene, t, float(self.scene.get("loop_seconds") or 60))))
        if self.morning_db and self.pos + n > self.dawn[0]:  # before that moment: untouched, bit for bit
            u = np.clip((self.pos + np.arange(n, dtype=np.float64) - self.dawn[0]) / (self.dawn[1] - self.dawn[0]), 0, 1)
            g = g * 10 ** (self.morning_db * (u * u * (3 - 2 * u)) / 20)
        if self.night_db and self.pos + n > self.night[0]:  # before that moment: untouched, bit for bit
            g = g * self.night_gain(self.pos + np.arange(n, dtype=np.float64))
        self.pos += n
        return y * self.pan[None, :] * g[:, None]


class Room:
    """The room the sounds are heard in: a soft reverb on the mix (audio.room = {"amount": 0.2, "size": 0.4}).

    size 0 = small panelled study (0.3 s), 1 = big stone hall (2 s). The reverb is a convolution with a seeded
    decaying-noise response, overlap-added across chunks, so the result does not depend on the chunk size."""

    def __init__(self, spec: dict, sr: int, seed: int):
        self.amount = float(np.clip(spec.get("amount", 0.2), 0, 1))
        size = float(np.clip(spec.get("size", 0.4), 0, 1))
        rt60 = 0.3 + 1.7 * size
        n = int(sr * min(3.0, rt60 * 1.2))
        t = np.arange(n) / sr
        rng = np.random.default_rng([int(seed), 9311])
        ir = rng.standard_normal((n, 2)) * np.exp(-6.91 * t / rt60)[:, None]  # -60 dB after rt60
        ir = Filter(sos("lowpass", min(5200 - 2200 * size, 0.45 * sr), sr))(ir)  # walls and books swallow the highs
        pre = int(sr * (0.008 + 0.02 * size))  # the first reflection arrives a little later in a bigger room
        ir = np.vstack([np.zeros((pre, 2)), ir])
        self.ir = ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))
        self.tail = np.zeros((len(self.ir) - 1, 2))

    def process(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import fftconvolve
        n = len(x)
        wet = np.stack([fftconvolve(x[:, c], self.ir[:, c]) for c in (0, 1)], axis=1)
        wet[:len(self.tail)] += self.tail[:len(wet)]
        if len(self.tail) > len(wet):
            wet = np.vstack([wet, self.tail[len(wet):]])
        self.tail = wet[n:]
        return wet[:n] * self.amount


def stream(audio_cfg: dict, duration_s: float, sr: int = 48000, only_layer: str | None = None, profile: dict | None = None,
           force_s: float | None = None, stats: dict | None = None):
    """Yield (n, 2) float32 chunks of the mix. Master gain, profile low-pass and start/end fades applied.
    force_s (previews only): rare random sounds that would not occur in the first force_s seconds are played once
    anyway, so they can be heard and checked; stats["forced"] lists them. Finals never pass it."""
    layers = [l for l in audio_cfg.get("layers", []) if not l.get("mute")]
    solo = [l for l in layers if l.get("solo")]
    if solo:
        layers = solo
    if only_layer:
        layers = [l for l in audio_cfg.get("layers", []) if l["id"] == only_layer]
    base_seed = int(audio_cfg.get("seed", 1))
    chans = [Channel(l, sr, base_seed, audio_cfg.get("_scene"), force_s, audio_cfg.get("_positions"),
                     float(audio_cfg.get("_total_s") or duration_s), audio_cfg.get("_dawn")) for l in layers]
    if stats is not None:
        stats["forced"] = [{"layer": l["id"], **it} for l, c in zip(layers, chans) for it in getattr(c.layer, "forced", [])]
    master = 10 ** (audio_cfg.get("master_gain_db", 0.0) / 20)
    lp = (profile or {}).get("lowpass_hz")
    mlp = Filter(sos("lowpass", lp, sr)) if lp and not only_layer else None
    total = int(duration_s * sr)
    fi, fo = int(audio_cfg.get("fade_in_s", 4) * sr), int(audio_cfg.get("fade_out_s", 10) * sr)
    chunk = int(CHUNK_S * sr)
    done = 0
    rspec = audio_cfg.get("room") or {}
    room = Room(rspec, sr, base_seed) if float(rspec.get("amount", 0) or 0) > 0 else None
    wet_ch = [not l.get("dry") for l in layers]  # "dry": true keeps a layer out of the room (e.g. rain outside)
    while done < total:
        y = np.zeros((chunk, 2))
        send = np.zeros((chunk, 2)) if room else None
        for c, w in zip(chans, wet_ch):
            r = c.render(chunk)
            y += r
            if room and w:
                send += r
        if room:
            y += room.process(send)
        if mlp:
            y = mlp(y)
        n = min(chunk, total - done)
        y = y[:n] * master
        idx = done + np.arange(n)
        env = np.ones(n)
        if fi:
            env = np.minimum(env, np.sin(np.clip(idx / fi, 0, 1) * np.pi / 2) ** 2)
        if fo:
            env = np.minimum(env, np.sin(np.clip((total - idx) / fo, 0, 1) * np.pi / 2) ** 2)
        y *= env[:, None]
        done += n
        yield y.astype(np.float32)


def render_wav(audio_cfg: dict, duration_s: float, out: Path, sr=48000, only_layer=None, profile=None,
               stats: dict | None = None, force_s: float | None = None) -> Path:
    data = np.concatenate(list(stream(audio_cfg, duration_s, sr, only_layer, profile, force_s=force_s, stats=stats)))
    peak = float(np.abs(data).max()) if len(data) else 0.0
    scale = 1.0
    if only_layer and peak > 0.98:  # stems are for listening only; keep them unclipped
        scale = 0.98 / peak
        data *= scale
    if stats is not None:
        stats["scale"] = scale
    wavfile.write(out, sr, data)
    return out


def safety_limit(x: np.ndarray, ceiling_db: float) -> np.ndarray:
    """Smooth soft-knee limiter for previews/finals (sample peak, applied before AAC encode)."""
    c = 10 ** (ceiling_db / 20)
    knee = 0.8 * c
    a = np.abs(x)
    over = a > knee
    y = x.copy()
    y[over] = np.sign(x[over]) * (knee + (c - knee) * np.tanh((a[over] - knee) / (c - knee)))
    return y


class TruePeakLimiter:
    """Streaming look-ahead true-peak limiter.

    Peaks are estimated on a 4x oversampled signal (catches inter-sample peaks). The gain needed to keep each
    sample under the ceiling is spread over a short look-ahead/release window (min filter, then a moving
    average no wider than that window), so a pop is turned down smoothly instead of being cut flat. Output
    has exactly the same length and timing as the input; state carries across chunks, so the result does
    not depend on how the stream is chunked except at the very ends.
    """

    def __init__(self, ceiling_db: float, sr: int = 48000, lookahead_ms: float = 5.0):
        self.c = 10 ** (ceiling_db / 20)
        self.L = max(8, int(sr * lookahead_ms / 1000))
        self.hold = 2 * self.L + 32  # samples kept back until their future context is known
        self.prev = np.zeros((0, 2))
        self.pend = np.zeros((0, 2))
        self.sr, self.done, self.reduced = sr, 0, {}  # second -> lowest gain used in it (only where it worked)

    def _gain(self, x: np.ndarray) -> np.ndarray:
        from scipy.ndimage import minimum_filter1d, uniform_filter1d
        over = signal.resample_poly(x, 4, 1, axis=0)
        tp = np.abs(over[: len(x) * 4]).reshape(len(x), 4, 2).max(axis=(1, 2))
        tp = np.maximum(tp, np.abs(x).max(axis=1))
        g = np.minimum(1.0, self.c / np.maximum(tp, 1e-12))
        g = minimum_filter1d(g, size=2 * self.L + 1, mode="nearest")
        return np.minimum(uniform_filter1d(g, size=self.L | 1, mode="nearest"), 1.0)

    def _run(self, x: np.ndarray, final: bool) -> np.ndarray:
        a = len(self.prev)
        b = len(x) if final else max(a, len(x) - self.hold)
        if b <= a:
            return np.zeros((0, 2))
        g = self._gain(x)
        out = x[a:b] * g[a:b, None]
        for s0 in range(0, b - a, self.sr):  # which seconds the limiter turned down, and how far
            lo = float(g[a + s0:min(b, a + s0 + self.sr)].min())
            if lo < 0.989:  # more than 0.1 dB
                sec = (self.done + s0) // self.sr
                self.reduced[sec] = min(lo, self.reduced.get(sec, 1.0))
        self.done += b - a
        self.prev = x[max(0, b - self.hold):b]
        self.pend = x[b:]
        return out

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.concatenate([self.prev, self.pend, chunk.astype(np.float64)])
        return self._run(x, final=False).astype(np.float32)

    def flush(self) -> np.ndarray:
        if not len(self.pend):
            return np.zeros((0, 2), np.float32)
        pad = np.zeros((self.hold, 2))
        x = np.concatenate([self.prev, self.pend, pad])
        n = len(self.pend)
        out = self._run(x, final=True)[:n]
        self.pend = np.zeros((0, 2))
        return out.astype(np.float32)


def limited(chunks, ceiling_db: float, sr: int = 48000, stats: dict | None = None):
    """Wrap a chunk stream with the true-peak limiter (yields the same total number of samples).
    stats["limiter"]: the seconds in which it turned the mix down by more than 0.1 dB, as {second: dB}."""
    lim = TruePeakLimiter(ceiling_db, sr)
    if stats is not None:
        stats["limiter"] = lim.reduced  # filled while the stream is consumed
    for c in chunks:
        y = lim.process(c)
        if len(y):
            yield y
    y = lim.flush()
    if len(y):
        yield y
