"""Audio check for the preview mix: measured numbers against the profile, layer balance, recording length,
and a verdict. Deterministic measurements (FFmpeg EBU R128 + sample analysis), no AI involved."""
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from app.media.rendering import ffmpeg as ff

BACKGROUND_TYPES = {"noise", "wind", "ventilation", "drone", "hum"}  # beds that shouldn't cover the main sound
TRANSIENT_DB = 12.0   # a 20 ms burst this far above the surrounding 2 s level counts as a clunk/knock
QUIET_DB = 10.0       # a 2 s+ stretch this far below the recording's median level counts as a quiet stretch
MIN_RECORDING_S = 300  # shorter recordings repeat often enough to be noticed over hours
LOUDNESS_TOLERANCE = 1.5
LRA_MAX = 15.0


def _db(x: float) -> float | None:
    return round(20 * np.log10(x), 1) if x > 0 else None


def _flat_tops(y: np.ndarray, peak: float) -> int:
    """Number of runs of >= 3 identical samples at the peak level: the signature of hard clipping."""
    if peak <= 0:
        return 0
    a = np.abs(y).max(axis=1)
    at = np.isclose(a, peak, rtol=0, atol=peak * 1e-4)
    runs, n = 0, 0
    for v in at:
        n = n + 1 if v else 0
        if n == 3:
            runs += 1
    return runs


def accent_events(cfg: dict, audio_cfg: dict, preview_s: float, fade_in_s: float) -> dict | None:
    """Find sound events in an accent recording (e.g. bells ringing 25 s out of 12 min) and where they land in
    the preview, given the layer's seeded start offset."""
    import subprocess

    from app.config.settings import get_settings
    from app.media.mixing.mixer import FileLoopLayer
    path = Path((cfg.get("params") or {}).get("path", ""))
    if not path.is_file():
        return None
    raw = subprocess.run([get_settings().ffmpeg, "-v", "error", "-i", str(path), "-t", "900", "-ac", "1", "-ar", "8000",
                          "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, np.float32)
    if len(x) < 8000:
        return None
    hop = 400  # 50 ms at 8 kHz
    rms = np.sqrt(np.add.reduceat(x.astype(np.float64) ** 2, np.arange(0, len(x) - hop, hop)) / hop + 1e-12)
    db = 20 * np.log10(rms)
    thr = max(np.median(db) + 12, -50)
    active = db > thr
    starts = np.nonzero(active & ~np.r_[False, active[:-1]])[0] * hop / 8000
    active_s = float(active.sum() * hop / 8000)
    file_s = len(x) / 8000
    if not len(starts):
        return {"level": "warn", "summary": "no clear events found", "detail": "Is this really an accent (bells, birds)?"}
    # where does playback start in the file? (same seed as the mixer's Channel)
    layer = FileLoopLayer(sr=48000, seed=int(cfg.get("seed", 0)) + int(audio_cfg.get("seed", 1)) * 1000, **cfg["params"])
    loop_s, pos_s = len(layer.loop) / 48000, layer.pos / 48000
    in_preview = sorted(((s - pos_s) % loop_s) for s in starts if ((s - pos_s) % loop_s) < preview_s)
    summary = f"{active_s:.0f} s of sound in {file_s / 60:.1f} min, {len(starts)} events"
    if not in_preview:
        return {"level": "warn", "summary": summary, "detail": "No event in the preview: you won't hear it before approving. "
                                                               "Change the layer's seed to move the start point"}
    first = in_preview[0]
    if first < fade_in_s + 1:
        return {"level": "warn", "summary": summary, "detail": f"First event at {first:.1f} s falls in the fade-in"}
    return {"level": "ok", "summary": summary, "detail": f"first event in the preview at {first:.1f} s"}


def _fmt(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def recording_issues(y: np.ndarray, sr: int, segments=None) -> dict:
    """Find what makes a recording loop badly: loud transients (clunks), quiet stretches and a fade-out at the end.
    y: mono samples. Times are in the original recording. With segments, only issues inside them count."""
    hop = max(1, int(0.02 * sr))
    n = len(y) // hop
    if n < 100:
        return {"transients": [], "quiet": [], "fade_out": None}
    db = 10 * np.log10(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    t = (np.arange(n) + 0.5) * hop / sr
    inside = np.ones(n, bool)
    if segments:
        inside = np.zeros(n, bool)
        for sg in segments:
            inside |= (t >= sg[0]) & (t <= sg[1])
    med = float(np.median(db[inside])) if inside.any() else float(np.median(db))
    # short bursts only: well above the level just before AND just after (a step into a louder or quieter
    # part is not a clunk)
    k4 = 20
    mean = np.convolve(np.pad(db, (k4 + 5, k4 + 5), mode="edge"), np.ones(k4) / k4, mode="valid")
    before, after = mean[: n], mean[2 * 5 + k4: 2 * 5 + k4 + n]
    hits = np.nonzero((db - np.maximum(before, after) > TRANSIENT_DB) & inside & (db > med - 3))[0]
    transients, last = [], -1e9
    for i in hits:
        if t[i] - last > 0.5:
            transients.append(round(float(t[i]), 2))
        last = t[i]
    sec = int(1.0 / 0.02)
    m1 = np.convolve(db, np.ones(sec) / sec, mode="same")
    low = (m1 < med - QUIET_DB) & inside
    quiet, i = [], 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            if (j - i) * hop / sr >= 2.0:
                quiet.append([round(float(t[i]), 1), round(float(t[j - 1]), 1)])
            i = j
        else:
            i += 1
    fade = None
    end = np.nonzero(inside)[0]
    if len(end) > 10 * sec:
        tail = m1[end[-10 * sec]:end[-1] + 1]
        if tail[-sec:].mean() < med - 6 and np.polyfit(np.arange(len(tail)), tail, 1)[0] < 0:
            fade = round(float(t[end[-10 * sec]]), 1)
    return {"transients": transients, "quiet": quiet, "fade_out": fade}


def _decode_mono(path: Path, sr: int = 8000, max_s: int = 900) -> np.ndarray:
    import subprocess
    from app.config.settings import get_settings
    raw = subprocess.run([get_settings().ffmpeg, "-v", "error", "-i", str(path), "-t", str(max_s), "-f", "f32le", "-ac", "1",
                          "-ar", str(sr), "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def stereo_balance(path: Path, fade_in_s: float = 0.0) -> float | None:
    """Left minus right loudness of a stem in dB (+ = leans left), after the fade-in; None when silent."""
    sr, y = wavfile.read(path)
    if y.ndim != 2 or y.shape[1] != 2:
        return None
    y = y[int(fade_in_s * sr):].astype(np.float64)
    l_rms, r_rms = np.sqrt((y[:, 0] ** 2).mean()) if len(y) else 0, np.sqrt((y[:, 1] ** 2).mean()) if len(y) else 0
    if min(l_rms, r_rms) <= 1e-7:
        return None
    return round(float(20 * np.log10(l_rms / r_rms)), 2)


def check(mix: Path, stems: list[tuple[dict, Path, float]], profile: dict, recording_durations: dict[str, float],
          fade_in_s: float = 4.0, audio_cfg: dict | None = None, forced: list | None = None) -> dict:
    """stems: (layer config, stem path, scale applied to the stem file for listening)."""
    items = []

    def add(level, label, detail):
        items.append({"level": level, "check": label, "detail": detail})

    L = ff.loudness(mix)
    sr, y = wavfile.read(mix)
    y = y.astype(np.float64)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    target, tp_max = profile.get("target_lufs", -20.0), profile.get("true_peak_db", -2.0)
    I, TP, LRA = L["integrated_lufs"], L["true_peak_db"], L["lra"]
    metrics = {"integrated_lufs": I, "true_peak_db": TP, "sample_peak_db": _db(peak), "lra": LRA,
               "target_lufs": target, "true_peak_max_db": tp_max}

    add("ok" if I is not None and abs(I - target) <= LOUDNESS_TOLERANCE else "error",
        f"Loudness {I} LUFS (target {target} ± {LOUDNESS_TOLERANCE})", None)
    add("ok" if TP is not None and TP <= tp_max else "error",
        f"True peak {TP} dBTP (max {tp_max})", "Peaks above this can distort on some devices" if TP is not None and TP > tp_max else None)
    clips = _flat_tops(y, peak)
    add("ok" if clips == 0 else "error", f"No clipped (flat-topped) peaks", f"{clips} clipped peaks" if clips else None)
    add("ok" if (LRA or 0) <= LRA_MAX else "warn", f"Loudness range {LRA} LU (max {LRA_MAX})",
        "Volume swings a lot; may disturb sleep" if (LRA or 0) > LRA_MAX else None)
    start = int(fade_in_s * sr) + sr // 2
    body = y[start:] if len(y) > start else y
    if len(body):
        frames = body[: len(body) // (sr // 2) * (sr // 2)].reshape(-1, sr // 2, y.shape[1])
        rms = np.sqrt((frames ** 2).mean(axis=(1, 2)))
        quiet = int((rms < 10 ** (-60 / 20)).sum())
        add("ok" if quiet == 0 else "warn", "No silent gaps after the fade-in",
            f"{quiet / 2:.1f} s below -60 dBFS" if quiet else None)

    # Layer balance: loudness of each layer as it sits in the mix (stem scale undone)
    layers = []
    for cfg, path, scale in stems:
        sl = ff.loudness(path)["integrated_lufs"]
        lufs = None if sl is None else round(sl - 20 * np.log10(scale), 1)
        layers.append({"id": cfg["id"], "type": cfg["type"], "lufs_in_mix": lufs})
    audible = [l for l in layers if l["lufs_in_mix"] is not None]
    roles = {cfg["id"]: cfg.get("role") for cfg, _, _ in stems}
    for l in layers:
        l["role"] = roles.get(l["id"])
    if any(roles.values()) and audible:
        # Role-based balance: textures sit under the bed; accents (bells, birds) may peak above it.
        beds = [l for l in audible if l["role"] in ("bed", "main")]
        ref = max(beds, key=lambda l: l["lufs_in_mix"]) if beds else None
        if ref is None:
            add("warn", "No layer marked as 'bed'", "Mark the continuous base sound (e.g. wind, fire) as bed")
        else:
            ref["main"] = True
            for l in audible:
                if l is ref:
                    continue
                gap = round(l["lufs_in_mix"] - ref["lufs_in_mix"], 1)
                l["vs_main_db"] = gap
                if l["role"] == "texture" and gap > 3:
                    add("warn", f"Texture '{l['id']}' vs bed '{ref['id']}'", f"{gap} dB louder; textures should sit under the bed")
                elif l["role"] in ("bed", "main", None) and l["type"] in BACKGROUND_TYPES and gap > 0:
                    add("warn", f"Layer '{l['id']}' vs bed '{ref['id']}'", f"{gap} dB louder than the bed")
            if not any(i["check"].startswith(("Texture", "Layer '")) for i in items):
                add("ok", f"Layer roles balanced around bed '{ref['id']}'", None)
    elif stems and not audible:
        add("error", "All layers are silent", None)
    else:
        # No roles: an imported recording, else the loudest foreground layer, is the main sound.
        # Pure ambient beds (hum, drone, ventilation) have no single main sound, so balance isn't judged.
        foreground = [l for l in audible if l["type"] not in BACKGROUND_TYPES]
        main = next((l for l in audible if l["type"] == "file"), None) or (
            max(foreground, key=lambda l: l["lufs_in_mix"]) if foreground else None)
        if not main and audible:
            add("ok", "Ambient bed without a single main sound (balance by ear)", None)
        if main:
            main["main"] = True
            for l in audible:
                if l is main:
                    continue
                gap = round(l["lufs_in_mix"] - main["lufs_in_mix"], 1)
                l["vs_main_db"] = gap
                if l["type"] in BACKGROUND_TYPES and gap > -6:
                    add("warn" if gap <= 0 else "error",
                        f"Background layer '{l['id']}' vs main sound '{main['id']}'",
                        f"only {abs(gap)} dB quieter" if gap <= 0 else f"{gap} dB LOUDER than the main sound: lower it")
            if not any(i["check"].startswith("Background layer") for i in items):
                add("ok", f"Main sound '{main['id']}' leads the mix", None)

    # Stereo balance: left vs right loudness per 5 s window
    if y.ndim == 2 and y.shape[1] == 2 and len(y) >= sr:
        win = 5 * sr
        worst = 0.0
        for i in range(0, len(y) - sr, win):
            seg = y[i:i + win]
            l_rms, r_rms = np.sqrt((seg[:, 0] ** 2).mean()), np.sqrt((seg[:, 1] ** 2).mean())
            if min(l_rms, r_rms) > 1e-5:
                worst = max(worst, abs(20 * np.log10(l_rms / r_rms)))
        metrics["stereo_imbalance_db"] = round(worst, 2)
        # which layer leans: per stem, left minus right over the whole preview (louder layers matter more)
        by_id = {l["id"]: l for l in layers}
        leaning = []
        for cfg, path, _ in stems:
            try:
                b = stereo_balance(path, fade_in_s)
            except Exception:  # noqa: BLE001
                b = None
            if cfg["id"] in by_id:
                by_id[cfg["id"]]["balance_db"] = b
            if b is not None and abs(b) > 1.0:
                leaning.append((cfg["id"], b, by_id.get(cfg["id"], {}).get("lufs_in_mix")))
        leaning.sort(key=lambda x: -(abs(x[1]) + (x[2] or -60) / 10))
        who = "; ".join(f"'{i}' leans {abs(b):.1f} dB {'left' if b > 0 else 'right'}" for i, b, _ in leaning)
        add("ok" if worst <= 1.0 else "warn", f"Stereo balance within 1 dB per 5 s (worst {worst:.1f} dB)",
            None if worst <= 1.0 else ("Caused by: " + who + ". Use 'Auto centre' or change that layer's pan"
                                       if who else "One side is louder; no single layer leans more than 1 dB, "
                                                   "so it comes from when sounds happen (check the occasional sounds' pan)"))
        strong = [x for x in leaning if abs(x[1]) > 2.0]
        if worst <= 1.0 and strong:
            add("warn", "Layers that lean to one side",
                "; ".join(f"'{i}' leans {abs(b):.1f} dB {'left' if b > 0 else 'right'}" for i, b, _ in strong) +
                " (the mix still balances)")

    # Accent recordings: where are the actual events, and does the preview contain one?
    for cfg, _, _ in stems:
        if cfg.get("role") == "accent" and cfg.get("type") == "file":
            ev = accent_events(cfg, audio_cfg or {}, len(y) / sr, fade_in_s)
            if ev is None:
                continue
            add(ev["level"], f"Accent '{cfg['id']}': {ev['summary']}", ev.get("detail"))

    # Recordings: clunks, quiet stretches and fade-outs loop badly; list where they are so they can be cut out
    for cfg, _, _ in stems:
        if cfg.get("type") != "file" or not (cfg.get("params") or {}).get("path"):
            continue
        try:
            iss = recording_issues(_decode_mono(Path(cfg["params"]["path"])), 8000, cfg["params"].get("segments"))
        except Exception:
            continue
        found = []
        if iss["transients"]:
            more = f" (+{len(iss['transients']) - 12} more)" if len(iss["transients"]) > 12 else ""
            found.append("loud transients at " + ", ".join(_fmt(x) for x in iss["transients"][:12]) + more)
        if iss["quiet"]:
            found.append("quiet stretches " + ", ".join(f"{_fmt(a)}-{_fmt(b)}" for a, b in iss["quiet"][:8]))
        if iss["fade_out"] is not None:
            found.append(f"fades out from {_fmt(iss['fade_out'])}")
        where = "inside the selected segments" if cfg["params"].get("segments") else "in the recording"
        if found:
            add("warn", f"Recording '{cfg['id']}': {len(iss['transients'])} transient(s), {len(iss['quiet'])} quiet stretch(es)"
                        f"{', fade-out' if iss['fade_out'] is not None else ''} {where}",
                "; ".join(found) + ". Cut them out with params.segments [[start_s, end_s], ...] (times in the recording)")
        else:
            add("ok", f"Recording '{cfg['id']}': no clunks, quiet stretches or fade-out {where}", None)

    for lid, dur in recording_durations.items():
        if dur < 60:
            add("error", f"Recording '{lid}' is only {dur:.0f} s", "It repeats every minute; use a longer recording")
        elif dur < MIN_RECORDING_S:
            add("warn", f"Recording '{lid}' is {dur / 60:.1f} min", "Repetition may be noticeable over hours; 5+ min is better")
        else:
            add("ok", f"Recording '{lid}' is {dur / 60:.1f} min (repeats rarely)", None)

    if forced:
        add("ok", "Rare sounds placed in this preview so you can hear them",
            ", ".join(f"{f['name']} ({f['layer']}) at {_fmt(f['t'])}" for f in forced) +
            ". They would not have occurred in this preview by chance; the final plays them at their normal random rate")

    errors = [i for i in items if i["level"] == "error"]
    warns = [i for i in items if i["level"] == "warn"]
    verdict = ("fix" if errors else "check" if warns else "ready")
    text = {"fix": "Fix this first", "check": "Check the warnings, then listen",
            "ready": "Ready to approve (after you listen with headphones)"}[verdict]
    return {"verdict": verdict, "verdict_text": text, "metrics": metrics, "layers": layers, "items": items}
