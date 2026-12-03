"""Audio check for the preview mix: measured numbers against the profile, layer balance, recording length,
and a verdict. Deterministic measurements (FFmpeg EBU R128 + sample analysis), no AI involved."""
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from app.media.rendering import ffmpeg as ff

BACKGROUND_TYPES = {"noise", "wind", "ventilation", "drone", "hum"}  # beds that shouldn't cover the main sound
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


def check(mix: Path, stems: list[tuple[dict, Path, float]], profile: dict, recording_durations: dict[str, float],
          fade_in_s: float = 4.0) -> dict:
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
    # Main sound: an imported recording, else the loudest foreground layer (rain, ocean, fire, ...).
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
    elif stems and not audible:
        add("error", "All layers are silent", None)

    for lid, dur in recording_durations.items():
        if dur < 60:
            add("error", f"Recording '{lid}' is only {dur:.0f} s", "It repeats every minute; use a longer recording")
        elif dur < MIN_RECORDING_S:
            add("warn", f"Recording '{lid}' is {dur / 60:.1f} min", "Repetition may be noticeable over hours; 5+ min is better")
        else:
            add("ok", f"Recording '{lid}' is {dur / 60:.1f} min (repeats rarely)", None)

    errors = [i for i in items if i["level"] == "error"]
    warns = [i for i in items if i["level"] == "warn"]
    verdict = ("fix" if errors else "check" if warns else "ready")
    text = {"fix": "Fix this first", "check": "Check the warnings, then listen",
            "ready": "Ready to approve (after you listen with headphones)"}[verdict]
    return {"verdict": verdict, "verdict_text": text, "metrics": metrics, "layers": layers, "items": items}
