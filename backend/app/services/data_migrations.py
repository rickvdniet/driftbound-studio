"""Pure data migrations for project JSON, used by Alembic revisions (and testable on their own).

Hashes are recomputed with the same formula as state_machine.config_hash (kept inline so old migrations keep
working if that module changes)."""
import copy
import hashlib
import json

GEOMETRY_KEYS = ("width", "height", "fps", "loop_seconds")


def _hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# Frozen copies of the length params (defaults in px of the frame they were applied to). Kept here, not imported,
# so these migrations behave the same if the live tables in effects.py change later.
SHIMMER_LENGTHS = {"shimmer": {"amplitude": 3.0, "speed": 8.0}}
EFFECT_LENGTHS = {
    "particles": {"size": (1.0, 4.0), "speed": (20.0, 80.0), "wind": 0.0, "sway": 6.0},
    "fog": {"speed": 6.0, "speed_y": 0.0},
    "caustics": {"speed": 10.0},
    "stars": {"radius": (0.4, 1.4)},
    "window_droplets": {"radius": (1.5, 6.0), "slide_speed": (25.0, 70.0)},
}


def _scale(v, k):
    return [float(x) * k for x in v] if isinstance(v, (list, tuple)) else float(v) * k


def _convert_lengths(data: dict, to_frac: bool, table: dict) -> tuple[dict, dict]:
    """Convert length params of the effect types in `table` between legacy pixels and fractions of the frame width.

    Legacy pixel values were applied in pixels of the frame being rendered; the project's final render runs at
    data.render.width, so px / width keeps that render the same. Every length param is written explicitly
    (defaults included), because a missing value now means the default @1920, not @render width.
    Returns (new_data, {old_hash: new_hash}) for the stored preview fingerprints, so approvals stay valid."""
    anim = (data or {}).get("animation") or {}
    width = float(((data or {}).get("render") or {}).get("width") or 1920)
    new_anim = copy.deepcopy(anim)
    changed = False
    for e in new_anim.get("effects", []):
        lengths = table.get(e.get("type"))
        if not lengths:
            continue
        p = dict(e.get("params") or {})
        is_frac = p.get("units") == "frac"
        if to_frac and not is_frac:
            for k, d in lengths.items():
                p[k] = _scale(p.get(k, d), 1 / width)
            p["units"] = "frac"
        elif not to_frac and is_frac:
            for k, d in lengths.items():
                p[k] = _scale(p[k], width) if k in p else _scale(d, width / 1920)
            p.pop("units", None)
        else:
            continue
        e["params"] = p
        changed = True
    if not changed:
        return data, {}
    new = dict(data, animation=new_anim)
    img, audio = data.get("approved_image_asset_id"), data.get("audio")
    geom = {k: (data.get("render") or {}).get(k) for k in GEOMETRY_KEYS}
    hp_old, hp_new = _hash(img, anim, audio), _hash(img, new_anim, audio)
    hv_old, hv_new = _hash(img, anim, geom), _hash(img, new_anim, geom)
    if new.get("preview_hash") == hp_old:
        new["preview_hash"] = hp_new
    qa = new.get("qa_auto")
    if isinstance(qa, dict):
        qa = dict(qa)
        if qa.get("preview_hash") == hp_old:
            qa["preview_hash"] = hp_new
        if qa.get("visual_hash") == hv_old:
            qa["visual_hash"] = hv_new
        new["qa_auto"] = qa
    return new, {hp_old: hp_new}


def shimmer_to_fractions(data: dict) -> tuple[dict, dict]:
    return _convert_lengths(data, True, SHIMMER_LENGTHS)


def shimmer_to_pixels(data: dict) -> tuple[dict, dict]:
    return _convert_lengths(data, False, SHIMMER_LENGTHS)


def effect_lengths_to_fractions(data: dict) -> tuple[dict, dict]:
    """Particles, fog, caustics, stars and window droplets: pixels -> fractions of the frame width."""
    return _convert_lengths(data, True, EFFECT_LENGTHS)


def effect_lengths_to_pixels(data: dict) -> tuple[dict, dict]:
    return _convert_lengths(data, False, EFFECT_LENGTHS)
