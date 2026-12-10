"""Pure data migrations for project JSON, used by Alembic revisions (and testable on their own).

Hashes are recomputed with the same formula as state_machine.config_hash (kept inline so old migrations keep
working if that module changes)."""
import copy
import hashlib
import json

GEOMETRY_KEYS = ("width", "height", "fps", "loop_seconds")


def _hash(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _convert_shimmer(data: dict, to_frac: bool) -> tuple[dict, dict]:
    """Convert shimmer amplitude/speed between legacy pixels and fractions of the frame width.

    Legacy pixel values were applied in pixels of the frame being rendered; the project's final render runs at
    data.render.width, so px / width keeps that render identical. Returns (new_data, {old_hash: new_hash}) for
    the stored preview fingerprints, so approvals of an unchanged-looking preview stay valid."""
    anim = (data or {}).get("animation") or {}
    width = float(((data or {}).get("render") or {}).get("width") or 1920)
    new_anim = copy.deepcopy(anim)
    changed = False
    for e in new_anim.get("effects", []):
        if e.get("type") != "shimmer":
            continue
        p = dict(e.get("params") or {})
        is_frac = p.get("units") == "frac"
        if to_frac and not is_frac:
            p["amplitude"] = float(p.get("amplitude", 3.0)) / width
            p["speed"] = float(p.get("speed", 8.0)) / width
            p["units"] = "frac"
        elif not to_frac and is_frac:
            p["amplitude"] = float(p.get("amplitude", 3.0 / 1920)) * width
            p["speed"] = float(p.get("speed", 8.0 / 1920)) * width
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
    return _convert_shimmer(data, to_frac=True)


def shimmer_to_pixels(data: dict) -> tuple[dict, dict]:
    return _convert_shimmer(data, to_frac=False)
