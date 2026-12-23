"""Scene recipes: the reusable part of a finished project (effects, look, camera, linked events, generated sound),
saved as workspace/recipes/<name>.json and applied to another project.

Not in a recipe, because they belong to one image or one project's files: mask shapes, footage overlays, pan
layers, imported sounds and the depth map. Applying keeps those as the target project has them."""
import copy
import json
import re
from pathlib import Path

from app.services import workspace as wsp

FILE_EFFECTS = ("video_overlay", "pan_layer")
FILE_LAYERS = ("file", "sparse")
MASK_PARAMS = ("spill_mask", "lit_by")


def _dir() -> Path:
    d = wsp.ws() / "recipes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(name: str) -> Path:
    clean = re.sub(r"[^A-Za-z0-9 _-]+", "", name or "").strip()[:60]
    if not clean:
        raise ValueError("Give the recipe a name (letters, digits, spaces)")
    return _dir() / f"{clean}.json"


def _bound(e: dict) -> bool:
    return e.get("type") in FILE_EFFECTS or bool(e.get("attach_to"))


def mask_names(effects: list[dict]) -> list[str]:
    names = set()
    for e in effects:
        if isinstance(e.get("mask"), str):
            names.add(e["mask"])
        for k in MASK_PARAMS:
            v = (e.get("params") or {}).get(k)
            if isinstance(v, str) and v not in ("glow", "lights"):
                names.add(v)
    return sorted(names)


def extract(data: dict) -> dict:
    anim, audio = data.get("animation") or {}, data.get("audio") or {}
    effects = []
    for e in anim.get("effects", []):
        if _bound(e):
            continue
        e = copy.deepcopy(e)
        (e.get("params") or {}).pop("follows", None)  # points at a footage clip of the source project
        if not isinstance(e.get("mask"), (str, type(None))):
            e["mask"] = None  # an inline mask shape belongs to the source image
        effects.append(e)
    cam = {k: v for k, v in (anim.get("camera") or {}).items() if k != "depth"}
    return {"version": 1, "effects": effects, "look": copy.deepcopy(anim.get("look")), "camera": cam or None,
            "grain": anim.get("grain"), "scene": copy.deepcopy({k: v for k, v in data["scene"].items() if k != "daylight"} if data.get("scene") else data.get("scene")),  # daylight is a choice per video
            "audio": {**{k: copy.deepcopy(v) for k, v in audio.items() if k != "layers"},
                      "layers": [copy.deepcopy(l) for l in audio.get("layers", []) if l.get("type") not in FILE_LAYERS]},
            "masks_needed": mask_names(effects),
            "left_out": [e.get("id") or e["type"] for e in anim.get("effects", []) if _bound(e)]
                        + [l["id"] for l in audio.get("layers", []) if l.get("type") in FILE_LAYERS]}


def save(name: str, data: dict, source: str) -> dict:
    rec = {"name": _path(name).stem, "from_project": source, **extract(data)}
    _path(name).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def load(name: str) -> dict:
    p = _path(name)
    if not p.exists():
        raise ValueError(f"No recipe named '{name}'")
    return json.loads(p.read_text(encoding="utf-8"))


def listing() -> list[dict]:
    out = []
    for p in sorted(_dir().glob("*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"name": p.stem, "from_project": r.get("from_project"), "masks_needed": r.get("masks_needed", []),
                    "effects": [e.get("id") or e.get("type") for e in r.get("effects", [])],
                    "layers": [l.get("id") for l in (r.get("audio") or {}).get("layers", [])],
                    "left_out": r.get("left_out", [])})
    return out


def delete(name: str):
    _path(name).unlink(missing_ok=True)


def merged(data: dict, rec: dict) -> tuple[dict, dict, dict | None]:
    """(animation, audio, scene) of a project after applying a recipe: the recipe's settings plus the project's
    own file-bound parts (masks, footage, pan layers, imported sounds, depth map, crop)."""
    anim, audio = copy.deepcopy(data.get("animation") or {}), copy.deepcopy(data.get("audio") or {})
    keep = [e for e in anim.get("effects", []) if _bound(e)]
    anim["effects"] = [e for e in keep if e.get("type") == "pan_layer"] + copy.deepcopy(rec.get("effects", [])) \
        + [e for e in keep if e.get("type") != "pan_layer"]
    depth = (anim.get("camera") or {}).get("depth")
    for k in ("look", "camera"):
        anim.pop(k, None)
        if rec.get(k):
            anim[k] = copy.deepcopy(rec[k])
    if anim.get("camera"):
        if depth or anim.get("depth"):
            anim["camera"]["depth"] = depth or anim["depth"]
        else:
            anim["camera"].pop("parallax", None)  # no depth map for this image yet
    if not anim.get("depth"):
        for e in anim["effects"]:  # glow shape needs this image's depth map
            (e.get("params") or {}).pop("shape", None)
    if rec.get("grain") is not None:
        anim["grain"] = rec["grain"]
    r_audio = rec.get("audio") or {}
    audio = {**audio, **{k: v for k, v in r_audio.items() if k != "layers"},
             "layers": copy.deepcopy(r_audio.get("layers", []))
             + [l for l in audio.get("layers", []) if l.get("type") in FILE_LAYERS]}
    return anim, audio, copy.deepcopy(rec.get("scene"))
