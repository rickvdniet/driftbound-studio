"""Effect catalog: what the renderer supports, built from each effect class's PARAMS schema.

Used by GET /api/effects, by config validation on PUT /config and by frame-preview overrides, so the three
can never disagree with the renderer about which parameters exist.
"""
import copy
import difflib
import math
import re

from app.media.animation.effects import EFFECTS, LENGTH_PARAMS, REFERENCE_WIDTH, Effect
from app.media.rendering.look import LOOK_KEYS

COMMON_PARAMS = {
    "intensity": {"type": "number", "default": 1.0, "min": 0, "max": 5, "description": "Overall strength multiplier"},
    "behind": {"type": "number", "default": None, "min": 0, "max": 1,
               "description": "Draw this effect behind everything nearer than this depth (0 = far, 1 = near; needs a depth "
                              "map). Dust at 0.6 drifts behind the armchair, fog at 0.3 behind the near trees"},
}
EFFECT_KEYS = {"type", "id", "mask", "params", "seed", "enabled", "attach_to", "morning"}
COLOR_RE = re.compile(r"^#?[0-9A-Fa-f]{6}$")

ANIMATION_KEYS = {
    "effects": {"type": "list", "description": "Effects; see effects[]"},
    "masks": {"type": "object", "description": "Named masks: {polygons: [[[x, y], ...]], png, rect, invert, feather}"},
    "grain": {"type": "number", "default": 0.0, "min": 0, "max": 0.05,
              "description": "Film grain against banding (0.002 ≈ 2x file size, 0.005 ≈ 8x)"},
    "grain_seed": {"type": "integer", "default": 1},
    "fit": {"type": "string", "enum": ["cover", "pad"], "default": "cover"},
    "focus": {"type": "point", "default": [0.5, 0.5], "description": "Crop focus for fit=cover, fractions of the image"},
    "camera": {"type": "object", "default": None,
               "description": "Very slow camera move (off when omitted): {zoom: 0.012 (max 0.02 = 2%), focus: [x, y] "
                              "point it pushes towards, drift: 0..1 sideways drift inside the zoom margin, cycles: 1}. "
                              "Returns exactly to the start frame at the loop point. With parallax (0..1) and depth "
                              "(workspace path of a depth PNG, white = near) near things move more than far things"},
    "depth": {"type": "string", "default": None,
              "description": "Workspace path of the image's depth map (PNG, white = near); used by glow shape and camera parallax"},
    "look": {"type": "object", "default": None,
             "description": "Finishing pass over the whole frame (off when omitted): {bloom: 0..1 glow around lights, "
                            "bloom_threshold: 0.4, vignette: 0..1, warmth: -1..1, saturation: -1..1, contrast: 0..1}"},
}
CAMERA_KEYS = {"zoom": (0, 0.02), "focus": None, "drift": (0, 1), "cycles": (1, 8), "parallax": (0, 1),
               "depth": None}
RENDER_KEYS = {
    "width": {"type": "integer", "description": "Output width (16:9 with height)"},
    "height": {"type": "integer", "enum": [1080, 1440, 2160]},
    "fps": {"type": "integer"},
    "loop_seconds": {"type": "number", "min": 2, "max": 600, "unit": "s",
                     "description": "One visual loop; a whole number of frames. The preview is one loop by default"},
    "duration_hours": {"type": "number", "min": 0, "unit": "h"},
}
UNIT_NOTES = {
    "length": "fraction of the frame width with params.units = \"frac\", else px of a 1920-wide frame (defaults shown in px @1920)",
    "length/s": "as length, per second",
    "frac": "fraction of the frame width", "frac_h": "fraction of the frame height", "alpha": "0..1",
}


def _schema(cls) -> dict:
    return {**COMMON_PARAMS, **cls.PARAMS}


def _description(cls) -> str:
    doc = (cls.__doc__ or "").strip().split("\n\n")[0]
    return " ".join(doc.split())


def catalog(render_settings: dict | None = None) -> dict:
    effects = []
    for t, cls in EFFECTS.items():
        effects.append({"type": t, "description": _description(cls), "needs_mask": bool(cls.NEEDS_MASK),
                        "params": _schema(cls), "not_supported": list(cls.NOT_SUPPORTED),
                        "length_params": sorted(LENGTH_PARAMS.get(t, {}))})
    rs = render_settings or {}
    encoder = {k: {"value": rs.get(k), "scope": "global settings (per-project encoder settings: not yet, spec section 6)"}
               for k in ("video_encoder", "crf", "preset") if k in rs}
    return {"effects": effects, "effect_keys": sorted(EFFECT_KEYS), "animation": ANIMATION_KEYS, "render": RENDER_KEYS,
            "encoder": encoder, "units": UNIT_NOTES, "reference_width": REFERENCE_WIDTH,
            "notes": ["Unknown parameters are rejected (422): a typo would otherwise do nothing.",
                      "Drawing order: pan layers (by z), then effects in list order, then glass reflections on top."]}


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_value(key: str, v, s: dict) -> str | None:
    t = s.get("type")
    if t in ("number", "integer"):
        if not _is_num(v):
            return f"must be a number (got {v!r})"
        if t == "integer" and float(v) != int(v):
            return f"must be a whole number (got {v})"
        if "enum" in s and v not in s["enum"]:
            return f"must be one of {s['enum']} (got {v})"
        if "min" in s and v < s["min"]:
            return f"must be at least {s['min']} (got {v})"
        if "max" in s and v > s["max"]:
            return f"must be at most {s['max']} (got {v})"
        return None
    if t == "string":
        if not isinstance(v, str):
            return f"must be text (got {v!r})"
        if "enum" in s and v not in s["enum"]:
            return f"must be one of {s['enum']} (got {v!r})"
        return None
    if t == "color":
        return None if isinstance(v, str) and COLOR_RE.match(v) else f"must be a colour like \"#FFB070\" (got {v!r})"
    if t == "boolean":
        return None if isinstance(v, bool) else f"must be true or false (got {v!r})"
    n = {"range": 2, "point": 2, "rect": 4}.get(t)
    if n:
        if not isinstance(v, (list, tuple)) or len(v) != n or not all(_is_num(x) for x in v):
            return f"must be a list of {n} numbers (got {v!r})"
        if s.get("integer") and any(float(x) != int(x) for x in v):
            return f"must be whole numbers (got {v})"
        if t == "rect" and not all(-1 <= x <= 2 for x in v):
            return f"must be fractions of the frame (got {v})"
        if "min" in s and min(v) < s["min"]:
            return f"values must be at least {s['min']} (got {v})"
        if "max" in s and max(v) > s["max"]:
            return f"values must be at most {s['max']} (got {v})"
        return None
    return None


def _workspace_path(v) -> bool:
    return isinstance(v, str) and bool(v) and not v.startswith(("/", "\\")) and ":" not in v \
        and ".." not in v.replace("\\", "/").split("/")


def validate_animation(anim: dict) -> list[dict]:
    """Every problem in animation.effects: unknown effect types, unknown or misspelled params, wrong types and
    out-of-range values. Returns [{effect, param, message}] (empty when valid)."""
    issues = []
    cam = (anim or {}).get("camera")
    if cam is not None:
        if not isinstance(cam, dict):
            issues.append({"effect": "camera", "param": None, "message": "camera must be an object like {\"zoom\": 0.012}"})
        else:
            for k, v in cam.items():
                rng_ = CAMERA_KEYS.get(k, "unknown")
                if rng_ == "unknown":
                    issues.append({"effect": "camera", "param": k, "message": f"unknown camera setting {k!r} (allowed: {sorted(CAMERA_KEYS)})"})
                elif k == "focus":
                    if _check_value(k, v, {"type": "point", "min": 0, "max": 1}):
                        issues.append({"effect": "camera", "param": k, "message": "focus must be [x, y] fractions of the frame"})
                elif k == "depth":
                    if v is not None and not _workspace_path(v):
                        issues.append({"effect": "camera", "param": k, "message": "depth must be a workspace path to a PNG"})
                elif not _is_num(v) or not rng_[0] <= v <= rng_[1]:
                    issues.append({"effect": "camera", "param": k, "message": f"{k} must be a number from {rng_[0]} to {rng_[1]} (got {v!r})"})
    dp = (anim or {}).get("depth")
    if dp is not None and not _workspace_path(dp):
        issues.append({"effect": "depth", "param": None, "message": "depth must be a workspace path to a PNG"})
    look = (anim or {}).get("look")
    if look is not None and not isinstance(look, dict):
        issues.append({"effect": "look", "param": None, "message": "look must be an object like {\"bloom\": 0.4}"})
    for k, v in (look.items() if isinstance(look, dict) else ()):
        if k not in LOOK_KEYS:
            issues.append({"effect": "look", "param": k, "message": f"unknown look setting {k!r} (allowed: {sorted(LOOK_KEYS)})"})
        elif not _is_num(v) or not LOOK_KEYS[k][0] <= v <= LOOK_KEYS[k][1]:
            issues.append({"effect": "look", "param": k,
                           "message": f"{k} must be a number from {LOOK_KEYS[k][0]} to {LOOK_KEYS[k][1]} (got {v!r})"})
    effects = (anim or {}).get("effects") or []
    if not isinstance(effects, list):
        return [{"effect": None, "param": None, "message": "animation.effects must be a list"}]
    for i, e in enumerate(effects):
        name = (e.get("id") if isinstance(e, dict) else None) or f"effects[{i}]"
        add = lambda param, msg: issues.append({"effect": name, "param": param, "message": msg})
        if not isinstance(e, dict):
            add(None, "must be an object")
            continue
        t = e.get("type")
        cls = EFFECTS.get(t)
        if cls is None:
            add(None, f"unknown effect type {t!r}; supported: {sorted(EFFECTS)}")
            continue
        for k in sorted(set(e) - EFFECT_KEYS):
            add(k, f"unknown effect key {k!r} (allowed: {sorted(EFFECT_KEYS)})")
        if "morning" in e:  # dawn with a second picture: strength and colour of this effect in the morning loop
            from app.media.rendering.dawn_picture import validate_overrides
            for msg in validate_overrides({"effects": [e]}):
                add("morning", msg)
        params = e.get("params") or {}
        if not isinstance(params, dict):
            add("params", "must be an object")
            continue
        schema = _schema(cls)
        for k, v in params.items():
            s = schema.get(k)
            if s is None:
                close = difflib.get_close_matches(k.lower(), list(schema), n=1, cutoff=0.75)
                hint = f"; did you mean {close[0]!r}?" if close else ""
                add(k, f"unknown parameter {k!r} for {t}{hint} (supported: {sorted(schema)})")
                continue
            msg = _check_value(k, v, s)
            if msg:
                add(k, msg)
    return issues


def _key(i: dict) -> tuple:
    return i["effect"], i["param"], i["message"]


def new_issues(new_anim: dict, old_anim: dict | None) -> tuple[list[dict], list[dict]]:
    """(introduced, kept): problems the new config adds, and problems it shares with the stored config.
    Only introduced problems are rejected, so every config that saves today keeps saving."""
    old = {_key(i) for i in validate_animation(old_anim or {})}
    issues = validate_animation(new_anim)
    return [i for i in issues if _key(i) not in old], [i for i in issues if _key(i) in old]


def apply_overrides(anim: dict, overrides: dict | None) -> dict:
    """Animation config with temporary overrides for one frame preview (nothing is saved).

    overrides = {"effects": {<effect id>: {<param>: value, "enabled"/"mask"/"seed": ...}},
                 "add_effects": [<full effect>, ...], "masks": {<name>: <mask spec>},
                 "grain": 0, "fit": ..., "focus": [...], "look": {...}, "camera": {...}}
    """
    out = copy.deepcopy(anim)
    ov = overrides or {}
    unknown = set(ov) - {"effects", "add_effects", "masks", "grain", "grain_seed", "fit", "focus", "look", "camera", "depth"}
    if unknown:
        raise ValueError(f"unknown override keys {sorted(unknown)}; allowed: effects, add_effects, masks, grain, grain_seed, fit, focus, look, camera")
    by_id = {e.get("id"): e for e in out.get("effects", [])}
    for eid, patch in (ov.get("effects") or {}).items():
        e = by_id.get(eid)
        if e is None:
            raise ValueError(f"no effect with id {eid!r} in this project (ids: {sorted(k for k in by_id if k)})")
        if not isinstance(patch, dict):
            raise ValueError(f"override for {eid!r} must be an object of parameters")
        for k, v in patch.items():
            if k in ("enabled", "mask", "seed", "attach_to"):
                e[k] = v
            elif k == "params" and isinstance(v, dict):
                e["params"] = {**(e.get("params") or {}), **v}
            else:
                e["params"] = {**(e.get("params") or {}), k: v}
    out["effects"] = out.get("effects", []) + copy.deepcopy(list(ov.get("add_effects") or []))
    if ov.get("masks"):
        out["masks"] = {**(out.get("masks") or {}), **ov["masks"]}
    for k in ("grain", "grain_seed", "fit", "focus", "look", "camera", "depth"):
        if k in ov:
            out[k] = ov[k]
    return out
