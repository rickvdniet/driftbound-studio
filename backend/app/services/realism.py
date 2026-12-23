""""Make it real": reads a project's settings and proposes the realism settings that fit this scene.

Nothing changes until the user picks proposals. Each proposal is a small, named change to the configuration,
made of settings that exist on their own in the Studio. These are rules of thumb from the scene's settings (which
effects, layers and masks it has), not measurements of the picture or the sound: every one is to be judged in the
preview. Proposals that only connect things the scene already has are ticked by default; proposals that add
something new (a sound, an effect, longer renders) are not.
"""
import copy

OUTSIDE_TYPES = {"rain": 0.7, "wind": 0.7, "thunder": 0.6, "ocean": 0.6}
NIGHT_DB = {"thunder": -30, "rain": -6, "wind": -4, "fire": -5, "glass_taps": -10}
SURFACES = ("floor", "table", "desk", "street", "ground", "counter", "pavement")
DETAILS = {"curtain": "curtain", "lantern": "lantern", "page": "page_corner", "branch": "snow_from_branch"}


def _fx(anim, kind, pred=lambda e: True):
    return [e for e in anim.get("effects", []) if e.get("type") == kind and e.get("enabled", True) and pred(e)]


def _prm(e):
    return e.get("params") or {}


def _window(masks):
    names = list(masks or {})
    return "window" if "window" in names else next((n for n in names if "window" in n and not n.startswith("near")), None)


def _free_id(taken, base):
    i, name = 1, base
    while name in taken:
        i += 1
        name = f"{base}_{i}"
    return name


def _build(data: dict) -> list[dict]:
    """Proposals with their change as a function (anim, audio, scene) -> None on copies of the three configs."""
    anim, audio, scene = data.get("animation") or {}, data.get("audio") or {}, data.get("scene") or {}
    masks, layers = anim.get("masks") or {}, [l for l in audio.get("layers", []) if not l.get("mute")]
    hours = float((data.get("render") or {}).get("duration_hours") or 0)
    nvar = int(scene.get("variations") or 1)
    falling = _fx(anim, "particles", lambda e: _prm(e).get("kind", "snow") in ("rain", "snow"))
    dust = _fx(anim, "particles", lambda e: _prm(e).get("kind") == "dust")
    flashes, glows, rays = _fx(anim, "lightning"), _fx(anim, "glow", lambda e: _prm(e).get("kind", "fire") != "ambient"), _fx(anim, "light_rays")
    depth = anim.get("depth") or (anim.get("camera") or {}).get("depth")
    window = _window(masks)
    out = []

    def add(pid, title, why, changes, fn, default, needs=None):
        out.append({"id": pid, "title": title, "why": why, "changes": changes, "default": bool(default and not needs),
                    "needs": needs, "_fn": fn})

    # -- sound ---------------------------------------------------------------------------------------------
    outside = [l for l in layers if l["type"] in OUTSIDE_TYPES and not l.get("outside")]
    if outside:
        room = float((audio.get("room") or {}).get("amount") or 0) > 0
        def fn(a, au, sc, ids={l["id"] for l in outside}):
            for l in au["layers"]:
                if l["id"] in ids:
                    l["outside"] = OUTSIDE_TYPES[l["type"]]
                    if room:
                        l["dry"] = True
        add("outside_sound", "Rain, wind and thunder sound like they are outside",
            "They are now as clear as the sounds in the room. Through glass the highs are held back.",
            [f"{l['id']}: outside {OUTSIDE_TYPES[l['type']]}" + (", not in the room reverb" if room and not l.get("dry") else "") for l in outside],
            fn, True)

    arc = [l for l in layers if l["type"] in NIGHT_DB and not l.get("night_db")]
    if arc and hours >= 2 and not any(l.get("night_db") for l in layers):
        def fn(a, au, sc, ids={l["id"] for l in arc}):
            for l in au["layers"]:
                if l["id"] in ids:
                    l["night_db"] = NIGHT_DB[l["type"]]
        add("night_arc", "The night moves on",
            f"Over {hours:g} hours the sound never changes now. With this the storm passes, the rain thins and the fire "
            "settles, once, in the later part of the video. The preview and the first 15 minutes stay the same.",
            [f"{l['id']}: {NIGHT_DB[l['type']]} dB later in the night" for l in arc], fn, True)

    if (falling or any(l["type"] == "rain" for l in layers)) and window and not any(l["type"] == "glass_taps" for l in audio.get("layers", [])):
        snow = bool(falling) and all(_prm(e).get("kind", "snow") == "snow" for e in falling)
        base = next((l.get("gain_db", -14) for l in layers if l["type"] == "rain"), -16)
        layer = {"id": _free_id({l["id"] for l in audio.get("layers", [])}, "glass_taps"), "type": "glass_taps",
                 "gain_db": round(base - 10, 1), "seed": len(audio.get("layers", [])) + 11,
                 "params": {"per_minute": 40, "softness": 0.6, "character": "dry_snow" if snow else "rain", "position": window}}
        def fn(a, au, sc, layer=layer):
            au["layers"].append(copy.deepcopy(layer))
        add("glass_taps", "Soft taps on the window glass",
            "A new, quiet sound layer: single drops or grains hitting the pane, never in a rhythm, placed where the window is.",
            [f"new layer {layer['id']} at {layer['gain_db']} dB ({layer['params']['character'].replace('_', ' ')}): check its level in the preview"],
            fn, False)

    # -- light ---------------------------------------------------------------------------------------------
    todo = [e for e in falling if flashes and not _prm(e).get("flash")]
    if todo:
        def fn(a, au, sc, ids={e.get("id") for e in todo}):
            for e in a["effects"]:
                if e.get("id") in ids and e.get("type") == "particles":
                    e["params"] = {**_prm(e), "flash": 1.0}
        add("rain_flash", "Rain and snow light up in a lightning flash",
            "During a flash the window gets bright but the drops in front of it stay as they are.",
            [f"{e.get('id')}: flash 1.0" for e in todo], fn, True)

    todo = [e for e in dust if (glows or rays) and not _prm(e).get("light_tint")]
    if todo:
        both = bool(rays)
        def fn(a, au, sc, ids={e.get("id") for e in todo}):
            for e in a["effects"]:
                if e.get("id") in ids and e.get("type") == "particles":
                    e["params"] = {**_prm(e), "light_tint": 0.6, **({"lit_by": "lights"} if both and _prm(e).get("lit_by") == "glow" else {})}
        add("dust_light", "Dust takes the colour of the light it floats in",
            "Dust is one colour everywhere now. Near the fire it should be warm" + (", in the light from the window cool." if both else "."),
            [f"{e.get('id')}: light_tint 0.6" + (", shown in the fire light and the light rays" if both and _prm(e).get("lit_by") == "glow" else "")
             for e in todo], fn, True)

    todo = [e for e in flashes if float(_prm(e).get("spill") or 0) > 0 and not _prm(e).get("room_shape")]
    if todo:
        def fn(a, au, sc, ids={e.get("id") for e in todo}):
            for e in a["effects"]:
                if e.get("id") in ids and e.get("type") == "lightning":
                    e["params"] = {**_prm(e), "room_shape": 0.6}
        add("flash_room_shape", "The flash follows the shape of the room",
            "The flash lights the room evenly now. Surfaces that face the window should catch more of it than those turned away.",
            [f"{e.get('id')}: room_shape 0.6" for e in todo], fn, True,
            None if depth else "Make a depth map (section 3, Camera).")

    sched = next((_prm(e).get("link", "lightning") for e in flashes), None)
    todo = [e for e in rays if sched and sched in (scene.get("events") or {}) and not _prm(e).get("link")]
    if todo:
        def fn(a, au, sc, ids={e.get("id") for e in todo}):
            for e in a["effects"]:
                if e.get("id") in ids and e.get("type") == "light_rays":
                    e["params"] = {**_prm(e), "link": sched}
        add("rays_flash", "The light rays brighten with the lightning",
            "The shafts of light from the window stay the same during a flash now.",
            [f"{e.get('id')}: follows '{sched}' (strength 0.8, fades in about 1 s)" for e in todo], fn, True)

    used = {e.get("mask") for e in _fx(anim, "surface_reflection")}
    surf = [n for n in masks if any(s in n.lower() for s in SURFACES) and n not in used]
    if surf and (glows or flashes or _fx(anim, "video_overlay")):
        new = [{"type": "surface_reflection", "id": _free_id({e.get("id") for e in anim.get("effects", [])}, f"{n}_reflection"),
                "mask": n, "params": {"strength": 0.35}} for n in surf]
        def fn(a, au, sc, new=new):
            a["effects"] = a["effects"] + copy.deepcopy(new)
        add("reflection", "The fire and the lightning are mirrored on " + " and ".join(surf),
            "A new effect: the light that moves above a shiny surface shows on it, soft and drawn out. The painting itself is not changed.",
            [f"new effect {e['id']} on mask '{e['mask']}', strength 0.35: its upper edge must be where the surface ends" for e in new], fn, False)
    elif not used and (glows or flashes):
        add("reflection", "Reflections on a shiny floor or table", "The moving light can be mirrored on a polished or wet surface.",
            [], lambda a, au, sc: None, False, "Draw a mask named 'floor' or 'table' over the surface (section 2, Region masks).")

    have = {(e.get("mask"), _prm(e).get("kind", "curtain")) for e in _fx(anim, "living_detail")}
    det = [(n, k) for n in masks for key, k in DETAILS.items() if key in n.lower() and (n, k) not in have]
    if det:
        gusts = bool(scene.get("wind"))
        new = [{"type": "living_detail", "id": _free_id({e.get("id") for e in anim.get("effects", [])}, f"{n}_moves"), "mask": n,
                "seed": 40 + i, "params": {"kind": k, **({"wind": "gust"} if gusts and k != "page_corner" else {})}} for i, (n, k) in enumerate(det)]
        def fn(a, au, sc, new=new):
            a["effects"] = a["effects"] + copy.deepcopy(new)
        add("living_detail", "Now and then something small moves: " + ", ".join(n for n, _ in det),
            "A new effect: once per loop it moves for a few seconds and comes back to rest exactly where it was.",
            [f"new effect {e['id']} ({e['params']['kind'].replace('_', ' ')})" + (", with the wind gusts" if e["params"].get("wind") else "") for e in new],
            fn, False)

    # -- over time -----------------------------------------------------------------------------------------
    if falling and not scene.get("weather"):
        snd = [l for l in layers if l["type"] in ("rain", "wind", "glass_taps")]
        def fn(a, au, sc, ids={e.get("id") for e in falling}, lids={l["id"] for l in snd}):
            sc["variations"] = max(2, int(sc.get("variations") or 1))
            sc["weather"] = {"low": 0.45, "seed": 1}
            for e in a["effects"]:
                if e.get("id") in ids and e.get("type") == "particles":
                    e["params"] = {**_prm(e), "weather": 1.0}
            for l in au["layers"]:
                if l["id"] in lids:
                    l["weather"] = 1.0
        add("weather", "The weather is heavier in one loop and lighter in the next",
            "Every loop looks and sounds the same now." + ("" if nvar >= 2 else
            " This needs 2 loop variations, so the preview and the visual master take twice as long to build."),
            ([] if nvar >= 2 else ["loop variations: 2"]) + ["weather between loops: lightest 0.45"]
            + [f"{e.get('id')} follows the weather" for e in falling] + [f"{l['id']} (sound) follows the weather" for l in snd],
            fn, False)

    if hours >= 3 and not scene.get("daylight"):
        day = {"to": "dawn", "strength": 0.6, **({"outside_mask": window} if window else {})}
        def fn(a, au, sc, day=day):
            sc["daylight"] = copy.deepcopy(day)
        add("daylight", "The night ends: first light of dawn near the end",
            f"In the last part of the {hours:g} h video the sky slowly gets lighter" + (f" (seen through '{window}')" if window else
            " (no window mask found: only the room changes a little)") + ". The loop is not rendered again, but about "
            f"{round(0.12 * hours * 60)} min of video is encoded again in the full render.",
            ["daylight: night to dawn, strength 0.6" + (f", sky seen through '{window}'" if window else "")], fn, False)
    return out


def proposals(data: dict) -> list[dict]:
    return [{k: v for k, v in p.items() if k != "_fn"} for p in _build(data)]


def apply(data: dict, ids: list[str]) -> tuple[dict, dict, dict, list[dict]]:
    """(animation, audio, scene, applied) with the picked proposals applied to copies. Unknown ids and proposals
    that still need something are skipped."""
    anim, audio, scene = (copy.deepcopy(data.get(k) or {}) for k in ("animation", "audio", "scene"))
    anim.setdefault("effects", [])
    audio.setdefault("layers", [])
    done = []
    for p in _build(data):
        if p["id"] in ids and not p["needs"]:
            p["_fn"](anim, audio, scene)
            done.append({k: v for k, v in p.items() if k != "_fn"})
    return anim, audio, scene, done
