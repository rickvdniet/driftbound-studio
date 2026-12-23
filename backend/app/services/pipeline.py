"""End-to-end production pipeline: stage functions (sync, for API calls) and job handlers (worker)."""
import copy
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import session
from app.licensing.licenses import evaluate_asset
from app.media.wind import with_scene
from app.media.mixing.mixer import MIX_VERSION, render_wav
from app.media.rendering import ffmpeg as ff
from app.media.rendering import render as rnd
from app.models import Approval, Asset, Concept, CostEntry, MetadataRevision, Project, StateTransition, Upload
from app.publishing import metadata as md
from app.publishing import thumbnails as th
from app.quality import checks
from app.services import budget, settings_store
from app.services import state_machine as sm
from app.services import workspace as wsp
from app.services.concepts import ConceptData, default_project_config


# The limiter controls true peak (4x oversampled); keep a small margin for AAC encoding overshoot.
LIMITER_HEADROOM_DB = 0.5


class StageError(Exception):
    pass


def _set(project: Project, **kw):
    d = dict(project.data)
    d.update(kw)
    project.data = d


# ---------------------------------------------------------------- creation / images

def create_project(db: Session, concept: Concept, actor="user") -> Project:
    c = ConceptData(**concept.data)
    base = wsp.slugify(c.name)
    pid, i = base, 2
    while db.get(Project, pid):
        pid, i = f"{base}-{i}", i + 1
    cfg = default_project_config(c)
    r = settings_store.get(db, "render")
    p = Project(id=pid, name=c.name, concept_id=concept.id, state="DRAFT", data={
        "brief": c.model_dump(), "animation": {**cfg["animation"], "grain": r.get("grain", 0.0)}, "audio": cfg["audio"],
        "render": {"duration_hours": c.duration_hours, "width": r["width"], "height": r["height"], "fps": r["fps"],
                   "loop_seconds": r["loop_seconds"]},
        "estimated_api_cost_eur": 0.0,
    })
    db.add(p)
    db.flush()
    wsp.project_dir(pid)
    for st in ("CONCEPT_READY",):
        sm.transition(db, p, st, "system")
    sm.approve(db, p, "concept", "approved", "Concept approved for production", None)
    sm.transition(db, p, "CONCEPT_APPROVED", actor, "Concept converted to project")
    concept.status = "in_production"
    return p


def import_image(db: Session, project: Project, filename: str, data: bytes, license: dict, provider="import", prompt=None) -> Asset:
    from PIL import Image
    d = wsp.project_dir(project.id)
    out = d / "images" / "originals" / wsp.safe_filename(filename)
    out.write_bytes(data)
    try:
        with Image.open(out) as im:
            im.verify()
    except Exception:
        out.unlink(missing_ok=True)
        raise StageError("Not a valid image file")
    a = wsp.register(db, out, kind="image", project_id=project.id, role="candidate", provider=provider,
                     model=license.get("model"), prompt=prompt, license=license,
                     commercial_ok=license.get("commercial_use"), meta={"realistic": bool(license.get("realistic"))})
    if sm.idx(project.state) < sm.idx("IMAGE_REVIEW"):
        sm.transition(db, project, "IMAGE_REVIEW", "user", "Image imported")
    return a


def approve_image(db: Session, project: Project, asset_id: int, note=None):
    a = db.get(Asset, asset_id)
    if not a or a.project_id != project.id or a.kind != "image":
        raise StageError("Image not found in this project")
    if project.data.get("approved_image_asset_id") not in (None, asset_id):
        sm.invalidate_from(db, project, "preview", "approved image changed")
        if project.data.get("morning_image_asset_id"):  # it was lined up with the image that is being replaced
            sm.invalidate_from(db, project, "morning_image", "night image changed")
    for other in db.scalars(select(Asset).where(Asset.project_id == project.id, Asset.kind == "image", Asset.role == "approved")):
        other.role = "candidate"
    a.role = "approved"
    anim = dict(project.data["animation"])
    if not anim.get("masks") and (a.meta or {}).get("suggested_masks"):
        anim["masks"] = a.meta["suggested_masks"]
    _set(project, approved_image_asset_id=asset_id, animation=anim)
    sm.approve(db, project, "image", "approved", note, str(asset_id))
    sm.transition(db, project, "IMAGE_APPROVED", "user", f"Visual direction approved (asset {asset_id})")


def import_morning_image(db: Session, project: Project, filename: str, data: bytes | None, license: dict,
                         source: Asset | None = None) -> Asset:
    """Dawn with a second picture: the same scene in the morning. The file is kept as imported; what the Studio
    uses is a copy resized and lined up with the approved night image, with the alignment report in its meta.
    source: take an image that is already in the project (a candidate) in place of an upload."""
    import cv2
    from app.media.rendering import dawn_picture as dp
    night_id = project.data.get("approved_image_asset_id")
    if not night_id:
        raise StageError("Approve the night image first: the morning picture is lined up with it")
    d = wsp.project_dir(project.id) / "images" / "morning"
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if source is not None:
        src, license = wsp.resolve(source.path), dict(source.license or license)
    else:
        src = d / f"{stamp}_{wsp.safe_filename(filename)}"
        src.write_bytes(data)
    morning, night = cv2.imread(str(src), cv2.IMREAD_COLOR), cv2.imread(str(_image_path(db, project)), cv2.IMREAD_COLOR)
    if morning is None:
        if source is None:
            src.unlink(missing_ok=True)
        raise StageError("Not a valid image file")
    aligned, report = dp.align(night, morning)
    out = d / f"morning_aligned_{stamp}.png"
    cv2.imwrite(str(out), aligned)
    return wsp.register(db, out, kind="morning_image", project_id=project.id, role="candidate",
                        provider=(source.provider if source else "import_ai" if license.get("ai_generated") else "import"),
                        model=license.get("model"), license=license, commercial_ok=license.get("commercial_use"),
                        width=aligned.shape[1], height=aligned.shape[0],
                        meta={"alignment": report, "aligned_to": night_id, "source": wsp.rel(src),
                              "source_asset": source.id if source else None})


def _morning_image(db: Session, project: Project, asset_id: int | None = None, approved: bool = True) -> Asset:
    """The morning image when it can be used (approved, lined up with the current night image, edges matching);
    otherwise a StageError that says what to do."""
    aid = asset_id or project.data.get("morning_image_asset_id")
    a = db.get(Asset, aid) if aid else None
    if not a or a.project_id != project.id or a.kind != "morning_image":
        raise StageError("Dawn with a second picture is on, but there is no approved morning image: import and approve one "
                         "(section 3, under Daylight), or switch the option off there")
    m = a.meta or {}
    if m.get("aligned_to") != project.data.get("approved_image_asset_id"):
        raise StageError("The night image changed after the morning picture was lined up with it: import the morning picture again")
    al = m.get("alignment") or {}
    if al.get("blocks_build", True):
        raise StageError(f"The morning picture does not match the night image well enough: {al.get('score', 0):.0%} of the edges "
                         f"(walls, window, furniture) coincide, {al.get('threshold', 0):.0%} is needed. Halfway the change you "
                         "would see double edges. Use a morning picture made from the same image.")
    if approved and not sm.valid_approval(db, project, "morning_image", str(a.id)):
        raise StageError("The morning image is not approved yet (section 3, under Daylight)")
    return a


def approve_morning_image(db: Session, project: Project, asset_id: int, note=None):
    a = _morning_image(db, project, asset_id, approved=False)
    for other in db.scalars(select(Asset).where(Asset.project_id == project.id, Asset.kind == "morning_image", Asset.role == "approved")):
        other.role = "candidate"
    a.role = "approved"
    _set(project, morning_image_asset_id=a.id)
    sm.approve(db, project, "morning_image", "approved", note, str(a.id))
    if sm.valid_approval(db, project, "preview") and not sm.valid_approval(db, project, "preview", sm.preview_hash(project)):
        sm.invalidate_from(db, project, "preview", "morning image changed")


def dawn_estimate(db: Session, project: Project) -> dict:
    """Extra build time and disk space of the second-picture dawn, before anything is built. The cross-fade speed
    is measured now on this computer (a 2 s sample); the loop time is what the night loop took, when recorded."""
    from app.media.rendering import dawn_picture as dp
    r, rs = project.data["render"], settings_store.get(db, "render")
    pl = dawn_plan(project)
    vm = _latest_asset(db, project.id, "visual_master")
    mm = _latest_asset(db, project.id, "visual_master_morning")
    master_s = r["loop_seconds"] * loop_variations(project)
    encoder = ((vm.meta or {}).get("encoder") if vm else None) or rnd.pick_encoder(rs["video_encoder"])
    rate = dp.benchmark(r["width"], r["height"], r["fps"], encoder, rs["crf"] - 2, rs["preset"],
                        wsp.project_dir(project.id) / "animations" / "_dawn_benchmark.mp4")
    loop_bytes = vm.size_bytes if vm else None
    night_ok = bool(vm) and _loop_fresh(db, project, "visual_master", anim_cfg(project), project.data.get("approved_image_asset_id"), master_s)
    morning_ok = bool(mm) and bool(project.data.get("morning_image_asset_id")) and _loop_fresh(
        db, project, "visual_master_morning", morning_cfg(project), project.data.get("morning_image_asset_id"), master_s)
    change_s = pl["transition"] * master_s if pl else 0.0
    out = {"plan": pl, "kind": "estimate", "night_loop_current": night_ok, "morning_loop_current": morning_ok,
           "loop_seconds_measured": (vm.meta or {}).get("seconds") if vm else None, "loop_bytes": loop_bytes,
           "crossfade_video_s": change_s, "crossfade_fps_measured": round(rate, 1),
           "crossfade_seconds": round(change_s * r["fps"] / rate, 0) if pl else 0,
           "crossfade_bytes": int(loop_bytes * pl["transition"] * 1.3) if pl and loop_bytes else None}
    out["extra_disk_bytes"] = (0 if morning_ok else (loop_bytes or 0)) + (out["crossfade_bytes"] or 0)
    return out


def _geometry(project: Project) -> dict:
    r = project.data["render"]
    return {k: r[k] for k in ("width", "height", "fps", "loop_seconds")}


LOOP_MIN_S, LOOP_MAX_S = 2, 600


def check_loop_seconds(r: dict):
    """The loop is one visual master; every effect is periodic in it, so it must be a whole number of frames."""
    loop_s, fps = float(r["loop_seconds"]), float(r["fps"])
    if not LOOP_MIN_S <= loop_s <= LOOP_MAX_S:
        raise StageError(f"Loop length must be between {LOOP_MIN_S} and {LOOP_MAX_S} s (got {loop_s:g} s)")
    if abs(loop_s * fps - round(loop_s * fps)) > 1e-6:
        raise StageError(f"Loop length {loop_s:g} s is not a whole number of frames at {fps:g} fps")


def preview_seconds(r: dict, payload: dict | None = None) -> float:
    """The preview covers one full loop by default, so the loop seam is part of what gets approved."""
    s = (payload or {}).get("seconds")
    return float(s) if s else float(r["loop_seconds"]) * int(r.get("_variations", 1))


def _check_geometry(project: Project):
    built = project.data.get("preview_render")
    if built and built != _geometry(project):
        raise StageError("Resolution, frame rate or loop length changed since the preview was built; "
                         "rebuild the visuals first")


def loop_variations(project: Project) -> int:
    from app.media.events import variations
    return variations(project.data.get("scene"))


def anim_cfg(project: Project) -> dict:
    """Animation config as renderers see it (scene wind attached when the project has one). This is the night
    loop: morning overrides (dawn with a second picture) are left out, so they never make it stale."""
    from app.media.rendering.dawn_picture import night_anim
    return with_scene(night_anim(project.data["animation"]), project.data)


def morning_cfg(project: Project) -> dict:
    """The same animation for the morning loop: same seeds, timing and camera, with each effect's morning overrides."""
    from app.media.rendering.dawn_picture import morning_anim
    return with_scene(morning_anim(project.data["animation"]), project.data)


def dawn_plan(project: Project, duration_s: float | None = None) -> dict | None:
    """Where the second-picture dawn falls in the video (None: option off, or the video is too short for it)."""
    from app.media.rendering import daylight, dawn_picture
    scene = project.data.get("scene")
    if not dawn_picture.active(scene):
        return None
    r = project.data["render"]
    return daylight.plan(duration_s or float(r["duration_hours"]) * 3600, r["loop_seconds"] * loop_variations(project),
                         daylight.spec(scene))


def audio_cfg_of(project: Project) -> dict:
    cfg = with_scene(project.data["audio"], project.data)
    pos = picture_positions(project)
    if any(l.get("night_db") for l in cfg.get("layers", [])):  # the night arc is laid over the full video length
        cfg = {**cfg, "_total_s": float(project.data["render"]["duration_hours"]) * 3600}
    if any(l.get("morning_db") for l in cfg.get("layers", [])):  # sound changes while the picture goes to morning
        pl = dawn_plan(project)
        if pl:
            cfg = {**cfg, "_dawn": [pl["starts_s"], pl["ends_s"]]}
    return {**cfg, "_positions": pos} if pos else cfg


def linked_source_mask(project: Project, link: str) -> str | None:
    """The mask of the visible effect that shows a scene schedule (glow/lightning with that link), if any."""
    for e in project.data["animation"].get("effects", []):
        names = [n.strip() for n in str((e.get("params") or {}).get("link") or "").split(",")]
        if e.get("type") == "lightning" and not (e.get("params") or {}).get("link"):
            names = ["lightning"]
        if link in names and isinstance(e.get("mask"), str):
            return e["mask"]
    return None


def pan_for_centre(pan: float, balance_db: float) -> float:
    """New pan for a layer that measured balance_db (left minus right) at `pan`, so it measures 0 dB.
    Constant-power pan: L/R = cos/sin of (pan + 1) * pi / 4."""
    th = (float(pan) + 1) * np.pi / 4
    own = balance_db - 20 * np.log10(max(np.cos(th), 1e-6) / max(np.sin(th), 1e-6))  # the sound's own lean
    th2 = np.arctan(10 ** (own / 20))  # cos/sin = 10^(-own/20)
    return round(float(np.clip(th2 * 4 / np.pi - 1, -1, 1)), 3)


def auto_centre(db: Session, p: Project) -> list[dict]:
    """Pan corrections from the last audio build's stems (they must belong to the current audio config)."""
    from app.quality.audio_check import stereo_balance
    mix = db.scalars(select(Asset).where(Asset.project_id == p.id, Asset.kind == "audio_mix").order_by(Asset.id.desc())).first()
    if not mix or (mix.meta or {}).get("audio") != audio_cfg_of(p):
        raise StageError("Build the audio first (Rebuild audio only): auto centre measures the stems of the current audio settings")
    stems = {(a.meta or {}).get("layer_id"): a for a in db.scalars(select(Asset).where(
        Asset.project_id == p.id, Asset.kind == "audio_layer"))}
    audio = dict(p.data["audio"])
    layers, changes = [dict(l) for l in audio.get("layers", [])], []
    for l in layers:
        a = stems.get(l["id"])
        if a is None or l.get("mute") or not wsp.resolve(a.path).exists():
            continue
        b = stereo_balance(wsp.resolve(a.path), float(audio.get("fade_in_s", 4)))
        if b is None or abs(b) <= 0.5:
            continue
        new = pan_for_centre(float(l.get("pan", 0.0)), b)
        changes.append({"layer": l["id"], "measured_db": b, "pan_before": float(l.get("pan", 0.0)), "pan_after": new})
        l["pan"] = new
    if changes:
        audio["layers"] = layers
        update_config(db, p, audio=audio)
    return changes


def picture_positions(project: Project) -> dict | None:
    """Stereo position (-1 left .. +1 right) of each mask in the picture, for sounds placed with "position": <mask>
    (e.g. a log pop at the hearth, thunder at the window). None when no layer uses positions (configs unchanged)."""
    layers = project.data["audio"].get("layers", [])
    used = {(l.get("params") or {}).get("position") for l in layers} | {
        sm_.get("position") for l in layers for sm_ in ((l.get("params") or {}).get("samples") or [])}
    used.discard(None)
    if not used:
        return None
    from app.media.animation.masks import build_mask
    out = {}
    for name in sorted(used):
        spec = (project.data["animation"].get("masks") or {}).get(name)
        if spec is None:
            continue
        m = build_mask(spec, 192, 108, wsp.ws())
        if float(m.sum()) > 0:
            cx = float((m.sum(axis=0) * np.arange(192)).sum() / m.sum()) / 191
            out[name] = round(float(np.clip((cx - 0.5) * 2 * 0.8, -0.8, 0.8)), 3)  # never hard left/right
    return out or None


def update_config(db: Session, project: Project, animation: dict | None = None, audio: dict | None = None,
                  render: dict | None = None, scene: dict | None = None):
    if scene is not None:
        from app.media.events import validate
        from app.media.rendering import daylight
        try:
            validate(scene, float({**project.data["render"], **(render or {})}["loop_seconds"]))
            daylight.validate(scene, (animation or project.data["animation"]).get("masks") or {})
        except ValueError as e:
            raise StageError(str(e))
        _set(project, scene=scene)
    if animation is not None:
        _set(project, animation=animation)
    if audio is not None:
        _set(project, audio=audio)
    if render is not None:
        check_loop_seconds({**project.data["render"], **render})
        before = _geometry(project)
        _set(project, render={**project.data["render"], **render})
        if _geometry(project) != before and sm.valid_approval(db, project, "preview"):
            sm.invalidate_from(db, project, "preview", "resolution/frame rate/loop length changed")
    if (animation is not None or audio is not None or scene is not None) and sm.valid_approval(db, project, "preview"):
        if not sm.valid_approval(db, project, "preview", sm.preview_hash(project)):
            sm.invalidate_from(db, project, "preview", "animation/audio configuration changed")


# ---------------------------------------------------------------- job handlers

def _latest_asset_path(db: Session, project_id: str, kind: str) -> Path | None:
    a = db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == kind).order_by(Asset.id.desc())).first()
    return wsp.resolve(a.path) if a else None


def _try_delete_path(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _try_delete_file(rel_path: str):
    """Best effort: a file still open elsewhere (Windows) is left in place instead of failing the job."""
    try:
        wsp.resolve(rel_path).unlink(missing_ok=True)
    except OSError:
        pass

def _image_path(db, project) -> Path:
    aid = project.data.get("approved_image_asset_id")
    a = db.get(Asset, aid) if aid else None
    if not a:
        raise StageError("Approve an image first")
    return wsp.resolve(a.path)


def job_generate_images(ctx, project_id: str, payload: dict):
    from app.providers.image import comfyui, procedural
    with session() as db:
        p = db.get(Project, project_id)
        prov = payload.get("provider") or settings_store.get(db, "providers")["image"]
        brief = p.data["brief"]
        if sm.idx(p.state) < sm.idx("GENERATING_OR_IMPORTING_IMAGES"):
            sm.transition(db, p, "SELECTING_PROVIDERS")
            sm.transition(db, p, "GENERATING_OR_IMPORTING_IMAGES", note=f"provider={prov}")
        workflow = settings_store.get(db, "providers").get("comfyui_workflow")
    d = wsp.project_dir(project_id) / "images" / "candidates"
    count, seed0 = int(payload.get("count", 3)), int(payload.get("seed", 1))
    made = []
    for i in range(count):
        ctx.progress(i / count, f"generating candidate {i + 1}/{count} with {prov}")
        seed = seed0 + i
        if prov == "procedural":
            theme = payload.get("theme") or ("saturn" if "saturn" in brief["name"].lower() or "space" in brief["primary_keyword"] else "space")
            out = d / f"procedural_{seed}.png"
            info = procedural.generate(out, theme=theme, seed=seed)
            made.append((out, info))
        elif prov == "comfyui":
            if not workflow:
                raise StageError("No ComfyUI workflow configured (Settings → Providers)")
            for out in comfyui.generate(workflow, d, prompt=brief["image_prompt"], negative=brief["negative_prompt"], seed=seed):
                made.append((out, {"provider": "comfyui", "model": "see workflow", "seed": seed}))
        else:
            raise StageError(f"Unknown image provider {prov}")
    with session() as db:
        p = db.get(Project, project_id)
        ids = []
        for out, info in made:
            lic = {"name": "generated-local", "commercial_use": True, "source": info["provider"]}
            a = wsp.register(db, out, kind="image", project_id=project_id, role="candidate", provider=info["provider"],
                             model=info.get("model"), prompt=brief["image_prompt"], seed=info.get("seed"), license=lic,
                             commercial_ok=True, meta={k: v for k, v in info.items() if k in ("suggested_masks", "quality_note")})
            ids.append(a.id)
        sm.transition(db, p, "IMAGE_REVIEW", note=f"{len(ids)} candidates")
    return {"assets": ids}


def gain_measure_seconds(project: Project) -> float:
    return max(60.0, float(project.data["render"]["loop_seconds"]))


def _audio_gain(db, project: Project, sr: int, profile: dict, tmp: Path) -> float:
    """Measure the raw mix once (one loop, at least 60 s, gain 0) and derive the master gain for the target
    loudness. Cached per audio-config hash and measuring length, so the approved preview and the final render
    use the same gain."""
    h = sm.config_hash(audio_cfg_of(project), MIX_VERSION, profile)  # profile: target loudness changes invalidate it
    measure_s = gain_measure_seconds(project)
    cache = project.data.get("audio_gain") or {}
    if cache.get("hash") == h and cache.get("measure_s", 60) == measure_s:
        return cache["gain_db"]
    cfg = dict(audio_cfg_of(project), master_gain_db=0.0, fade_in_s=0, fade_out_s=0)
    render_wav(cfg, measure_s, tmp, sr, profile=profile)
    L = ff.loudness(tmp)
    tmp.unlink(missing_ok=True)
    if L["integrated_lufs"] is None:
        raise StageError("Mix is silent; enable at least one audible layer")
    gain = round(profile["target_lufs"] - L["integrated_lufs"], 2)
    _set(project, audio_gain={"hash": h, "gain_db": gain, "measured_raw": L, "measure_s": measure_s})
    return gain


def job_build_preview(ctx, project_id: str, payload: dict):
    """Build (or rebuild only the requested parts of) the visual master and audio preview, then mux a preview."""
    parts = set(payload.get("parts", ["visual", "audio"]))
    with session() as db:
        p = db.get(Project, project_id)
        if not sm.valid_approval(db, p, "image"):
            raise StageError("Approve the visual direction (image) first")
        img = _image_path(db, p)
        r, rs = p.data["render"], settings_store.get(db, "render")
        check_loop_seconds(r)
        nvar = loop_variations(p)  # the preview shows every loop variation, so all of them get approved
        seconds = preview_seconds({**r, "_variations": nvar}, payload)
        profile = settings_store.get(db, "audio_profiles")[p.data["audio"].get("profile", "sleep")]
        sm.transition(db, p, "BUILDING_MASTERS", note=f"parts={sorted(parts)}")
        anim, audio_cfg = anim_cfg(p), audio_cfg_of(p)
        gain = _audio_gain(db, p, rs["sample_rate"], profile, wsp.project_dir(project_id) / "audio" / "mixes" / "_measure.wav") if "audio" in parts else None
        encoder = rnd.pick_encoder(rs["video_encoder"])
        from app.media.rendering import dawn_picture
        dawn, night_fresh = None, False
        if dawn_picture.active(p.data.get("scene")):  # dawn with a second picture: a morning loop next to the night loop
            ma = _morning_image(db, p)
            night_fresh = _loop_fresh(db, p, "visual_master", anim, p.data.get("approved_image_asset_id"), r["loop_seconds"] * nvar)
            dawn = {"image": wsp.resolve(ma.path), "image_id": ma.id, "anim": morning_cfg(p)}
            dawn["fresh"] = _loop_fresh(db, p, "visual_master_morning", dawn["anim"], ma.id, r["loop_seconds"] * nvar)
            vm = _latest_asset(db, project_id, "visual_master")
            if night_fresh and (vm.meta or {}).get("encoder"):
                encoder = vm.meta["encoder"]  # both loops and the cross-fade must come from the same encoder
    d = wsp.project_dir(project_id)
    w, h, fps, loop_s = r["width"], r["height"], r["fps"], r["loop_seconds"]
    result, t0 = {}, time.time()
    # Unique file names per build: Windows refuses to overwrite a file another program has open
    # (a video player, Explorer preview, the browser), so never write over earlier outputs.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with session() as db:
        master = _latest_asset_path(db, project_id, "visual_master")
        mix = _latest_asset_path(db, project_id, "audio_mix")
    rendered_night = "visual" in parts and not night_fresh  # a night loop that is still current is not built again
    if rendered_night:
        master = d / "animations" / "masters" / f"master_{stamp}.mp4"
        info = rnd.render_master(img, anim, master, w=w, h=h, fps=fps, loop_s=loop_s, workspace=wsp.ws(), encoder=encoder,
                                 crf=rs["crf"] - 2, preset=rs["preset"], progress=lambda f, m: ctx.progress(f * 0.7, m),
                                 workers=rs.get("workers") or None, variants=nvar)
        ctx.progress(0.72, "checking loop boundary")
        loop = rnd.loop_check(master, img, anim, w // 2, h // 2, fps, loop_s, wsp.ws(), variants=nvar)
        result.update(master=info, loop_check=loop)
        # Keep the master as soon as it exists: a later step (audio, mux, QA) failing must not lose ~1 h of rendering.
        with session() as db:
            p = db.get(Project, project_id)
            _replace_assets(db, project_id, ("visual_master",))
            wsp.register(db, master, kind="visual_master", project_id=project_id, provider="procedural", model="driftbound-fx",
                         duration_s=loop_s * nvar, width=w, height=h, codec="h264",
                         meta={"animation": anim, "loop_check": loop, "encoder": encoder, "geometry": _geometry(p),
                               "image": p.data.get("approved_image_asset_id"), "seconds": round(info["seconds"], 1)})
            _set(p, loop_check=loop, preview_render={"width": w, "height": h, "fps": fps, "loop_seconds": loop_s})
    if dawn and "visual" in parts and not (dawn["fresh"] and not rendered_night):
        # the morning loop: the same loop from the morning image (same seeds, event moments, camera and variations)
        mm = d / "animations" / "masters" / f"master_morning_{stamp}.mp4"
        info_m = rnd.render_master(dawn["image"], dawn["anim"], mm, w=w, h=h, fps=fps, loop_s=loop_s, workspace=wsp.ws(),
                                   encoder=encoder, crf=rs["crf"] - 2, preset=rs["preset"],
                                   progress=lambda f, m: ctx.progress(0.35 + f * 0.35, "morning loop: " + m),
                                   workers=rs.get("workers") or None, variants=nvar)
        loop_m = rnd.loop_check(mm, dawn["image"], dawn["anim"], w // 2, h // 2, fps, loop_s, wsp.ws(), variants=nvar)
        result.update(master_morning=info_m, loop_check_morning=loop_m)
        with session() as db:
            p = db.get(Project, project_id)
            _replace_assets(db, project_id, ("visual_master_morning",))
            wsp.register(db, mm, kind="visual_master_morning", project_id=project_id, provider="procedural", model="driftbound-fx",
                         duration_s=loop_s * nvar, width=w, height=h, codec="h264",
                         meta={"animation": dawn["anim"], "loop_check": loop_m, "encoder": encoder, "geometry": _geometry(p),
                               "image": dawn["image_id"], "seconds": round(info_m["seconds"], 1)})
    if "audio" in parts:
        ctx.progress(0.75, "rendering audio stems and preview mix")
        # Preview = the first N seconds of the final video: fade-in, but no fade-out
        # (the final only fades out at its real end).
        cfg = dict(audio_cfg, master_gain_db=gain, fade_out_s=0)
        stems = []
        check_stems = []
        for layer in cfg.get("layers", []):
            out = d / "audio" / "layers" / f"stem_{wsp.safe_filename(layer['id'])}_{stamp}.wav"
            st = {}
            render_wav(cfg, seconds, out, only_layer=layer["id"], stats=st, force_s=seconds)
            stems.append((layer["id"], out))
            solo = any(l.get("solo") for l in cfg.get("layers", []))
            if not layer.get("mute") and (layer.get("solo") or not solo):
                check_stems.append((layer, out, st.get("scale", 1.0)))
        mix_stats = {}
        mix = rnd.audio_to_wav(cfg, seconds, d / "audio" / "mixes" / f"preview_mix_{stamp}.wav", 48000, profile,
                              profile["true_peak_db"] - LIMITER_HEADROOM_DB, force_s=seconds, stats=mix_stats)
        result["audio_loudness"] = ff.loudness(mix)
        ctx.progress(0.88, "audio check")
        from app.quality.audio_check import check as audio_check
        rec_durations = {}
        for layer, _, _ in check_stems:
            if layer["type"] == "file":
                try:
                    rec_durations[layer["id"]] = float(ff.probe(Path(layer["params"]["path"]))["format"]["duration"])
                except Exception:
                    pass
        result["audio_check"] = audio_check(mix, check_stems, profile, rec_durations, cfg.get("fade_in_s", 4), audio_cfg=cfg,
                                            forced=mix_stats.get("forced"), limiter=mix_stats.get("limiter"))
        result["audio_check"]["built_at"] = datetime.now(timezone.utc).isoformat()
        with session() as db:  # keep the audio as soon as it exists (same reason as the visual master)
            p = db.get(Project, project_id)
            _replace_assets(db, project_id, ("audio_mix", "audio_layer"))
            for lid, path in stems:
                wsp.register(db, path, kind="audio_layer", project_id=project_id, role="stem", provider="synth",
                             model=lid, duration_s=seconds, meta={"layer_id": lid})
            wsp.register(db, mix, kind="audio_mix", project_id=project_id, role="preview", provider="synth",
                         duration_s=seconds, meta={"loudness": result["audio_loudness"], "gain_db": gain, "seed": audio_cfg.get("seed"),
                                                   "audio": audio_cfg})
            _set(p, audio_check=result["audio_check"])
    missing = _missing_masters(project_id, anim, audio_cfg, gain, loop_s * nvar, seconds)
    if dawn:
        with session() as db:
            if not _loop_fresh(db, db.get(Project, project_id), "visual_master_morning", dawn["anim"], dawn["image_id"], loop_s * nvar):
                missing = ", ".join(x for x in (missing, "visual (no morning loop from the current settings yet)") if x)
    if missing:
        # Partial build: what was built is kept; the preview needs the other part too.
        with session() as db:
            p = db.get(Project, project_id)
            from app.workers.worker import _previous_preview_still_valid
            back = "PREVIEW_READY" if _previous_preview_still_valid(db, p) else "IMAGE_APPROVED"
            built = " and ".join(x for x in ("visual", "audio") if x in parts)
            msg = f"Done: {built} master ready, no preview yet. Still needed: {missing}. Build that part to get a preview."
            sm.transition(db, p, back, note=msg)
            budget.record_local_render(db, project_id, time.time() - t0, "partial preview build")
        return {k: v for k, v in result.items() if k not in ("master", "master_morning")} | {
            "partial": True, "message": msg, "missing": missing, "seconds": round(time.time() - t0, 1)}
    with session() as db:
        master = _latest_asset_path(db, project_id, "visual_master")
        mix = _latest_asset_path(db, project_id, "audio_mix")
    ctx.progress(0.92, "muxing preview")
    preview = rnd.mux_preview(master, mix, d / "previews" / f"preview_{stamp}.mp4", seconds)
    ctx.progress(0.94, "qa_auto: checking the rendered frames")
    with session() as db:
        p = db.get(Project, project_id)
        prev_qa = p.data.get("qa_auto") or {}
        last_audio = result.get("audio_check") or p.data.get("audio_check")
        vis_hash = sm.config_hash(p.data.get("approved_image_asset_id"), anim, _geometry(p))
    result["qa_auto"] = _qa_auto(img, anim, r, d, stamp, vis_hash, prev_qa, last_audio, rendered_night, audio_cfg)
    dawn_out = None
    if dawn:
        ctx.progress(0.97, "dawn: sped-up sample of the change and stills")
        with session() as db:
            mm = _latest_asset_path(db, project_id, "visual_master_morning")
        dawn_out = dawn_picture.samples(master, mm, d / "previews", stamp, w=w, h=h, fps=fps)
    with session() as db:
        p = db.get(Project, project_id)
        _replace_assets(db, project_id, ("preview", "daylight_sample"))
        wsp.register(db, preview, kind="preview", project_id=project_id, provider="driftbound", duration_s=seconds)
        from app.media.rendering import daylight
        day = daylight.spec(p.data.get("scene"))
        if dawn_out:  # dawn with a second picture: the change sped up, five stills, and the checks on them
            _replace_assets(db, project_id, ("dawn_change",))
            pl = dawn_plan(p) or {}
            meta = {**day, **pl, "video_s": r["duration_hours"] * 3600}
            wsp.register(db, dawn_out["video"], kind="dawn_change", project_id=project_id, provider="driftbound", duration_s=30.0, meta=meta)
            wsp.register(db, dawn_out["stills"], kind="daylight_sample", project_id=project_id, provider="driftbound", meta=meta)
            _set(p, dawn_check={"items": dawn_out["checks"], "preview_hash": sm.preview_hash(p),
                                "loop_check_morning": (_latest_asset(db, project_id, "visual_master_morning").meta or {}).get("loop_check"),
                                "built_at": datetime.now(timezone.utc).isoformat()})
        elif day:  # what the approval of this preview also covers: the picture at the start, halfway and at the end
            total = r["duration_hours"] * 3600
            pl = daylight.plan(total, loop_s * nvar, day)
            frame = next(daylight.read_frames(master, w, h), None)
            if pl and frame is not None:
                sample = daylight.sample_image(frame, daylight.Grade(day, p.data["animation"].get("masks"), w, h, wsp.ws()),
                                               d / "previews" / f"daylight_{stamp}.jpg")
                wsp.register(db, sample, kind="daylight_sample", project_id=project_id, provider="driftbound",
                             meta={**day, **pl, "video_s": total})
        qa = dict(result["qa_auto"], preview_hash=sm.preview_hash(p))
        _set(p, qa_auto=qa)
        _set(p, preview_hash=sm.preview_hash(p), preview_built_at=datetime.now(timezone.utc).isoformat())
        budget.record_local_render(db, project_id, time.time() - t0, "preview build")
        sm.transition(db, p, "PREVIEW_READY", note=f"Preview ready: {seconds:g} s (loop {loop_s:g} s)")
    return {k: v for k, v in result.items() if k not in ("master", "master_morning")} | {"seconds": round(time.time() - t0, 1)}


def _latest_asset(db: Session, project_id: str, kind: str) -> Asset | None:
    return db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == kind).order_by(Asset.id.desc())).first()


def _loop_fresh(db: Session, p: Project, kind: str, anim: dict, image_id, loop_s: float) -> bool:
    """True when the stored loop of this kind was built from exactly these settings, this image and this size, so
    it can be used again. A loop from before images were recorded counts when the last picture check saw the same
    settings."""
    a = _latest_asset(db, p.id, kind)
    if not a or not wsp.resolve(a.path).exists():
        return False
    m = a.meta or {}
    if m.get("animation") != anim or a.duration_s is None or abs(float(a.duration_s) - loop_s) > 1e-3:
        return False
    if m.get("geometry", p.data.get("preview_render")) != _geometry(p):
        return False
    if "image" in m:
        return m["image"] == image_id
    return (p.data.get("qa_auto") or {}).get("visual_hash") == sm.config_hash(image_id, anim, _geometry(p))


def _replace_assets(db, project_id: str, kinds: tuple):
    for kind in kinds:
        for old in db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == kind)):
            _try_delete_file(old.path)
            db.delete(old)


def _missing_masters(project_id: str, anim: dict, audio_cfg: dict, gain, loop_s: float, seconds: float) -> str | None:
    """What a preview still needs: a visual master built from the current animation and an audio mix built from
    the current audio config (masters from an older config don't count). None when both are ready."""
    with session() as db:
        vm = db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == "visual_master")
                        .order_by(Asset.id.desc())).first()
        am = db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == "audio_mix")
                        .order_by(Asset.id.desc())).first()
        need = []
        if not vm or not wsp.resolve(vm.path).exists():
            need.append("visual (no visual master yet)")
        elif (vm.meta or {}).get("animation") not in (None, anim):
            need.append("visual (the master was built from an older animation)")
        elif vm.duration_s is not None and abs(float(vm.duration_s) - loop_s) > 1e-3:
            need.append(f"visual (the master is a {float(vm.duration_s):g} s loop; the loop length is now {loop_s:g} s)")
        if not am or not wsp.resolve(am.path).exists():
            need.append("audio (no audio mix yet)")
        elif "audio" in (am.meta or {}) and am.meta["audio"] != audio_cfg:
            need.append("audio (the mix was built from an older audio config)")
        elif am.duration_s is not None and float(am.duration_s) < seconds - 1e-3:  # longer is fine: the mux trims
            need.append(f"audio (the mix is {float(am.duration_s):g} s; the preview is now {seconds:g} s)")
        return ", ".join(need) or None


def _peak_memory_mb() -> float | None:
    """Peak memory of this worker process (+ finished render workers on Unix)."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        if hasattr(mi, "peak_wset"):  # Windows
            return round(mi.peak_wset / 2 ** 20, 1)
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        return round(kb / 1024, 1)
    except Exception:
        return None


def _qa_auto(img, anim, render, d, stamp, vis_hash, prev_qa, audio_check_result, visual_rebuilt, audio_cfg=None) -> dict:
    """Run (or reuse) the visual QA and merge it with the audio check into one report."""
    from app.quality import qa_auto
    if not visual_rebuilt and prev_qa.get("visual_hash") == vis_hash and prev_qa.get("visual_items") is not None:
        vis = {"items": prev_qa["visual_items"], "crops": prev_qa.get("crops", []), "reused": True}
    else:
        polys = {k: len((v or {}).get("polygons", [])) for k, v in (anim.get("masks") or {}).items()}
        vis = qa_auto.run(img, anim, render, wsp.ws(), d / "quality" / f"qa_{stamp}", polys)
        vis["crops"] = [{**c, "path": wsp.rel(c["path"])} for c in vis["crops"]]
    mem = _peak_memory_mb()
    items = [qa_auto._item("build", "Preview built", "pass", f"peak memory {mem} MB" if mem else None, None,
                           "Render workers on Windows are separate processes and not included")] + list(vis["items"])
    items += qa_auto.sync_items(anim, audio_cfg, render, wsp.ws())  # depends on audio too: never reused
    level = {"ok": "pass", "warn": "warn", "error": "fail"}
    for a in (audio_check_result or {}).get("items", []):
        items.append(qa_auto._item("audio", a["check"], level[a["level"]], None, None, a.get("detail"),
                                   blocking=a["level"] == "error"))
    blocking = [i for i in items if i.get("blocking")]
    return {"built_at": datetime.now(timezone.utc).isoformat(), "visual_hash": vis_hash, "visual_items": vis["items"],
            "items": items, "crops": vis["crops"], "blocking": bool(blocking), "peak_memory_mb": mem,
            "audio_metrics": (audio_check_result or {}).get("metrics"), "visual_reused": bool(vis.get("reused"))}


def approve_preview(db: Session, project: Project, note=None):
    if project.state != "PREVIEW_READY":
        raise StageError(f"Preview not ready (state {project.state})")
    h = sm.preview_hash(project)
    if project.data.get("preview_hash") != h:
        raise StageError("Configuration changed since the preview was built; rebuild the preview")
    _check_geometry(project)
    qa = project.data.get("qa_auto")
    if qa and qa.get("preview_hash") == h and qa.get("blocking"):
        failing = [i["check"] for i in qa["items"] if i.get("blocking")]
        raise StageError(f"{len(failing)} blocking QA check(s) failed: " + "; ".join(failing[:5]))
    sm.approve(db, project, "preview", "approved", note, h)
    sm.transition(db, project, "PREVIEW_APPROVED", "user", "Preview approved")


def job_render_final(ctx, project_id: str, payload: dict):
    with session() as db:
        p = db.get(Project, project_id)
        h = sm.preview_hash(p)
        if not sm.valid_approval(db, p, "preview", h):
            raise StageError("Full renders require an approved preview of the current configuration")
        _check_geometry(p)
        r, rs = p.data["render"], settings_store.get(db, "render")
        duration = float(payload.get("duration_s") or r["duration_hours"] * 3600)
        if duration > checks.YT_MAX_SECONDS:
            raise StageError("Duration exceeds the YouTube limit")
        profile = settings_store.get(db, "audio_profiles")[p.data["audio"].get("profile", "sleep")]
        gain = (p.data.get("audio_gain") or {}).get("gain_db")
        ag = p.data.get("audio_gain") or {}
        if ag.get("hash") != sm.config_hash(audio_cfg_of(p), MIX_VERSION, profile) or \
                ag.get("measure_s", 60) != gain_measure_seconds(p):
            raise StageError("Audio gain is stale; rebuild the preview")
        audio_cfg = dict(audio_cfg_of(p), master_gain_db=gain)
        if "_total_s" in audio_cfg:
            audio_cfg["_total_s"] = duration  # the length actually rendered
        if "_dawn" in audio_cfg:
            pl = dawn_plan(p, duration)
            audio_cfg = {k: v for k, v in audio_cfg.items() if k != "_dawn"} | ({"_dawn": [pl["starts_s"], pl["ends_s"]]} if pl else {})
        master = _latest_asset_path(db, project_id, "visual_master")
        if not master or not master.exists():
            raise StageError("Visual master missing; rebuild the preview")
        mbytes = master.stat().st_size
        est = int(mbytes * duration / (r["loop_seconds"] * loop_variations(p)) + duration * rs["audio_bitrate_kbps"] * 125)
        from app.media.rendering import daylight
        master_s = r["loop_seconds"] * loop_variations(p)
        day = daylight.spec(p.data.get("scene"))
        day_plan = daylight.plan(duration, master_s, day) if day else None
        from app.media.rendering import dawn_picture
        morning_master = None
        if day_plan and dawn_picture.active(p.data.get("scene")):  # the morning loop exists already; only the cross-fade is made
            ma_img = _morning_image(db, p)
            if not _loop_fresh(db, p, "visual_master_morning", morning_cfg(p), ma_img.id, master_s):
                raise StageError("The morning loop is missing or was built from older settings; rebuild the preview")
            morning_master = _latest_asset_path(db, project_id, "visual_master_morning")
            est += int(mbytes * day_plan["transition"] * 1.3)
        elif day_plan:  # the end state and the transition are made first, as files next to the master
            est += int(mbytes * (day_plan["transition"] + 1) * 1.3)
            day_grade = daylight.Grade(day, p.data["animation"].get("masks"), r["width"], r["height"], wsp.ws())
        if day_plan:
            ma = db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == "visual_master")
                            .order_by(Asset.id.desc())).first()
            # the same encoder as the master, so the parts can be joined without re-encoding
            encoder = ((ma.meta or {}).get("encoder") if ma else None) or rnd.pick_encoder(rs["video_encoder"])
        if wsp.disk_free_bytes() < est * 1.2 + 2 * 1024 ** 3:
            raise StageError(f"Not enough disk space: need ~{est / 1e9:.1f} GB + margin")
        sm.transition(db, p, "RENDERING", note=f"{duration / 3600:.2f} h, est. {est / 1e9:.2f} GB")
        brand = settings_store.get(db, "brand")
    d = wsp.project_dir(project_id)
    out = d / "exports" / f"{project_id}_{int(duration)}s.mp4"
    t0 = time.time()
    playlist, parts, share = None, [], 0.0
    if day_plan:
        share = 0.3  # of the progress bar
        frames = int(round(master_s * r["fps"]))
        enc = dict(encoder=encoder, crf=rs["crf"] - 2, preset=rs["preset"])
        graded, trans = (master.with_name(f"{master.stem}_daylight_{x}.mp4") for x in ("end", "change"))
        parts = [graded, trans, master.with_name(f"{master.stem}_daylight.ffconcat")]
        if morning_master:  # night loop, cross-fade in linear light, morning loop: only the cross-fade is encoded
            parts = parts[1:]
            dawn_picture.render_crossfade(master, morning_master, trans, day_plan["transition"], frames, w=r["width"], h=r["height"],
                                          fps=r["fps"], **enc, progress=lambda f, m: ctx.progress(f * share, m))
            graded = morning_master
        else:
            daylight.render_graded(master, graded, day_grade, w=r["width"], h=r["height"], fps=r["fps"], frames=frames, **enc,
                                   progress=lambda f, m: ctx.progress(f * 0.08, m))
            ctx.progress(0.08, f"daylight: the change itself ({day_plan['transition'] * master_s / 60:.0f} min of video to encode)")
            daylight.render_transition(master, graded, trans, day_plan["transition"], frames, fps=r["fps"], h=r["height"], **enc)
        playlist = daylight.concat_list(parts[-1], master, trans, graded, day_plan, master_s)
    try:
        rnd.render_final(master, audio_cfg, duration, out, profile=profile, ceiling_db=profile["true_peak_db"] - LIMITER_HEADROOM_DB,
                         audio_kbps=rs["audio_bitrate_kbps"], playlist=playlist,
                         progress=lambda f, m: ctx.progress(share + f * (0.8 - share), m))
    finally:
        for f in parts:  # they are inside the final now
            _try_delete_path(f)
    if day_plan:  # the joins between the parts must play like any other moment
        for t in (day_plan["starts_s"], day_plan["ends_s"]):
            if t < duration - 1:
                try:
                    ff.run(["-v", "error", "-xerror", "-ss", f"{max(0.0, t - 2):.3f}", "-i", str(out), "-t", "4", "-an", "-f", "null", "-"])
                except ff.FFmpegError as e:
                    _try_delete_path(out)
                    raise StageError(f"The daylight change could not be joined to the loop at {t / 60:.0f} min "
                                     f"({str(e)[-200:]}). Rebuild the preview and render again, or switch the daylight change off.")
    render_s = time.time() - t0
    dawn_final = dawn_picture.final_checks(out, day_plan, master_s, duration, w=r["width"], h=r["height"], fps=r["fps"],
                                           morning=morning_master) if morning_master else None
    with session() as db:
        p = db.get(Project, project_id)
        if dawn_final is not None:
            _set(p, dawn_check={**(p.data.get("dawn_check") or {}), "final_items": dawn_final})
        for old in db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == "final_video")):
            old.role = "superseded"
        fa = wsp.register(db, out, kind="final_video", project_id=project_id, role="selected", provider="driftbound",
                          duration_s=duration, width=r["width"], height=r["height"], codec="h264",
                          meta={"preview_hash": h, "audio_gain_db": gain, "render_seconds": round(render_s, 1),
                                **({"daylight": {**day, **day_plan}} if day_plan else {})})
        budget.record_local_render(db, project_id, render_s, "final render")
        sm.transition(db, p, "QUALITY_CHECK")
        fid = fa.id
    ctx.progress(0.82, "technical quality checks")
    tech = checks.technical(out, expected_s=duration, w=r["width"], h=r["height"], profile=profile, master=master)
    ctx.progress(0.92, "thumbnails and metadata")
    with session() as db:
        p = db.get(Project, project_id)
        _set(p, qa_technical=tech.dict(), final_asset_id=fid)
        generate_thumbnails(db, p, brand)
        generate_metadata(db, p)
        run_creative_qa(db, p)
        sm.transition(db, p, "FINAL_REVIEW", note=f"QA: {tech.dict()['status']}")
    return {"final_asset_id": fid, "qa": tech.dict()["status"], "render_seconds": round(render_s, 1)}


def _final_hours(db: Session, p: Project) -> float:
    """Duration of the actual final render (falls back to the target duration)."""
    fa = db.get(Asset, p.data["final_asset_id"]) if p.data.get("final_asset_id") else None
    return (fa.duration_s / 3600) if fa and fa.duration_s else p.data["render"]["duration_hours"]


def _thumbnail_avoid(p: Project):
    """Union of the animated effects' masks (candles, mugs, fire...) at thumbnail size: text shouldn't cover them."""
    from app.media.animation.masks import build_mask
    anim = p.data.get("animation") or {}
    out = np.zeros((th.H, th.W), np.float32)
    for e in anim.get("effects", []):
        spec = e.get("mask")
        if isinstance(spec, str):
            spec = (anim.get("masks") or {}).get(spec)
        if not spec or e.get("enabled") is False:
            continue
        try:
            m = build_mask(spec, th.W, th.H, wsp.ws())
        except Exception:
            continue
        if float(m.mean()) < 0.6:  # skip frame-wide areas (sky, fog): they say nothing about where the subject is
            out = np.maximum(out, m)
    return out


def generate_thumbnails(db: Session, p: Project, brand: dict, position: str | None = None):
    d = wsp.project_dir(p.id)
    img = _image_path(db, p)
    position = position or p.data.get("thumbnail_text_position") or "auto"
    hours = _final_hours(db, p)
    text = f"{int(hours)} HOURS" if float(hours).is_integer() and hours >= 1 else None
    regenerate = position is not None and p.data.get("thumbnail_asset_id")
    for old in db.scalars(select(Asset).where(Asset.project_id == p.id, Asset.kind == "thumbnail")):
        if regenerate:  # new candidates replace the old ones; the selected thumbnail stays until you pick another
            old.role = old.role if old.role == "selected" else "history"
        else:
            old.role = "history" if old.role == "selected" else old.role
    if position:
        _set(p, thumbnail_text_position=position)
    first = None
    for v in th.generate(img, d / "thumbnails", text=text, palette=brand["palette"], position=position,
                         avoid=_thumbnail_avoid(p), stamp=datetime.now().strftime("%Y%m%d_%H%M%S")):
        a = wsp.register(db, v["path"], kind="thumbnail", project_id=p.id, role="candidate", provider="driftbound",
                         meta={"variant": v["variant"], "note": v["note"]})
        first = first or a
    if first and not p.data.get("thumbnail_asset_id"):
        first.role = "selected"
        _set(p, thumbnail_asset_id=first.id)


def generate_metadata(db: Session, p: Project, use_llm=True):
    brand = settings_store.get(db, "brand")
    assets = list(db.scalars(select(Asset).where(Asset.project_id == p.id)))
    attributions = [t for t in (evaluate_asset(a).get("attribution_text") for a in assets if a.kind in ("audio_licensed", "video_clip", "pan_strip")) if t]
    disc = md.disclosure_recommendation([a for a in assets if a.kind == "image" and a.role == "approved"])
    m = md.template_metadata(p.data["brief"], _final_hours(db, p), brand, attributions, disc)
    m.category_id = settings_store.get(db, "publishing")["default_category_id"]
    _set(p, metadata=m.model_dump(), metadata_errors=md.validate(m))
    db.add(MetadataRevision(project_id=p.id, title=m.title, description=m.description, tags=m.tags,
                            thumbnail_asset_id=p.data.get("thumbnail_asset_id"), observation="generated (template)"))


class NeedsConfirmation(StageError):
    pass


def save_metadata(db: Session, p: Project, meta: dict, reopen_final: bool = False):
    """Save metadata. The final approval covers the metadata, so changing it after approval reopens the final review;
    that only happens with reopen_final=True (the dashboard asks first). Saving unchanged metadata changes nothing."""
    m = md.Metadata(**{**p.data.get("metadata", {}), **meta})
    m.tags = md.fit_tags(m.tags)
    try:
        old = md.Metadata(**p.data["metadata"]) if p.data.get("metadata") else None
    except Exception:
        old = None
    if old is not None:
        old.tags = md.fit_tags(old.tags)
    if old is not None and m.model_dump() == old.model_dump():
        return p.data.get("metadata_errors") or []
    if sm.valid_approval(db, p, "final") and not reopen_final:
        raise NeedsConfirmation("The final is approved and its approval includes the metadata. Saving this change "
                                "reopens the final review: approve the final again before export/upload.")
    errs = md.validate(m)
    _set(p, metadata=m.model_dump(), metadata_errors=errs)
    db.add(MetadataRevision(project_id=p.id, title=m.title, description=m.description, tags=m.tags,
                            thumbnail_asset_id=p.data.get("thumbnail_asset_id"), observation="edited by user"))
    if sm.valid_approval(db, p, "final"):
        sm.invalidate_from(db, p, "final", "metadata changed")
        if p.state in ("APPROVED", "READY_FOR_UPLOAD"):
            sm.transition(db, p, "FINAL_REVIEW", note="metadata changed after approval")
    run_creative_qa(db, p)
    return errs


def select_thumbnail(db: Session, p: Project, asset_id: int):
    a = db.get(Asset, asset_id)
    if not a or a.project_id != p.id or a.kind != "thumbnail":
        raise StageError("Thumbnail not found")
    for t in db.scalars(select(Asset).where(Asset.project_id == p.id, Asset.kind == "thumbnail", Asset.role == "selected")):
        t.role = "candidate"
    a.role = "selected"
    _set(p, thumbnail_asset_id=asset_id)
    run_creative_qa(db, p)


def record_license_evidence(db: Session, a: Asset, fields: dict) -> dict:
    """Merge rights evidence into an asset's license (keeping the previous license in meta.license_history), set
    commercial_ok, re-run the rights evaluation and, when the project already has a final QA, its creative part.
    fields: commercial_ok, source, tool, evidence_text, evidence_url, name (all optional)."""
    from app.licensing.licenses import evaluate_asset
    if not fields:
        raise StageError("Nothing to record: send at least one of commercial_ok, source, tool, evidence_text, evidence_url")
    url = fields.get("evidence_url")
    if url is not None and not url.startswith(("https://", "http://")):
        raise StageError("evidence_url must be an http(s) link")
    before = dict(a.license or {})
    lic = dict(before)
    for k in ("source", "tool", "name"):
        if k in fields:
            lic[k] = fields[k]
    if "commercial_ok" in fields:
        lic["commercial_use"] = bool(fields["commercial_ok"])
    if "evidence_text" in fields or "evidence_url" in fields:
        old = lic.get("evidence")
        ev = dict(old) if isinstance(old, dict) else ({"previous": old} if old else {})
        if "evidence_text" in fields:
            ev["text"] = fields["evidence_text"]
        if "evidence_url" in fields:
            ev["url"] = fields["evidence_url"]
        lic["evidence"] = ev
    if not lic.get("name"):
        lic["name"] = "custom"  # rights rest on the stored evidence, not on a known license
    lic["evidence_recorded_at"] = datetime.now(timezone.utc).isoformat()
    a.license = lic
    if "commercial_ok" in fields:
        a.commercial_ok = bool(fields["commercial_ok"])
    evaluation = evaluate_asset(a)
    history = list((a.meta or {}).get("license_history") or []) + [{"at": lic["evidence_recorded_at"], "license": before}]
    a.meta = {**(a.meta or {}), "evaluation": evaluation, "license_history": history[-10:]}
    qa = None
    p = db.get(Project, a.project_id) if a.project_id else None
    if p is not None and p.data.get("qa_creative") is not None:  # only refresh a final QA that already ran
        run_creative_qa(db, p)
        qa = p.data["qa_creative"]
    db.flush()
    return {"asset": {c.name: getattr(a, c.name) for c in a.__table__.columns if c.name in ("id", "kind", "license", "commercial_ok", "meta")},
            "evaluation": evaluation, "qa_creative": qa}


def run_creative_qa(db: Session, p: Project):
    thumb = db.get(Asset, p.data.get("thumbnail_asset_id")) if p.data.get("thumbnail_asset_id") else None
    meta = md.Metadata(**p.data["metadata"]) if p.data.get("metadata") else None
    _set(p, qa_creative=checks.creative(db, p, meta, thumb).dict())


def approve_final(db: Session, p: Project, note=None):
    if p.state != "FINAL_REVIEW":
        raise StageError(f"Not in final review (state {p.state})")
    errs = (p.data.get("qa_technical") or {}).get("errors", []) + (p.data.get("qa_creative") or {}).get("errors", [])
    if errs:
        raise StageError(f"{len(errs)} blocking QA errors: " + "; ".join(e["check"] for e in errs))
    sm.approve(db, p, "final", "approved", note, sm.config_hash(p.data.get("final_asset_id"), p.data.get("metadata"),
                                                                 p.data.get("thumbnail_asset_id")))
    sm.transition(db, p, "APPROVED", "user", "Final content approved")


def manifest(db: Session, p: Project) -> dict:
    assets = list(db.scalars(select(Asset).where(Asset.project_id == p.id)))
    return {
        "project": p.id, "name": p.name, "generated_at": datetime.now(timezone.utc).isoformat(),
        "creative_brief": p.data["brief"], "image_prompt": p.data["brief"].get("image_prompt"),
        "animation": p.data["animation"], "audio": p.data["audio"], "audio_gain": p.data.get("audio_gain"),
        "render": p.data["render"], "loop_check": p.data.get("loop_check"),
        "assets": [{"id": a.id, "kind": a.kind, "role": a.role, "path": a.path, "sha256": a.sha256, "provider": a.provider,
                    "model": a.model, "seed": a.seed, "license": a.license, "cost_eur": a.cost_eur} for a in assets],
        "quality": {"technical": p.data.get("qa_technical"), "creative": p.data.get("qa_creative")},
        "approvals": [{"stage": a.stage, "decision": a.decision, "valid": a.valid, "at": a.at.isoformat(), "note": a.note}
                      for a in db.scalars(select(Approval).where(Approval.project_id == p.id))],
        "transitions": [{"from": t.from_state, "to": t.to_state, "actor": t.actor, "at": t.at.isoformat()}
                        for t in db.scalars(select(StateTransition).where(StateTransition.project_id == p.id))],
        "api_cost_eur": budget.api_spend(db, p.id),
        "note": "Internal production documentation. Not a guarantee of YouTube Partner Program approval.",
    }


CHECKLIST = """# Publishing checklist: {name}

- [ ] Watched the preview and spot-checked the final video (start, a loop boundary, the end)
- [ ] Title, description and tags reviewed (no health claims)
- [ ] Thumbnail represents the video accurately
- [ ] Audience: "made for kids" answered explicitly in YouTube Studio ({kids})
- [ ] Altered/synthetic content disclosure set as recommended: {disclosure}
- [ ] Sound credits present for every attribution-required asset
- [ ] Upload as **Private** first; check processing, HD availability and copyright checks
- [ ] Add to playlist: {playlist}
- [ ] Publish or schedule only after the private upload looks right
- [ ] Monetization settings are configured manually in YouTube Studio (not available via the API)
"""


def export_package(db: Session, p: Project) -> Path:
    if p.state not in ("APPROVED", "READY_FOR_UPLOAD", "UPLOADED_PRIVATE", "PUBLISH_APPROVED", "SCHEDULED", "PUBLISHED"):
        raise StageError("Approve the final content first")
    d = wsp.ws() / "exports" / p.id
    d.mkdir(parents=True, exist_ok=True)
    video = db.get(Asset, p.data["final_asset_id"])
    thumb = db.get(Asset, p.data["thumbnail_asset_id"]) if p.data.get("thumbnail_asset_id") else None
    src = wsp.resolve(video.path)
    dst = d / src.name
    if not dst.exists():
        try:
            dst.hardlink_to(src)  # no media duplication
        except OSError:
            shutil.copy2(src, dst)
    if thumb:
        shutil.copy2(wsp.resolve(thumb.path), d / "thumbnail.jpg")
    m = p.data["metadata"]
    (d / "title.txt").write_text(m["title"], encoding="utf-8")
    (d / "description.txt").write_text(m["description"], encoding="utf-8")
    (d / "tags.txt").write_text(", ".join(m["tags"]), encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(manifest(db, p), indent=2, default=str), encoding="utf-8")
    (d / "CHECKLIST.md").write_text(CHECKLIST.format(
        name=p.name, kids=settings_store.get(db, "publishing").get("made_for_kids_confirmed"),
        disclosure=m.get("synthetic_disclosure", {}).get("reason"), playlist=m.get("playlist")), encoding="utf-8")
    if p.state == "APPROVED":
        sm.transition(db, p, "READY_FOR_UPLOAD", note="Upload package exported")
    _set(p, export_dir=wsp.rel(d))
    return d


def job_upload_private(ctx, project_id: str, payload: dict):
    from app.providers.youtube.publisher import get_publisher
    with session() as db:
        p = db.get(Project, project_id)
        if p.state not in ("READY_FOR_UPLOAD", "UPLOADING_PRIVATE"):
            raise StageError("Export the approved package first")
        pub_s = settings_store.get(db, "publishing")
        if pub_s.get("made_for_kids_confirmed") is None:
            raise StageError("Confirm the audience ('made for kids' yes/no) in Settings → Publishing first")
        video = db.get(Asset, p.data["final_asset_id"])
        dup = db.scalars(select(Upload).where(Upload.file_sha256 == video.sha256, Upload.status == "uploaded")).first()
        if dup:
            raise StageError(f"This exact file was already uploaded (video {dup.youtube_id}); duplicate upload blocked")
        name = settings_store.get(db, "providers")["youtube_publisher"]
        up = Upload(project_id=project_id, provider=name, file_sha256=video.sha256, status="uploading")
        db.add(up)
        db.flush()
        upload_id = up.id
        meta = dict(p.data["metadata"], made_for_kids=pub_s["made_for_kids_confirmed"],
                    contains_synthetic_media=p.data["metadata"].get("synthetic_disclosure", {}).get("contains_synthetic_media_flag", False))
        vpath = wsp.resolve(video.path)
        tpath = wsp.resolve(db.get(Asset, p.data["thumbnail_asset_id"]).path) if p.data.get("thumbnail_asset_id") else None
        sm.transition(db, p, "UPLOADING_PRIVATE", note=f"provider={name}")
    publisher = get_publisher(name)
    res = publisher.upload(vpath, meta, tpath, progress=lambda f: ctx.progress(f, "uploading (private)"))
    with session() as db:
        p = db.get(Project, project_id)
        up = db.get(Upload, upload_id)
        up.status, up.youtube_id, up.privacy, up.progress = "uploaded", res["video_id"], "private", 1.0
        _set(p, youtube_video_id=res["video_id"])
        sm.transition(db, p, "UPLOADED_PRIVATE", note=f"video {res['video_id']} (private)")
    return res


def approve_publication(db: Session, p: Project, mode: str, publish_at: str | None = None, note=None):
    from app.providers.youtube.publisher import get_publisher
    if p.state != "UPLOADED_PRIVATE":
        raise StageError("Only private uploads can be published")
    if mode not in ("public", "unlisted", "schedule"):
        raise StageError("mode must be public, unlisted or schedule")
    sm.approve(db, p, "publish", "approved", note, f"{mode}:{publish_at}")
    sm.transition(db, p, "PUBLISH_APPROVED", "user", f"Publication approved: {mode} {publish_at or ''}")
    pub = get_publisher(settings_store.get(db, "providers")["youtube_publisher"])
    pub.set_publication(p.data["youtube_video_id"], "private" if mode == "schedule" else mode, publish_at)
    up = db.scalars(select(Upload).where(Upload.project_id == p.id).order_by(Upload.id.desc())).first()
    if up:
        up.privacy = "private" if mode == "schedule" else mode
        up.publish_at = datetime.fromisoformat(publish_at) if publish_at else None
    sm.transition(db, p, "SCHEDULED" if mode == "schedule" else "PUBLISHED", note=mode)


def job_quick_preview(ctx, project_id: str, payload: dict):
    """10-second check at half resolution: effects + sound, ~1 minute. Changes no state or approvals."""
    seconds = float(payload.get("seconds", 10))
    with session() as db:
        p = db.get(Project, project_id)
        img = _image_path(db, p)
        r, rs = p.data["render"], settings_store.get(db, "render")
        profile = settings_store.get(db, "audio_profiles")[p.data["audio"].get("profile", "sleep")]
        anim, audio_cfg = anim_cfg(p), audio_cfg_of(p)
        gain = _audio_gain(db, p, rs["sample_rate"], profile, wsp.project_dir(project_id) / "audio" / "mixes" / "_measure.wav")
    d = wsp.project_dir(project_id)
    w, h = r["width"] // 4 * 2, r["height"] // 4 * 2
    fps, loop_s = r["fps"], r["loop_seconds"]
    n = int(seconds * fps)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video = d / "previews" / f"quick_video_{stamp}.mp4"
    frames = rnd.iter_frames_parallel(img, anim, w, h, fps, loop_s, wsp.ws(), rnd.auto_workers(w, h, rs.get("workers") or None),
                                      n_frames=n)
    rnd.encode_frames(frames, video, w=w, h=h, fps=fps, total=n, encoder="libx264", crf=23, preset="veryfast",
                      progress=lambda f, m: ctx.progress(f * 0.85, m))
    wav = rnd.audio_to_wav(dict(audio_cfg, master_gain_db=gain, fade_out_s=0), seconds, d / "audio" / "mixes" / f"quick_{stamp}.wav",
                           48000, profile, profile["true_peak_db"] - LIMITER_HEADROOM_DB, force_s=seconds)
    out = rnd.mux_preview(video, wav, d / "previews" / f"quick_{stamp}.mp4", seconds)
    for tmp in (video, wav):
        try:
            tmp.unlink()
        except OSError:
            pass
    with session() as db:
        for old in db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == "quick_preview")):
            _try_delete_file(old.path)
            db.delete(old)
        a = wsp.register(db, out, kind="quick_preview", project_id=project_id, provider="driftbound", duration_s=seconds,
                         width=w, height=h)
    return {"asset_id": a.id, "seconds": seconds}


def job_effect_clip(ctx, project_id: str, payload: dict):
    """A few seconds of one effect's area at full output resolution, every effect on, no sound: to judge size,
    speed and visibility of that effect as they will be in the final. Changes no state or approvals."""
    from app.media.animation.masks import build_mask
    seconds = min(10.0, max(1.0, float(payload.get("seconds", 5))))
    with session() as db:
        p = db.get(Project, project_id)
        img, r, anim = _image_path(db, p), p.data["render"], anim_cfg(p)
    eff = next((e for e in anim.get("effects", []) if e.get("id") == payload.get("effect")), None)
    if eff is None:
        raise StageError(f"No effect {payload.get('effect')!r} in this project")
    W, H, fps, loop_s = int(r["width"]), int(r["height"]), int(r["fps"]), float(r["loop_seconds"])
    x0, y0, x1, y1 = W // 4, H // 4, 3 * W // 4, 3 * H // 4  # no mask: the middle of the frame
    spec = (anim.get("masks") or {}).get(eff.get("mask")) if isinstance(eff.get("mask"), str) else None
    if spec and not eff.get("attach_to"):
        ys, xs = np.nonzero(build_mask(spec, W, H, wsp.ws()) > 0.05)
        if len(xs):
            pad = int(0.06 * W)
            x0, x1, y0, y1 = max(0, xs.min() - pad), min(W, xs.max() + pad), max(0, ys.min() - pad), min(H, ys.max() + pad)
    x0, y0 = int(x0) // 2 * 2, int(y0) // 2 * 2
    cw, ch = max(64, (int(x1) - x0) // 2 * 2), max(64, (int(y1) - y0) // 2 * 2)
    T = int(round(loop_s * fps))
    n = min(T, int(seconds * fps))
    f0 = max(0, min(int(float(payload.get("start", 0)) * fps), T - n))
    with session() as db:
        workers = rnd.auto_workers(W, H, settings_store.get(db, "render").get("workers") or None)
    d = wsp.project_dir(project_id)
    out = d / "previews" / f"effect_{wsp.safe_filename(eff['id'])}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    frames = (np.ascontiguousarray(fr[y0:y0 + ch, x0:x0 + cw]) for fr in
              rnd.iter_frames_parallel(img, anim, W, H, fps, loop_s, wsp.ws(), workers, n_frames=n, start=f0))
    rnd.encode_frames(frames, out, w=cw, h=ch, fps=fps, total=n, encoder="libx264", crf=18, preset="veryfast",
                      progress=lambda f, m: ctx.progress(f, m))
    with session() as db:
        for old in db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == "effect_clip")):
            _try_delete_file(old.path)
            db.delete(old)
        a = wsp.register(db, out, kind="effect_clip", project_id=project_id, provider="driftbound", duration_s=seconds,
                         width=cw, height=ch, meta={"effect": eff["id"], "start_s": f0 / fps, "crop": [x0, y0, cw, ch], "of": [W, H]})
    return {"asset_id": a.id, "effect": eff["id"]}


def job_youtube_check(ctx, project_id: str, payload: dict):
    """A few seconds of the current settings at output resolution, re-encoded like YouTube would (an estimate),
    with what is left of each effect measured. Stored as data.youtube_check; changes no state or approvals."""
    from app.media.animation.masks import build_mask
    from app.quality import youtube_check as yt
    seconds = min(10.0, max(2.0, float(payload.get("seconds", 6))))
    with session() as db:
        p = db.get(Project, project_id)
        img, r, anim, h = _image_path(db, p), p.data["render"], anim_cfg(p), sm.preview_hash(p)
        workers = None
        rs = settings_store.get(db, "render")
    W, H, fps, loop_s = int(r["width"]), int(r["height"]), int(r["fps"]), float(r["loop_seconds"])
    T = int(round(loop_s * fps))
    n = min(T, int(seconds * fps))
    f0 = max(0, min(int(float(payload.get("start", 0)) * fps), T - n))
    d = wsp.project_dir(project_id) / "quality"
    d.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    src, sim, out = d / f"yt_src_{stamp}.mp4", d / f"yt_sim_{stamp}.webm", d / f"youtube_check_{stamp}.mp4"
    try:
        frames = rnd.iter_frames_parallel(img, anim, W, H, fps, loop_s, wsp.ws(), rnd.auto_workers(W, H, rs.get("workers") or workers),
                                          n_frames=n, start=f0)
        rnd.encode_frames(frames, src, w=W, h=H, fps=fps, total=n, encoder="libx264", crf=8, preset="veryfast",
                          progress=lambda f, m: ctx.progress(f * 0.6, m))
        ctx.progress(0.62, "re-encoding like YouTube (estimate)")
        info = yt.encode_like_youtube(src, sim, H, fps)
        if sim.suffix == ".webm" and info["codec"] != "VP9":
            sim = sim.with_suffix(".mp4") if sim.with_suffix(".mp4").exists() else sim
        ctx.progress(0.85, "measuring what is left")
        regions, kinds = {}, {}
        for e in anim.get("effects", []):
            spec = (anim.get("masks") or {}).get(e.get("mask")) if isinstance(e.get("mask"), str) else None
            if e.get("enabled", True) and e.get("id") and not e.get("attach_to") and (spec or e.get("mask") is None):
                regions[e["id"]] = build_mask(spec, W // 4, H // 4, wsp.ws()) if spec else np.ones((H // 4, W // 4), np.float32)
                kinds[e["id"]] = e["type"]
        m = yt.measure(src, sim, regions)
        found = yt.items(m, info, H, kinds)
        worst = min((k for k in regions if m["kept"].get(k) is not None), key=lambda k: m["kept"][k], default=None)
        cw, ch = min(W, 960) // 2 * 2, min(H, 720) // 2 * 2
        cx, cy = W // 2, H // 2
        if worst:
            ys, xs = np.nonzero(regions[worst] > 0.3)
            if len(xs):
                cx, cy = int(xs.mean() * 4), int(ys.mean() * 4)
        box = (max(0, min(W - cw, cx - cw // 2)), max(0, min(H - ch, cy - ch // 2)), cw, ch)
        yt.side_by_side(src, sim, out, box, fps, f"like YouTube ({info['codec'].split(' ')[0]}, ~{info['kbps'] / 1000:.1f} Mbit/s, estimate)")
    finally:
        for tmp in (src, sim, sim.with_suffix(".webm")):
            tmp.unlink(missing_ok=True)
    res = {"built_at": datetime.now(timezone.utc).isoformat(), "preview_hash": h, "height": H, "seconds": n / fps,
           "start_s": f0 / fps, **info, "kept": m["kept"], "flat_before": m["flat_before"], "flat_after": m["flat_after"],
           "items": found, "shown": worst, "kind": "heuristic"}
    with session() as db:
        for old in db.scalars(select(Asset).where(Asset.project_id == project_id, Asset.kind == "youtube_check")):
            _try_delete_file(old.path)
            db.delete(old)
        a = wsp.register(db, out, kind="youtube_check", project_id=project_id, provider="driftbound", duration_s=n / fps,
                         width=2 * box[2] + 4, height=box[3])
        _set(db.get(Project, project_id), youtube_check=res)
    return {"asset_id": a.id, "kept": m["kept"]}


def job_qa_check(ctx, project_id: str, payload: dict):
    """The visual checks and the picture-sound sync on the current settings, on frames computed in memory: no
    master is built. Finds a loop jump, an invisible or leaking effect or a missing mask before the long build.
    Stored as data.qa_check (never as the preview's QA): state, approvals and the preview stay as they are.
    Also brings the stored QA of an existing preview of this configuration up to the current rules."""
    from app.quality import qa_auto
    with session() as db:
        p = db.get(Project, project_id)
        img, r = _image_path(db, p), p.data["render"]
        anim, audio_cfg, h = anim_cfg(p), audio_cfg_of(p), sm.preview_hash(p)
    d = wsp.project_dir(project_id)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ctx.progress(0.05, "checking the effects on frames in memory")
    polys = {k: len((v or {}).get("polygons", [])) for k, v in (anim.get("masks") or {}).items()}
    vis = qa_auto.run(img, anim, r, wsp.ws(), d / "quality" / f"check_{stamp}", polys)
    ctx.progress(0.9, "checking picture and sound together")
    items = list(vis["items"]) + qa_auto.sync_items(anim, audio_cfg, r, wsp.ws())
    out = {"built_at": datetime.now(timezone.utc).isoformat(), "preview_hash": h, "items": items,
           "crops": [{**c, "path": wsp.rel(c["path"])} for c in vis["crops"]], "blocking": any(i.get("blocking") for i in items)}
    with session() as db:
        p = db.get(Project, project_id)
        kw = {"qa_check": out}
        stored = copy.deepcopy(p.data.get("qa_auto"))
        if stored and stored.get("preview_hash") == sm.preview_hash(p) and qa_auto.reevaluate(stored, p.data.get("animation") or {}):
            kw["qa_auto"] = stored
        _set(p, **kw)
    return {"blocking": out["blocking"], "failed": [i["check"] for i in items if i["status"] == "fail"]}


def job_upscale_image(ctx, project_id: str, payload: dict):
    """Upscale an image candidate for sharp 1440p/4K output (Real-ESRGAN if installed, else Lanczos)."""
    from app.media import upscale
    with session() as db:
        src = db.get(Asset, int(payload["asset_id"]))
        if not src or src.project_id != project_id or src.kind != "image":
            raise StageError("Image not found in this project")
        src_path, lic, commercial, prov, meta = wsp.resolve(src.path), dict(src.license or {}), src.commercial_ok, src.provider, dict(src.meta or {})
        src_id = src.id
    ctx.progress(0.1, "upscaling (Real-ESRGAN can take a minute)")
    out = wsp.project_dir(project_id) / "images" / "candidates" / f"{src_path.stem}_up{int(payload.get('target_width', 3840))}.png"
    info = upscale.upscale(src_path, out, int(payload.get("target_width", 3840)))
    with session() as db:
        a = wsp.register(db, out, kind="image", project_id=project_id, role="candidate", provider=prov,
                         model=info["method"], license=lic, commercial_ok=commercial,
                         meta={**{k: v for k, v in meta.items() if k in ("suggested_masks", "realistic")},
                               "upscaled_from": src_id, "upscale": info})
    return {"asset_id": a.id, **info}


def job_make_depth(ctx, project_id: str, payload: dict):
    """Depth map of an image for camera.parallax. Only adds a file: config, state and approvals stay as they are."""
    from app.media import depth
    with session() as db:
        src = db.get(Asset, int(payload["asset_id"]))
        if not src or src.project_id != project_id or src.kind != "image":
            raise StageError("Image not found in this project")
        src_path, src_id = wsp.resolve(src.path), src.id
    if depth.missing():
        raise StageError(depth.missing())
    ctx.progress(0.2, "estimating depth")
    out = wsp.project_dir(project_id) / "images" / "depth" / f"depth_{src_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    info = depth.make_depth_map(src_path, out)
    with session() as db:
        a = wsp.register(db, out, kind="depth_map", project_id=project_id, provider="depth-anything", model=info["model"],
                         meta={"image_asset_id": src_id})
    return {"asset_id": a.id, **info}


def composite_inpaint(original: np.ndarray, result: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep the original everywhere outside the (feathered) mask: only the masked area changes. uint8 BGR."""
    import cv2
    if result.shape[:2] != original.shape[:2]:
        result = cv2.resize(result, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    m = mask.astype(np.float32)[..., None]
    out = original.astype(np.float32) * (1 - m) + result[..., :3].astype(np.float32) * m
    return np.where(m > 0, np.clip(out + 0.5, 0, 255), original).astype(np.uint8)


def job_inpaint_image(ctx, project_id: str, payload: dict):
    """Redo a small masked area of an image with the local ComfyUI (e.g. scribbles on book pages). The result is a
    new candidate (approve it like any image); the original stays as it is, and the change is recorded."""
    import cv2

    from app.media.animation.masks import build_mask
    from app.providers.image import comfyui
    with session() as db:
        p = db.get(Project, project_id)
        src = db.get(Asset, int(payload["asset_id"]))
        if not src or src.project_id != project_id or src.kind != "image":
            raise StageError("Image not found in this project")
        workflow = settings_store.get(db, "providers").get("comfyui_inpaint_workflow")
        if not workflow:
            raise StageError("No ComfyUI inpaint workflow configured (Settings → Providers → comfyui_inpaint_workflow)")
        spec = payload.get("mask")
        if isinstance(spec, str):
            name, spec = spec, (p.data["animation"].get("masks") or {}).get(spec)
            if spec is None:
                raise StageError(f"Mask '{name}' is not drawn in this project")
        if not spec:
            raise StageError("Choose the area to redo (a mask)")
        src_path, lic, commercial, src_id = wsp.resolve(src.path), dict(src.license or {}), src.commercial_ok, src.id
    if not str(payload.get("prompt") or "").strip():
        raise StageError("Describe what should be in the area (the prompt)")
    original = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    h, w = original.shape[:2]
    mask = build_mask({**spec, "feather": float(payload.get("feather", spec.get("feather", 0.004)))}, w, h, wsp.ws())
    if float(mask.max()) <= 0:
        raise StageError("The mask is empty")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = wsp.project_dir(project_id) / "images" / "candidates"
    d.mkdir(parents=True, exist_ok=True)
    mask_png = wsp.project_dir(project_id) / "masks" / f"inpaint_{src_id}_{stamp}.png"
    mask_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(mask_png), (build_mask({**spec, "feather": 0}, w, h, wsp.ws()) > 0.5).astype(np.uint8) * 255)
    seed = int(payload.get("seed") or int(time.time()) % 100000)
    ctx.progress(0.1, "inpainting with ComfyUI")
    outs = comfyui.inpaint(workflow, src_path, mask_png, d, prompt=str(payload["prompt"]),
                           negative=str(payload.get("negative") or ""), seed=seed)
    if not outs:
        raise StageError("ComfyUI returned no image")
    res = cv2.imread(str(outs[0]), cv2.IMREAD_COLOR)
    out = d / f"{src_path.stem}_inpaint_{stamp}.png"
    cv2.imwrite(str(out), composite_inpaint(original, res, mask))
    for o in outs:  # the raw ComfyUI output is replaced by the composite (outside the mask = the original)
        try:
            o.unlink()
        except OSError:
            pass
    changed = float((mask > 0).mean())
    with session() as db:
        a = wsp.register(db, out, kind="image", project_id=project_id, role="candidate", provider="comfyui",
                         model="inpaint (see workflow)", license={**lic, "ai_generated": True, "inpainted": True},
                         commercial_ok=commercial,
                         meta={"inpainted_from": src_id,
                               "inpaint": {"mask": payload.get("mask") if isinstance(payload.get("mask"), str) else "custom",
                                           "mask_png": wsp.rel(mask_png), "prompt": payload["prompt"],
                                           "negative": payload.get("negative") or "", "seed": seed,
                                           "changed_fraction": round(changed, 4),
                                           "at": datetime.now(timezone.utc).isoformat()}})
    return {"asset_id": a.id, "changed_fraction": round(changed, 4)}


TASKS = {"generate_images": job_generate_images, "build_preview": job_build_preview,
         "inpaint_image": job_inpaint_image, "make_depth": job_make_depth,
         "quick_preview": job_quick_preview, "qa_check": job_qa_check, "effect_clip": job_effect_clip, "youtube_check": job_youtube_check, "upscale_image": job_upscale_image,
         "render_final": job_render_final, "upload_private": job_upload_private}
