"""REST API. All business rules live in services; routes validate input and translate errors."""
import asyncio
import json
import shutil
import sqlite3
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.analytics import business
from app.config.settings import get_settings
from app.db import get_db, session
from app.models import (Approval, Asset, CompetitorChannel, Concept, Experiment, Job, Keyword, MetricRecord, Project,
                        StateTransition, Upload)
from app.providers import registry
from app.research import service as research
from app.services import budget, pipeline, settings_store
from app.services import state_machine as sm
from app.services import workspace as wsp
from app.services.concepts import SEED, ConceptData, heuristic_scores, template_concept
from app.workers.queue import enqueue

api = APIRouter(prefix="/api")
# scope="function": commit happens before the response is sent (no read-after-write races)
DB = Depends(get_db, scope="function")


def err(e: Exception, code=400):
    raise HTTPException(code, str(e))


def project_or_404(db, pid) -> Project:
    p = db.get(Project, pid)
    if not p:
        raise HTTPException(404, "project not found")
    return p


def ser(obj, exclude=()):
    d = {c.name: getattr(obj, c.name) for c in obj.__table__.columns if c.name not in exclude}
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in d.items()}


# ---------------------------------------------------------------- overview, settings, hardware

@api.get("/health")
def health():
    return {"ok": True}


@api.get("/overview")
def overview(db: Session = DB):
    states = dict(db.execute(select(Project.state, func.count()).group_by(Project.state)).all())
    in_prod = sum(v for k, v in states.items() if k in sm.ORDER and sm.idx("CONCEPT_APPROVED") <= sm.idx(k) < sm.idx("FINAL_REVIEW"))
    awaiting = sum(states.get(s, 0) for s in ("IMAGE_REVIEW", "PREVIEW_READY", "FINAL_REVIEW", "UPLOADED_PRIVATE"))
    hw = settings_store.get(db, "hardware_cache")
    top_kw = db.scalars(select(Keyword).where(Keyword.opportunity_score.is_not(None)).order_by(Keyword.opportunity_score.desc()).limit(5))
    return {
        "projects": sum(states.values()), "states": states, "in_production": in_prod, "awaiting_approval": awaiting,
        "published": states.get("PUBLISHED", 0), "scheduled": states.get("SCHEDULED", 0),
        "failed_jobs": db.scalar(select(func.count(Job.id)).where(Job.status == "failed")),
        "running_jobs": db.scalar(select(func.count(Job.id)).where(Job.status.in_(["queued", "running"]))),
        "api_spend_month_eur": budget.api_spend(db), "api_reserved_eur": budget.api_spend(db, statuses=("reserved",)),
        "budget": settings_store.get(db, "budget"), "storage": wsp.storage_report(),
        "hardware": {k: hw.get(k) for k in ("cpu_model", "cpu_threads", "ram_total_gb", "gpus", "scanned_at")} if hw else None,
        "analytics": business.channel_totals(db),
        "recent": [ser(t) for t in db.scalars(select(StateTransition).order_by(StateTransition.id.desc()).limit(12))],
        "opportunities": [{"keyword": k.keyword, "score": k.opportunity_score, "confidence": k.confidence} for k in top_kw],
    }


@api.get("/settings")
def get_settings_all(db: Session = DB):
    return settings_store.all_settings(db)


@api.put("/settings/{key}")
def put_setting(key: str, value: dict, db: Session = DB):
    if key not in settings_store.DEFAULTS:
        raise HTTPException(404, "unknown settings group")
    if key == "budget" and value.get("paid_api_enabled") and not value.get("confirm_paid"):
        raise HTTPException(400, "Enabling paid APIs requires confirm_paid=true (explicit opt-in)")
    value.pop("confirm_paid", None)
    if key == "scoring_weights":
        research.rescore_all(db)
    return settings_store.put(db, key, value)


@api.get("/hardware")
def hardware(db: Session = DB):
    return settings_store.get(db, "hardware_cache") or {}


@api.post("/hardware/scan")
def hardware_scan(db: Session = DB):
    from app.hardware.detect import detect
    info = detect(test_encoders=True)
    info["scanned_at"] = datetime.now(timezone.utc).isoformat()
    settings_store.put(db, "hardware_cache", info)
    return info


@api.get("/providers")
def providers():
    return registry.catalogue()


# ---------------------------------------------------------------- keywords & competitors

class KeywordIn(BaseModel):
    keyword: str
    cluster: str = "manual"
    intent: str | None = None
    est_monthly_volume: int | None = None
    volume_source: str | None = None
    volume_kind: str | None = None
    trend_interest: float | None = None
    evergreen: float | None = None
    differentiation: float | None = None
    feasibility: float | None = None
    notes: str | None = None


@api.get("/keywords")
def keywords(db: Session = DB):
    return [ser(k) for k in db.scalars(select(Keyword).order_by(Keyword.cluster, Keyword.keyword))]


@api.post("/keywords")
def add_keyword(k: KeywordIn, db: Session = DB):
    kw = Keyword(**k.model_dump(), evidence=[{"source": "manual", "at": datetime.now(timezone.utc).isoformat()}], related=[])
    if kw.est_monthly_volume and not kw.volume_kind:
        kw.volume_kind = "third_party_estimate"
    db.add(kw)
    db.flush()
    research.rescore_all(db)
    return ser(kw)


@api.patch("/keywords/{kid}")
def patch_keyword(kid: int, body: dict, db: Session = DB):
    k = db.get(Keyword, kid) or err(KeyError("not found"), 404)
    for f in KeywordIn.model_fields:
        if f in body:
            setattr(k, f, body[f])
    research.rescore_all(db)
    return ser(k)


@api.delete("/keywords/{kid}")
def del_keyword(kid: int, db: Session = DB):
    k = db.get(Keyword, kid)
    if k:
        db.delete(k)
    return {"deleted": kid}


@api.post("/keywords/import")
async def import_keywords(file: UploadFile = File(...), source: str = Form("manual"), kind: str = Form("third_party_estimate"),
                          cluster: str = Form("imported"), db: Session = DB):
    if kind not in ("third_party_estimate", "relative_interest", "verified"):
        raise HTTPException(400, "kind must be third_party_estimate, relative_interest or verified")
    text = (await file.read(5_000_001)).decode("utf-8", "replace")
    try:
        return research.import_keywords_csv(db, text, source, kind, cluster)
    except ValueError as e:
        err(e)


class CollectIn(BaseModel):
    keyword_id: int
    max_results: int = 25


@api.post("/research/collect")
def collect(body: CollectIn, db: Session = DB):
    """Fetch public competitor data for one keyword via the free YouTube Data API (~102 quota units)."""
    from app.providers.keyword_research.youtube_data_api import QuotaExceeded, YouTubeResearch
    k = db.get(Keyword, body.keyword_id) or err(KeyError("keyword not found"), 404)
    rs = settings_store.get(db, "research")
    try:
        yt = YouTubeResearch(db, get_settings().youtube_api_key, rs["daily_quota_limit"], rs["cache_hours"])
        ids = yt.search_videos(k.keyword, body.max_results)
        vids = yt.videos(ids)
        chans = yt.channels([v["snippet"]["channelId"] for v in vids])
    except (ValueError, QuotaExceeded) as e:
        err(e)
    research.ingest_api_items(db, k.keyword, k.cluster, vids, chans)
    research.update_keyword_from_competitors(db, k)
    return {"videos": len(vids), "channels": len(chans), "keyword": ser(k)}


@api.get("/research/quota")
def quota(db: Session = DB):
    from app.providers.keyword_research.youtube_data_api import units_today
    return {"units_today": units_today(db), "limit": settings_store.get(db, "research")["daily_quota_limit"],
            "api_key_configured": bool(get_settings().youtube_api_key)}


@api.get("/competitors/videos")
def competitor_videos(query: str | None = None, db: Session = DB):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in research.video_table(db, query)]


@api.get("/competitors/channels")
def competitor_channels(db: Session = DB):
    return [ser(c) for c in db.scalars(select(CompetitorChannel))]


@api.post("/research/purge")
def purge(db: Session = DB):
    return {"purged_videos": research.purge_expired(db, settings_store.get(db, "research")["retention_days"])}


# ---------------------------------------------------------------- concepts

@api.get("/concepts")
def concepts(db: Session = DB):
    return [ser(c) for c in db.scalars(select(Concept).order_by(Concept.id))]


@api.post("/concepts")
def create_concept(data: ConceptData, db: Session = DB):
    names = [c.name for c in db.scalars(select(Concept))]
    c = Concept(name=data.name, mode="manual", data=data.model_dump(), generated_by="manual", scores=heuristic_scores(data, None, names))
    db.add(c)
    db.flush()
    return ser(c)


@api.put("/concepts/{cid}")
def update_concept(cid: int, data: ConceptData, db: Session = DB):
    c = db.get(Concept, cid) or err(KeyError("not found"), 404)
    kw = db.scalar(select(Keyword).where(Keyword.keyword == data.primary_keyword))
    c.name, c.data = data.name, data.model_dump()
    c.scores = heuristic_scores(data, (kw.opportunity_score or 0) / 100 if kw and kw.opportunity_score else None,
                                [x.name for x in db.scalars(select(Concept))])
    return ser(c)


@api.post("/concepts/{cid}/status")
def concept_status(cid: int, body: dict, db: Session = DB):
    c = db.get(Concept, cid) or err(KeyError("not found"), 404)
    if body.get("status") not in ("draft", "approved", "rejected", "archived"):
        raise HTTPException(400, "invalid status")
    c.status = body["status"]
    return ser(c)


class GenerateIn(BaseModel):
    mode: str = "seo"  # seo | competitor_gap | experimental
    keyword_id: int | None = None
    idea: str | None = None


@api.post("/concepts/generate")
def generate_concept(body: GenerateIn, db: Session = DB):
    """Local LLM when available (Ollama), otherwise a deterministic template. Never a paid API."""
    from app.providers.llm.provider import LLMUnavailable, get_llm
    kw = db.get(Keyword, body.keyword_id) if body.keyword_id else None
    existing = [c.name for c in db.scalars(select(Concept))]
    evidence = [{"keyword": kw.keyword, "score": kw.opportunity_score, "confidence": kw.confidence,
                 "breakdown": kw.score_breakdown.get("breakdown")}] if kw else []
    llm = get_llm(settings_store.get(db, "providers"))
    data, by = None, "template"
    if llm:
        prompt = (f"Create ONE original ambient YouTube video concept for the Driftbound channel (premium immersive environments). "
                  f"Mode: {body.mode}. Target keyword: {kw.keyword if kw else 'free choice'}. Idea: {body.idea or '-'}. "
                  f"Avoid these existing concepts: {', '.join(existing)}. Category must be one of sleep, study, focus, relaxation. "
                  f"scene.audio must be a subset of [space, rain_interior, fireplace, underwater, train, ocean, wind, storm, water]; "
                  f"scene.fx a subset of [stars, space_clouds, rain, droplets, snow, fire_glow, candles, embers, fog, caustics, "
                  f"particles_uw, bubbles, water_shimmer, sway, clouds, ambient]. No health claims. estimated_api_cost_eur = 0.")
        try:
            data = llm.structured("You are a careful creative director. Output JSON only.", prompt, ConceptData)
            by = f"ollama:{llm.model}"
        except LLMUnavailable:
            data = None
    if data is None:
        # Template: pick the seed environment closest to the keyword, then retarget it.
        words = set((kw.keyword if kw else body.idea or "").lower().split())
        row = max(SEED, key=lambda r: len(words & set(" ".join([r[0], r[3], *r[6]]).lower().split())))
        data = template_concept(row)
        if kw:
            data.primary_keyword = kw.keyword
            data.name = f"{data.name} ({kw.keyword})"
        data.originality_notes = "Template draft. Edit the environment to make it distinct before approving."
    data.research_evidence = evidence or data.research_evidence
    c = Concept(name=data.name, mode=body.mode, data=data.model_dump(), generated_by=by,
                scores=heuristic_scores(data, (kw.opportunity_score or 0) / 100 if kw and kw.opportunity_score else None, existing))
    db.add(c)
    db.flush()
    return ser(c)


@api.post("/concepts/{cid}/to-project")
def concept_to_project(cid: int, db: Session = DB):
    c = db.get(Concept, cid) or err(KeyError("not found"), 404)
    if c.status != "approved":
        raise HTTPException(400, "Approve the concept first")
    return ser(pipeline.create_project(db, c))


# ---------------------------------------------------------------- projects

@api.get("/projects")
def projects(db: Session = DB):
    return [ser(p, exclude=("data",)) | {"duration_hours": p.data.get("render", {}).get("duration_hours"),
                                         "category": p.data.get("brief", {}).get("category"),
                                         "youtube_video_id": p.data.get("youtube_video_id")}
            for p in db.scalars(select(Project).order_by(Project.updated_at.desc()))]


@api.get("/projects/{pid}")
def project(pid: str, db: Session = DB):
    p = project_or_404(db, pid)
    rs = settings_store.get(db, "render")
    master = pipeline._latest_asset_path(db, pid, "visual_master") or wsp.project_dir(pid) / "_none"
    dur = p.data["render"]["duration_hours"] * 3600
    est = (int(master.stat().st_size * dur / (p.data["render"]["loop_seconds"] * pipeline.loop_variations(p)) + dur * rs["audio_bitrate_kbps"] * 125)
           if master.exists() else None)
    return {**ser(p), "assets": [ser(a) for a in db.scalars(select(Asset).where(Asset.project_id == pid).order_by(Asset.id))],
            "approvals": [ser(a) for a in db.scalars(select(Approval).where(Approval.project_id == pid).order_by(Approval.id))],
            "transitions": [ser(t) for t in db.scalars(select(StateTransition).where(StateTransition.project_id == pid).order_by(StateTransition.id))],
            "jobs": [ser(j) for j in db.scalars(select(Job).where(Job.project_id == pid).order_by(Job.id.desc()).limit(20))],
            "uploads": [ser(u) for u in db.scalars(select(Upload).where(Upload.project_id == pid))],
            "preview_approved": bool(sm.valid_approval(db, p, "preview", sm.preview_hash(p))),
            "morning_image_approved": bool(p.data.get("morning_image_asset_id") and sm.valid_approval(
                db, p, "morning_image", str(p.data["morning_image_asset_id"]))),
            "qa_check_current": (p.data.get("qa_check") or {}).get("preview_hash") == sm.preview_hash(p),
            "estimated_output_bytes": est, "disk_free_bytes": wsp.disk_free_bytes(),
            "publisher": settings_store.get(db, "providers").get("youtube_publisher", "mock"),
            "api_cost_eur": budget.api_spend(db, pid)}


class ConfigIn(BaseModel):
    animation: dict | None = None
    audio: dict | None = None
    render: dict | None = None
    scene: dict | None = None  # {"wind": {"direction": [1, 0], "strength": 0.027, "gusts": {"rate": 0.12, "seed": 1}}}


def _issue_text(issues: list[dict]) -> str:
    return "; ".join(f"{i['effect'] or 'animation'}{'.' + i['param'] if i['param'] else ''}: {i['message']}" for i in issues)


@api.put("/projects/{pid}/config")
def project_config(pid: str, body: ConfigIn, db: Session = DB):
    from app.media.animation.catalog import new_issues
    p = project_or_404(db, pid)
    kept = []
    if body.animation is not None:
        # Only problems this save introduces are rejected; ones already stored keep saving (reported as warnings).
        introduced, kept = new_issues(body.animation, p.data.get("animation"))
        if introduced:
            raise HTTPException(422, f"Invalid animation config ({len(introduced)} problem"
                                     f"{'s' if len(introduced) > 1 else ''}): {_issue_text(introduced)}. "
                                     "See GET /api/effects for the supported parameters.")
    from app.services import snapshots
    snapshots.save(pid, p.data, "before a change", auto=True)  # undo: the settings as they were, at most one per 5 min
    try:
        pipeline.update_config(db, p, body.animation, body.audio, body.render, body.scene)
    except pipeline.StageError as e:
        err(e)
    return {**ser(p), "config_warnings": kept}


def _editable_or_409(p, what: str):
    from app.services import state_machine as sm
    if p.state in sm.ORDER and sm.ORDER.index(p.state) >= sm.ORDER.index("RENDERING") or p.state == "ARCHIVED":
        raise HTTPException(409, f"This project is rendering, finished or archived: {what}")


@api.get("/projects/{pid}/realism")
def realism_proposals(pid: str, db: Session = DB):
    """"Make it real": proposals for this scene from its own settings (rules of thumb, nothing is changed)."""
    from app.services import realism
    p = project_or_404(db, pid)
    return {"kind": "heuristic", "proposals": realism.proposals(p.data)}


@api.post("/projects/{pid}/realism/apply")
def realism_apply(pid: str, body: dict, db: Session = DB):
    """Apply the picked proposals as one settings change (undo: the snapshot saved just before)."""
    from app.media.animation.catalog import new_issues
    from app.services import realism, snapshots
    p = project_or_404(db, pid)
    _editable_or_409(p, "its settings are not changed")
    anim, audio, scene, done = realism.apply(p.data, [str(x) for x in body.get("ids") or []])
    if not done:
        raise HTTPException(400, "None of the picked proposals can be applied")
    introduced, _ = new_issues(anim, p.data.get("animation"))
    if introduced:
        raise HTTPException(422, f"Not applied, the result would not be a valid animation: {_issue_text(introduced)}")
    snapshots.save(pid, p.data, "before 'make it real'")
    same = lambda new, key: new == (p.data.get(key) or {})
    try:
        pipeline.update_config(db, p, None if same(anim, "animation") else anim, None if same(audio, "audio") else audio,
                               None, None if same(scene, "scene") else scene)
    except pipeline.StageError as e:
        err(e)
    return {"applied": done, "state": p.state, "preview_approved": bool(sm_valid_preview(db, p))}


def sm_valid_preview(db, p):
    from app.services import state_machine as sm
    return sm.valid_approval(db, p, "preview", sm.preview_hash(p))


@api.get("/projects/{pid}/snapshots")
def snapshot_list(pid: str, db: Session = DB):
    from app.services import snapshots
    project_or_404(db, pid)
    return snapshots.listing(pid)


@api.post("/projects/{pid}/snapshots")
def snapshot_save(pid: str, body: dict | None = None, db: Session = DB):
    """Keep the current settings under a name. The project is only read."""
    from app.services import snapshots
    p = project_or_404(db, pid)
    return snapshots.save(pid, p.data, str((body or {}).get("name") or "snapshot"))


@api.post("/projects/{pid}/snapshots/restore")
def snapshot_restore(pid: str, body: dict, db: Session = DB):
    """Put the settings of a snapshot back (effects, look, camera, sound, linked events, loop and size). The
    settings of this moment are kept as a snapshot first. A config change like any other: an approved preview
    of other settings is invalidated. Refused from the final render onwards."""
    from app.media.animation.catalog import validate_animation
    from app.services import snapshots
    p = project_or_404(db, pid)
    _editable_or_409(p, "its settings are not replaced")
    try:
        s = snapshots.load(pid, str(body.get("file") or ""))
    except ValueError as e:
        raise HTTPException(404, str(e))
    issues = validate_animation(s.get("animation") or {})
    if issues:
        raise HTTPException(422, f"This snapshot does not fit this version of the studio: {_issue_text(issues)}")
    snapshots.save(pid, p.data, "before restoring a snapshot", auto=False)
    try:
        pipeline.update_config(db, p, s.get("animation"), s.get("audio"), s.get("render"), s.get("scene") or {})
    except pipeline.StageError as e:
        err(e)
    return ser(p)


@api.post("/projects/{pid}/duplicate")
def project_duplicate(pid: str, db: Session = DB):
    """A copy of this project to experiment on: settings, image, masks, footage and sounds. Previews, finals and
    preview/final/publish approvals are not copied. The original is only read."""
    import contextlib
    import io
    from app.cli import copy_project
    p = project_or_404(db, pid)
    base, n = wsp.slugify(f"{p.id[:54]}-copy"), 1
    new_id = base
    while db.get(Project, new_id) or (wsp.ws() / "projects" / new_id).exists():
        n += 1
        new_id = f"{base}-{n}"
    db.rollback()  # nothing pending here; the copy uses its own session
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = copy_project.main([pid, new_id])
    if code != 0:
        raise HTTPException(500, out.getvalue().strip() or "The copy failed")
    return {"id": new_id, "log": out.getvalue().strip()}


def _git(*args: str, timeout: int = 60) -> str:
    import subprocess
    from app.config.settings import REPO_ROOT
    r = subprocess.run(["git", *args], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip()[-400:] or f"git {args[0]} failed")
    return r.stdout.strip()


@api.get("/version")
def version(check: bool = False):
    """Which version of the studio runs. check=true also asks the remote whether a newer one exists (git fetch)."""
    try:
        commit, date, subject = _git("log", "-1", "--format=%h%x09%cI%x09%s").split("\t", 2)
        out = {"commit": commit, "date": date, "subject": subject, "branch": _git("rev-parse", "--abbrev-ref", "HEAD")}
    except Exception as e:  # noqa: BLE001  (no git, or not a checkout)
        return {"commit": None, "error": str(e)[:200]}
    if check:
        try:
            _git("fetch", "--quiet", "origin", out["branch"])  # by name: works without a configured upstream
            out["behind"] = int(_git("rev-list", "--count", "HEAD..FETCH_HEAD"))
            out["newest"] = _git("log", "-1", "--format=%h %s", "FETCH_HEAD") if out["behind"] else None
        except Exception as e:  # noqa: BLE001
            out["check_error"] = str(e)[:200]
    return out


@api.post("/version/update")
def version_update(db: Session = DB):
    """Download the newest version (git pull --ff-only). It runs after the studio is restarted. Refused while a job
    runs or waits, and when files of the studio were changed by hand."""
    busy = db.scalars(select(Job).where(Job.status.in_(["queued", "running"]))).first()
    if busy:
        raise HTTPException(409, f"A job is {busy.status} ({busy.type}). Update when nothing is being built")
    try:
        before = _git("rev-parse", "--short", "HEAD")
        _git("pull", "--ff-only", "--quiet", "origin", _git("rev-parse", "--abbrev-ref", "HEAD"), timeout=180)
        after = _git("rev-parse", "--short", "HEAD")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(409, f"Could not update: {str(e)[:300]}")
    return {"from": before, "to": after, "updated": before != after,
            "next": "Stop the studio (Ctrl+C in its window) and start it again with .\\scripts\\start.ps1" if before != after
                    else "Already the newest version"}


@api.get("/recipes")
def recipe_list():
    from app.services import recipes
    return recipes.listing()


@api.post("/projects/{pid}/recipe")
def recipe_save(pid: str, body: dict, db: Session = DB):
    """Save this project's reusable settings as a recipe. The project itself is only read."""
    from app.services import recipes
    p = project_or_404(db, pid)
    try:
        return recipes.save(str(body.get("name") or ""), p.data, pid)
    except ValueError as e:
        raise HTTPException(400, str(e))


@api.delete("/recipes/{name}")
def recipe_delete(name: str):
    from app.services import recipes
    try:
        recipes.delete(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@api.post("/projects/{pid}/apply-recipe")
def recipe_apply(pid: str, body: dict, db: Session = DB):
    """Replace this project's effects, look, camera, linked events and generated sound layers by a recipe's.
    Masks, footage, pan layers, imported sounds and the depth map stay. A config change like any other: an
    approved preview is invalidated. Refused from the final render onwards."""
    from app.media.animation.catalog import validate_animation
    from app.services import recipes
    from app.services import state_machine as sm
    p = project_or_404(db, pid)
    if p.state in sm.ORDER and sm.ORDER.index(p.state) >= sm.ORDER.index("RENDERING") or p.state == "ARCHIVED":
        raise HTTPException(409, "This project is rendering, finished or archived: recipes are not applied to it")
    try:
        rec = recipes.load(str(body.get("name") or ""))
    except ValueError as e:
        raise HTTPException(404, str(e))
    from app.services import snapshots
    snapshots.save(pid, p.data, f"before recipe {rec.get('name', '')}".strip())
    anim, audio, scene = recipes.merged(p.data, rec)
    issues = validate_animation(anim)
    if issues:
        raise HTTPException(422, f"The recipe does not fit this version of the studio: {_issue_text(issues)}")
    try:
        pipeline.update_config(db, p, anim, audio, None, scene if scene is not None else {})
    except pipeline.StageError as e:
        err(e)
    missing = [m for m in recipes.mask_names(anim["effects"]) if m not in (anim.get("masks") or {})]
    return {**ser(p), "masks_to_draw": missing, "left_out": rec.get("left_out", [])}


@api.get("/effects")
def effect_catalog(db: Session = DB):
    """Every effect type the renderer supports, with its parameters, ranges and what it does not support."""
    from app.media.animation.catalog import catalog
    return catalog(settings_store.get(db, "render"))


QUEUE_BEHIND = {"build_preview", "quick_preview"}  # one more may wait behind a running one ("run after current")


def _job(db, typ, pid, payload):
    busy = db.scalars(select(Job).where(Job.project_id == pid, Job.type == typ, Job.status.in_(["queued", "running"]))).all()
    queued = [j for j in busy if j.status == "queued"]
    if busy and (typ not in QUEUE_BEHIND or queued):
        j = queued[0] if queued else busy[0]
        raise HTTPException(409, f"A {typ} job is already {j.status} (#{j.id})" +
                            ("; one build can wait behind a running one, and one is already waiting" if typ in QUEUE_BEHIND else ""))
    out = ser(enqueue(db, typ, pid, payload))
    if busy:
        out["queued_after"] = busy[0].id
    return out


@api.post("/projects/{pid}/images/generate")
def gen_images(pid: str, body: dict, db: Session = DB):
    project_or_404(db, pid)
    return _job(db, "generate_images", pid, body)


@api.post("/projects/{pid}/images/import")
async def import_image(pid: str, file: UploadFile = File(...), license: str = Form("{}"), prompt: str = Form(""),
                       db: Session = DB):
    p = project_or_404(db, pid)
    data = await file.read(60_000_001)
    if len(data) > 60_000_000:
        raise HTTPException(413, "image too large")
    lic = json.loads(license or "{}")
    lic.setdefault("name", "user-owned")
    try:
        return ser(pipeline.import_image(db, p, file.filename or "image.png", data, lic,
                                         provider="import_ai" if lic.get("ai_generated") else "import", prompt=prompt or None))
    except pipeline.StageError as e:
        err(e)


@api.post("/projects/{pid}/morning-image/import")
async def import_morning_image(pid: str, file: UploadFile = File(...), license: str = Form("{}"), db: Session = DB):
    """Dawn with a second picture: the same scene in the morning. It is lined up with the approved night image;
    the result carries an alignment score. Nothing is used until a person approves it."""
    p = project_or_404(db, pid)
    _editable_or_409(p, "images are not added to it")
    data = await file.read(60_000_001)
    if len(data) > 60_000_000:
        raise HTTPException(413, "image too large")
    lic = json.loads(license or "{}")
    lic.setdefault("name", "user-owned")
    try:
        return ser(pipeline.import_morning_image(db, p, file.filename or "morning.png", data, lic))
    except pipeline.StageError as e:
        err(e)


@api.post("/projects/{pid}/morning-image/from/{aid}")
def morning_image_from_candidate(pid: str, aid: int, db: Session = DB):
    """Use an image that is already in the project (a candidate) as the morning picture, with its licence record."""
    p = project_or_404(db, pid)
    _editable_or_409(p, "images are not added to it")
    src = db.get(Asset, aid)
    if not src or src.project_id != pid or src.kind != "image":
        raise HTTPException(404, "Image not found in this project")
    try:
        return ser(pipeline.import_morning_image(db, p, "", None, {}, source=src))
    except pipeline.StageError as e:
        err(e)


@api.post("/projects/{pid}/morning-image/{aid}/approve")
def approve_morning_image(pid: str, aid: int, db: Session = DB):
    p = project_or_404(db, pid)
    _editable_or_409(p, "its images are not changed")
    try:
        pipeline.approve_morning_image(db, p, aid)
    except (pipeline.StageError, sm.TransitionError) as e:
        err(e)
    return ser(p)


@api.get("/projects/{pid}/dawn/estimate")
def dawn_estimate(pid: str, db: Session = DB):
    """Extra build time and disk space of the second-picture dawn (measures the cross-fade speed for 2 s)."""
    p = project_or_404(db, pid)
    try:
        return pipeline.dawn_estimate(db, p)
    except pipeline.StageError as e:
        err(e)


@api.post("/projects/{pid}/video/import")
async def import_video(pid: str, file: UploadFile = File(...), license: str = Form(...), mask: str = Form("flames"),
                       db: Session = DB):
    """Licensed real footage (e.g. a fire clip) → asset with provenance + a video_overlay effect on a mask."""
    from app.licensing.licenses import evaluate
    p = project_or_404(db, pid)
    lic = json.loads(license)
    ev = evaluate(lic)
    d = wsp.project_dir(pid) / "animations" / "originals"
    d.mkdir(parents=True, exist_ok=True)
    out = d / wsp.safe_filename(file.filename or "clip.mp4")
    data = await file.read(1_000_000_001)
    if len(data) > 1_000_000_000:
        raise HTTPException(413, "clip too large (max 1 GB); use a short clip of 10–30 s")
    out.write_bytes(data)
    try:
        from app.media.rendering import ffmpeg as ff
        info = ff.probe(out)
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        dur = float(info["format"]["duration"])
    except Exception:
        out.unlink(missing_ok=True)
        raise HTTPException(400, "Not a readable video file")
    if dur < 4:
        out.unlink(missing_ok=True)
        raise HTTPException(400, "Clip too short; use at least 5 seconds (10–30 s works best)")
    from app.media import footage
    try:
        sc = footage.scan(out)
    except Exception as e:  # noqa: BLE001  the scan is a helper; a clip it can't read still imports
        sc = {"error": str(e)[:200]}
    a = wsp.register(db, out, kind="video_clip", project_id=pid, role="selected", provider="licensed_import", duration_s=dur,
                     width=v.get("width"), height=v.get("height"), codec=v.get("codec_name"),
                     license={**lic, "imported_at": datetime.now(timezone.utc).isoformat()}, commercial_ok=ev["commercial"],
                     meta={"evaluation": ev, "scan": sc})
    anim = dict(p.data["animation"])
    anim["effects"] = anim.get("effects", []) + [{
        "type": "video_overlay", "id": f"footage_{a.id}", "mask": mask or None, "seed": a.id,
        "params": {"path": a.path, "asset_id": a.id, "blend": "screen", "opacity": 1.0, "suppress": 0.6,
                   "black_point": 0.06, "brightness": 1.0, "crossfade_s": 1.0, "fps_mode": "blend"}}]
    pipeline.update_config(db, p, animation=anim)
    return {"asset": ser(a), "evaluation": ev, "scan": sc}


@api.post("/projects/{pid}/video/{aid}/scan")
def scan_video(pid: str, aid: int, db: Session = DB):
    """(Re)scan an imported clip for flashes and glitches; the result is stored on the clip asset."""
    from app.media import footage
    project_or_404(db, pid)
    a = db.get(Asset, aid)
    if not a or a.project_id != pid or a.kind != "video_clip":
        raise HTTPException(404, "clip not found in this project")
    try:
        sc = footage.scan(wsp.resolve(a.path))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"cannot scan this clip: {str(e)[:200]}")
    a.meta = {**(a.meta or {}), "scan": sc}
    db.commit()
    return sc


def strip_seam_check(img) -> dict:
    """How well the strip's right edge continues into its left edge: jump across the wrap vs the typical
    column-to-column step inside the strip (both on colour weighted by alpha, 0..255)."""
    import numpy as np
    a = img[..., 3:4].astype(np.float32) / 255 if img.shape[2] == 4 else 1.0
    c = img[..., :3].astype(np.float32) * a
    steps = np.abs(np.diff(c, axis=1)).mean(axis=(0, 2))
    typical = float(np.median(steps)) + 0.5
    wrap = float(np.abs(c[:, 0] - c[:, -1]).mean())
    ratio = wrap / typical
    return {"wrap_jump": round(wrap, 2), "typical_step": round(typical, 2), "ratio": round(ratio, 2), "ok": ratio <= 3.0}


@api.post("/projects/{pid}/pan-layer/import")
async def import_pan_strip(pid: str, file: UploadFile = File(...), license: str = Form(...), mask: str = Form("window"),
                           layer_id: str = Form("pan_layer"), tiles_per_loop: int = Form(1), direction: int = Form(-1),
                           y_offset: float = Form(0.3), scale: float = Form(0.4), db: Session = DB):
    """Horizontally seamless RGBA strip (PNG) → asset with provenance + a pan_layer effect behind a mask."""
    import cv2
    import numpy as np
    from app.licensing.licenses import evaluate
    p = project_or_404(db, pid)
    if tiles_per_loop < 1:
        raise HTTPException(400, "tiles_per_loop must be a whole number of 1 or more")
    if direction not in (1, -1):
        raise HTTPException(400, "direction must be +1 (moves right) or -1 (moves left)")
    lic = json.loads(license)
    ev = evaluate(lic)
    data = await file.read(200_000_001)
    if len(data) > 200_000_000:
        raise HTTPException(413, "strip too large (max 200 MB)")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3:
        raise HTTPException(400, "Not a readable colour image; use an RGBA PNG")
    h, w = img.shape[:2]
    if w < 2 * h:
        raise HTTPException(400, f"The strip is {w}x{h}; a pan strip should be at least twice as wide as it is tall")
    seam = strip_seam_check(img)
    warnings = [] if seam["ok"] else [
        f"The right edge does not continue into the left edge (jump {seam['wrap_jump']} vs typical "
        f"{seam['typical_step']}): the wrap will show as a vertical seam moving through the window"]
    if img.shape[2] != 4:
        warnings.append("The strip has no alpha channel: it fills the whole strip area (no sky shows through)")
    elif int(img[..., 3].min()) == 255:
        warnings.append("The alpha channel is fully opaque: nothing behind the strip will show through")
    d = wsp.project_dir(pid) / "animations" / "strips"
    d.mkdir(parents=True, exist_ok=True)
    out = d / wsp.safe_filename(f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_{file.filename or 'strip.png'}")
    out.write_bytes(data)
    a = wsp.register(db, out, kind="pan_strip", project_id=pid, role="selected", provider="licensed_import",
                     width=w, height=h, license={**lic, "imported_at": datetime.now(timezone.utc).isoformat()},
                     commercial_ok=ev["commercial"], meta={"evaluation": ev, "seam": seam})
    anim = dict(p.data["animation"])
    ids = {e.get("id") for e in anim.get("effects", [])}
    eid, n = layer_id or "pan_layer", 2
    while eid in ids:
        eid, n = f"{layer_id}_{n}", n + 1
    anim["effects"] = anim.get("effects", []) + [{
        "type": "pan_layer", "id": eid, "mask": mask or None, "seed": a.id,
        "params": {"path": a.path, "asset_id": a.id, "strip_aspect": round(w / h, 5), "tiles_per_loop": tiles_per_loop,
                   "direction": direction, "y_offset": y_offset, "scale": scale, "opacity": 1.0, "z": 0}}]
    pipeline.update_config(db, p, animation=anim)
    return {"asset": ser(a), "evaluation": ev, "effect_id": eid, "seam": seam, "warnings": warnings}


@api.post("/projects/{pid}/pan-layer/{effect_id}/morning-strip")
async def import_morning_strip(pid: str, effect_id: str, file: UploadFile = File(...), license: str = Form(...), db: Session = DB):
    """Dawn with a second picture: another strip for this pan layer in the morning loop (e.g. the same landscape in
    grey daylight). It must have the same shape as the night strip, so both move at the same speed."""
    import cv2
    import numpy as np
    from app.licensing.licenses import evaluate
    p = project_or_404(db, pid)
    _editable_or_409(p, "strips are not added to it")
    anim = dict(p.data["animation"])
    e = next((x for x in anim.get("effects", []) if x.get("id") == effect_id and x.get("type") == "pan_layer"), None)
    if not e:
        raise HTTPException(404, "No pan layer with this id in the project")
    lic = json.loads(license)
    ev = evaluate(lic)
    data = await file.read(200_000_001)
    if len(data) > 200_000_000:
        raise HTTPException(413, "strip too large (max 200 MB)")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3:
        raise HTTPException(400, "Not a readable colour image")
    h, w = img.shape[:2]
    night = e.get("params", {}).get("strip_aspect")
    if night and abs(w / h - night) > 0.02 * night:
        raise HTTPException(400, f"The morning strip is {w}x{h} (width/height {w / h:.2f}); the night strip is {night:.2f}. "
                                 "Use the same shape, otherwise the landscape moves at another speed in the morning. "
                                 "Best: make the morning strip as an edit of the night strip.")
    seam = strip_seam_check(img)
    warnings = [] if seam["ok"] else ["The right edge does not continue into the left edge: the wrap will show as a vertical seam"]
    d = wsp.project_dir(pid) / "animations" / "strips"
    d.mkdir(parents=True, exist_ok=True)
    out = d / wsp.safe_filename(f"{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}_morning_{file.filename or 'strip.png'}")
    out.write_bytes(data)
    a = wsp.register(db, out, kind="pan_strip", project_id=pid, role="selected", provider="licensed_import",
                     width=w, height=h, license={**lic, "imported_at": datetime.now(timezone.utc).isoformat()},
                     commercial_ok=ev["commercial"], meta={"evaluation": ev, "seam": seam, "morning_of": effect_id})
    anim["effects"] = [{**x, "morning": {**(x.get("morning") or {}), "path": a.path, "asset_id": a.id}} if x is e else x
                       for x in anim["effects"]]
    try:
        pipeline.update_config(db, p, animation=anim)
    except pipeline.StageError as ex:
        err(ex)
    return {"asset": ser(a), "evaluation": ev, "effect_id": effect_id, "seam": seam, "warnings": warnings}


@api.post("/projects/{pid}/audio/import")
async def import_audio(pid: str, file: UploadFile = File(...), license: str = Form(...), layer_id: str = Form("recording"),
                       gain_db: float = Form(-12), db: Session = DB):
    """Licensed recording → asset with provenance + a looping 'file' layer in the soundscape."""
    from app.licensing.licenses import evaluate
    p = project_or_404(db, pid)
    lic = json.loads(license)
    ev = evaluate(lic)
    out = wsp.project_dir(pid) / "audio" / "licensed" / wsp.safe_filename(file.filename or "audio.wav")
    out.write_bytes(await file.read(500_000_001))
    try:
        from app.media.rendering import ffmpeg as ff
        info = ff.probe(out)
        dur = float(info["format"]["duration"])
    except Exception:
        out.unlink(missing_ok=True)
        raise HTTPException(400, "Not a readable audio file")
    a = wsp.register(db, out, kind="audio_licensed", project_id=pid, provider="licensed_import", duration_s=dur,
                     license={**lic, "imported_at": datetime.now(timezone.utc).isoformat()}, commercial_ok=ev["commercial"],
                     meta={"evaluation": ev})
    audio = dict(p.data["audio"])
    audio["layers"] = audio.get("layers", []) + [{"id": wsp.safe_filename(layer_id), "type": "file", "gain_db": gain_db, "seed": a.id,
                                                  "params": {"path": str(out), "crossfade_s": 3.0}, "asset_id": a.id}]
    pipeline.update_config(db, p, audio=audio)
    return {"asset": ser(a), "evaluation": ev}


SAMPLE_MAX_S = 30.0


@api.post("/projects/{pid}/audio/sample-import")
async def import_sample(pid: str, file: UploadFile = File(...), license: str = Form(...), name: str = Form(""),
                        layer_id: str = Form("occasional"), link: str = Form(""), weight: float = Form(1.0),
                        position: str = Form(""), db: Session = DB):
    """Short licensed one-shot (page turn, log pop, creak) → asset with provenance, added to an 'occasional
    sounds' (sparse) layer. link: a scene event schedule, so the sound plays when its visible cause happens."""
    from app.licensing.licenses import evaluate
    p = project_or_404(db, pid)
    lic = json.loads(license)
    ev = evaluate(lic)
    out = wsp.project_dir(pid) / "audio" / "samples" / wsp.safe_filename(file.filename or "sample.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(await file.read(50_000_001))
    try:
        from app.media.rendering import ffmpeg as ff
        dur = float(ff.probe(out)["format"]["duration"])
    except Exception:
        out.unlink(missing_ok=True)
        raise HTTPException(400, "Not a readable audio file")
    if dur > SAMPLE_MAX_S:
        out.unlink(missing_ok=True)
        raise HTTPException(400, f"Occasional sounds must be short one-offs (under {SAMPLE_MAX_S:g} s; this is {dur:.0f} s). "
                                 "Use 'Import as looping layer' for long recordings.")
    a = wsp.register(db, out, kind="audio_licensed", project_id=pid, provider="licensed_import", duration_s=dur,
                     role="sample", license={**lic, "imported_at": datetime.now(timezone.utc).isoformat()},
                     commercial_ok=ev["commercial"], meta={"evaluation": ev})
    smp = {"path": str(out), "name": (name or out.stem)[:40], "weight": float(weight), "asset_id": a.id}
    if link.strip():
        smp["link"] = link.strip()
    pos = position.strip() or (pipeline.linked_source_mask(p, link.strip()) if link.strip() else None)
    if pos:  # left-right placement follows where the source is in the picture (e.g. a log pop at the hearth)
        smp["position"] = pos
    audio = dict(p.data["audio"])
    layers = [dict(l) for l in audio.get("layers", [])]
    lid = wsp.safe_filename(layer_id)
    layer = next((l for l in layers if l["id"] == lid and l["type"] == "sparse"), None)
    if layer is None:
        layer = {"id": lid, "type": "sparse", "gain_db": -12, "seed": a.id, "params": {"per_hour": 12, "samples": []}}
        layers.append(layer)
    layer["params"] = {**(layer.get("params") or {}), "samples": list((layer.get("params") or {}).get("samples", [])) + [smp]}
    audio["layers"] = layers
    try:
        pipeline.update_config(db, p, audio=audio)
    except pipeline.StageError as e:
        err(e)
    return {"asset": ser(a), "evaluation": ev, "layer_id": lid}


@api.get("/library/sounds")
def sound_library(exclude_project: str | None = None, db: Session = DB):
    """Every licensed recording and one-off sound already imported in any project, each file once, with its
    licence record: to reuse in another project without importing and describing it again."""
    seen, out = set(), []
    for a in db.scalars(select(Asset).where(Asset.kind == "audio_licensed").order_by(Asset.id.desc())):
        if a.project_id == exclude_project or a.sha256 in seen:
            continue
        try:
            if not wsp.resolve(a.path).exists():
                continue
        except ValueError:
            continue
        seen.add(a.sha256)
        lic = a.license or {}
        out.append({"asset_id": a.id, "project_id": a.project_id, "file": a.path.rsplit("/", 1)[-1], "one_off": a.role == "sample",
                    "duration_s": a.duration_s, "license": lic.get("name"), "title": lic.get("title"), "creator": lic.get("creator"),
                    "commercial_ok": a.commercial_ok, "issues": ((a.meta or {}).get("evaluation") or {}).get("issues", [])})
    return out


@api.post("/projects/{pid}/audio/use")
def use_library_sound(pid: str, body: dict, db: Session = DB):
    """Copy a recording from another project into this one, with its licence record, and add it to the soundscape:
    a long recording as a looping layer, a one-off to the occasional sounds. The other project is only read."""
    import shutil as sh
    p = project_or_404(db, pid)
    _editable_or_409(p, "sounds are not added to it")
    src = db.get(Asset, int(body.get("asset_id") or 0))
    if src is None or src.kind != "audio_licensed":
        raise HTTPException(404, "That recording is not in the library")
    one_off = src.role == "sample"
    out = wsp.project_dir(pid) / "audio" / ("samples" if one_off else "licensed") / src.path.rsplit("/", 1)[-1]
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        sh.copy2(wsp.resolve(src.path), out)
    a = wsp.register(db, out, kind="audio_licensed", project_id=pid, provider="licensed_import", duration_s=src.duration_s,
                     role=src.role, license={**(src.license or {}), "copied_from_asset": src.id, "copied_from_project": src.project_id},
                     commercial_ok=src.commercial_ok, meta={"evaluation": (src.meta or {}).get("evaluation")})
    audio = dict(p.data["audio"])
    layers = [dict(l) for l in audio.get("layers", [])]
    if one_off:
        lid = "occasional"
        layer = next((l for l in layers if l["id"] == lid and l["type"] == "sparse"), None)
        if layer is None:
            layer = {"id": lid, "type": "sparse", "gain_db": -12, "seed": a.id, "params": {"per_hour": 12, "samples": []}}
            layers.append(layer)
        smp = {"path": str(out), "name": ((src.license or {}).get("title") or out.stem)[:40], "weight": 1.0, "asset_id": a.id}
        layer["params"] = {**(layer.get("params") or {}), "samples": list((layer.get("params") or {}).get("samples", [])) + [smp]}
    else:
        lid, n = wsp.safe_filename(out.stem)[:30], 1
        while any(l["id"] == lid for l in layers):
            n += 1
            lid = f"{wsp.safe_filename(out.stem)[:27]}_{n}"
        layers.append({"id": lid, "type": "file", "gain_db": -12, "seed": a.id, "params": {"path": str(out), "crossfade_s": 3.0},
                       "asset_id": a.id})
    audio["layers"] = layers
    from app.services import snapshots
    snapshots.save(pid, p.data, "before adding a library sound", auto=True)
    try:
        pipeline.update_config(db, p, audio=audio)
    except pipeline.StageError as e:
        err(e)
    return {"asset": ser(a), "layer_id": lid, "evaluation": (src.meta or {}).get("evaluation")}


@api.post("/projects/{pid}/images/{aid}/inpaint")
def inpaint_image(pid: str, aid: int, body: dict, db: Session = DB):
    """Redo a masked area with the local ComfyUI: {mask: <mask name> or {polygons: ...}, prompt, negative?, seed?}.
    Makes a new image candidate; the original stays."""
    project_or_404(db, pid)
    if not str(body.get("prompt") or "").strip() or not body.get("mask"):
        raise HTTPException(400, "Choose a mask and describe what should be there")
    return _job(db, "inpaint_image", pid, {"asset_id": aid, "mask": body["mask"], "prompt": body["prompt"],
                                           "negative": body.get("negative", ""), "seed": body.get("seed")})


@api.post("/projects/{pid}/images/{aid}/upscale")
def upscale_image(pid: str, aid: int, body: dict, db: Session = DB):
    project_or_404(db, pid)
    return _job(db, "upscale_image", pid, {"asset_id": aid, "target_width": int(body.get("target_width", 3840))})


@api.post("/projects/{pid}/images/{aid}/depth")
def make_depth(pid: str, aid: int, db: Session = DB):
    """Make a depth map of this image (for camera.parallax). Nothing in the project's settings changes."""
    from app.media.depth import missing
    project_or_404(db, pid)
    if missing():
        raise HTTPException(400, missing())
    return _job(db, "make_depth", pid, {"asset_id": aid})


@api.post("/projects/{pid}/effect-clip")
def effect_clip(pid: str, body: dict, db: Session = DB):
    """5 s close-up of one effect's area at full output resolution (all effects on, no sound). Changes nothing."""
    p = project_or_404(db, pid)
    if not p.data.get("approved_image_asset_id"):
        raise HTTPException(400, "Approve an image first")
    if not any(e.get("id") == body.get("effect") for e in p.data["animation"].get("effects", [])):
        raise HTTPException(404, f"No effect {body.get('effect')!r} in this project")
    return _job(db, "effect_clip", pid, {"effect": body["effect"], "start": float(body.get("start") or 0), "seconds": 5})


@api.post("/projects/{pid}/youtube-check")
def youtube_check(pid: str, body: dict | None = None, db: Session = DB):
    """6 s of the current settings re-encoded at a YouTube-like bitrate (an estimate), with what is left of each
    effect measured and a side-by-side clip. Changes no state or approvals."""
    p = project_or_404(db, pid)
    if not p.data.get("approved_image_asset_id"):
        raise HTTPException(400, "Approve an image first")
    return _job(db, "youtube_check", pid, {"start": float((body or {}).get("start") or 0), "seconds": 6})


@api.post("/projects/{pid}/qa-check")
def qa_check(pid: str, db: Session = DB):
    """Run the visual checks on the current settings without building anything. Changes no state or approvals."""
    p = project_or_404(db, pid)
    if not p.data.get("approved_image_asset_id"):
        raise HTTPException(400, "Approve an image first")
    return _job(db, "qa_check", pid, {})


@api.post("/projects/{pid}/quick-preview")
def quick_preview(pid: str, body: dict | None = None, db: Session = DB):
    """Quick check (10 s) or, with {"full_loop": true}, a fast preview of one whole loop; both at half resolution,
    with every effect and the sound. Neither changes state or approvals."""
    p = project_or_404(db, pid)
    if not p.data.get("approved_image_asset_id"):
        raise HTTPException(400, "Approve an image first")
    secs = float(p.data["render"]["loop_seconds"]) if (body or {}).get("full_loop") else 10
    return _job(db, "quick_preview", pid, {"seconds": secs})


@api.post("/projects/{pid}/audio/auto-centre")
def audio_auto_centre(pid: str, db: Session = DB):
    """Set each layer's pan so its sound averages to the middle, measured on the stems of the last preview build.
    Changes the audio config (an approved preview then needs a rebuild, as with any audio change)."""
    p = project_or_404(db, pid)
    try:
        changes = pipeline.auto_centre(db, p)
    except pipeline.StageError as e:
        err(e)
    return {"changes": changes}


@api.get("/upscaler")
def upscaler():
    from app.media.upscale import find_realesrgan
    b = find_realesrgan()
    return {"realesrgan": str(b) if b else None}


@api.post("/projects/{pid}/images/{aid}/approve")
def approve_image(pid: str, aid: int, db: Session = DB):
    p = project_or_404(db, pid)
    try:
        pipeline.approve_image(db, p, aid)
    except (pipeline.StageError, sm.TransitionError) as e:
        err(e)
    return ser(p)


@api.post("/projects/{pid}/preview")
def build_preview(pid: str, body: dict, db: Session = DB):
    p = project_or_404(db, pid)
    if not sm.valid_approval(db, p, "image"):
        raise HTTPException(400, "Approve an image first")
    return _job(db, "build_preview", pid, {"parts": body.get("parts", ["visual", "audio"]), "seconds": body.get("seconds")})


@api.post("/projects/{pid}/preview/approve")
def approve_preview(pid: str, db: Session = DB):
    p = project_or_404(db, pid)
    try:
        pipeline.approve_preview(db, p)
    except (pipeline.StageError, sm.TransitionError) as e:
        err(e)
    return ser(p)


@api.post("/projects/{pid}/render")
def render(pid: str, body: dict, db: Session = DB):
    p = project_or_404(db, pid)
    if not sm.valid_approval(db, p, "preview", sm.preview_hash(p)):
        raise HTTPException(400, "Approve the current preview before a full render")
    return _job(db, "render_final", pid, {"duration_s": body.get("duration_s")})


@api.post("/projects/{pid}/thumbnails/regenerate")
def regenerate_thumbnails(pid: str, body: dict, db: Session = DB):
    """New thumbnail candidates with the text at `position` ("auto" = calmest place away from animated masks)."""
    from app.publishing.thumbnails import POSITIONS
    p = project_or_404(db, pid)
    pos = body.get("position", "auto")
    if pos != "auto" and pos not in POSITIONS:
        err(ValueError(f"position must be auto or one of {', '.join(POSITIONS)}"))
    if not p.data.get("final_asset_id"):
        err(ValueError("Thumbnails are made from the final render; render the final first"))
    pipeline.generate_thumbnails(db, p, settings_store.get(db, "brand"), position=pos)
    return ser(p)


@api.post("/projects/{pid}/thumbnails/{aid}/select")
def select_thumb(pid: str, aid: int, db: Session = DB):
    p = project_or_404(db, pid)
    try:
        pipeline.select_thumbnail(db, p, aid)
    except pipeline.StageError as e:
        err(e)
    return ser(p)


@api.put("/projects/{pid}/metadata")
def put_metadata(pid: str, body: dict, reopen_final: bool = False, db: Session = DB):
    p = project_or_404(db, pid)
    try:
        errs = pipeline.save_metadata(db, p, body, reopen_final)
    except pipeline.NeedsConfirmation as e:
        err(e, 409)
    return {"errors": errs, "metadata": p.data.get("metadata"), "state": p.state}


@api.post("/projects/{pid}/approve-final")
def approve_final(pid: str, db: Session = DB):
    p = project_or_404(db, pid)
    try:
        pipeline.approve_final(db, p)
    except (pipeline.StageError, sm.TransitionError) as e:
        err(e)
    return ser(p)


@api.post("/projects/{pid}/export")
def export(pid: str, db: Session = DB):
    p = project_or_404(db, pid)
    try:
        return {"export_dir": wsp.rel(pipeline.export_package(db, p))}
    except pipeline.StageError as e:
        err(e)
    except (OSError, UnicodeError) as e:  # disk full, file open elsewhere (Windows), encoding
        err(RuntimeError(f"Export failed while writing files: {e}"), 500)


@api.post("/projects/{pid}/upload")
def upload(pid: str, db: Session = DB):
    project_or_404(db, pid)
    return _job(db, "upload_private", pid, {})


@api.post("/projects/{pid}/publish")
def publish(pid: str, body: dict, db: Session = DB):
    p = project_or_404(db, pid)
    if body.get("confirm") is not True:
        raise HTTPException(400, "Publishing requires confirm=true")
    try:
        pipeline.approve_publication(db, p, body.get("mode", "public"), body.get("publish_at"))
    except (pipeline.StageError, sm.TransitionError) as e:
        err(e)
    return ser(p)


@api.post("/projects/{pid}/state")
def side_state(pid: str, body: dict, db: Session = DB):
    p = project_or_404(db, pid)
    to = body.get("state")
    if to not in ("PAUSED", "ARCHIVED", "CANCELLED") and not (to and p.state in ("PAUSED", "ARCHIVED", "CANCELLED")):
        raise HTTPException(400, "Only PAUSED/ARCHIVED/CANCELLED, or restoring from them")
    try:
        sm.transition(db, p, to, "user", body.get("note"))
    except sm.TransitionError as e:
        err(e)
    return ser(p)


@api.get("/projects/{pid}/manifest")
def get_manifest(pid: str, db: Session = DB):
    return pipeline.manifest(db, project_or_404(db, pid))


@api.get("/projects/{pid}/mask-preview")
def mask_preview(pid: str, name: str, db: Session = DB):
    import cv2
    from app.media.animation.masks import build_mask, preview_overlay
    p = project_or_404(db, pid)
    img = cv2.imread(str(pipeline._image_path(db, p)))
    img = cv2.resize(img, (960, int(960 * img.shape[0] / img.shape[1])))
    spec = p.data["animation"].get("masks", {}).get(name)
    m = build_mask(spec, img.shape[1], img.shape[0], wsp.ws())
    out = wsp.project_dir(pid) / "masks" / f"preview_{wsp.safe_filename(name)}.jpg"
    cv2.imwrite(str(out), preview_overlay(img, m))
    return FileResponse(out, headers={"Cache-Control": "no-store"})


@api.get("/projects/{pid}/frame-preview")
def frame_preview(pid: str, t: float = 0.0, db: Session = DB):
    """One animated frame at reduced size, for quick effect tuning without building the master."""
    import cv2
    from app.media.rendering.render import frame_iter
    p = project_or_404(db, pid)
    r = p.data["render"]
    fr = next(frame_iter(pipeline._image_path(db, p), pipeline.anim_cfg(p), 960, 540, r["fps"], r["loop_seconds"], wsp.ws(),
                         frames=[int(t * r["fps"])]))
    out = wsp.project_dir(pid) / "previews" / "frame.jpg"
    cv2.imwrite(str(out), fr)
    return FileResponse(out, headers={"Cache-Control": "no-store"})


class FramePreviewIn(BaseModel):
    t: float = 0.0
    overrides: dict | None = None
    crop: list[float] | None = None  # [x0, y0, x1, y1], fractions of the frame
    scale: float | None = None       # 1.0 = full output resolution; default: 960 px wide, like GET
    format: str = "png"


@api.post("/projects/{pid}/frame-preview")
def frame_preview_post(pid: str, body: FramePreviewIn, db: Session = DB):
    """One frame with temporary overrides, an optional crop and a chosen scale. Nothing is saved: for A/B tests."""
    import cv2
    from fastapi.responses import Response
    from app.media.animation.catalog import apply_overrides, new_issues
    from app.media.rendering.render import frame_iter
    from app.media.wind import with_scene
    p = project_or_404(db, pid)
    r = p.data["render"]
    W, H = int(r["width"]), int(r["height"])
    fmt = body.format.lower().replace("jpeg", "jpg")
    if fmt not in ("png", "jpg"):
        raise HTTPException(422, "format must be png or jpg")
    scale = body.scale if body.scale is not None else min(1.0, 960 / W)
    if not 0.05 <= scale <= 1.0:
        raise HTTPException(422, f"scale must be between 0.05 and 1.0 (1.0 = full output resolution, {W}x{H}); got {scale}")
    if body.crop is not None:
        c = body.crop
        if len(c) != 4 or not (0 <= c[0] < c[2] <= 1 and 0 <= c[1] < c[3] <= 1):
            raise HTTPException(422, f"crop must be [x0, y0, x1, y1] fractions with x0 < x1 and y0 < y1, all within 0-1; got {c}")
    try:
        anim = apply_overrides(p.data["animation"], body.overrides)
    except ValueError as e:
        raise HTTPException(422, str(e))
    introduced, _ = new_issues(anim, p.data["animation"])
    if introduced:
        raise HTTPException(422, f"Invalid overrides: {_issue_text(introduced)}. See GET /api/effects.")
    w, h = max(16, round(W * scale / 2) * 2), max(16, round(H * scale / 2) * 2)
    try:
        fr = next(frame_iter(pipeline._image_path(db, p), with_scene(anim, p.data), w, h, r["fps"], r["loop_seconds"],
                             wsp.ws(), frames=[int(body.t * r["fps"])]))
    except (ValueError, KeyError) as e:
        raise HTTPException(422, f"Could not render this frame with these overrides: {e}")
    if body.crop is not None:
        x0, y0, x1, y1 = body.crop
        fr = fr[int(round(y0 * h)):max(int(round(y1 * h)), int(round(y0 * h)) + 1),
                int(round(x0 * w)):max(int(round(x1 * w)), int(round(x0 * w)) + 1)]
    ok, buf = cv2.imencode(f".{fmt}", fr, [cv2.IMWRITE_JPEG_QUALITY, 92] if fmt == "jpg" else [])
    return Response(buf.tobytes(), media_type="image/png" if fmt == "png" else "image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Render-Size": f"{w}x{h}",
                             "X-Image-Size": f"{fr.shape[1]}x{fr.shape[0]}", "X-Frame": str(int(body.t * r["fps"]))})


@api.get("/projects/{pid}/diagnostic")
def diagnostic(pid: str, db: Session = DB):
    """A zip to show a scene's problems to someone else: settings, check results, small frames, 30 s of sound.
    No footage, imported sounds, video or credentials. Only reads the project."""
    from app.services import diagnostic as dg
    p = project_or_404(db, pid)
    out = dg.build(db, p, version())
    return FileResponse(out, filename=out.name, media_type="application/zip", headers={"Cache-Control": "no-store"})


@api.get("/projects/{pid}/review-prompt")
def review_prompt(pid: str, mode: str = "review", db: Session = DB):
    """The AI review prompt (docs/prompts/video_review.md) with this project's facts filled in."""
    from app.services import review_prompt as rp
    p = project_or_404(db, pid)
    try:
        return {"prompt": rp.build(db, p, mode), "mode": mode}
    except ValueError as e:
        raise HTTPException(422, str(e))


# ---------------------------------------------------------------- assets & files

class LicenseEvidenceIn(BaseModel):
    commercial_ok: bool | None = None
    source: str | None = None         # e.g. "user-generated"
    tool: str | None = None           # e.g. "ChatGPT"
    evidence_text: str | None = None  # e.g. the terms that grant the rights
    evidence_url: str | None = None
    name: str | None = None           # license name; when the asset has none, "custom" is used


@api.patch("/assets/{aid}/license")
def patch_asset_license(aid: int, body: LicenseEvidenceIn, db: Session = DB):
    """Record usage-rights evidence on an asset, re-evaluate its rights and refresh the project's creative QA.
    Changes nothing else: no render, metadata or state change."""
    a = db.get(Asset, aid)
    if not a:
        raise HTTPException(404, "asset not found")
    try:
        return pipeline.record_license_evidence(db, a, body.model_dump(exclude_none=True))
    except pipeline.StageError as e:
        raise HTTPException(422, str(e))


@api.get("/assets")
def assets(kind: str | None = None, project_id: str | None = None, q: str | None = None, db: Session = DB):
    s = select(Asset).order_by(Asset.id.desc()).limit(500)
    if kind:
        s = s.where(Asset.kind == kind)
    if project_id:
        s = s.where(Asset.project_id == project_id)
    rows = [ser(a) for a in db.scalars(s)]
    if q:
        rows = [r for r in rows if q.lower() in json.dumps(r).lower()]
    dup = dict(db.execute(select(Asset.sha256, func.count()).group_by(Asset.sha256).having(func.count() > 1)).all())
    for r in rows:
        r["duplicate_count"] = dup.get(r["sha256"], 1)
    return rows


@api.get("/files/{path:path}")
def files(path: str):
    try:
        p = wsp.resolve(path)
    except ValueError:
        raise HTTPException(403, "forbidden")
    if not p.is_file() or p.suffix.lower() in (".db", ".json") and "secrets" in p.parts:
        raise HTTPException(404, "not found")
    return FileResponse(p)


# ---------------------------------------------------------------- jobs

@api.get("/jobs")
def jobs(db: Session = DB):
    return [ser(j) for j in db.scalars(select(Job).order_by(Job.id.desc()).limit(100))]


@api.post("/jobs/{jid}/cancel")
def cancel(jid: int, db: Session = DB):
    j = db.get(Job, jid) or err(KeyError("not found"), 404)
    if j.status == "queued":
        j.status = "cancelled"
    else:
        j.cancel_requested = True
    return ser(j)


@api.post("/jobs/{jid}/retry")
def retry(jid: int, db: Session = DB):
    j = db.get(Job, jid) or err(KeyError("not found"), 404)
    if j.status not in ("failed", "cancelled"):
        raise HTTPException(400, "only failed/cancelled jobs can be retried")
    return ser(enqueue(db, j.type, j.project_id, j.payload))


@api.get("/jobs/stream")
async def job_stream():
    async def gen():
        last = None
        for _ in range(3600):
            with session() as db:
                rows = [ser(j, exclude=("payload", "result")) for j in db.scalars(
                    select(Job).where(Job.status.in_(["queued", "running"])).order_by(Job.id))]
            data = json.dumps(rows)
            if data != last:
                yield f"data: {data}\n\n"
                last = data
            await asyncio.sleep(1)
    return StreamingResponse(gen(), media_type="text/event-stream")


# ---------------------------------------------------------------- analytics, costs, experiments, backup

@api.get("/analytics")
def analytics(db: Session = DB):
    return {"totals": business.channel_totals(db), "ypp": business.ypp_progress(db, business.YPP_REQUIREMENTS),
            "records": [ser(r) for r in db.scalars(select(MetricRecord).order_by(MetricRecord.id.desc()).limit(200))]}


@api.post("/analytics/import")
async def analytics_import(file: UploadFile = File(...), period_start: str = Form(...), period_end: str = Form(...),
                           db: Session = DB):
    try:
        return {"rows": business.import_studio_csv(db, (await file.read(20_000_001)).decode("utf-8", "replace"), period_start, period_end)}
    except ValueError as e:
        err(e)


@api.post("/analytics/manual")
def analytics_manual(body: dict, db: Session = DB):
    """Channel snapshot typed in from YouTube Studio (subscribers, eligible public watch hours, ...)."""
    allowed = {"views", "watch_hours", "subscribers", "subscribers_gained", "eligible_public_watch_hours_12m", "revenue"}
    m = {k: float(v) for k, v in body.get("metrics", {}).items() if k in allowed and v not in (None, "")}
    d = body.get("as_of") or datetime.now(timezone.utc).date().isoformat()
    db.add(MetricRecord(video_id=body.get("video_id"), period_start=d, period_end=d, metrics=m, source="manual"))
    return {"ok": True}


@api.post("/analytics/forecast")
def forecast(body: dict):
    return business.forecast(body)


@api.get("/costs")
def costs(db: Session = DB):
    return {**business.cost_summary(db), "budget": settings_store.get(db, "budget"),
            "month_api_spend_eur": budget.api_spend(db)}


@api.get("/experiments")
def experiments(db: Session = DB):
    return [ser(e) for e in db.scalars(select(Experiment).order_by(Experiment.id.desc()))]


@api.post("/experiments")
def add_experiment(body: dict, db: Session = DB):
    if body.get("type") not in ("controlled", "youtube_native", "before_after", "observational"):
        raise HTTPException(400, "invalid experiment type")
    e = Experiment(hypothesis=body["hypothesis"], type=body["type"], primary_metric=body.get("primary_metric", "views"),
                   data={k: v for k, v in body.items() if k not in ("hypothesis", "type", "primary_metric")})
    db.add(e)
    db.flush()
    return ser(e)


@api.post("/backup")
def backup():
    s = get_settings()
    dst = s.workspace / "backups" / f"driftbound_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db"
    src = sqlite3.connect(s.db_url.removeprefix("sqlite:///"))
    out = sqlite3.connect(dst)
    src.backup(out)
    out.close()
    src.close()
    return {"backup": wsp.rel(dst), "bytes": dst.stat().st_size}
