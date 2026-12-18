"""Build the AI review prompt (docs/prompts/video_review.md) for one project, with its facts filled in."""
import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import REPO_ROOT
from app.media.animation.effects import EFFECTS
from app.models import Asset, Project
from app.services import settings_store

TEMPLATE = REPO_ROOT / "docs" / "prompts" / "video_review.md"
MODES = ("review", "apply")

# Studio features the template mentions that are not built yet (AI_REVIEW_INTEGRATION.md sections 4-10).
# The prompt states this, so the reviewer uses the template's fallbacks instead of guessing.
NOT_YET = [
    "data.previews (earlier previews; section 4): only the newest preview exists",
    "qa_auto measurements of section 5 (pan speed per band, keyframe pulse, particle shape, overlay lift, fade bands); "
    "qa_auto has: seamless loop, visible, containment, real displacement (shimmer, sway, pan layers), lit windows, "
    "static areas, mask shapes, brightness pumping, flash blow-out, sound/picture sync of linked events",
    "per-project encoder settings (section 6)",
    "POST /api/projects/{pid}/review (section 7): returns 404, so put the review entry in your final answer instead",
    "data.config_history and config revert (section 8): use the localStorage backup described under LIMITS",
    "mask-preview?overlay=all (section 10): use GET /api/projects/{pid}/mask-preview?name=<mask> per mask",
]


def _latest(db: Session, pid: str, kind: str) -> Asset | None:
    return db.scalars(select(Asset).where(Asset.project_id == pid, Asset.kind == kind).order_by(Asset.id.desc())).first()


def project_facts(db: Session, p: Project) -> str:
    d = p.data
    b, r, anim = d.get("brief") or {}, d["render"], d.get("animation") or {}
    lines = [
        f"- Name: {b.get('name', p.name)} | category: {b.get('category', '?')} | state: {p.state}",
        f"- Primary keyword: {b.get('primary_keyword', '?')}; secondary: {', '.join(b.get('secondary_keywords') or []) or 'none'}",
        f"- Search intent: {', '.join(b.get('search_intent') or []) or 'not recorded'}",
        f"- Environment: {b.get('environment', '?')}; audience: {b.get('audience', '?')}",
        f"- Brief promises (animated elements): {', '.join(b.get('animated_elements') or []) or 'not recorded'}",
        f"- Render: {r['width']}x{r['height']} @ {r['fps']} fps, loop {r['loop_seconds']} s (a preview build covers one loop "
        f"by default; send \"seconds\" only for a longer audio check), final {r.get('duration_hours', '?')} h",
        f"- Animation: grain {anim.get('grain', 0)}, fit {anim.get('fit', 'cover')}, focus {anim.get('focus', [0.5, 0.5])}",
    ]
    if d.get("scene"):
        lines.append(f"- Scene wind: {json.dumps(d['scene'])}")
    lines.append("- Effects (drawing order: pan layers by z, then this list, then glass reflections on top):")
    for e in anim.get("effects") or []:
        flags = [x for x in (("disabled" if e.get("enabled") is False else ""),
                             (f"attached to {e['attach_to']}" if e.get("attach_to") else "")) if x]
        mask = e.get("mask") if isinstance(e.get("mask"), str) or e.get("mask") is None else "inline"
        lines.append(f"  - {e.get('id') or '(no id)'}: {e.get('type')} on mask {mask or 'full frame'}"
                     f"{' (' + ', '.join(flags) + ')' if flags else ''}, seed {e.get('seed')}, params {json.dumps(e.get('params') or {})}")
    masks = anim.get("masks") or {}
    lines.append("- Masks: " + (", ".join(f"{k} ({len(v.get('polygons') or [])} polygons)" for k, v in masks.items()) or "none"))
    prev, img = _latest(db, p.id, "preview"), db.get(Asset, d.get("approved_image_asset_id")) if d.get("approved_image_asset_id") else None
    lines.append(f"- Newest preview: {('/api/files/' + prev.path) if prev else 'none built yet'}"
                 + (f" (built {prev.created_at:%Y-%m-%d %H:%M})" if prev and prev.created_at else ""))
    lines.append(f"- Approved image: {('/api/files/' + img.path) if img else 'none'}")
    qa = d.get("qa_auto") or {}
    if qa.get("items"):
        bad = [f"{i['check']} ({i['status']})" for i in qa["items"] if i.get("status") not in ("pass", "n/a")]
        lines.append(f"- qa_auto on the newest preview: {len(qa['items'])} checks, not passing: {', '.join(bad) or 'none'}")
    lines.append(f"- Publisher: {settings_store.get(db, 'providers').get('youtube_publisher', 'mock')}")
    used = sorted({e.get("type") for e in anim.get("effects") or [] if e.get("type") in EFFECTS})
    lines.append("- Not supported by the renderer (per effect type in use; full list in GET /api/effects):")
    for t in used:
        lines.append(f"  - {t}: {'; '.join(EFFECTS[t].NOT_SUPPORTED) or 'nothing listed'}")
    lines.append("- Not available yet in this Studio version:")
    lines += [f"  - {x.replace('{pid}', p.id)}" for x in NOT_YET]
    return "\n".join(lines)


def review_history(p: Project) -> str:
    entries = list(p.data.get("reviews") or [])[-3:]  # section 7 will fill data.reviews; until then empty
    if not entries:
        return "No earlier reviews are recorded in the Studio yet."
    out = []
    for e in reversed(entries):
        out.append(f"- {e.get('at', '?')} ({e.get('source', '?')}, {e.get('mode', '?')}): {e.get('summary', '')}")
        for c in e.get("changes") or []:
            out.append(f"  - changed {c.get('path')}: {c.get('from')} -> {c.get('to')}")
        for rj in e.get("rejected") or []:
            out.append(f"  - rejected: {rj.get('idea')} ({rj.get('reason')})")
    return "\n".join(out)


def build(db: Session, p: Project, mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    text = TEMPLATE.read_text(encoding="utf-8")
    fill = {"project_id": p.id, "mode": mode.upper(), "project_facts": project_facts(db, p), "review_history": review_history(p)}
    for k, v in fill.items():
        text = text.replace("{{" + k + "}}", v)
    return text
