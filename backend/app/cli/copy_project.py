"""Make a test copy of a project (its config, image, footage, samples and masks) without touching the original.

    python -m app.cli.copy_project <source_project_id> [<new_id>] [--dry-run]

The copy gets the same animation, audio, render settings and scene, and copies of the files they use (paths and
asset ids are rewritten). Previews, masters, finals, exports and QA output are not copied. If the source has an
approved image, the copy starts at IMAGE_APPROVED with that image (recorded as copied, so the quick check and
preview builds work); preview, final and publish approvals are never copied.
The source project is only read.
"""
import argparse
import copy
import shutil
import sys
from pathlib import Path

from sqlalchemy import select

from app.db import session
from app.models import Asset, Project, StateTransition
from app.services import state_machine as sm
from app.services import workspace as wsp

SKIP_DIRS = {"previews", "exports", "quality", "thumbnails", "manifests", "logs", "metadata", "snapshots"}
SKIP_SUBDIRS = {("animations", "masters"), ("audio", "mixes"), ("audio", "layers")}
COPY_KINDS = {"image", "video_clip", "audio_licensed", "audio_recording", "mask", "pan_strip"}


def _rewrite(obj, old_rel: str, new_rel: str, old_abs: str, new_abs: str, ids: dict):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("asset_id", "approved_image_asset_id") and isinstance(v, int) and v in ids:
                out[k] = ids[v]
            else:
                out[k] = _rewrite(v, old_rel, new_rel, old_abs, new_abs, ids)
        return out
    if isinstance(obj, list):
        return [_rewrite(v, old_rel, new_rel, old_abs, new_abs, ids) for v in obj]
    if isinstance(obj, str):
        norm = obj.replace("\\", "/")
        i = norm.find(old_rel)
        if i < 0:
            return obj
        rest = norm[i + len(old_rel):]
        if i == 0:  # workspace-relative
            return new_rel + rest
        return str(Path(new_abs) / rest)  # absolute (wherever the workspace was): into the copy's folder
    return obj


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.cli.copy_project")
    ap.add_argument("source")
    ap.add_argument("new_id", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    with session() as db:
        src = db.get(Project, a.source)
        if src is None:
            print(f"Project {a.source} not found")
            return 1
        dst_id = wsp.slugify(a.new_id or f"{src.id}-test")
        if db.get(Project, dst_id) or (wsp.ws() / "projects" / dst_id).exists():
            print(f"{dst_id} already exists; choose another id")
            return 1
        src_dir, dst_dir = wsp.ws() / "projects" / src.id, wsp.ws() / "projects" / dst_id
        files = []
        for f in src_dir.rglob("*"):
            rel = f.relative_to(src_dir).parts
            if f.is_file() and rel[0] not in SKIP_DIRS and tuple(rel[:2]) not in SKIP_SUBDIRS:
                files.append(f)
        assets = list(db.scalars(select(Asset).where(Asset.project_id == src.id, Asset.kind.in_(COPY_KINDS))))
        print(f"Copy {src.id} ({src.state}) -> {dst_id}: {len(files)} files, {len(assets)} assets"
              f"{' (dry run: nothing written)' if a.dry_run else ''}")
        if a.dry_run:
            return 0
        for f in files:
            out = dst_dir / f.relative_to(src_dir)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, out)
        wsp.project_dir(dst_id)
        old_rel, new_rel = f"projects/{src.id}/", f"projects/{dst_id}/"
        old_abs, new_abs = str(src_dir), str(dst_dir)
        p = Project(id=dst_id, name=f"{src.name} (test copy)", concept_id=src.concept_id, state="CONCEPT_APPROVED", data={})
        db.add(p)
        db.flush()
        ids = {}
        for x in assets:
            path = x.path.replace(old_rel, new_rel)
            if not wsp.resolve(path).exists():
                continue  # e.g. an output that was not copied
            n = Asset(**{c.name: copy.deepcopy(getattr(x, c.name)) for c in Asset.__table__.columns if c.name not in ("id", "created_at")})
            n.project_id, n.path = dst_id, path
            db.add(n)
            db.flush()
            ids[x.id] = n.id
        data = _rewrite(copy.deepcopy(src.data), old_rel, new_rel, old_abs, new_abs, ids)
        for k in ("preview_hash", "preview_built_at", "preview_render", "loop_check", "qa_auto", "audio_check",
                  "final_qa", "creative_qa", "upload", "publication", "qa_check", "youtube_check",
                  "morning_image_asset_id", "dawn_check"):
            data.pop(k, None)
        p.data = data
        img = data.get("approved_image_asset_id")
        if img and sm.valid_approval(db, src, "image"):
            sm.approve(db, p, "image", "approved", f"copied from {src.id} (image approved there)", str(img))
            db.add(StateTransition(project_id=dst_id, from_state="CONCEPT_APPROVED", to_state="IMAGE_APPROVED",
                                   actor="copy", note=f"test copy of {src.id}"))
            p.state = "IMAGE_APPROVED"
        else:
            data.pop("approved_image_asset_id", None)
            p.data = data
        print(f"Created {dst_id} ({p.state}). Open it in the app; the original {src.id} was not changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
