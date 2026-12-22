"""Diagnostic export: one zip with what is needed to look at a scene's problems somewhere else.

In it: the settings, the stored check results, the approved image and three composed frames at reduced size, the
masks and depth map at reduced size, and 30 s of the preview mix. Not in it: footage clips, imported or licensed
sound files, the preview or final video, credentials, or anything from other projects. Paths are made relative
(no user or folder names). Building it only reads the project."""
import json
import zipfile
from datetime import datetime
from pathlib import Path

import cv2

from app.logging_setup import redact
from app.media.animation.masks import build_mask
from app.media.rendering import ffmpeg
from app.models import Asset, Project
from app.services import state_machine as sm
from app.services import workspace as wsp

WIDTH = 1280          # image and frames
MASK_WIDTH = 640
AUDIO_S = 30
CONTENTS = ("settings.json", "checks.json", "info.json", "image.jpg", "frame_*.jpg", "masks/*.png", "depth.png", "audio_30s.mp3")


def _clean(obj) -> str:
    """JSON text without the workspace or home folder (they hold a user name) and without anything secret-shaped."""
    s = json.dumps(obj, indent=1, default=str)
    for path, name in ((wsp.ws().resolve(), "<workspace>"), (Path.home(), "<home>")):
        for form in {str(path), str(path).replace("\\", "/"), json.dumps(str(path))[1:-1]}:
            s = s.replace(form, name)
    return redact(s)


def _small(img, width: int):
    h, w = img.shape[:2]
    return img if w <= width else cv2.resize(img, (width, max(2, round(h * width / w))), interpolation=cv2.INTER_AREA)


def build(db, p: Project, version: dict | None = None) -> Path:
    from sqlalchemy import select
    from app.media.rendering.render import frame_iter
    from app.services import pipeline
    d, data = wsp.project_dir(p.id), p.data
    out = d / "quality" / f"diagnostic_{p.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    r, anim = data.get("render") or {}, data.get("animation") or {}
    notes = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("settings.json", _clean({k: data.get(k) for k in ("animation", "audio", "scene", "render")}))
        z.writestr("checks.json", _clean({k: data.get(k) for k in ("qa_auto", "qa_check", "audio_check", "loop_check", "final_qa")}))
        jpg = lambda name, img: z.writestr(name, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
        try:
            img_path = pipeline._image_path(db, p)
            jpg("image.jpg", _small(cv2.imread(str(img_path)), WIDTH))
            w = min(WIDTH, int(r["width"])) // 2 * 2
            h = round(w * int(r["height"]) / int(r["width"]) / 2) * 2
            fps, loop = int(r["fps"]), float(r["loop_seconds"])
            times = [0.0, round(loop / 3, 2), round(loop * 2 / 3, 2)]
            for t, fr in zip(times, frame_iter(img_path, pipeline.anim_cfg(p), w, h, fps, loop, wsp.ws(), frames=[int(t * fps) for t in times])):
                jpg(f"frame_{t:07.2f}s.jpg", fr)
        except Exception as e:  # noqa: BLE001  (no image yet, or a setting that does not render: say so, keep the rest)
            notes.append(f"image/frames left out: {str(e)[:200]}")
        for name, spec in (anim.get("masks") or {}).items():
            try:
                m = build_mask(spec, MASK_WIDTH, round(MASK_WIDTH * int(r.get("height", 9)) / int(r.get("width", 16))), wsp.ws())
                z.writestr(f"masks/{wsp.safe_filename(name)}.png", cv2.imencode(".png", (m * 255).clip(0, 255).astype("uint8"))[1].tobytes())
            except Exception as e:  # noqa: BLE001
                notes.append(f"mask {name} left out: {str(e)[:120]}")
        from app.media.rendering.render import depth_path
        dp = depth_path(anim)
        try:
            if dp and wsp.resolve(dp).exists():
                z.writestr("depth.png", cv2.imencode(".png", _small(cv2.imread(str(wsp.resolve(dp)), cv2.IMREAD_GRAYSCALE), MASK_WIDTH))[1].tobytes())
        except Exception as e:  # noqa: BLE001
            notes.append(f"depth map left out: {str(e)[:120]}")
        mix = db.scalars(select(Asset).where(Asset.project_id == p.id, Asset.kind == "audio_mix").order_by(Asset.id.desc())).first()
        if mix and wsp.resolve(mix.path).exists():
            layers = ((data.get("audio_check") or {}).get("layers") or [])
            peak = max((float(x.get("st_max_at_s") or 0) for x in layers if isinstance(x, dict)), default=0.0)
            start = max(0.0, peak - AUDIO_S / 3)
            clip = out.with_suffix(".mp3")
            try:
                ffmpeg.run(["-y", "-ss", f"{start:.2f}", "-t", str(AUDIO_S), "-i", str(wsp.resolve(mix.path)), "-vn",
                            "-c:a", "libmp3lame", "-b:a", "160k", str(clip)], timeout=120)
                z.write(clip, "audio_30s.mp3")
                notes.append(f"audio_30s.mp3 starts at {start:.1f} s of the preview mix")
            except Exception as e:  # noqa: BLE001
                notes.append(f"audio left out: {str(e)[-160:]}")
            finally:
                clip.unlink(missing_ok=True)
        else:
            notes.append("no preview mix yet: no audio in this export")
        assets = db.scalars(select(Asset).where(Asset.project_id == p.id)).all()
        z.writestr("info.json", _clean({
            "project": p.id, "name": p.name, "state": p.state, "studio_version": version,
            "preview_hash_now": sm.preview_hash(p) if data.get("approved_image_asset_id") else None,
            "preview_hash_built": data.get("preview_hash"), "preview_built_at": data.get("preview_built_at"),
            "preview_approved": bool(sm.valid_approval(db, p, "preview", sm.preview_hash(p))) if data.get("approved_image_asset_id") else False,
            "assets": [{"kind": a.kind, "role": a.role, "width": a.width, "height": a.height, "duration_s": a.duration_s,
                        "name": Path(a.path).name} for a in assets if a.kind in ("video_clip", "audio_licensed", "audio_recording", "image", "depth_map", "pan_strip")],
            "notes": notes, "not_included": "footage clips, imported sound files, preview/final video, credentials"}))
    return out
