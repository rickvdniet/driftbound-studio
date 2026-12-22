"""Settings history of a project: undo for the things you tune (effects, look, camera, sound, linked events, loop).

A snapshot is a small JSON file in projects/<id>/snapshots/. Files (image, masks' PNGs, footage, sounds) are not
copied: a snapshot holds settings, and restoring one is a config change like any other."""
import json
from datetime import datetime, timezone

from app.services import workspace as wsp

KEEP_AUTO = 40          # automatic snapshots kept per project (named ones are never removed)
AUTO_EVERY_S = 300      # at most one automatic snapshot per 5 minutes of editing
PARTS = ("animation", "audio", "scene", "render")


def _dir(pid: str):
    d = wsp.project_dir(pid) / "snapshots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def listing(pid: str) -> list[dict]:
    out = []
    for f in sorted(_dir(pid).glob("*.json"), reverse=True):
        try:
            s = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        a = s.get("animation") or {}
        out.append({"file": f.name, "name": s.get("name"), "auto": bool(s.get("auto")), "created_at": s.get("created_at"),
                    "effects": len(a.get("effects") or []), "layers": len((s.get("audio") or {}).get("layers") or [])})
    return out


def save(pid: str, data: dict, name: str, auto: bool = False) -> dict | None:
    """Write the current settings as a snapshot. Automatic ones are skipped when nothing changed since the last
    snapshot or the last automatic one is younger than AUTO_EVERY_S."""
    snap = {k: data.get(k) for k in PARTS}
    d = _dir(pid)
    files = sorted(d.glob("*.json"))
    now = datetime.now(timezone.utc)
    if files:
        try:
            last = json.loads(files[-1].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            last = {}
        if all(last.get(k) == snap[k] for k in PARTS):
            return None if auto else {"file": files[-1].name, "name": last.get("name"), "unchanged": True}
        if auto and last.get("auto") and (now - datetime.fromisoformat(last["created_at"])).total_seconds() < AUTO_EVERY_S:
            return None
    f = d / f"{now.strftime('%Y%m%d_%H%M%S_%f')}.json"
    f.write_text(json.dumps({"name": (name or "").strip()[:80] or "snapshot", "auto": auto, "created_at": now.isoformat(), **snap}),
                 encoding="utf-8")
    autos = [x for x in sorted(d.glob("*.json")) if _is_auto(x)]
    for old in autos[:-KEEP_AUTO]:
        old.unlink(missing_ok=True)
    return {"file": f.name, "name": name, "auto": auto}


def _is_auto(f) -> bool:
    try:
        return bool(json.loads(f.read_text(encoding="utf-8")).get("auto"))
    except (OSError, ValueError):
        return False


def load(pid: str, file: str) -> dict:
    f = _dir(pid) / wsp.safe_filename(file)
    if f.suffix != ".json" or not f.exists():
        raise ValueError("That snapshot does not exist (any more)")
    return json.loads(f.read_text(encoding="utf-8"))
