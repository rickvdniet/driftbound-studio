"""Read-only report: what the effect-parameter validation flags in every project's stored config.

    python -m app.cli.check_configs            # all projects
    python -m app.cli.check_configs <project>  # one project

Opens the database read-only (safe while the Studio and a render are running). Problems listed here are NOT
rejected when you save the same config again: PUT /config only rejects problems a save introduces. They are
worth fixing, because the renderer ignores unknown parameters (a typo does nothing) and may fail on bad values.
"""
import json
import sqlite3
import sys
from pathlib import Path

from app.config.settings import get_settings
from app.media.animation.catalog import validate_animation


def main(argv: list[str]) -> int:
    url = get_settings().db_url
    if not url.startswith("sqlite:///"):
        print(f"Only SQLite databases are supported by this check (got {url.split(':')[0]})")
        return 1
    path = url[len("sqlite:///"):]
    # as_uri() gives file:///C:/... on Windows and file:///home/... on Linux; mode=ro never writes
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    rows = con.execute("select id, data from projects order by id").fetchall()
    only = set(argv[1:])
    total = flagged = 0
    for pid, data in rows:
        if only and pid not in only:
            continue
        total += 1
        anim = (json.loads(data) or {}).get("animation") or {}
        issues = validate_animation(anim)
        if not issues:
            print(f"OK    {pid} ({len(anim.get('effects') or [])} effects)")
            continue
        flagged += 1
        print(f"FLAG  {pid}: {len(issues)} problem(s)")
        for i in issues:
            print(f"      - {i['effect']}{'.' + i['param'] if i['param'] else ''}: {i['message']}")
    print(f"\n{total} project(s) checked, {flagged} with problems. Nothing was changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
