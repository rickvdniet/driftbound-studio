"""Record usage-rights evidence on assets (same logic as PATCH /api/assets/{id}/license).

    python -m app.cli.record_license <project_id> <asset_id> [<asset_id> ...] --tool ChatGPT --source user-generated \\
        --commercial-ok --evidence-text "..." --evidence-url https://... [--dry-run]

Refuses assets that belong to another project. Re-evaluates each asset's rights and, if the project's final QA
already ran, refreshes its creative QA. Changes no render, metadata or project state.
"""
import argparse
import sys

from app.db import session
from app.models import Asset, Project
from app.services import pipeline


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.cli.record_license")
    ap.add_argument("project_id")
    ap.add_argument("asset_ids", type=int, nargs="+")
    ap.add_argument("--tool")
    ap.add_argument("--source")
    ap.add_argument("--commercial-ok", dest="commercial_ok", action="store_true", default=None)
    ap.add_argument("--not-commercial", dest="commercial_ok", action="store_false")
    ap.add_argument("--evidence-text")
    ap.add_argument("--evidence-url")
    ap.add_argument("--name")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    fields = {k: v for k, v in vars(a).items() if k in ("tool", "source", "commercial_ok", "evidence_text", "evidence_url", "name")
              and v is not None}
    with session() as db:
        p = db.get(Project, a.project_id)
        if p is None:
            print(f"Project {a.project_id} not found")
            return 1
        assets = [db.get(Asset, i) for i in a.asset_ids]
        bad = [i for i, x in zip(a.asset_ids, assets) if x is None or x.project_id != p.id]
        if bad:
            print(f"Not assets of {p.id}: {bad}. Nothing changed.")
            return 1
        for x in assets:
            print(f"#{x.id} {x.kind} ({x.role}): license now {x.license}")
        if a.dry_run:
            print(f"Dry run: would record {fields}. Nothing changed.")
            return 0
        state = p.state
        res = None
        for x in assets:
            res = pipeline.record_license_evidence(db, x, fields)
            ev = res["evaluation"]
            print(f"#{x.id}: rights {'OK' if ev['ok'] else 'still unclear: ' + '; '.join(ev['issues'])}")
        db.commit()
        qa = (res or {}).get("qa_creative")
        if qa is None:
            print("No final QA has run for this project yet; nothing to refresh.")
        else:
            errs = [e["check"] for e in qa.get("errors", [])]
            print(f"Creative QA refreshed: {'passes' if not errs else 'still failing: ' + '; '.join(errs)}")
        print(f"Project state unchanged: {state}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
