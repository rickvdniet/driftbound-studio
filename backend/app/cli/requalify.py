"""Re-evaluate the stored QA results of a project's existing preview with the current rules. Renders nothing.

    python -m app.cli.requalify <project_id>

Only the stored check results change (today: "Stays inside its mask" of light_rays effects becomes n/a, because
light rays leave their window mask by design). Settings, the preview hash, the preview file, the project state
and approvals are not touched. Refuses when the stored results belong to another configuration than the current one.
"""
import copy
import sys

from app.db import session
from app.models import Project
from app.quality import qa_auto
from app.services import state_machine as sm


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 1
    with session() as db:
        p = db.get(Project, args[0])
        if not p:
            print(f"no project {args[0]!r}")
            return 1
        qa, h, state = copy.deepcopy(p.data.get("qa_auto")), sm.preview_hash(p), p.state
        if not qa:
            print("this project has no stored QA results: build a preview first")
            return 1
        if qa.get("preview_hash") != h:
            print("the stored QA results belong to an older configuration than the current one; nothing changed")
            return 1
        changed = qa_auto.reevaluate(qa, p.data.get("animation") or {})
        if changed:
            d = dict(p.data)
            d["qa_auto"] = qa
            p.data = d
            db.commit()
        same = sm.preview_hash(p) == h and p.state == state
    print(f"{args[0]}: state {state}, preview hash {h[:12]} ({'unchanged' if same else 'CHANGED'})")
    print("re-evaluated: " + ("; ".join(changed) if changed else "nothing to change"))
    count = lambda s: sum(1 for i in qa["items"] if i["status"] == s)
    print(f"QA now: {count('pass')} pass, {count('warn')} warn, {count('fail')} fail, {count('n/a')} n/a; "
          f"blocking: {'yes' if qa['blocking'] else 'no'}")
    for i in qa["items"]:
        if i["status"] in ("fail", "warn"):
            print(f"  [{i['status']}{', blocking' if i.get('blocking') else ''}] {i['check']}: {i.get('measured')} "
                  f"(target {i.get('target')})" + (f" - {i['detail']}" if i.get("detail") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
