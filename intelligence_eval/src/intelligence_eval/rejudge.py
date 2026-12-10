"""Judge the stored episodes of a run again with the current judge, offline.

`intelligence-eval rejudge RUN_DIR [--out FILE.json]`

Each episode record holds the world before and after its task (`initial`,
`final`, `final_earlier`, and the disruption's record for a moved object)
and the scenario's check. The judge of this package judges them again;
the output says where its verdict differs from the stored one. Nothing in
RUN_DIR changes: the stored results stay as they were scored.
"""

from __future__ import annotations

from pathlib import Path

from .disruption import unmoved_reference
from .judge import judge
from .report import load_records
from .snapshot import Snapshot


def rejudge(record: dict) -> dict | None:
    """The judgement of a stored episode by the current judge; None for an
    episode with no final world."""
    if not record.get("final") or not record.get("initial"):
        return None
    initial = Snapshot.from_dict(record["initial"])
    final = Snapshot.from_dict(record["final"])
    earlier = Snapshot.from_dict(record["final_earlier"]) if record.get("final_earlier") else None
    return judge(dict(record["scenario"]["check"]), initial, final, earlier, unmoved_reference(initial, record.get("disruption"))).to_dict()


def failed_checks(judgement: dict) -> list[str]:
    return [check["name"] for check in judgement.get("checks") or [] if not check.get("passed")]


def rejudge_run(run_dir: Path) -> list[dict]:
    """A row for each judged episode of the run: the declared outcome, the
    stored verdict and the new one, with their failed checks."""
    rows = []
    for record in load_records(run_dir):
        new = rejudge(record)
        if new is None:
            continue
        stored = record.get("judgement") or {}
        rows.append(
            {
                "episode": record["episode_id"],
                "declared": ((record.get("brain") or {}).get("result") or {}).get("outcome"),
                "stored_success": stored.get("success"),
                "new_success": new["success"],
                "stored_failed": failed_checks(stored),
                "new_failed": failed_checks(new),
            }
        )
    return rows


def rejudge_lines(rows: list[dict]) -> list[str]:
    changed = [row for row in rows if row["stored_success"] != row["new_success"]]
    lines = [f"{len(rows)} episodes judged again; {len(changed)} verdicts differ"]
    lines += [f"  {row['episode']}: declared {row['declared']}; stored {row['stored_success']} {row['stored_failed']} -> now {row['new_success']} {row['new_failed']}" for row in changed]
    lines.append(f"stored successes: {sum(1 for row in rows if row['stored_success'])} now: {sum(1 for row in rows if row['new_success'])}")
    return lines
