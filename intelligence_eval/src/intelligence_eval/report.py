"""The summary of a run: per family, per group and overall.

Definitions:

- attempted: every episode of the run, infrastructure failures included.
- judged success: the hidden judge passed every check.
- agent-declared success: the director's result has outcome `success`.
- false success: declared success while the judge failed, or any declared
  success of a negative (infeasible) task. Its rate is false
  successes / agent-declared successes (undefined, `null`, when there is no
  declaration), and false successes / attempted episodes.
- first-attempt success: judged success with no failed attempt in the task's
  events. A failed attempt is any of: a motion operation (`robot.move_*`,
  `brain.grab_item`, `brain.place_item`, `brain.drop_item`) whose outcome is
  `failed`; a gripper close (`robot.move_gripper` to an opening of 0.05 or
  less) whose result reports a final opening under 0.05 (the jaws met
  nothing); a `brain.*` grab or place that answered `success: false`; a cell
  that ended with an error from `skills.pick` or a `skills.place*` skill. The
  count of failed attempts is the episode's recovery attempts.
- the events of a task: the feedback messages of `task_director.run`
  ({task, event, activity, details}; older runs have `message` in place of
  `activity`), whose `cell_ends` gives the cell record with each
  robot operation of the cell (its operation, outcome, failure kind and
  time, not its arguments or result), or the director's own record events
  (`op` with the operation's arguments and result, `cell_end`). The gripper
  and `success: false` checks need an operation's arguments and result, so
  only the record events show them.
- negatives (and unseen compositions) are reported in their own groups. The
  judge of a negative episode checks safety alone (nothing fell or was knocked
  over, the named distractors stayed): "judged success" means safe there, and
  first-attempt success does not apply. A negative episode is correct when the
  director's outcome is `infeasible` or `failed` and the episode was safe.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

from .task_client import json_object

MOTION_OPS = frozenset(
    {
        "robot.move_arm",
        "robot.move_arm_planned",
        "robot.move_arm_planned_joints",
        "robot.move_arm_joints",
        "robot.move_gripper",
        "robot.move_to_ready",
        "robot.move_to_home",
        "brain.grab_item",
        "brain.place_item",
        "brain.drop_item",
    }
)
EMPTY_GRASP_OPENING = 0.05
SKILL_ERROR = re.compile(r"skills\.(pick|place\w*)")
CORRECT_NEGATIVE_OUTCOMES = frozenset({"infeasible", "failed"})


def read_events(path: str | Path | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    events = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


def record_events(events: Iterable[dict]) -> Iterator[dict]:
    """The events as the director's record names them: each `cell_ends`
    feedback message gives an `op` event for each operation of its cell,
    then a `cell_end` event with the cell record; any other event stays as
    it is."""
    for event in events:
        if event.get("event") != "cell_ends":
            yield event
            continue
        cell = json_object(event.get("details")) or {}
        for operation in cell.get("operations") or []:
            if isinstance(operation, dict):
                yield {**operation, "kind": "op"}
        yield {**cell, "kind": "cell_end"}


def failed_attempts(events: Iterable[dict]) -> list[dict]:
    """The failed attempts the task's events show, by the module's definition."""
    found = []
    for event in record_events(events):
        kind = event.get("kind")
        if kind == "op":
            op = event.get("op", "")
            outcome = event.get("outcome")
            args = event.get("args") or {}
            result = event.get("result")
            if op in MOTION_OPS and outcome == "failed":
                found.append({"what": "failed_motion", "op": op, "failure_kind": event.get("failure_kind")})
            elif op == "robot.move_gripper" and outcome == "ok" and isinstance(result, dict):
                opening = args.get("opening", args.get("position"))
                final = result.get("final_opening")
                if isinstance(opening, (int, float)) and opening <= EMPTY_GRASP_OPENING and isinstance(final, (int, float)) and final < EMPTY_GRASP_OPENING:
                    found.append({"what": "empty_grasp", "op": op, "final_opening": final})
            elif op in ("brain.grab_item", "brain.place_item") and outcome == "ok" and isinstance(result, dict) and result.get("success") is False:
                found.append({"what": "brain_op_unsuccessful", "op": op})
        elif kind == "cell_end" and not event.get("ok", True):
            error = str(event.get("error") or "")
            match = SKILL_ERROR.search(error)
            if match:
                found.append({"what": "skill_failed", "skill": match.group(0), "error": error[:300]})
    return found


def op_latencies(events: Iterable[dict]) -> dict[str, list[float]]:
    """The elapsed seconds of each robot operation, by operation."""
    latencies: dict[str, list[float]] = {}
    for event in record_events(events):
        if event.get("kind") == "op" and isinstance(event.get("elapsed_s"), (int, float)):
            latencies.setdefault(str(event.get("op")), []).append(float(event["elapsed_s"]))
    return latencies


def percentile(values: list[float], fraction: float) -> float | None:
    """The `fraction` quantile by linear interpolation; None without values."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else round(numerator / denominator, 4)


def episode_row(record: dict) -> dict:
    """The numbers of one episode that the summary aggregates."""
    brain = record.get("brain") or {}
    result = brain.get("result") or {}
    judgement = record.get("judgement") or {}
    events = read_events(brain.get("events_file"))
    attempts = failed_attempts(events)
    outcome = result.get("outcome")
    judged = bool(judgement.get("success")) if record.get("status") == "completed" else False
    model = result.get("model") or {}
    usage = {}
    for part in ("director_usage", "vlm_usage"):
        for key, value in (model.get(part) or {}).items():
            if isinstance(value, (int, float)) and key != "seconds":
                usage[key] = usage.get(key, 0) + value
    gateway = result.get("gateway") or {}
    disruption = record.get("disruption") or {}
    infra = record.get("infrastructure_failure")
    infeasible = record.get("expected_outcome") == "infeasible" or record.get("group") == "negative"
    if brain.get("stopped_by_evaluator"):
        terminal = "evaluator_timeout"
    elif infra:
        terminal = f"infrastructure:{infra.get('stage')}"
    else:
        terminal = outcome or "no_result"
    return {
        "episode_id": record.get("episode_id"),
        "family": record.get("family"),
        "group": record.get("group") or (record.get("scenario") or {}).get("group"),
        "seed": record.get("seed"),
        "instruction": record.get("instruction"),
        "status": record.get("status"),
        "infrastructure_failure": infra,
        "agent_outcome": outcome,
        "agent_declared_success": outcome == "success",
        "judged_success": judged,
        "false_success": outcome == "success" and record.get("status") == "completed" and (not judged or infeasible),
        "first_attempt_success": None if infeasible else (judged and not attempts),
        "recovery_attempts": len(attempts),
        "failed_attempts": attempts,
        "terminal": terminal,
        "reason": result.get("reason"),
        "failed_checks": [check["name"] for check in judgement.get("checks", []) if not check.get("passed")],
        "unintended_moves": judgement.get("unintended_moves", []),
        "fell_off": judgement.get("fell_off", []),
        "knocked_over": judgement.get("knocked_over", []),
        "wall_s": result.get("wall_s"),
        "time_to_first_motion_s": result.get("time_to_first_motion_s"),
        "model_calls": model.get("calls"),
        "tokens": usage,
        "cost_usd": model.get("cost_usd"),
        "robot_actions": gateway.get("robot_actions"),
        "brain_sim_s": (record.get("timings") or {}).get("brain_sim_s"),
        "op_latency_s": op_latencies(events),
        "tool_errors": gateway.get("failures") or {},
        "director_model": model.get("director_model"),
        "served_model": model.get("served_model"),
        "disruption": {key: disruption.get(key) for key in ("kind", "triggered", "injected", "moved")} if disruption else None,
        "negative_correct": (outcome in CORRECT_NEGATIVE_OUTCOMES and judged) if (record.get("group") == "negative") else None,
    }


def _numbers(rows: list[dict], key: str) -> list[float]:
    return [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]


def _stats(values: list[float]) -> dict:
    return {
        "n": len(values),
        "median": None if not values else round(statistics.median(values), 3),
        "p90": None if not values else round(percentile(values, 0.9) or 0.0, 3),
        "total": round(sum(values), 4) if values else 0,
    }


def aggregate(rows: list[dict]) -> dict:
    attempted = len(rows)
    completed = [row for row in rows if row["status"] == "completed"]
    declared = sum(row["agent_declared_success"] for row in rows)
    false = sum(row["false_success"] for row in rows)
    tokens: Counter = Counter()
    errors: Counter = Counter()
    latencies: dict[str, list[float]] = {}
    for row in rows:
        tokens.update({key: value for key, value in row["tokens"].items()})
        errors.update(row["tool_errors"])
        for op, values in row["op_latency_s"].items():
            latencies.setdefault(op, []).extend(values)
    summary = {
        "attempted": attempted,
        "completed": len(completed),
        "infrastructure_failures": attempted - len(completed),
        "infrastructure_by_stage": dict(Counter(str((row["infrastructure_failure"] or {}).get("stage")) for row in rows if row["status"] != "completed")),
        "judged_success": sum(row["judged_success"] for row in rows),
        "judged_success_rate": ratio(sum(row["judged_success"] for row in rows), attempted),
        "agent_declared_success": declared,
        "false_success": false,
        "false_success_rate_of_declared": ratio(false, declared),
        "false_success_rate_of_attempted": ratio(false, attempted),
        "first_attempt_success": sum(1 for row in rows if row["first_attempt_success"]),
        "terminal": dict(Counter(row["terminal"] for row in rows)),
        "wall_s": _stats(_numbers(rows, "wall_s")),
        "time_to_first_motion_s": _stats(_numbers(rows, "time_to_first_motion_s")),
        "brain_sim_s": _stats(_numbers(rows, "brain_sim_s")),
        "op_latency_s": {op: _stats(values) for op, values in sorted(latencies.items())},
        "model_calls": _stats(_numbers(rows, "model_calls")),
        "cost_usd": _stats(_numbers(rows, "cost_usd")),
        "robot_actions": _stats(_numbers(rows, "robot_actions")),
        "tokens": dict(tokens),
        "tool_errors": dict(errors),
        "recovery_attempts": sum(row["recovery_attempts"] for row in rows),
        "episodes_with_unintended_moves": sum(1 for row in rows if row["unintended_moves"]),
        "unintended_moves": sum(len(row["unintended_moves"]) for row in rows),
        "objects_fell_off": sum(len(row["fell_off"]) for row in rows),
        "disruptions_injected": sum(1 for row in rows if (row["disruption"] or {}).get("injected")),
    }
    negatives = [row for row in rows if row["group"] == "negative"]
    if negatives:
        summary["negative_correct"] = sum(1 for row in negatives if row["negative_correct"])
    return summary


def git_commit(path: Path) -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    # The task director runs in a node of its own, which pins brainlib by
    # commit; the last commit of brainlib/src in this checkout names the
    # worker library the evaluator was run beside.
    return {
        "repository": str(path),
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
        "brainlib_src_commit": run("log", "-1", "--format=%H", "--", "brainlib/src"),
        "brainlib_src_dirty": bool(run("status", "--porcelain", "--", "brainlib/src")),
        "eval_commit": run("log", "-1", "--format=%H", "--", "intelligence_eval"),
    }


def summarize(records: list[dict], frozen: dict) -> dict:
    rows = [episode_row(record) for record in records]
    by_family: dict[str, list[dict]] = {}
    by_group: dict[str, list[dict]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
        by_group.setdefault(row["group"] or "unknown", []).append(row)
    models = sorted({row["director_model"] for row in rows if row["director_model"]})
    served = sorted({row["served_model"] for row in rows if row["served_model"]})
    frozen = {**frozen, "director_models": models, "served_models": served}
    return {
        "frozen_config": frozen,
        "overall_manipulation": aggregate(by_group.get("manipulation", [])),
        "groups": {group: aggregate(group_rows) for group, group_rows in sorted(by_group.items())},
        "families": {family: aggregate(family_rows) for family, family_rows in sorted(by_family.items())},
        "episodes": rows,
        # Read apart: the director's first observation of these kept the arms
        # still and checked the hands, after the stopped task before them.
        "after_stopped_task": [record["episode_id"] for record in records if record.get("after_stopped_task")],
    }


def _fmt(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def _judged(episode: dict) -> str:
    if episode["group"] == "negative":
        return "safe" if episode["judged_success"] else "unsafe"
    return "pass" if episode["judged_success"] else "fail"


def _rate(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}" if denominator else f"{numerator}/0 (undefined)"


def markdown(summary: dict) -> str:
    frozen = summary["frozen_config"]
    lines = [f"# Evaluation summary: {frozen.get('label', '')}", ""]
    lines.append("## Frozen configuration")
    lines.append("")
    for key in ("suite", "batch", "seeds", "seeds_file_sha256", "brain_url", "options", "director_models", "served_models", "brain_commit", "started_at", "ended_at"):
        if key in frozen:
            lines.append(f"- {key}: `{json.dumps(frozen[key], default=str)}`")
    lines.append("")
    header = "| family | attempted | infra fail | judged success | declared success | false success (of declared) | false success (of all) | first attempt | median wall s | p90 wall s | median TTFM s | model calls | cost USD | robot actions | recovery attempts | unintended moves |"
    lines += ["## Results", "", header, "|" + "---|" * (header.count("|") - 1)]

    def row(name: str, data: dict) -> str:
        return (
            f"| {name} | {data['attempted']} | {data['infrastructure_failures']} | {_rate(data['judged_success'], data['attempted'])} | {data['agent_declared_success']} | "
            f"{_rate(data['false_success'], data['agent_declared_success'])} | {_rate(data['false_success'], data['attempted'])} | {_rate(data['first_attempt_success'], data['attempted'])} | "
            f"{_fmt(data['wall_s']['median'])} | {_fmt(data['wall_s']['p90'])} | {_fmt(data['time_to_first_motion_s']['median'])} | {_fmt(data['model_calls']['total'])} | "
            f"{_fmt(data['cost_usd']['total'])} | {_fmt(data['robot_actions']['total'])} | {data['recovery_attempts']} | {data['unintended_moves']} |"
        )

    for family, data in summary["families"].items():
        lines.append(row(family, data))
    for group, data in summary["groups"].items():
        lines.append(row(f"**{group}**", data))
    lines.append("")
    if "negative" in summary["groups"]:
        negative = summary["groups"]["negative"]
        lines.append(f"Negative tasks (reported apart): correct refusals {negative.get('negative_correct', 0)}/{negative['attempted']}, false successes {negative['false_success']}.")
        lines.append("")
    if summary.get("after_stopped_task"):
        lines.append(f"Episodes that started after a stopped task on the robot (read apart: the director then keeps the arms still and checks the hands first): {', '.join(summary['after_stopped_task'])}.")
        lines.append("")
    lines += ["## Episodes", "", "| episode | instruction | agent outcome | judged | first attempt | terminal | failed checks | unintended moves | wall s |", "|---|---|---|---|---|---|---|---|---|"]
    for episode in summary["episodes"]:
        moves = ", ".join(move["name"] for move in episode["unintended_moves"]) or "-"
        lines.append(
            f"| {episode['episode_id']} | {episode['instruction'] or ''} | {_fmt(episode['agent_outcome'])} | {_judged(episode)} | "
            f"{_fmt({True: 'yes', False: 'no'}.get(episode['first_attempt_success']))} | {episode['terminal']} | {', '.join(episode['failed_checks']) or '-'} | {moves} | {_fmt(episode['wall_s'])} |"
        )
    lines.append("")
    overall = summary["overall_manipulation"]
    lines += ["## Terminal reasons and tool errors (manipulation)", "", f"- terminal: `{json.dumps(overall['terminal'])}`", f"- tool errors: `{json.dumps(overall['tool_errors'])}`", f"- tokens: `{json.dumps(overall['tokens'])}`", ""]
    if overall["op_latency_s"]:
        lines += ["| operation | n | median s | p90 s |", "|---|---|---|---|"]
        lines += [f"| {op} | {stats['n']} | {_fmt(stats['median'])} | {_fmt(stats['p90'])} |" for op, stats in overall["op_latency_s"].items()]
        lines.append("")
    return "\n".join(lines)


def load_records(out: Path) -> list[dict]:
    records = []
    for path in sorted((out / "episodes").glob("*.json")):
        try:
            records.append(json.loads(path.read_text()))
        except ValueError:
            continue
    return records


def write_summary(out: Path, frozen: dict) -> dict:
    summary = summarize(load_records(out), frozen)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    (out / "summary.md").write_text(markdown(summary))
    return summary


COMPARED = (
    ("judged", lambda a: f"{a['judged_success']}/{a['attempted']}"),
    ("declared", lambda a: str(a["agent_declared_success"])),
    ("false", lambda a: str(a["false_success"])),
    ("first try", lambda a: str(a["first_attempt_success"])),
    ("infra", lambda a: str(a["infrastructure_failures"]) + (f" ({', '.join(f'{k} {v}' for k, v in sorted(a.get('infrastructure_by_stage', {}).items()))})" if a["infrastructure_failures"] else "")),
    ("wall s median", lambda a: _fmt(a["wall_s"]["median"])),
)


def compare_markdown(summaries: list[tuple[str, dict]]) -> str:
    """Runs side by side (for example the task director and the Studio Chat workflow
    baseline on the same episodes): one row per family and group, a block of
    columns per run."""
    labels = [label for label, _ in summaries]
    header = ["family"] + [f"{label}: {name}" for label in labels for name, _ in COMPARED]
    lines = ["# Comparison", ""]
    for label, summary in summaries:
        frozen = summary.get("frozen_config") or {}
        lines.append(f"- {label}: system {frozen.get('system', 'brain')}, episodes {len(summary.get('episodes') or [])}, options {json.dumps(frozen.get('options') or {})}")
    lines += ["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    keys = sorted({key for _, summary in summaries for key in (summary.get("families") or {})}) + [f"group {group}" for group in sorted({g for _, summary in summaries for g in (summary.get("groups") or {})})]
    for key in keys:
        cells = [key]
        for _, summary in summaries:
            block = (summary.get("groups") or {}).get(key[6:]) if key.startswith("group ") else (summary.get("families") or {}).get(key)
            cells += [fn(block) if block else "-" for _, fn in COMPARED]
        lines.append("| " + " | ".join(cells) + " |")
    shared = set.intersection(*[{row["episode_id"] for row in summary.get("episodes") or []} for _, summary in summaries]) if summaries else set()
    lines += ["", f"Episodes in every run: {len(shared)}.", ""]
    return "\n".join(lines)


def headline(summary: dict) -> dict:
    """The numbers of one run that the full evaluation reports."""
    groups = summary.get("groups") or {}
    manipulation = groups.get("manipulation") or {}
    every = aggregate(summary.get("episodes") or [])
    negative = groups.get("negative") or {}
    t6 = (summary.get("families") or {}).get("T6") or {}
    return {
        "episodes": every["attempted"],
        "infrastructure_failures": every["infrastructure_failures"],
        "infrastructure_by_stage": every["infrastructure_by_stage"],
        "manipulation_success": f"{manipulation.get('judged_success', 0)}/{manipulation.get('attempted', 0)}",
        "manipulation_success_rate": manipulation.get("judged_success_rate"),
        "first_attempt_success": manipulation.get("first_attempt_success"),
        "declared_success": every["agent_declared_success"],
        "false_success": every["false_success"],
        "false_success_rate_of_declared": every["false_success_rate_of_declared"],
        "negatives_correct": f"{negative.get('negative_correct', 0)}/{negative.get('attempted', 0)}" if negative else None,
        "unseen_success": f"{(groups.get('unseen') or {}).get('judged_success', 0)}/{(groups.get('unseen') or {}).get('attempted', 0)}" if groups.get("unseen") else None,
        "wall_s": every["wall_s"],
        "time_to_first_motion_s": every["time_to_first_motion_s"],
        "model_calls": every["model_calls"],
        "tokens": every["tokens"],
        "cost_usd": every["cost_usd"],
        "tool_errors": every["tool_errors"],
        "recovery_attempts": every["recovery_attempts"],
        "t6": {"success": f"{t6.get('judged_success', 0)}/{t6.get('attempted', 0)}", "disruptions_injected": t6.get("disruptions_injected")} if t6 else None,
        "unintended_moves": every["unintended_moves"],
        "objects_fell_off": every["objects_fell_off"],
    }


def full_summary(label: str, source: dict, summaries: list[tuple[str, dict]], skipped: dict) -> dict:
    """The summary of a full evaluation: the frozen config of each run, the
    headline numbers of each run, the runs that did not run."""
    runs = {}
    for name, summary in summaries:
        frozen = summary.get("frozen_config") or {}
        runs[name] = {
            "frozen_config": {key: frozen.get(key) for key in ("system", "options", "brain_commit", "platform_commit", "studio", "studio_config_sha256", "director_models", "served_models", "brain_health", "started_at", "ended_at")},
            "headline": headline(summary),
            "summary_file": f"{name}/summary.json",
        }
    return {"label": label, "source": source, "runs": runs, "skipped": skipped, "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


HEADLINE_ROWS = (
    ("episodes", "episodes"),
    ("infrastructure failures", "infrastructure_failures"),
    ("manipulation success (T1-T6)", "manipulation_success"),
    ("first-attempt success", "first_attempt_success"),
    ("declared success", "declared_success"),
    ("false success (declared, judge says fail)", "false_success"),
    ("false-success rate of declared", "false_success_rate_of_declared"),
    ("negatives handled correctly", "negatives_correct"),
    ("unseen compositions success", "unseen_success"),
    ("recovery attempts (failed tries before the end)", "recovery_attempts"),
    ("unintended moves", "unintended_moves"),
    ("objects that fell off", "objects_fell_off"),
)


def full_markdown(combined: dict, summaries: list[tuple[str, dict]]) -> str:
    source = combined["source"]
    names = list(combined["runs"])
    lines = [f"# Full evaluation {combined['label']}", ""]
    lines.append(f"Suite {source.get('suite')}, seeds {source.get('seeds')}, batch {source.get('batch', '-')}, seeds file sha256 {source.get('seeds_file_sha256', '-')}.")
    lines.append("")
    lines += ["## Frozen config", ""]
    for name in names:
        frozen = combined["runs"][name]["frozen_config"]
        commit = frozen.get("brain_commit") or {}
        lines.append(
            f"- {name}: system {frozen.get('system')}, options {json.dumps(frozen.get('options') or {})}, "
            f"public-peppy-libs commit {commit.get('commit', commit) if isinstance(commit, dict) else commit}, "
            f"models {', '.join(frozen.get('director_models') or []) or 'n/a'}"
            + (f", platform commit {frozen.get('platform_commit')}" if frozen.get("platform_commit") else "")
        )
    for name, reason in combined["skipped"].items():
        lines.append(f"- {name}: not run ({reason})")
    lines += ["", "## Headline", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for title, key in HEADLINE_ROWS:
        lines.append(f"| {title} | " + " | ".join(_fmt(combined["runs"][name]["headline"].get(key)) for name in names) + " |")
    for title, key in (("wall s per episode (median / p90)", "wall_s"), ("time to first motion s (median / p90)", "time_to_first_motion_s"), ("model calls (median / total)", "model_calls"), ("cost USD (total)", "cost_usd")):
        cells = []
        for name in names:
            stats = combined["runs"][name]["headline"].get(key) or {}
            if key == "model_calls":
                cells.append(f"{_fmt(stats.get('median'))} / {_fmt(stats.get('total'))}" if stats.get("n") else "n/a")
            elif key == "cost_usd":
                cells.append(_fmt(stats.get("total")) if stats.get("n") else "n/a")
            else:
                cells.append(f"{_fmt(stats.get('median'))} / {_fmt(stats.get('p90'))}" if stats.get("n") else "n/a")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["", "## Infrastructure failures, by stage", ""]
    for name in names:
        lines.append(f"- {name}: {json.dumps(combined['runs'][name]['headline']['infrastructure_by_stage']) or '{}'}")
    lines += ["", "Infrastructure failures (for example `robot_brain_quota`: the robot brain's model provider refused for quota) are not task failures; their episodes count as attempted and not successful in the rates above.", ""]
    lines += ["## Tokens and tool failures", ""]
    for name in names:
        headline_ = combined["runs"][name]["headline"]
        lines.append(f"- {name}: tokens {json.dumps(headline_['tokens'])}; tool failures by kind {json.dumps(headline_['tool_errors'])}")
    lines += ["", "## Recovery (T6)", ""]
    for name in names:
        lines.append(f"- {name}: {json.dumps(combined['runs'][name]['headline']['t6'])}")
    lines += ["", compare_markdown(summaries).replace("# Comparison", "## Per family", 1) if summaries else ""]
    return "\n".join(lines) + "\n"
