"""The numbers of an evaluation run, per system: the model use, latencies,
tool failures and recovery of every episode, from the episode records
(each holds the director's own result.json) and the judge's verdicts.

`intelligence-eval numbers RUN_DIR [--system NAME] [--json FILE] [--markdown FILE]`

A run directory of `intelligence-eval full` holds one directory per system;
one of `intelligence-eval run` holds `episodes/` itself: `--system` names its
system. Medians and p90 are over the episodes that have the value; every
table shows its denominator. The p90 is the nearest-rank value of the sorted
values.
"""

from __future__ import annotations

import statistics
from collections import Counter
from pathlib import Path

from .report import load_records

SYSTEMS = ("brain", "direct_tools", "studio_workflow")
USAGE_KEYS = ("calls", "input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def nearest_rank(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def fmt(value, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def median_p90(values: list[float], digits: int = 1) -> str:
    if not values:
        return "n/a"
    return f"{fmt(statistics.median(values), digits)} / {fmt(nearest_rank(values, 0.9), digits)} (n={len(values)})"


def run_systems(run: Path, system: str | None = None) -> dict[str, Path]:
    """The directory of each system of a run. Raises ValueError for a
    directory that holds no episodes."""
    if (run / "episodes").is_dir():
        return {system or "run": run}
    systems = {name: run / name for name in SYSTEMS if (run / name / "episodes").is_dir()}
    if not systems:
        raise ValueError(f"{run}: no episodes/ and no {', '.join(SYSTEMS)} directory with episodes/")
    return systems


def brain_result(episode: dict) -> dict | None:
    result = (episode.get("brain") or {}).get("result")
    return result if isinstance(result, dict) and result.get("outcome") else None


def meant_to_succeed(episode: dict) -> bool:
    return episode.get("expected_outcome", "success") == "success"


def infrastructure_kind(failure) -> str:
    if isinstance(failure, dict):
        return str(failure.get("kind") or failure.get("stage") or "other")
    return str(failure)


def system_numbers(episodes: list[dict]) -> dict:
    out: dict = {"episodes": len(episodes)}
    with_result = [(episode, result) for episode in episodes if (result := brain_result(episode)) is not None]
    out["with_brain_result"] = len(with_result)
    out["infrastructure"] = Counter(infrastructure_kind(episode["infrastructure_failure"]) for episode in episodes if episode.get("infrastructure_failure"))
    out["outcomes"] = Counter(result["outcome"] for _, result in with_result)
    out["reasons"] = Counter(result.get("reason", "") for _, result in with_result)
    # Judge successes of the tasks meant to succeed (manipulation and unseen),
    # episodes with an infrastructure failure excluded from the successes.
    judged = [episode for episode in episodes if isinstance(episode.get("judgement"), dict) and meant_to_succeed(episode)]
    out["judge_success"] = sum(1 for episode in judged if episode["judgement"].get("success") and not episode.get("infrastructure_failure"))
    out["judged"] = len(judged)
    out["latency"] = {
        "task wall s": [result["wall_s"] for _, result in with_result if result.get("wall_s") is not None],
        "time to first motion s": [result["time_to_first_motion_s"] for _, result in with_result if result.get("time_to_first_motion_s") is not None],
        "rounds per task": [result["rounds"] for _, result in with_result if result.get("rounds") is not None],
        "round s (model call + its cells)": [value for _, result in with_result for value in (result.get("round_seconds") or [])],
        "episode s (setup + task + judge)": [episode["timings"]["episode_s"] for episode in episodes if (episode.get("timings") or {}).get("episode_s") is not None],
    }
    director: Counter = Counter()
    vlm: Counter = Counter()
    cost = []
    per_call_s = []
    for _, result in with_result:
        model = result.get("model") or {}
        director_usage = model.get("director_usage") or {}
        vlm_usage = model.get("vlm_usage") or {}
        for key in USAGE_KEYS:
            director[key] += director_usage.get(key, 0) or 0
            vlm[key] += vlm_usage.get(key, 0) or 0
        director["seconds"] += director_usage.get("seconds", 0.0) or 0.0
        vlm["seconds"] += vlm_usage.get("seconds", 0.0) or 0.0
        if director_usage.get("calls"):
            per_call_s.append((director_usage.get("seconds", 0.0) or 0.0) / director_usage["calls"])
        if model.get("cost_usd") is not None:
            cost.append(float(model["cost_usd"]))
    out["director_usage"] = dict(director)
    out["vlm_usage"] = dict(vlm)
    out["cost"] = cost
    out["director_s_per_call"] = per_call_s
    out["models"] = Counter(
        f"{(result.get('model') or {}).get('director_model')} (effort {(result.get('model') or {}).get('director_effort')}), VLM {(result.get('model') or {}).get('vlm_model')}"
        for _, result in with_result
    )
    out["model_calls"] = [(result.get("model") or {}).get("calls") for _, result in with_result if (result.get("model") or {}).get("calls") is not None]
    failures: Counter = Counter()
    operations: Counter = Counter()
    actions = []
    for _, result in with_result:
        gateway = result.get("gateway") or {}
        failures.update(gateway.get("failures") or {})
        operations.update(gateway.get("operations") or {})
        if gateway.get("robot_actions") is not None:
            actions.append(gateway["robot_actions"])
    out["tool_failures"] = dict(failures)
    out["operations"] = dict(operations)
    out["robot_actions"] = actions
    out["cell_failures"] = [result.get("cell_failures", 0) or 0 for _, result in with_result]
    out["worker_restarts"] = [result.get("worker_restarts", 0) or 0 for _, result in with_result]
    # Recovery: a task meant to succeed that hit at least one failed cell and
    # that the judge passed. A failed robot operation without a failed cell
    # does not count; `gateway_failures` shows the task's tool failures.
    with_failed_cells = [(episode, result) for episode, result in with_result if (result.get("cell_failures") or 0) > 0 and meant_to_succeed(episode)]
    out["recovered_after_failed_cells"] = [
        {"episode": episode["episode_id"], "cell_failures": result.get("cell_failures"), "gateway_failures": dict((result.get("gateway") or {}).get("failures") or {})}
        for episode, result in with_failed_cells
        if (episode.get("judgement") or {}).get("success")
    ]
    out["after_failed_cells"] = len(with_failed_cells)
    out["disrupted"] = [
        {
            "episode": episode["episode_id"],
            "disruption": disruption.get("kind") if isinstance(disruption, dict) else disruption,
            "brain": (brain_result(episode) or {}).get("outcome"),
            "judge": (episode.get("judgement") or {}).get("success"),
        }
        for episode in episodes
        if (disruption := (episode.get("scenario") or {}).get("disruption"))
    ]
    return out


def run_numbers(run: Path, system: str | None = None) -> dict[str, dict]:
    """The numbers of each system of the run `run` (see `run_systems`)."""
    return {name: system_numbers(load_records(directory)) for name, directory in run_systems(run, system).items()}


def markdown(label: str, numbers: dict[str, dict]) -> str:
    systems = list(numbers)
    header = ["| | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]

    def row(name: str, cell) -> str:
        return f"| {name} | " + " | ".join(cell(numbers[system]) for system in systems) + " |"

    lines = [f"# Report numbers for {label}", "", "## Latency (median / p90, n)", "", *header]
    for key in numbers[systems[0]]["latency"]:
        digits = 2 if "round s" in key or "first" in key else 1
        lines.append(row(key, lambda n, key=key, digits=digits: median_p90(n["latency"][key], digits)))
    lines.append(row("Director s per model call", lambda n: median_p90(n["director_s_per_call"], 2)))
    lines += ["", "## Model usage", "", *header]
    lines.append(row("models", lambda n: "; ".join(f"{k} x{v}" for k, v in n["models"].items()) or "n/a"))
    lines.append(row("episodes with a director result", lambda n: f"{n['with_brain_result']} of {n['episodes']}"))
    for part in ("director_usage", "vlm_usage"):
        for key in (*USAGE_KEYS, "seconds"):
            lines.append(row(f"{part.split('_')[0]} {key} (total)", lambda n, part=part, key=key: fmt(n[part].get(key, 0), 0)))
    lines.append(row("model calls per task (median / p90, n)", lambda n: median_p90(n["model_calls"], 0)))
    lines.append(row("cost USD per task (median / p90, n)", lambda n: median_p90(n["cost"], 3)))
    lines.append(row("cost USD total", lambda n: fmt(sum(n["cost"]), 2)))
    lines.append(row("cost USD per judged success (tasks meant to succeed)", lambda n: fmt(sum(n["cost"]) / n["judge_success"], 3) if n["judge_success"] else "n/a"))
    lines += ["", "## Tool use and failures", "", *header]
    lines.append(row("robot actions per task (median / p90, n)", lambda n: median_p90(n["robot_actions"], 0)))
    lines.append(row("failed cells (total; tasks with one)", lambda n: f"{sum(n['cell_failures'])}; {n['after_failed_cells']}"))
    lines.append(row("worker restarts (total)", lambda n: str(sum(n["worker_restarts"]))))
    for kind in sorted({kind for system in systems for kind in numbers[system]["tool_failures"]}):
        lines.append(row(f"tool results `{kind}`", lambda n, kind=kind: str(n["tool_failures"].get(kind, 0))))
    lines += ["", "## Outcomes and recovery", ""]
    for system in systems:
        n = numbers[system]
        lines.append(
            f"- {system}: judge success {n['judge_success']} of {n['judged']} tasks meant to succeed ({n['episodes']} episodes); "
            f"director outcomes {dict(n['outcomes'])}; end reasons {dict(n['reasons'])}; infrastructure {dict(n['infrastructure'])}"
        )
        recovered = n["recovered_after_failed_cells"]
        lines.append(
            f"  - recovered (tasks meant to succeed that the judge passed after at least one failed cell): {len(recovered)} of "
            f"{n['after_failed_cells']} tasks with a failed cell: {', '.join(item['episode'] for item in recovered) or 'none'}"
        )
        if n["disrupted"]:
            lines.append("  - disrupted episodes: " + "; ".join(f"{item['episode']} ({item['disruption']}): director {item['brain']}, judge {'pass' if item['judge'] else 'fail'}" for item in n["disrupted"]))
    return "\n".join(lines) + "\n"

