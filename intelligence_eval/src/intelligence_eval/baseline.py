"""The Studio Chat workflow baseline: an episode run through the existing
workflow path instead of the robot's task director.

The path is that of a Studio Chat robot session (phase 2): the session's
model writes a workflow of the task brief (`propose_run`), and once the user
starts it the Workflow Director runs it on the robot with the robot's skills
(the `brain.*` actions of its brain backend). The platform's own eval program
for the chat (`eval` of `platform/backend/crates/studio-chat`, see "Evaluate
the model" in its README) plays that path with approval automation: a
`workflow` scenario applies a world, starts a robot session of the brief, starts
the run of the first card of a run, confirms each assumption the run waits for,
and aborts the run when it suspends.

`studio_scenario` writes one episode as such a scenario: the episode's world
document (without `catalogue`, which a scenario refuses) as `setup`, the
episode's instruction as the brief's task, robot alpha. Its `expect` holds one
`workable` check of the task objects, because the scenario format needs one
check at least; the baseline's verdict comes from this package's judges, not
from that check.

`run_studio` runs the eval program on that scenario, kills it after the
episode's time budget (then aborts each run of the episode that the director
still runs), and reads its `report.json`. The runs of the episode are those
that the director did not list before the eval program started; when that
listing failed, they are unknown and no run is aborted. `studio_result` turns that report into a result of the
same shape as a task director's result, so that `report` summarizes both. A
session with a workflow that calls the robot's task director, which the
robots' endpoint also serves, is an infrastructure failure: that run is the
system under test, not the baseline.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .mcp import McpClient, McpToolError
from .reach import required_places
from .tasks import Scenario

WORKFLOW_ENDPOINT = "http://127.0.0.1:8904/workflow_controls/v1/mcp"
# The baseline is Studio Chat's own path, workflows of item steps. A robot
# session gives each item stage of a robot with a task director to the
# director, so the baseline runs on a launch of its own, where the robot has
# the router brain alone.
BASELINE_LAUNCH = "peppy stack launch simulation_mcp --join openarm_sim:alpha --with alpha.vlm_router_brain"
SECRETS_FILE = Path.home() / ".config" / "peppy" / "anthropic.env"
# Text that marks a failure of the robot brain's model provider (its quota),
# not of the baseline.
QUOTA_PATTERNS = (re.compile(r"RESOURCE_EXHAUSTED"), re.compile(r"\b429\b"), re.compile(r"quota", re.IGNORECASE))
# How a run of the Workflow Director ended, as the task director names a task's outcome.
ENDING_OUTCOME = {
    "completed": "success",
    "degraded": "success",
    "refused": "infeasible",
    "failed": "failed",
    "aborted": "failed",
    "halted": "failed",
    "interrupted": "failed",
}
KILL_WAIT_S = 20.0
ENDED_STATES = ("completed", "degraded", "failed", "refused", "aborted", "halted", "interrupted")


@dataclass
class StudioConfig:
    """Where the eval program and its configuration are."""

    eval_bin: Path
    config: Path
    secrets_file: Path = SECRETS_FILE
    workflow_endpoint: str = WORKFLOW_ENDPOINT
    extra_env: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return {"eval_bin": str(self.eval_bin), "config": str(self.config), "workflow_endpoint": self.workflow_endpoint}


def setup_world(world_text: str) -> dict:
    """The episode's world document as a scenario's `setup`: no `catalogue`."""
    document = json.loads(world_text)
    document.pop("catalogue", None)
    return document


def director_refusal(listing: dict, robot: str) -> str | None:
    """Why the baseline cannot run on `robot`, as `robot.list` (`listing`)
    gives it: the robot has a task director; None when it has none."""
    for entry in listing.get("robots") or []:
        if entry.get("robot") == robot and any(str(tool).startswith("task_director.") for tool in entry.get("tools") or []):
            return (
                f"robot {robot} has a task director, to which a Studio Chat robot session gives each item stage: "
                f"run the baseline on a launch of its own where {robot} has the router brain alone, `{BASELINE_LAUNCH}`"
            )
    return None


def studio_scenario(scenario: Scenario, world_text: str, scenario_id: str, robot: str = "alpha") -> dict:
    names = [placement.name for placement in scenario.placements]
    named = list(scenario.check.get("task_objects") or []) + required_places(scenario.check)
    objects = [name for name in dict.fromkeys(named) if name in names] or names[:1]
    return {
        "id": scenario_id,
        "message": scenario.instruction,
        "kind": "workflow",
        "robots": [robot],
        "setup": setup_world(world_text),
        "expect": {"ending": "completed", "checks": [{"workable": {"robot": robot, "objects": objects}}]},
    }


def scenario_id_of(episode_id: str) -> str:
    """A scenario id the eval program takes: lower case, digits and underscores."""
    return "ie_" + re.sub(r"[^a-z0-9]+", "_", episode_id.lower()).strip("_")


def read_secrets(path: Path) -> dict:
    """`export NAME=value` lines of a secrets file; the values are never logged."""
    values = {}
    if not path.exists():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").strip()
        if "=" in line:
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip().strip("'\"")
    return values


async def list_runs(endpoint: str) -> list[dict] | None:
    """The director's runs (`workflow.runs`); None when it does not answer."""
    async with McpClient(endpoint, timeout_s=30.0) as client:
        try:
            listing = await client.run_tool("workflow.runs", {}, deadline_s=30.0)
        except McpToolError:
            return None
    return list(listing.get("runs") or [])


def open_runs(runs: list[dict]) -> list[dict]:
    """The runs that have not ended (started or suspended)."""
    return [run for run in runs if str(run.get("state") or "") not in ENDED_STATES]


async def abort_own_runs(endpoint: str, before: set[str]) -> list[dict] | None:
    """Abort each run of the director that has not ended and that the
    episode started (not in `before`, the run ids listed before the eval
    program started); other clients' runs are never touched. None, and
    nothing aborted, when the director does not list its runs."""
    runs = await list_runs(endpoint)
    if runs is None:
        return None
    answers = []
    async with McpClient(endpoint, timeout_s=30.0) as client:
        for run in open_runs(runs):
            run_id = str(run.get("run") or "")
            if not run_id or run_id in before:
                continue
            try:
                answers.append({"run": run_id, "answer": await client.run_tool("workflow.abort", {"run": run_id}, deadline_s=60.0)})
            except McpToolError as error:
                answers.append({"run": run_id, "error": f"{type(error).__name__}: {error}"})
    return answers


async def run_studio(studio: StudioConfig, scenario: dict, work_dir: Path, timeout_s: float) -> dict:
    """Run the eval program on one scenario; the run's record."""
    work_dir.mkdir(parents=True, exist_ok=True)
    scenarios_path = work_dir / "scenarios.json5"
    scenarios_path.write_text(json.dumps([scenario], indent=1))
    out = work_dir / "report"
    if out.exists():
        shutil.rmtree(out)
    log_path = work_dir / "eval.log"
    env = {**os.environ, **{key: value for key, value in read_secrets(studio.secrets_file).items() if key.startswith("STUDIO_CHAT_")}, **studio.extra_env}
    command = [str(studio.eval_bin), "--config", str(studio.config), "--scenarios", str(scenarios_path), "--only", scenario["id"], "--runs", "1", "--out", str(out)]
    record: dict = {"command": command[1:], "log": str(log_path), "report_dir": str(out), "timed_out": False}
    runs_before = await list_runs(studio.workflow_endpoint)
    before = None if runs_before is None else {str(run.get("run")) for run in runs_before}
    # A run of another client that holds the setup claim makes every apply
    # of the eval program fail (`claimed`): an infrastructure failure. None:
    # the runs before the episode are unknown.
    record["foreign_open_runs"] = None if runs_before is None else [{key: run.get(key) for key in ("run", "workflow", "state", "started_by")} for run in open_runs(runs_before)]
    started = time.monotonic()
    with log_path.open("w") as log:
        process = await asyncio.create_subprocess_exec(*command, stdout=log, stderr=asyncio.subprocess.STDOUT, env=env, start_new_session=True)
        try:
            record["exit_code"] = await asyncio.wait_for(process.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            record["timed_out"] = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), timeout=KILL_WAIT_S)
            except asyncio.TimeoutError:
                os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            record["exit_code"] = process.returncode
            # Without the runs from before the episode, no run is known to be its own.
            record["aborted_runs"] = None if before is None else await abort_own_runs(studio.workflow_endpoint, before)
            if record["aborted_runs"] is None:
                record["abort_skipped"] = "workflow.runs did not answer, so the runs of the episode are unknown"
    record["wall_s"] = round(time.monotonic() - started, 2)
    report_path = out / "report.json"
    record["report"] = json.loads(report_path.read_text()) if report_path.exists() else None
    record["conversation"] = read_conversations(out)
    return record


def _walk(value: Any):
    """Every dict inside a JSON value."""
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def quota_failures(text: str) -> list[str]:
    """The lines of `text` that show the robot brain's provider refusing for quota."""
    return [line.strip()[:300] for line in text.splitlines() if QUOTA_PATTERNS[0].search(line) or (QUOTA_PATTERNS[1].search(line) and QUOTA_PATTERNS[2].search(line))]


def _first_run(report: dict) -> dict | None:
    for scenario in report.get("scenarios") or []:
        for run in scenario.get("runs") or []:
            return run
    for run in report.get("runs") or []:
        return run
    return None


WORKFLOW_TEXT_CHARS = 20000


def read_conversations(report_dir: Path) -> dict:
    """What the eval program saved of the conversation next to its report
    (`conversations/<id>.json`, and `conversations/<id>/workflows/*.json5`):
    every `run_end` event of its turns, and the text of each workflow the
    session wrote."""
    directory = Path(report_dir) / "conversations"
    found: dict = {"run_ends": [], "workflows": {}, "files": []}
    if not directory.is_dir():
        return found
    for path in sorted(directory.glob("*.json")):
        found["files"].append(path.name)
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            found.setdefault("errors", []).append(f"{path.name}: {error}")
            continue
        for item in _walk(record):
            if item.get("type") != "run_end":
                continue
            result = item.get("result") if isinstance(item.get("result"), dict) else {}
            found["run_ends"].append(
                {
                    "run": item.get("run"),
                    "workflow": item.get("workflow"),
                    "revision": item.get("revision"),
                    "state": item.get("state"),
                    "ending": result.get("ending"),
                    "failed": result.get("failed"),
                    "refusal": result.get("refusal"),
                    "incidents": [{key: incident.get(key) for key in ("step", "lane", "failure_kind", "message")} for incident in result.get("incidents") or [] if isinstance(incident, dict)],
                    "reason": item.get("reason"),
                }
            )
    for path in sorted(directory.glob("*/workflows/*.json5")):
        found["workflows"][str(path.relative_to(directory))] = path.read_text(errors="replace")[:WORKFLOW_TEXT_CHARS]
    return found


def first_run_end(conversation: dict | None) -> dict | None:
    """How the first run of the session (run 0) stands at its last
    `run_end` event, as the eval program's own `first_run_result` reads it."""
    ends = [end for end in (conversation or {}).get("run_ends") or [] if end.get("run") == 0]
    return ends[-1] if ends else None


def summarize_run(report: dict | None, conversation: dict | None = None) -> dict:
    """What the baseline record keeps of the eval program's report and saved
    conversation: the workflows the session wrote, how its first run ended,
    the model counters and the eval program's own scores."""
    summary: dict = {}
    if report:
        run = _first_run(report) or {}
        header = report.get("header") if isinstance(report.get("header"), dict) else report
        summary.update(model=header.get("model"), reasoning_effort=header.get("reasoning_effort"), chat_commit=header.get("chat_commit"))
        summary["counters"] = run.get("counters")
        summary["scores"] = run.get("scores")
        summary["early_end"] = run.get("early_end")
        judgement = run.get("judgement") if isinstance(run.get("judgement"), dict) else {}
        outcome = judgement.get("outcome") if isinstance(judgement.get("outcome"), dict) else None
        # The judge's calls stay in the report directory.
        summary["studio_judgement"] = {key: value for key, value in outcome.items() if key not in ("calls", "belt_module_assets")} if outcome else None
    end = first_run_end(conversation)
    summary["first_run"] = end
    summary["run_ending"] = end.get("ending") if end and end.get("state") == "ended" else None
    summary["run_state"] = end.get("state") if end else None
    summary["workflows"] = (conversation or {}).get("workflows") or {}
    summary["runs_seen"] = len((conversation or {}).get("run_ends") or [])
    return summary


def _reason(summary: dict) -> str:
    end = summary.get("first_run")
    if summary.get("run_ending"):
        text = f"the session's first run ended {summary['run_ending']}"
        failed = (end or {}).get("failed") or (end or {}).get("refusal")
        return f"{text}: {json.dumps(failed)[:300]}" if failed else text
    if end:
        return f"the session's first run stands {end.get('state')}" + (f": {end.get('reason')}" if end.get("reason") else "")
    return "the session started no run"


def studio_result(record: dict, model_name: str | None = None) -> tuple[dict, dict | None]:
    """A result of the shape of a task director's result, and the
    infrastructure failure (None when the baseline itself ran)."""
    report = record.get("report")
    summary = summarize_run(report, record.get("conversation"))
    log_text = Path(record["log"]).read_text(errors="replace") if record.get("log") and Path(record["log"]).exists() else ""
    report_text = json.dumps(report) if report else ""
    # The robot brain's 429 shows in the incidents of the run (the saved
    # conversation), not in the eval program's log.
    incidents = [incident.get("message") or "" for end in (record.get("conversation") or {}).get("run_ends") or [] for incident in end.get("incidents") or []]
    quota = quota_failures(log_text) + quota_failures(report_text) + quota_failures("\n".join(incidents))
    ending = summary.get("run_ending")
    counters = summary.get("counters") or {}
    calls = counters.get("model_rounds") if isinstance(counters, dict) else None
    result = {
        "outcome": ENDING_OUTCOME.get(ending or "", "failed"),
        "reason": _reason(summary),
        "wall_s": record.get("wall_s"),
        "time_to_first_motion_s": None,
        "model": {
            "calls": calls,
            "cost_usd": None,
            "director_model": summary.get("model") or model_name,
            "served_model": summary.get("model") or model_name,
            "director_usage": {"prompt_tokens": counters.get("prompt_tokens"), "completion_tokens": counters.get("completion_tokens")} if isinstance(counters, dict) else {},
            "counters": counters,
        },
        "gateway": {},
        "workflow_ending": ending,
        "studio": {key: summary.get(key) for key in ("run_state", "first_run", "runs_seen", "scores", "early_end", "studio_judgement", "reasoning_effort", "chat_commit")},
    }
    infra = None
    claimed = [line.strip()[:300] for line in log_text.splitlines() if "(claimed)" in line or "holds the setup claim" in line]
    # The robots' endpoint also serves the robot's task director: a workflow
    # that calls it runs the system under test, not the baseline.
    director = sorted(name for name, text in (summary.get("workflows") or {}).items() if "task_director" in text)
    if director:
        infra = {"stage": "baseline_called_task_director", "message": "a workflow of the session calls the robot's task director", "workflows": director}
    elif claimed and summary.get("run_ending") is None:
        infra = {"stage": "setup_claimed", "message": "another client's workflow run holds the simulation's setup claim", "lines": claimed[:5], "foreign_open_runs": record.get("foreign_open_runs")}
    elif quota:
        infra = {"stage": "robot_brain_quota", "message": "the robot brain's model provider refused for quota (429 RESOURCE_EXHAUSTED)", "lines": quota[:10]}
    elif record.get("timed_out"):
        infra = None
    elif report is None or _first_run(report) is None:
        infra = {"stage": "studio_eval", "message": f"the eval program exited {record.get('exit_code')} with no run in its report", "log_tail": log_text[-3000:]}
    return result, infra
