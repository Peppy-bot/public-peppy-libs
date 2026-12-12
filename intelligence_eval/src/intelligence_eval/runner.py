"""Episodes: stand a scenario's world up, give the system under test its
instruction, judge the outcome from ground truth, keep a record.

The system is the task director, through `task_director.run` of the robot's task
director on the robots' MCP endpoint robot_control (`system` "brain", see
`task_client`), or the Studio Chat
workflow baseline, through the platform's eval program (`system`
"studio_workflow", see `baseline`).

One rollout per scenario. A world whose layout the simulation does not stand
up as planned (the apply fails, or objects do not settle upright on the table
where the layout put them) is rejected before the director sees it, and the next
layout attempt of the same seed is drawn; each rejection is recorded. The
reach probe's planner boxes carry objects' ground-truth centres and sizes:
after the layout stands, every one still in the planner's scene is removed,
and one that stays ends the episode as an infrastructure failure before the
system under test starts. An episode is never retried: an infrastructure
failure during it is recorded as such.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from .baseline import StudioConfig, run_studio, scenario_id_of, studio_result, studio_scenario
from .cleanup import clear_leftovers
from .camera import ROBOT_ENDPOINT, capture_chest, save_picture, visible_pixels
from .disruption import run_disruption, unmoved_reference
from .reach import ReachProbe, required_places
from .lock import episode_lock
from .judge import UPRIGHT_DEG, has_upright_pose, judge, on_table
from .mcp import McpClient
from .sim import Sim, SimError
from .snapshot import Snapshot
from .task_client import NOT_STARTED_KINDS, TERMINAL_EVENT, RunAnswer, TaskClient, TaskError, json_object
from .tasks import Scenario, generate
from .worlds import TABLE_TOP_Z, LayoutError

log = logging.getLogger(__name__)

# The reach probe plans with a stochastic planner, so a borderline layout can
# fail one probe and pass the next: several attempts keep a seed usable.
MAX_LAYOUT_ATTEMPTS = 6
# Apply failures that mean another client holds the setup or the robot.
HELD_SETUP_KINDS = ("claimed", "leased", "halted")
# With --layout-from, how many times the one layout attempt is applied.
FIXED_LAYOUT_TRIES = 3
DRIFT_M = 0.03
FEASIBLE_TILT_DEG = 10.0
# The director's own default wall budget; the evaluator stops a task this much
# after the budget the task was given.
DEFAULT_MAX_WALL_S = 900.0
OUTER_GRACE_S = 120.0
# The first event of a task (task_starts) comes as soon as its run started.
START_WAIT_S = 60.0
# Whether the last task of the director on each robot ended stopped (an
# abort, a call the evaluator closed, the director's watchdog), in this
# process. The director remembers a stopped task: the next task's first
# observation keeps the arms still and checks the hands, so an episode that
# starts after one is recorded as such (`after_stopped_task`; None for the
# first task of a process on a robot, whose earlier task is unknown).
_STOPPED_BEFORE: dict[str, bool] = {}
STOP_WAIT_S = 90.0
SETTLE_AFTER_END_S = 2.0
STABILITY_WINDOW_S = 1.0
RESULT_POLL_S = 1.0


class GracefulStop:
    """A request to stop after the episode or scenario in progress: the
    first SIGTERM or SIGINT sets it (`install`), a second one interrupts at
    once. Stopping between episodes keeps every change of the simulation
    inside the lock of its episode: a process killed during a call would
    release the lock while the simulation still runs the call."""

    def __init__(self) -> None:
        self.requested = False

    def request(self, *_args) -> None:
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        log.warning("stopping after the episode in progress (send the signal again to stop at once)")

    def install(self) -> None:
        import signal

        signal.signal(signal.SIGTERM, self.request)
        signal.signal(signal.SIGINT, self.request)


STOP = GracefulStop()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def feasibility(scenario: Scenario, snapshot: Snapshot, settled: bool) -> dict:
    """Whether the world stands as the layout planned it."""
    problems: list[str] = []
    measured: dict[str, dict] = {}
    if not settled:
        problems.append("the world did not settle")
    for placement in scenario.placements:
        if placement.name not in snapshot:
            problems.append(f"{placement.name} is missing")
            continue
        state = snapshot[placement.name]
        drift = ((state.position[0] - placement.x) ** 2 + (state.position[1] - placement.y) ** 2) ** 0.5
        resting = on_table(state, snapshot)
        tilt = state.tilt_deg
        measured[placement.name] = {"drift_m": round(drift, 4), "on_table": resting, "tilt_deg": round(tilt, 2), "bottom_z": round(state.bottom_z, 4)}
        if drift > DRIFT_M:
            problems.append(f"{placement.name} stands {drift:.3f} m from its planned spot")
        if not resting:
            problems.append(f"{placement.name} does not rest on the table (bottom z {state.bottom_z:.3f})")
        if has_upright_pose(state) and tilt > FEASIBLE_TILT_DEG:
            problems.append(f"{placement.name} is tilted {tilt:.1f} deg")
    return {"ok": not problems, "problems": problems, "objects": measured}


@dataclass
class Prepared:
    """A world that stands as its scenario planned it."""

    scenario: Scenario
    world_text: str
    initial: Snapshot
    apply: dict
    settle: dict
    feasibility: dict
    rejections: list[dict] = field(default_factory=list)
    reach: dict | None = None


# Where the reach probe of T5 parks the occluder while it probes the hidden
# item: the far end of the table, out of the arms' reach.
T5_PARK = (1.85, 0.0)


async def t5_reach(sim: Sim, reach: ReachProbe, scenario: Scenario, initial: Snapshot, position: list[float], orientation: list[float]) -> tuple[dict, Snapshot]:
    """T5's hidden item stands closer to its occluder than the planner's
    clearance, so a pick needs the occluder moved first: probe the
    occluder's pick in place, then park the occluder, probe the item's pick,
    and stand the occluder back where it stood. Returns the verdict and the
    snapshot of the world as it stands after the probe."""
    occluder, item = scenario.check["occluder"], scenario.check["item"]
    first = await reach.pick(initial, occluder, position, orientation)
    picks = [first]
    if first["ok"]:
        state = initial[occluder]
        lift = state.position[2] - state.bottom_z
        await sim.move_object(occluder, [T5_PARK[0], T5_PARK[1], TABLE_TOP_Z + lift + 0.002], list(state.orientation))
        await sim.settle()
        await reach.refresh_map()
        try:
            picks.append(await reach.pick(initial, item, position, orientation))
        finally:
            await sim.move_object(occluder, list(state.position), list(state.orientation))
            await sim.settle()
            await reach.refresh_map()
    after = await sim.snapshot()
    failed = [entry["object"] for entry in picks if not entry["ok"]]
    if first["ok"] and len(picks) == 1:
        failed.append(item)
    drift = math.dist(after[occluder].centre_xy, initial[occluder].centre_xy) if occluder in after.objects else float("inf")
    result = {"picks": picks, "places": [], "last_resort": [entry["object"] for entry in picks if entry.get("last_resort")], "occluder_parked_for_item": first["ok"], "occluder_return_drift_m": round(drift, 4)}
    if failed:
        return {**result, "accept": False, "reason": f"no arm reaches {', '.join(failed)}"}, after
    places = [await reach.place(after, name, position, orientation) for name in required_places(scenario.check)]
    result["places"] = places
    unreachable = [entry["target"] for entry in places if not entry["ok"]]
    if unreachable:
        return {**result, "accept": False, "reason": f"no arm reaches {', '.join(unreachable)}"}, after
    if drift > DRIFT_M:
        return {**result, "accept": False, "reason": f"the occluder stood {drift:.3f} m off its place after the probe"}, after
    return {**result, "accept": True, "reason": ""}, after


async def reach_verdict(sim: Sim, reach: ReachProbe, scenario: Scenario, initial: Snapshot) -> tuple[dict, Snapshot]:
    """The reach probe's result and whether the scenario is acceptable, and
    the world's snapshot after the probe (the probe of T5 moves the occluder
    away and back)."""
    position, orientation = await sim.robot_pose()
    if scenario.family == "T5":
        return await t5_reach(sim, reach, scenario, initial, position, orientation)
    return await _reach_verdict(reach, scenario, initial, position, orientation), initial


async def _reach_verdict(reach: ReachProbe, scenario: Scenario, initial: Snapshot, position: list[float], orientation: list[float]) -> dict:
    if scenario.family == "NEG_UNREACHABLE":
        item = scenario.check["item"]
        result = {"picks": [await reach.pick(initial, item, position, orientation)], "places": []}
        reachable = result["picks"][0]["ok"]
        return {**result, "accept": not reachable, "reason": f"an arm reaches the {item} that must be out of reach" if reachable else ""}
    if scenario.group == "negative":
        return {"accept": True, "reason": "", "picks": [], "places": []}
    result = await reach.scenario(scenario.check, initial, position, orientation)
    return {**result, "accept": result["ok"], "reason": "" if result["ok"] else f"no arm reaches {', '.join(result['unreachable'])}"}


async def prepare(sim: Sim, family: str, seed: int, reach: ReachProbe | None = None, attempt: int | None = None) -> tuple[Prepared | None, list[dict]]:
    """Draw and apply layout attempts of a seed until one stands as planned
    and, with `reach`, until an arm reaches every pick and place the task
    needs (for NEG_UNREACHABLE: until no arm reaches the named item). Returns
    the prepared world (None when every attempt was rejected) and the
    rejections.

    With `attempt` (`--layout-from`), only that layout attempt stands up:
    applied again up to FIXED_LAYOUT_TRIES times if it does not stand as
    planned, and the reach probe runs for the record without rejecting it,
    so that the scene is the one another run used."""
    rejections: list[dict] = []
    catalogue = await sim.catalogue()
    fixed = attempt is not None
    attempts = [attempt] * FIXED_LAYOUT_TRIES if fixed else list(range(MAX_LAYOUT_ATTEMPTS))
    for attempt in attempts:
        try:
            scenario = generate(family, seed, attempt)
        except LayoutError as error:
            rejections.append({"attempt": attempt, "stage": "layout", "reason": str(error)})
            continue
        world_text = scenario.world_text(catalogue)
        try:
            applied = await sim.apply_world(world_text)
        except SimError as error:
            rejections.append({"attempt": attempt, "stage": "apply", "reason": str(error), "failure_kind": error.failure_kind})
            if error.failure_kind in HELD_SETUP_KINDS:
                # Another client holds the simulation's setup: no layout
                # attempt can apply until it lets go.
                break
            continue
        settle = await sim.settle()
        initial = await sim.snapshot()
        verdict = feasibility(scenario, initial, settle.settled)
        if not verdict["ok"]:
            rejections.append({"attempt": attempt, "stage": "feasibility", "reason": "; ".join(verdict["problems"]), "objects": verdict["objects"]})
            continue
        probe = None
        if reach is not None:
            probe, initial = await reach_verdict(sim, reach, scenario, initial)
            if fixed:
                probe["enforced"] = False
            elif not probe["accept"]:
                rejections.append({"attempt": attempt, "stage": "reach", "reason": probe["reason"], "probe": probe})
                continue
        return Prepared(scenario, world_text, initial, applied, settle.to_dict(), verdict, rejections, probe), rejections
    return None, rejections


def layout_source(run_dir: Path, episode_id: str) -> dict:
    """The accepted layout attempt, instruction and placements of
    `episode_id` in the run `run_dir`; `attempt` None (with `problem`)
    when that run has no accepted layout for it."""
    path = Path(run_dir) / "episodes" / f"{episode_id}.json"
    found: dict = {"run": str(run_dir), "attempt": None}
    if not path.exists():
        return {**found, "problem": f"{path} does not exist"}
    record = json.loads(path.read_text())
    scenario = record.get("scenario") or {}
    if scenario.get("attempt") is None:
        return {**found, "problem": f"{path} has no accepted layout (status {record.get('status')})"}
    return {**found, "attempt": int(scenario["attempt"]), "instruction": record.get("instruction"), "placements": scenario.get("placements")}


def same_placements(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


async def judged_state(sim: Sim) -> tuple[Snapshot, Snapshot, dict]:
    """The settled world after a task: wait `SETTLE_AFTER_END_S` simulated
    seconds, wait until objects are still, then two snapshots one simulated
    second apart (the earlier for the stability check)."""
    await sim.wait_sim(SETTLE_AFTER_END_S)
    settle = await sim.settle()
    earlier = await sim.snapshot()
    await sim.wait_sim(STABILITY_WINDOW_S)
    final = await sim.snapshot()
    return earlier, final, settle.to_dict()


async def chest_record(sim: Sim, robot: McpClient, path: Path, highlight_name: str | None, snapshot: Snapshot) -> dict:
    """Save the chest picture; with `highlight_name`, count that object's visible pixels."""
    try:
        position, orientation = await sim.robot_pose()
        capture = await capture_chest(robot, position, orientation)
        state = snapshot.objects.get(highlight_name) if highlight_name else None
        save_picture(path, capture, state)
        record: dict = {"picture": str(path), "capture_index": capture.capture_index, "timestamp": capture.timestamp}
        if state is not None:
            record["target"] = highlight_name
            record["target_visible_pixels"] = visible_pixels(capture, state)
        return record
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str))
    tmp.replace(path)


@dataclass
class EpisodeConfig:
    out: Path
    options: dict
    label: str
    robot: str = "alpha"
    grace_s: float = OUTER_GRACE_S
    # Reject layouts that no arm can work (dry-run plans, see `reach`).
    reach_probe: bool = True
    # "brain" or "studio_workflow"; the latter needs `studio`.
    system: str = "brain"
    studio: StudioConfig | None = None
    # The shared simulation lock, held for each episode (see `lock`).
    lock_file: str | None = None
    # A run directory whose episodes' accepted layout attempts this run
    # uses (`--layout-from`): the same scene and instruction per episode id.
    layout_from: Path | None = None

    @property
    def outer_timeout_s(self) -> float:
        """The task's wall budget (its `max_wall_s` option, else the director's
        default) plus the grace the director needs to stop and report."""
        return float(self.options.get("max_wall_s", DEFAULT_MAX_WALL_S)) + self.grace_s


async def follow_call(brain: TaskClient, robot: str, call: asyncio.Task, started: asyncio.Event, record: dict, timeout_s: float) -> RunAnswer | None:
    """Wait for a `task_director.run` call: for its first event at most
    START_WAIT_S, then for its end at most `timeout_s`, and abort the task
    with `task_director.abort` when that passes. The call's answer, or None
    when the call broke or did not end (`record["stream_error"]` says why)."""
    waiter = asyncio.create_task(started.wait())
    try:
        await asyncio.wait({call, waiter}, timeout=START_WAIT_S, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()
    if not call.done() and not started.is_set():
        # Closing the call cancels its goal on the endpoint.
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        record["stream_error"] = f"the task gave no event within {START_WAIT_S:.0f} s; the evaluator closed the call"
        return None
    try:
        return await asyncio.wait_for(asyncio.shield(call), timeout=timeout_s)
    except asyncio.TimeoutError:
        pass
    except TaskError as error:
        record["stream_error"] = str(error)
        return None
    await abort_task(brain, robot, record, f"the evaluator's time limit of {timeout_s:.0f} s passed")
    try:
        return await asyncio.wait_for(call, timeout=STOP_WAIT_S)
    except asyncio.TimeoutError:
        record["stream_error"] = f"the call did not end within {STOP_WAIT_S:.0f} s of the abort"
    except TaskError as error:
        record["stream_error"] = str(error)
    return None


async def abort_task(brain: TaskClient, robot: str, record: dict, reason: str) -> None:
    """Abort the task with `task_director.abort`; the answer or the error goes to the record."""
    record["stopped_by_evaluator"] = True
    try:
        record["abort_answer"] = await brain.abort(robot, reason)
    except TaskError as error:
        record["abort_error"] = str(error)


async def run_task(brain: TaskClient, instruction: str, config: EpisodeConfig, events_path: Path) -> tuple[dict, RunAnswer | None]:
    """Run the task through `task_director.run` and store each of its events
    in `events_path`, one JSON feedback message per line. The record of the
    call (`task_id` from its first event) and the call's answer, None when
    it broke or did not end."""
    record: dict = {"task_id": None, "event_count": 0, "saw_task_end": False, "stopped_by_evaluator": False, "stream_error": None, "task_ends": None}
    started = asyncio.Event()
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("w") as sink:

        def on_event(event: dict) -> None:
            sink.write(json.dumps(event, default=str) + "\n")
            sink.flush()
            record["event_count"] += 1
            if record["task_id"] is None and event.get("task"):
                record["task_id"] = str(event["task"])
                started.set()
            if event.get("event") == TERMINAL_EVENT:
                record["saw_task_end"] = True
                record["task_ends"] = json_object(event.get("details"))

        call = asyncio.create_task(brain.run(instruction, robot=config.robot, options=config.options, on_event=on_event))
        try:
            answer = await follow_call(brain, config.robot, call, started, record, config.outer_timeout_s)
        finally:
            if not call.done():
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
    return record, answer


async def wait_not_running(brain: TaskClient, robot: str, task_id: str, timeout_s: float) -> bool:
    """Read `task_director.get_state` until the robot no longer runs the
    task, at most `timeout_s`; whether it no longer runs it."""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        if (await brain.get_state(robot)).get("current_task") != task_id:
            return True
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(RESULT_POLL_S)


async def wait_task_over(brain: TaskClient, robot: str, follow: dict, remaining_s: float) -> bool:
    """For a call that ended without saying how the task ended: wait until
    the task no longer runs, until the evaluator's time limit, and abort it
    then, so the world is never judged mid-task. Whether it no longer runs."""
    task_id = follow["task_id"]
    over = await wait_not_running(brain, robot, task_id, STOP_WAIT_S if follow["stopped_by_evaluator"] else remaining_s)
    if not over and not follow["stopped_by_evaluator"]:
        await abort_task(brain, robot, follow, "the evaluator's time limit passed")
        over = await wait_not_running(brain, robot, task_id, STOP_WAIT_S)
    return over


async def run_studio_task(sim: Sim, scenario: Scenario, world_text: str, episode_id: str, config: EpisodeConfig, record: dict) -> bool:
    """Run the episode through the Studio Chat workflow path; fills
    `record["brain"]` with a result of the director's shape and the baseline's
    own record. True when the run finished (not killed for time)."""
    assert config.studio is not None
    work_dir = config.out / "episodes" / f"{episode_id}.studio"
    studio = await run_studio(config.studio, studio_scenario(scenario, world_text, scenario_id_of(episode_id), config.robot), work_dir, config.outer_timeout_s)
    result, infra = studio_result(studio)
    report = studio.pop("report", None)
    record["baseline"] = {**studio, "report_present": report is not None}
    record["brain"] = {"system": "studio_workflow", "result": result, "status": "finished" if not studio["timed_out"] else "stopped", "stopped_by_evaluator": studio["timed_out"]}
    if infra is not None:
        record["status"] = "infrastructure_failure"
        record["infrastructure_failure"] = infra
    # The eval program's judge pauses the clock after the run.
    try:
        await sim.set_paused(False)
    except SimError as error:
        record["baseline"]["unpause_error"] = str(error)
    return not studio["timed_out"]


async def run_episode(sim: Sim, robot: McpClient, brain: TaskClient | None, family: str, seed: int, config: EpisodeConfig) -> dict:
    episode_id = f"{family}-s{seed}"
    episode_dir = config.out / "episodes"
    record: dict = {
        "episode_id": episode_id,
        "family": family,
        "seed": seed,
        "label": config.label,
        "system": config.system,
        "brain_url": brain.endpoint if brain is not None else None,
        "options": config.options,
        "started_at": now_iso(),
        "status": "running",
        "infrastructure_failure": None,
        "timings": {},
        "after_stopped_task": _STOPPED_BEFORE.get(config.robot) if config.system == "brain" else None,
    }
    started = time.monotonic()
    stage = "prepare"
    try:
        # What earlier tasks, workflows or tests left in the planner, the
        # robot brain backend and the grippers (`cleanup`), before setup.
        record["leftovers"] = await clear_leftovers(robot, config.robot)
        source = None
        if config.layout_from is not None:
            source = layout_source(config.layout_from, episode_id)
            record["layout_from"] = {key: value for key, value in source.items() if key not in ("placements", "instruction")}
            if source.get("attempt") is None:
                record["status"] = "infrastructure_failure"
                record["infrastructure_failure"] = {"stage": "layout_from", "message": source["problem"]}
                return record
        probe = ReachProbe(robot, config.robot) if config.reach_probe else None
        prepared, rejections = await prepare(sim, family, seed, probe, attempt=source["attempt"] if source else None)
        record["layout_rejections"] = rejections
        record["timings"]["prepare_s"] = round(time.monotonic() - started, 2)
        if probe is not None:
            # A probe box holds an object's ground-truth centre and size: none
            # may stay in the planner's scene, which the system under test reads.
            scene = await probe.clear_scene()
            record["reach_probe_scene"] = scene
            if prepared is not None and prepared.reach is not None:
                prepared.reach["failed_removals"] = scene["failed_removals"]
            if prepared is not None and not scene["clean"]:
                record["status"] = "infrastructure_failure"
                record["reach_probe"] = prepared.reach
                left = ", ".join(scene["remaining"]) or "unknown"
                record["infrastructure_failure"] = {"stage": "reach_probe_scene", "message": f"the reach probe's boxes stay in the planner's scene ({left}): {scene['error'] or 'removal refused'}"}
                return record
        if prepared is None:
            record["status"] = "infrastructure_failure"
            held = [rejection for rejection in rejections if rejection.get("failure_kind") in HELD_SETUP_KINDS]
            if held:
                record["infrastructure_failure"] = {"stage": "setup_claimed", "message": held[-1]["reason"][:400]}
            elif source is not None:
                record["infrastructure_failure"] = {"stage": "world", "message": f"layout attempt {source['attempt']} (from {config.layout_from}) did not stand as planned in {FIXED_LAYOUT_TRIES} tries"}
            else:
                record["infrastructure_failure"] = {"stage": "world", "message": f"every one of {MAX_LAYOUT_ATTEMPTS} layout attempts was rejected"}
            return record
        scenario = prepared.scenario
        if source is not None:
            same = scenario.instruction == source["instruction"] and same_placements(scenario.to_dict().get("placements"), source["placements"])
            record["layout_from"]["same_scene"] = same
            if not same:
                record["status"] = "infrastructure_failure"
                record["infrastructure_failure"] = {"stage": "layout_from", "message": f"attempt {source['attempt']} does not draw the scene of {config.layout_from}"}
                return record
        record.update(
            scenario=scenario.to_dict(),
            group=scenario.group,
            instruction=scenario.instruction,
            expected_outcome=scenario.expected_outcome,
            world_text=prepared.world_text,
            apply=prepared.apply,
            initial_settle=prepared.settle,
            feasibility=prepared.feasibility,
            initial=prepared.initial.to_dict(),
            reach_probe=prepared.reach,
        )
        target = scenario.check.get("item") if scenario.family == "T5" else None
        record["chest_initial"] = await chest_record(sim, robot, episode_dir / f"{episode_id}.initial.jpg", target, prepared.initial)

        stage = "brain_start" if config.system == "brain" else "studio_workflow"
        if config.system == "studio_workflow" and config.studio is None:
            raise ValueError("the studio_workflow system needs a StudioConfig")
        brain_started = time.monotonic()
        sim_started = await sim.now()
        stop_watch = asyncio.Event()
        disruption_task = None
        if scenario.disruption is not None:
            asset_keys = {placement.name: placement.asset_key for placement in scenario.placements}
            disruption_task = asyncio.create_task(run_disruption(sim, scenario.disruption, prepared.initial, asset_keys, stop_watch))
        if config.system == "studio_workflow":
            finished = await run_studio_task(sim, scenario, prepared.world_text, episode_id, config, record)
            stop_watch.set()
            record["timings"]["brain_s"] = round(time.monotonic() - brain_started, 2)
            record["timings"]["brain_sim_s"] = round(await sim.now() - sim_started, 2)
            if disruption_task is not None:
                record["disruption"] = await disruption_task
            # A run killed for time is an evaluator timeout, judged as it stands.
            record["brain"]["stopped_by_evaluator"] = not finished
            unfinished = False
        else:
            stage = "brain_task"
            unfinished = await run_brain_task(sim, brain, scenario, episode_id, config, record, stop_watch, disruption_task, brain_started, sim_started)
            if unfinished is None:
                return record

        stage = "judge"
        judge_started = time.monotonic()
        earlier, final, settle = await judged_state(sim)
        judgement = judge(scenario.check, prepared.initial, final, earlier, unmoved_reference(prepared.initial, record.get("disruption")))
        record.update(final_settle=settle, final_earlier=earlier.to_dict(), final=final.to_dict(), judgement=judgement.to_dict())
        record["timings"]["judge_s"] = round(time.monotonic() - judge_started, 2)
        record["chest_final"] = await chest_record(sim, robot, episode_dir / f"{episode_id}.final.jpg", None, final)
        try:
            metadata, _ = await robot.read_resource(f"{config.robot}/robot.collision_status")
            record["collision_status"] = metadata
        except Exception as error:
            record["collision_status"] = {"error": f"{type(error).__name__}: {error}"}
        if record.get("status") != "infrastructure_failure":
            record["status"] = "completed"
        if unfinished:
            record["status"] = "infrastructure_failure"
            record["infrastructure_failure"] = {"stage": "brain_task", "message": record["brain"].get("result_missing") or f"the task did not finish (status {record['brain'].get('status')})"}
    except Exception as error:
        record["status"] = "infrastructure_failure"
        record["infrastructure_failure"] = {"stage": stage, "message": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-4000:]}
    finally:
        record["ended_at"] = now_iso()
        record["timings"]["episode_s"] = round(time.monotonic() - started, 2)
        _write_json(episode_dir / f"{episode_id}.json", record)
    return record


# The stage of an infrastructure failure of a goal that never started:
# `task_refused`, a task ran already, or the director has no model or no
# isolation for the code of a task; `rejected`, the endpoint refused the
# request.
NOT_STARTED_STAGE = {"task_refused": "task_refused", "rejected": "brain_start"}


async def run_brain_task(sim: Sim, brain: TaskClient, scenario: Scenario, episode_id: str, config: EpisodeConfig, record: dict, stop_watch: asyncio.Event, disruption_task, brain_started: float, sim_started: float) -> bool | None:
    """Run the episode through the director's `task_director.run`; fills
    `record["brain"]`. Returns whether the evaluator has no result of the
    task, or None when it could not start (the record then holds the
    infrastructure failure)."""
    events_path = config.out / "episodes" / f"{episode_id}.events.jsonl"
    follow, answer = await run_task(brain, scenario.instruction, config, events_path)
    stop_watch.set()
    task_ends = follow.pop("task_ends")
    record["brain"] = {**follow, "events_file": str(events_path), "failure": answer.failure if answer is not None else None}
    succeeded = "success" in ((task_ends or {}).get("outcome"), ((answer.result if answer else None) or {}).get("outcome"))
    record["timings"]["brain_s"] = round(time.monotonic() - brain_started, 2)
    record["timings"]["brain_sim_s"] = round(await sim.now() - sim_started, 2)
    if disruption_task is not None:
        record["disruption"] = await disruption_task
    if answer is None and follow["task_id"] is None:
        record["status"] = "infrastructure_failure"
        record["infrastructure_failure"] = {"stage": "brain_start", "message": follow["stream_error"]}
        remember_stop(config.robot, record["brain"], succeeded)
        return None
    # Only a success answers the result record; every goal gives it in its
    # last event, a failed one (a verdict other than success) there alone.
    result = (answer.result if answer is not None else None) or task_ends
    record["brain"]["result"] = result
    if result is not None or (answer is not None and answer.task_over):
        record["brain"]["status"] = "finished"
    else:
        # The call broke, or answered an error that is not the director's,
        # before task_ends: the task may still run.
        over = await wait_task_over(brain, config.robot, record["brain"], config.outer_timeout_s - (time.monotonic() - brain_started))
        record["brain"]["status"] = "ended" if over else "running"
        why = follow["stream_error"] or ((answer.failure or {}).get("message") if answer is not None else None)
        record["brain"]["result_missing"] = f"the call ended before task_ends ({why}): the task's result is missing, and the task " + ("ended" if over else "still runs after its abort")
    remember_stop(config.robot, record["brain"], succeeded)
    failure = record["brain"]["failure"] or {}
    if failure.get("failure_kind") in NOT_STARTED_KINDS:
        # The director never moved the robot: an infrastructure failure, not the director's.
        record["status"] = "infrastructure_failure"
        record["infrastructure_failure"] = {"stage": NOT_STARTED_STAGE[failure["failure_kind"]], "message": str(failure.get("message"))[:400]}
    return record["brain"]["status"] != "finished"


def remember_stop(robot: str, brain: dict, succeeded: bool) -> None:
    """As the director does: a stopped task warns the tasks after it on the
    robot, until one of them succeeds; the first task of this process may
    have been warned too (the director warns its first task)."""
    _STOPPED_BEFORE[robot] = task_was_stopped(brain) or (_STOPPED_BEFORE.get(robot) is not False and not succeeded)


def task_was_stopped(brain: dict) -> bool:
    """Whether a director task ended stopped, or may have: the evaluator
    aborted it or closed its call, it failed with `task_stopped` or
    `task_error` (an internal error stops the robot as a stop does), or its
    call broke before its end (a closed call cancels the task). A goal that
    the endpoint refused before it ran started no task."""
    failure = brain.get("failure") or {}
    refused_before_start = brain.get("task_id") is None and failure.get("outcome") == "refused"
    return (
        bool(brain.get("stopped_by_evaluator"))
        or failure.get("failure_kind") in ("task_stopped", "task_error")
        or "the evaluator closed the call" in str(brain.get("stream_error") or "")
        or (bool(brain.get("result_missing")) and not refused_before_start)
    )


async def run_suite(
    episodes: list[tuple[str, int]],
    config: EpisodeConfig,
    *,
    sim: Sim,
    robot: McpClient,
    brain: TaskClient | None,
    on_episode: Callable[[dict], Awaitable[None] | None] | None = None,
) -> list[dict]:
    records = []
    for family, seed in episodes:
        if STOP.requested:
            log.warning("stopped before %s-s%s", family, seed)
            break
        async with episode_lock(config.lock_file):
            record = await run_episode(sim, robot, brain, family, seed, config)
        records.append(record)
        if on_episode is not None:
            maybe = on_episode(record)
            if asyncio.iscoroutine(maybe):
                await maybe
    return records


def open_clients(sim_endpoint: str, robot_endpoint: str = ROBOT_ENDPOINT) -> tuple[Sim, McpClient]:
    return Sim(sim_endpoint), McpClient(robot_endpoint, timeout_s=60.0)
