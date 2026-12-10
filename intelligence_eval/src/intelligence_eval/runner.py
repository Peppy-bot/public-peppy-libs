"""Episodes: stand a scenario's world up, give the system under test its
instruction, judge the outcome from ground truth, keep a record.

The system is the Brain, through its task service (`system` "brain"), or the
Studio Chat workflow baseline, through the platform's eval program
(`system` "studio_workflow", see `baseline`).

One rollout per scenario. A world whose layout the simulation does not stand
up as planned (the apply fails, or objects do not settle upright on the table
where the layout put them) is rejected before the Brain sees it, and the next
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

from intelligence_brain.mcp import McpClient

from .baseline import StudioConfig, run_studio, scenario_id_of, studio_result, studio_scenario
from .cleanup import clear_leftovers
from .brain_client import TERMINAL_KIND, BrainClient, BrainError
from .camera import ROBOT_ENDPOINT, capture_chest, save_picture, visible_pixels
from .disruption import run_disruption
from .reach import ReachProbe, required_places
from .lock import episode_lock
from .judge import UPRIGHT_DEG, has_upright_pose, judge, on_table
from .sim import Sim, SimError
from .snapshot import ObjectState, Snapshot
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
# The Brain's own default wall budget; the evaluator stops a task this much
# after the budget the task was given.
DEFAULT_MAX_WALL_S = 900.0
OUTER_GRACE_S = 120.0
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
        """The task's wall budget (its `max_wall_s` option, else the Brain's
        default) plus the grace the Brain needs to stop and report."""
        return float(self.options.get("max_wall_s", DEFAULT_MAX_WALL_S)) + self.grace_s


async def follow_task(brain: BrainClient, task_id: str, events_path: Path, timeout_s: float) -> dict:
    """Store the task's events until `task_end`; stop the task through the
    API when `timeout_s` passes first."""
    record: dict = {"event_count": 0, "stopped_by_evaluator": False, "stream_error": None, "saw_task_end": False}
    events_path.parent.mkdir(parents=True, exist_ok=True)

    async def consume() -> None:
        with events_path.open("w") as sink:
            async for event in brain.events(task_id):
                sink.write(json.dumps(event, default=str) + "\n")
                sink.flush()
                record["event_count"] += 1
                if event.get("kind") == TERMINAL_KIND:
                    record["saw_task_end"] = True

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(asyncio.shield(consumer), timeout=timeout_s)
    except asyncio.TimeoutError:
        record["stopped_by_evaluator"] = True
        try:
            record["stop_answer"] = await brain.stop(task_id, f"the evaluator's time limit of {timeout_s:.0f} s passed")
        except BrainError as error:
            record["stop_error"] = str(error)
        try:
            await asyncio.wait_for(consumer, timeout=STOP_WAIT_S)
        except asyncio.TimeoutError:
            consumer.cancel()
            record["stream_error"] = f"no task_end within {STOP_WAIT_S} s of the stop"
        except BrainError as error:
            record["stream_error"] = str(error)
    except BrainError as error:
        record["stream_error"] = str(error)
    return record


async def wait_result(brain: BrainClient, task_id: str, timeout_s: float) -> dict:
    """The task's record once it finished, or as it stands after `timeout_s`."""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        answer = await brain.get(task_id)
        if answer.get("status") == "finished" and "result" in answer:
            return answer
        if time.monotonic() > deadline:
            return answer
        await asyncio.sleep(RESULT_POLL_S)


async def finished_task(brain: BrainClient, task_id: str, follow: dict, remaining_s: float) -> dict:
    """The task's final record. When the event stream ended without
    `task_end`, the task may still run: wait for it until the evaluator's
    time limit and stop it then, so the world is never judged mid-task."""
    if follow["saw_task_end"] or follow["stopped_by_evaluator"]:
        return await wait_result(brain, task_id, STOP_WAIT_S)
    answer = await wait_result(brain, task_id, remaining_s)
    if answer.get("status") == "finished":
        return answer
    follow["stopped_by_evaluator"] = True
    try:
        follow["stop_answer"] = await brain.stop(task_id, "the evaluator's time limit passed")
    except BrainError as error:
        follow["stop_error"] = str(error)
    return await wait_result(brain, task_id, STOP_WAIT_S)


async def run_studio_task(sim: Sim, scenario: Scenario, world_text: str, episode_id: str, config: EpisodeConfig, record: dict) -> bool:
    """Run the episode through the Studio Chat workflow path; fills
    `record["brain"]` with a result of the Brain's shape and the baseline's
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


async def run_episode(sim: Sim, robot: McpClient, brain: BrainClient | None, family: str, seed: int, config: EpisodeConfig) -> dict:
    episode_id = f"{family}-s{seed}"
    episode_dir = config.out / "episodes"
    record: dict = {
        "episode_id": episode_id,
        "family": family,
        "seed": seed,
        "label": config.label,
        "system": config.system,
        "brain_url": brain.base_url if brain is not None else None,
        "options": config.options,
        "started_at": now_iso(),
        "status": "running",
        "infrastructure_failure": None,
        "timings": {},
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
        reference = prepared.initial
        disruption = record.get("disruption") or {}
        if disruption.get("injected") and disruption.get("after"):
            reference = Snapshot(prepared.initial.sim_time, dict(prepared.initial.objects))
            moved = ObjectState.from_dict(disruption["after"])
            reference.objects[disruption["moved"]] = moved
        judgement = judge(scenario.check, prepared.initial, final, earlier, reference)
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
            record["infrastructure_failure"] = {"stage": "brain_task", "message": f"the task did not finish (status {record['brain'].get('status')})"}
    except Exception as error:
        record["status"] = "infrastructure_failure"
        record["infrastructure_failure"] = {"stage": stage, "message": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-4000:]}
    finally:
        record["ended_at"] = now_iso()
        record["timings"]["episode_s"] = round(time.monotonic() - started, 2)
        _write_json(episode_dir / f"{episode_id}.json", record)
    return record


def lease_refusal(result: dict | None) -> str | None:
    """Why the Brain could not hold the robot's lease, when its task ended
    `refused` for that; else None."""
    if not result or result.get("outcome") != "refused":
        return None
    refusal = (result.get("lease") or {}).get("refusal")
    if refusal:
        return f"{refusal.get('kind') or refusal.get('code')}: {refusal.get('message', '')}"[:400]
    return None


async def run_brain_task(sim: Sim, brain: BrainClient, scenario: Scenario, episode_id: str, config: EpisodeConfig, record: dict, stop_watch: asyncio.Event, disruption_task, brain_started: float, sim_started: float) -> bool | None:
    """Run the episode through the Brain's task service; fills
    `record["brain"]`. Returns whether the task did not finish, or None when
    it could not start (the record then holds the infrastructure failure)."""
    episode_dir = config.out / "episodes"
    try:
        answer = await brain.start(scenario.instruction, robot=config.robot, options=config.options)
    except BrainError as error:
        stop_watch.set()
        if disruption_task is not None:
            disruption_task.cancel()
        record["status"] = "infrastructure_failure"
        record["infrastructure_failure"] = {"stage": "brain_start", "message": str(error), "status": error.status, "body": error.body}
        return None
    task_id = str(answer.get("task_id"))
    record["brain"] = {"task_id": task_id, "start_answer": answer}
    follow = await follow_task(brain, task_id, episode_dir / f"{episode_id}.events.jsonl", config.outer_timeout_s)
    stop_watch.set()
    record["brain"].update(follow)
    record["brain"]["events_file"] = str(episode_dir / f"{episode_id}.events.jsonl")
    record["timings"]["brain_s"] = round(time.monotonic() - brain_started, 2)
    record["timings"]["brain_sim_s"] = round(await sim.now() - sim_started, 2)
    if disruption_task is not None:
        record["disruption"] = await disruption_task
    task_record = await finished_task(brain, task_id, follow, config.outer_timeout_s - (time.monotonic() - brain_started))
    record["brain"]["result"] = task_record.get("result")
    record["brain"]["status"] = task_record.get("status")
    refusal = lease_refusal(task_record.get("result"))
    if refusal is not None:
        # The robot's lease was held by another client: the Brain never
        # moved the robot. An infrastructure failure, not the Brain's.
        record["status"] = "infrastructure_failure"
        record["infrastructure_failure"] = {"stage": "robot_lease", "message": refusal}
    return task_record.get("status") != "finished"


async def run_suite(
    episodes: list[tuple[str, int]],
    config: EpisodeConfig,
    *,
    sim: Sim,
    robot: McpClient,
    brain: BrainClient | None,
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
    from .sim import CLIENT_INFO

    return Sim(sim_endpoint), McpClient(robot_endpoint, timeout_s=60.0, client_info=CLIENT_INFO)
