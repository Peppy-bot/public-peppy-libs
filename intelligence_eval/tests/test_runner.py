import asyncio
import json

import pytest
from fakes import FakeDirector, FakeRobot, FakeSim, cell_ends
from helpers import TOP

from intelligence_eval.report import write_summary
from intelligence_eval.runner import MAX_LAYOUT_ATTEMPTS, EpisodeConfig, feasibility, run_episode
from intelligence_eval.tasks import generate
from intelligence_eval.worlds import planned_snapshot


def config(tmp_path, **options):
    return EpisodeConfig(out=tmp_path, options=options, label="test", grace_s=0.0, reach_probe=False)


def finish_t1(sim: FakeSim, scenario_family="T1", seed=0):
    """What a successful robot does in T1 seed 0: put the item on its container."""
    scenario = generate(scenario_family, seed)
    item, container = scenario.check["item"], scenario.check["container"]

    def act(_body):
        cx, cy = sim.objects[container].centre_xy
        sim.place(item, cx, cy, sim.objects[container].top_z - 0.012)

    return act


async def test_episode_success_is_judged_and_recorded(tmp_path):
    sim = FakeSim()
    events = [cell_ends({"op": "robot.move_gripper", "outcome": "ok", "failure_kind": "", "elapsed_s": 0.5})]
    brain = FakeDirector(events=events, on_start=finish_t1(sim))
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["status"] == "completed", record["infrastructure_failure"]
    assert record["judgement"]["success"], record["judgement"]
    assert record["brain"]["result"]["outcome"] == "success"
    assert record["brain"]["saw_task_end"] and not record["brain"]["stopped_by_evaluator"]
    assert record["brain"]["task_id"] == FakeDirector.TASK and record["brain"]["status"] == "finished"
    assert record["brain_url"] == "http://director/task_controls/v1/mcp"
    assert "error" in record["chest_initial"]
    assert "check" not in json.dumps(brain.started)
    saved = json.loads((tmp_path / "episodes" / "T1-s0.json").read_text())
    assert saved["scenario"]["check"]["kind"] == "place"
    lines = (tmp_path / "episodes" / "T1-s0.events.jsonl").read_text().splitlines()
    assert [json.loads(line)["event"] for line in lines] == ["task_starts", "cell_ends", "task_ends"]
    summary = write_summary(tmp_path, {"label": "test"})
    assert summary["families"]["T1"]["judged_success"] == 1
    assert summary["families"]["T1"]["first_attempt_success"] == 1


async def test_false_success_when_nothing_moved(tmp_path):
    sim = FakeSim()
    brain = FakeDirector(outcome="success")
    async with brain.client() as client:
        await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path))
    summary = write_summary(tmp_path, {"label": "test"})
    assert summary["families"]["T1"]["false_success"] == 1
    assert summary["families"]["T1"]["false_success_rate_of_declared"] == 1.0


async def test_evaluator_stops_a_task_past_its_time(tmp_path):
    sim = FakeSim()
    brain = FakeDirector(hold=True)
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path, max_wall_s=0))
    assert record["brain"]["stopped_by_evaluator"] and record["brain"]["stop_answer"] == {"stopped": True, "state": "ended"}
    assert brain.stops == [{"task": FakeDirector.TASK, "reason": "the evaluator's time limit of 0 s passed"}]
    assert record["brain"]["result"]["outcome"] == "cancelled"
    assert record["status"] == "completed"
    summary = write_summary(tmp_path, {"label": "test"})
    assert summary["families"]["T1"]["terminal"] == {"evaluator_timeout": 1}


async def test_rejected_layouts_are_recorded_and_the_next_attempt_runs(tmp_path):
    sim = FakeSim(refuse_applies=1)
    brain = FakeDirector(outcome="failed")
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["layout_rejections"][0]["stage"] == "apply"
    assert record["scenario"]["attempt"] == 1
    assert record["status"] == "completed"


async def test_every_layout_rejected_is_an_infrastructure_failure(tmp_path):
    sim = FakeSim(refuse_applies=MAX_LAYOUT_ATTEMPTS)
    brain = FakeDirector()
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["status"] == "infrastructure_failure"
    assert record["infrastructure_failure"]["stage"] == "world"
    assert len(record["layout_rejections"]) == MAX_LAYOUT_ATTEMPTS
    assert not brain.started


async def test_unreachable_brain_is_an_infrastructure_failure(tmp_path):
    import httpx

    from intelligence_eval.task_client import TaskClient

    def refuse(request):
        raise httpx.ConnectError("refused")

    sim = FakeSim()
    async with TaskClient("http://director/task_controls/v1/mcp", transport=httpx.MockTransport(refuse)) as client:
        record = await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["status"] == "infrastructure_failure"
    assert record["infrastructure_failure"]["stage"] == "brain_start"
    assert "cannot reach" in record["infrastructure_failure"]["message"]


async def test_a_task_that_gives_no_event_is_closed_and_never_judged(tmp_path, monkeypatch):
    from intelligence_eval import runner

    monkeypatch.setattr(runner, "START_WAIT_S", 0.0)
    brain = FakeDirector()

    async def silent(request_id, token):
        await asyncio.Event().wait()
        yield b""

    brain._run = silent
    async with brain.client() as client:
        record = await run_episode(FakeSim(), FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["infrastructure_failure"]["stage"] == "brain_start"
    assert "no event" in record["infrastructure_failure"]["message"] and "judgement" not in record


async def test_t6_slip_is_injected_once_the_item_is_lifted(tmp_path):
    seed = next(seed for seed in range(20) if generate("T6", seed).disruption["kind"] == "slip")
    scenario = generate("T6", seed)
    item = scenario.check["item"]
    sim = FakeSim()
    brain = FakeDirector(hold=True)
    lifted = {"done": False}

    def lift_on_first_poll(fake, name):
        if not lifted["done"]:
            lifted["done"] = True
            state = fake.objects[item]
            fake.place(item, *state.centre_xy, state.bottom_z + 0.10)

    sim.on_poll = lift_on_first_poll
    original_move = sim.move_object

    async def move_and_release(name, position, orientation=None):
        await original_move(name, position, orientation)
        brain.release.set()

    sim.move_object = move_and_release
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T6", seed, config(tmp_path, max_wall_s=600))
    disruption = record["disruption"]
    assert disruption["triggered"] and disruption["injected"], disruption
    assert disruption["moved"] == item
    name, position, _ = sim.moves[0]
    assert name == item
    assert position[2] == pytest.approx(TOP + 0.003 + (sim.objects[item].position[2] - sim.objects[item].bottom_z), abs=1e-6)
    assert not record["brain"]["stopped_by_evaluator"]


def test_feasibility_flags_drift_and_toppling():
    scenario = generate("T3", 0)
    planned = planned_snapshot(scenario.placements)
    assert feasibility(scenario, planned, True)["ok"]
    from dataclasses import replace
    import math

    name = scenario.placements[0].name
    state = planned[name]
    planned.objects[name] = replace(state, position=(state.position[0] + 0.05, state.position[1], state.position[2]))
    other = next(placement.name for placement in scenario.placements[1:] if placement.asset.upright)
    half = math.radians(45) / 2
    planned.objects[other] = replace(planned[other], orientation=(math.sin(half), 0.0, 0.0, math.cos(half)))
    verdict = feasibility(scenario, planned, False)
    assert not verdict["ok"]
    text = " ".join(verdict["problems"])
    assert "did not settle" in text and "planned spot" in text and "tilted" in text


async def test_a_broken_call_reads_the_task_status_until_it_ended(tmp_path, monkeypatch):
    import httpx

    from intelligence_eval import runner

    monkeypatch.setattr(runner, "RESULT_POLL_S", 0.0)
    sim = FakeSim()
    brain = FakeDirector(on_start=finish_t1(sim))
    brain.running_reads = 2
    inner = brain._run

    async def broken(request_id, token):
        stream = inner(request_id, token)
        yield await anext(stream)
        raise httpx.ReadError("the connection broke")

    brain._run = broken
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path, max_wall_s=600))
    assert "the connection broke" in record["brain"]["stream_error"]
    assert brain.status_reads == 3 and not brain.stops
    assert record["brain"]["status"] == "finished" and record["brain"]["result"]["outcome"] == "success"
    assert record["status"] == "completed"
    assert record["judgement"]["success"]


async def test_a_broken_call_of_a_task_that_runs_on_is_stopped_at_the_time_limit(tmp_path, monkeypatch):
    import httpx

    from intelligence_eval import runner

    monkeypatch.setattr(runner, "RESULT_POLL_S", 0.0)
    brain = FakeDirector(hold=True)
    brain.running_reads = 10**6
    inner = brain._run

    async def broken(request_id, token):
        stream = inner(request_id, token)
        yield await anext(stream)
        raise httpx.ReadError("the connection broke")

    brain._run = broken
    async with brain.client() as client:
        record = await run_episode(FakeSim(), FakeRobot(), client, "T1", 0, config(tmp_path, max_wall_s=0))
    assert record["brain"]["stopped_by_evaluator"] and brain.stops[0]["reason"] == "the evaluator's time limit passed"
    assert record["brain"]["status"] == "finished" and record["brain"]["result"]["outcome"] == "cancelled"
    assert record["status"] == "completed"


async def test_a_task_that_does_not_end_after_its_stop_is_an_infrastructure_failure(tmp_path, monkeypatch):
    import httpx

    from intelligence_eval import runner

    monkeypatch.setattr(runner, "STOP_WAIT_S", 0.0)
    brain = FakeDirector(hold=True)
    inner = brain._run

    async def broken(request_id, token):
        stream = inner(request_id, token)
        yield await anext(stream)
        raise httpx.ReadError("the connection broke")

    brain._run = broken
    original = brain.tool

    def never_ends(name, args):
        answer = original(name, args)
        return {"state": "stopping", "details": "{}"} if name == "task.status" else answer

    brain.tool = never_ends
    async with brain.client() as client:
        record = await run_episode(FakeSim(), FakeRobot(), client, "T1", 0, config(tmp_path, max_wall_s=0))
    assert record["brain"]["status"] == "stopping" and record["brain"]["result"] is None
    assert record["status"] == "infrastructure_failure" and record["infrastructure_failure"]["stage"] == "brain_task"


async def test_a_refused_task_is_an_infrastructure_failure(tmp_path):
    sim = FakeSim()
    brain = FakeDirector(failure="task_refused")
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["status"] == "infrastructure_failure"
    assert record["infrastructure_failure"] == {"stage": "task_refused", "message": "task_refused: robot alpha is leased by another client"}
    assert record["brain"]["failure"]["failure_kind"] == "task_refused"
    # The result.json of a failed goal comes from its task_ends event.
    assert record["brain"]["result"]["task_id"] == FakeDirector.TASK
    summary = write_summary(tmp_path, {"label": "test"})
    assert summary["families"]["T1"]["infrastructure_by_stage"] == {"task_refused": 1}


async def test_a_stopped_task_is_the_brains_result(tmp_path):
    brain = FakeDirector(outcome="failed", failure="task_stopped")
    async with brain.client() as client:
        record = await run_episode(FakeSim(), FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["status"] == "completed" and record["infrastructure_failure"] is None
    assert record["brain"]["failure"]["failure_kind"] == "task_stopped" and record["brain"]["result"]["outcome"] == "failed"


async def test_a_stop_request_ends_the_suite_between_episodes(tmp_path, monkeypatch):
    from intelligence_eval import runner

    sim = FakeSim()
    brain = FakeDirector()
    monkeypatch.setattr(runner.STOP, "requested", False)

    async def stop_after_first(record):
        runner.STOP.requested = True

    async with brain.client() as client:
        records = await runner.run_suite([("T1", 0), ("T1", 1)], config(tmp_path), sim=sim, robot=FakeRobot(), brain=client, on_episode=stop_after_first)
    assert [record["episode_id"] for record in records] == ["T1-s0"]


async def test_a_held_setup_stops_the_layout_attempts(tmp_path):
    from intelligence_eval.sim import SimError

    class ClaimedSim(FakeSim):
        async def apply_world(self, text):
            raise SimError("world.apply", "failed", "claimed", "the applier holds the setup claim for the run of 'Set up a tabletop'")

    brain = FakeDirector()
    async with brain.client() as client:
        record = await run_episode(ClaimedSim(), FakeRobot(), client, "T1", 0, config(tmp_path))
    assert record["infrastructure_failure"]["stage"] == "setup_claimed"
    assert len(record["layout_rejections"]) == 1 and not brain.started


def _source_run(tmp_path, family, seed, attempt):
    """A run directory whose episode accepted layout `attempt`."""
    scenario = generate(family, seed, attempt)
    run = tmp_path / "source"
    (run / "episodes").mkdir(parents=True)
    record = {"episode_id": f"{family}-s{seed}", "status": "completed", "scenario": scenario.to_dict(), "instruction": scenario.instruction}
    (run / "episodes" / f"{family}-s{seed}.json").write_text(json.dumps(record))
    return run, scenario


class RejectingProbe:
    """A reach probe that rejects every layout."""

    def __init__(self, *args, **kwargs):
        pass

    async def pick(self, snapshot, name, position, orientation):
        return {"object": name, "ok": False}

    async def place(self, snapshot, name, position, orientation):
        return {"target": name, "ok": False}

    async def refresh_map(self):
        pass

    async def scenario(self, check, snapshot, position, orientation):
        return {"ok": False, "unreachable": ["everything"], "picks": [], "places": []}

    async def clear_scene(self):
        return {"removed": [], "remaining": [], "error": None, "failed_removals": [], "clean": True}


async def test_layout_from_runs_the_scene_of_another_run_without_redrawing(tmp_path, monkeypatch):
    from intelligence_eval import runner

    class PosedSim(FakeSim):
        async def robot_pose(self, robot="alpha"):
            return [0.89775, 0.0, 0.47], [0.0, 0.0, 0.0, 1.0]

    source, scenario = _source_run(tmp_path, "T3", 0, 2)
    monkeypatch.setattr(runner, "ReachProbe", RejectingProbe)
    sim = PosedSim()
    brain = FakeDirector(outcome="failed")
    cfg = EpisodeConfig(out=tmp_path / "out", options={}, label="matched", grace_s=0.0, layout_from=source)
    async with brain.client() as client:
        record = await run_episode(sim, FakeRobot(), client, "T3", 0, cfg)
    assert record["status"] == "completed", record["infrastructure_failure"]
    assert record["scenario"]["attempt"] == 2 and record["instruction"] == scenario.instruction
    assert record["layout_from"] == {"run": str(source), "attempt": 2, "same_scene": True}
    # The probe ran for the record and rejected the layout, which still ran.
    assert record["reach_probe"]["accept"] is False and record["reach_probe"]["enforced"] is False
    assert record["layout_rejections"] == []


async def test_layout_from_without_an_accepted_layout_is_an_infrastructure_failure(tmp_path):
    source = tmp_path / "source"
    (source / "episodes").mkdir(parents=True)
    (source / "episodes" / "T1-s0.json").write_text(json.dumps({"episode_id": "T1-s0", "status": "infrastructure_failure", "scenario": None}))
    cfg = EpisodeConfig(out=tmp_path / "out", options={}, label="matched", grace_s=0.0, reach_probe=False, layout_from=source)
    record = await run_episode(FakeSim(), FakeRobot(), None, "T1", 0, cfg)
    assert record["status"] == "infrastructure_failure" and record["infrastructure_failure"]["stage"] == "layout_from"
    record = await run_episode(FakeSim(), FakeRobot(), None, "T1", 1, cfg)
    assert record["infrastructure_failure"]["stage"] == "layout_from" and "does not exist" in record["infrastructure_failure"]["message"]
