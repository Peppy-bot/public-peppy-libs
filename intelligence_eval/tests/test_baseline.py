import json

from fakes import FakeRobot, FakeSim

from intelligence_eval import runner
from intelligence_eval.baseline import StudioConfig, quota_failures, read_conversations, read_secrets, scenario_id_of, studio_scenario
from intelligence_eval.report import write_summary
from intelligence_eval.runner import EpisodeConfig, run_episode
from intelligence_eval.tasks import generate


def test_studio_scenario_is_a_workflow_scenario_of_the_episode():
    scenario = generate("T1", 0)
    world = scenario.world_text("release-abc")
    entry = studio_scenario(scenario, world, scenario_id_of("T1-s0"))
    assert entry["id"] == "ie_t1_s0"
    assert entry["kind"] == "workflow" and entry["robots"] == ["alpha"]
    assert entry["message"] == scenario.instruction
    assert "catalogue" not in entry["setup"]
    assert entry["setup"]["objects"].keys() == json.loads(world)["objects"].keys()
    check = entry["expect"]["checks"][0]["workable"]
    assert check["robot"] == "alpha" and set(check["objects"]) == {scenario.check["item"], scenario.check["container"]}
    # Nothing of the evaluator's check reaches the session.
    assert "task_objects" not in json.dumps(entry) and "keep_still" not in json.dumps(entry)


def test_negative_scenario_names_an_object_of_its_world():
    scenario = generate("NEG_MISSING", 0)
    entry = studio_scenario(scenario, scenario.world_text("r"), "ie_neg")
    assert entry["expect"]["checks"][0]["workable"]["objects"][0] in entry["setup"]["objects"]


def test_secrets_are_read_from_export_lines(tmp_path):
    path = tmp_path / "a.env"
    path.write_text("# comment\nexport STUDIO_CHAT_ANTHROPIC_API_KEY='k-1'\nOTHER=2\n")
    assert read_secrets(path) == {"STUDIO_CHAT_ANTHROPIC_API_KEY": "k-1", "OTHER": "2"}
    assert read_secrets(tmp_path / "missing.env") == {}


def test_quota_lines_are_found():
    text = "step grab failed: 429 RESOURCE_EXHAUSTED: quota exceeded\nall good\nHTTP 429 too many requests"
    assert quota_failures(text) == ["step grab failed: 429 RESOURCE_EXHAUSTED: quota exceeded"]


def fake_studio(sim, scenario, ending, *, report=True, log=""):
    """A stand-in for the eval program: does what the run would do to the
    world, then gives a record as `run_studio` does."""

    async def run(studio, entry, work_dir, timeout_s):
        assert entry["message"] == scenario.instruction
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "eval.log").write_text(log)
        if ending == "completed":
            item, container = scenario.check["item"], scenario.check["container"]
            cx, cy = sim.objects[container].centre_xy
            sim.place(item, cx, cy, sim.objects[container].top_z - 0.012)
        body = None
        if report:
            # The judgement repeats the expected ending: it must not be read as the run's.
            body = {"header": {"model": "claude-sonnet-5-5"}, "scenarios": [{"id": entry["id"], "runs": [{"run": 1, "counters": {"model_rounds": 4, "tool_calls": 9, "prompt_tokens": 1000, "completion_tokens": 200}, "scores": {}, "judgement": {"kind": "workflow", "expectation": {"ending": "completed"}, "outcome": {}}}]}]}
        conversations = work_dir / "report" / "conversations"
        conversations.mkdir(parents=True, exist_ok=True)
        events = [{"at_ms": 1, "event": {"type": "run_progress", "run": 0, "director_run": "r9", "step": "pick", "message": ""}}]
        events.append({"at_ms": 2, "event": {"type": "run_end", "run": 0, "workflow": "move_item", "revision": 1, "state": "ended", "result": {"ending": ending}}})
        (conversations / "c1.json").write_text(json.dumps({"turns": [{"message": entry["message"], "events": events}]}))
        (conversations / "c1" / "workflows").mkdir(parents=True)
        (conversations / "c1" / "workflows" / "workflow_0.json5").write_text("{ manifest: { name: 'move_item' } }")
        record = {"command": [], "log": str(work_dir / "eval.log"), "report_dir": str(work_dir / "report"), "timed_out": False, "exit_code": 0, "wall_s": 12.0, "report": body}
        record["conversation"] = read_conversations(work_dir / "report")
        return record

    return run


def studio_config(tmp_path):
    return EpisodeConfig(out=tmp_path, options={}, label="studio", grace_s=0.0, reach_probe=False, system="studio_workflow", studio=StudioConfig(eval_bin=tmp_path / "eval", config=tmp_path / "c.json5"))


async def test_studio_episode_is_judged_by_the_evaluator(tmp_path, monkeypatch):
    sim = FakeSim()
    scenario = generate("T1", 0)
    monkeypatch.setattr(runner, "run_studio", fake_studio(sim, scenario, "completed"))
    record = await run_episode(sim, FakeRobot(), None, "T1", 0, studio_config(tmp_path))
    assert record["status"] == "completed", record["infrastructure_failure"]
    assert record["system"] == "studio_workflow" and record["brain_url"] is None
    assert record["brain"]["result"]["outcome"] == "success"
    assert record["brain"]["result"]["studio"]["first_run"]["workflow"] == "move_item"
    assert record["baseline"]["conversation"]["workflows"] == {"c1/workflows/workflow_0.json5": "{ manifest: { name: 'move_item' } }"}
    assert record["judgement"]["success"]
    assert sim.paused is False
    summary = write_summary(tmp_path, {"label": "studio"})
    assert summary["families"]["T1"]["judged_success"] == 1


async def test_studio_declared_success_without_the_goal_is_false_success(tmp_path, monkeypatch):
    sim = FakeSim()
    scenario = generate("T1", 0)
    monkeypatch.setattr(runner, "run_studio", fake_studio(sim, scenario, "degraded"))
    # "degraded" moves nothing in the stand-in, yet counts as a declared success.
    record = await run_episode(sim, FakeRobot(), None, "T1", 0, studio_config(tmp_path))
    assert record["brain"]["result"]["outcome"] == "success" and not record["judgement"]["success"]
    summary = write_summary(tmp_path, {"label": "studio"})
    assert summary["episodes"][0]["false_success"]


async def test_robot_brain_quota_is_an_infrastructure_failure(tmp_path, monkeypatch):
    sim = FakeSim()
    scenario = generate("T1", 0)
    monkeypatch.setattr(runner, "run_studio", fake_studio(sim, scenario, "aborted", log="brain.grab_item: 429 RESOURCE_EXHAUSTED"))
    record = await run_episode(sim, FakeRobot(), None, "T1", 0, studio_config(tmp_path))
    assert record["status"] == "infrastructure_failure"
    assert record["infrastructure_failure"]["stage"] == "robot_brain_quota"
    assert "judgement" in record


async def test_no_report_is_an_infrastructure_failure(tmp_path, monkeypatch):
    sim = FakeSim()
    scenario = generate("T1", 0)
    monkeypatch.setattr(runner, "run_studio", fake_studio(sim, scenario, None, report=False, log="error: endpoint does not answer"))
    record = await run_episode(sim, FakeRobot(), None, "T1", 0, studio_config(tmp_path))
    assert record["infrastructure_failure"]["stage"] == "studio_eval"


async def test_runs_compare_side_by_side(tmp_path, monkeypatch):
    from intelligence_eval.report import compare_markdown

    summaries = []
    for label, ending in (("brainlike", "completed"), ("baseline", "aborted")):
        sim = FakeSim()
        scenario = generate("T1", 0)
        monkeypatch.setattr(runner, "run_studio", fake_studio(sim, scenario, ending))
        out = tmp_path / label
        await run_episode(sim, FakeRobot(), None, "T1", 0, studio_config(out))
        summaries.append((label, write_summary(out, {"label": label, "system": "studio_workflow"})))
    text = compare_markdown(summaries)
    row = next(line for line in text.splitlines() if line.startswith("| T1 |"))
    assert row.startswith("| T1 | 1/1 | 1 | 0 | 1 | 0 |")
    assert "| 0/1 | 0 | 0 | 0 | 0 |" in row
    assert "Episodes in every run: 1." in text
    assert summaries[0][1]["episodes"][0]["tokens"] == {"prompt_tokens": 1000, "completion_tokens": 200}


async def test_full_summary_reports_each_run(tmp_path, monkeypatch):
    from intelligence_eval.report import full_markdown, full_summary

    summaries = []
    for label, ending, log in (("brain", "completed", ""), ("studio_workflow", "aborted", "brain.grab_item failed: 429 RESOURCE_EXHAUSTED")):
        sim = FakeSim()
        scenario = generate("T1", 0)
        monkeypatch.setattr(runner, "run_studio", fake_studio(sim, scenario, ending, log=log))
        out = tmp_path / label
        await run_episode(sim, FakeRobot(), None, "T1", 0, studio_config(out))
        summaries.append((label, write_summary(out, {"label": label, "system": label, "options": {}})))
    combined = full_summary("full-test", {"suite": "dev", "seeds": "dev"}, summaries, {"direct_tools": "no episodes"})
    assert combined["runs"]["brain"]["headline"]["manipulation_success"] == "1/1"
    assert combined["runs"]["studio_workflow"]["headline"]["infrastructure_by_stage"] == {"robot_brain_quota": 1}
    text = full_markdown(combined, summaries)
    assert "| manipulation success (T1-T6) | 1/1 | 0/1 |" in text
    assert "direct_tools: not run (no episodes)" in text
    assert "robot_brain_quota" in text and "## Per family" in text


def test_a_foreign_setup_claim_is_an_infrastructure_failure(tmp_path):
    from intelligence_eval.baseline import studio_result

    log = tmp_path / "eval.log"
    log.write_text("eval: world.apply: failed (claimed): the applier holds the setup claim for the run of 'Set up a tabletop'\n")
    result, infra = studio_result({"log": str(log), "report": None, "timed_out": False, "exit_code": 1, "wall_s": 3.0, "foreign_open_runs": [{"run": "r3"}]})
    assert infra["stage"] == "setup_claimed" and infra["foreign_open_runs"] == [{"run": "r3"}]
    assert result["outcome"] == "failed"


def test_open_runs_leaves_ended_ones_out():
    from intelligence_eval.baseline import open_runs

    runs = [{"run": "r1", "state": "refused"}, {"run": "r3", "state": "suspended"}, {"run": "r4", "state": "started"}]
    assert [run["run"] for run in open_runs(runs)] == ["r3", "r4"]


def test_the_expected_ending_is_not_read_as_the_run_ending(tmp_path):
    from intelligence_eval.baseline import studio_result

    log = tmp_path / "eval.log"
    log.write_text("")
    report = {"header": {"model": "m"}, "scenarios": [{"id": "x", "runs": [{"run": 1, "counters": {}, "judgement": {"kind": "workflow", "expectation": {"ending": "completed"}}}]}]}
    result, infra = studio_result({"log": str(log), "report": report, "timed_out": False, "exit_code": 0, "wall_s": 3.0, "conversation": {"run_ends": [{"run": 0, "state": "not_started", "reason": "no robot"}]}})
    assert result["outcome"] == "failed" and result["workflow_ending"] is None
    assert "not_started" in result["reason"] and infra is None


def test_quota_in_the_run_incidents_is_an_infrastructure_failure(tmp_path):
    from intelligence_eval.baseline import studio_result

    log = tmp_path / "eval.log"
    log.write_text("")
    incident = {"step": "alpha.find_apple", "lane": "alpha", "failure_kind": "attempt_failed", "message": "gemini-robotics-er-2-preview failed: RateLimitError: [gemini] 429 RESOURCE_EXHAUSTED. {...}"}
    conversation = {"run_ends": [{"run": 0, "state": "ended", "ending": "aborted", "incidents": [incident]}]}
    result, infra = studio_result({"log": str(log), "report": None, "timed_out": False, "exit_code": 0, "wall_s": 30.0, "conversation": conversation})
    assert result["workflow_ending"] == "aborted"
    assert infra["stage"] == "robot_brain_quota" and "429" in infra["lines"][0]
