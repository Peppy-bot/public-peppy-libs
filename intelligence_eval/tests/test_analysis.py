"""The offline analyses of run records: numbers, matched scenes, rejudge."""

import json

import pytest

from intelligence_eval.cli import main
from intelligence_eval.matched_scenes import comparison_lines, mcnemar_exact, pairs
from intelligence_eval.rejudge import rejudge_run
from intelligence_eval.run_numbers import markdown, nearest_rank, run_numbers, run_systems
from intelligence_eval.tasks import generate
from intelligence_eval.worlds import planned_snapshot


def write_episodes(directory, *records):
    (directory / "episodes").mkdir(parents=True)
    for record in records:
        (directory / "episodes" / f"{record['episode_id']}.json").write_text(json.dumps(record))


def episode(episode_id, *, success, cell_failures=0, failures=None, outcome="success", expected="success", infrastructure=None):
    result = {
        "outcome": outcome,
        "reason": "done",
        "wall_s": 40.0,
        "time_to_first_motion_s": 5.0,
        "rounds": 3,
        "round_seconds": [10.0, 12.0],
        "cell_failures": cell_failures,
        "worker_restarts": 0,
        "model": {"director_model": "m", "director_effort": "high", "vlm_model": "v", "calls": 3, "director_usage": {"calls": 3, "input_tokens": 100, "seconds": 6.0}, "vlm_usage": {}, "cost_usd": 0.5},
        "gateway": {"robot_actions": 4, "failures": failures or {}, "operations": {"robot.move_arm": 4}},
    }
    return {
        "episode_id": episode_id,
        "group": "manipulation",
        "expected_outcome": expected,
        "brain": {"result": result},
        "judgement": {"success": success, "checks": []},
        "infrastructure_failure": infrastructure,
        "timings": {"episode_s": 60.0},
    }


def test_numbers_count_a_recovery_only_after_a_failed_cell(tmp_path):
    run = tmp_path / "full"
    write_episodes(
        run / "brain",
        episode("T1-s0", success=True, cell_failures=2, failures={"failed/unreachable": 1}),
        episode("T1-s1", success=False, cell_failures=1),
        episode("T1-s2", success=True, failures={"failed/collision": 1}),
        episode("NEG_MISSING-s0", success=True, cell_failures=1, outcome="infeasible", expected="infeasible"),
    )
    write_episodes(run / "studio_workflow", episode("T1-s0", success=False, outcome="failed", infrastructure={"stage": "robot_brain_quota"}))
    assert list(run_systems(run)) == ["brain", "studio_workflow"]
    numbers = run_numbers(run)
    brain = numbers["brain"]
    assert brain["recovered_after_failed_cells"] == [{"episode": "T1-s0", "cell_failures": 2, "gateway_failures": {"failed/unreachable": 1}}]
    assert brain["after_failed_cells"] == 2 and brain["judge_success"] == 2 and brain["judged"] == 3
    assert brain["tool_failures"] == {"failed/unreachable": 1, "failed/collision": 1}
    assert numbers["studio_workflow"]["infrastructure"] == {"robot_brain_quota": 1} and numbers["studio_workflow"]["judge_success"] == 0
    text = markdown("full", numbers)
    assert "| task wall s | 40.0 / 40.0 (n=4) | 40.0 / 40.0 (n=1) |" in text
    assert "recovered (tasks meant to succeed that the judge passed after at least one failed cell): 1 of 2 tasks with a failed cell: T1-s0" in text


def test_numbers_of_a_run_of_one_system_and_of_a_directory_without_episodes(tmp_path, capsys):
    write_episodes(tmp_path / "one", episode("T1-s0", success=True))
    assert run_systems(tmp_path / "one", "direct_tools") == {"direct_tools": tmp_path / "one"}
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no episodes/"):
        run_systems(tmp_path / "empty")
    assert main(["numbers", str(tmp_path / "empty")]) == 2
    assert "no episodes/ and no brain, direct_tools, studio_workflow directory" in capsys.readouterr().err
    assert main(["numbers", str(tmp_path / "one"), "--json", str(tmp_path / "n.json"), "--markdown", str(tmp_path / "n.md")]) == 0
    assert json.loads((tmp_path / "n.json").read_text())["run"]["episodes"] == 1
    assert (tmp_path / "n.md").read_text().startswith("# Report numbers for one")


def test_nearest_rank():
    assert nearest_rank([], 0.9) is None
    assert nearest_rank([3.0, 1.0, 2.0], 0.9) == 3.0
    assert nearest_rank(list(map(float, range(1, 11))), 0.9) == 9.0


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(8, 4) == pytest.approx(0.3877, abs=1e-4)
    assert mcnemar_exact(7, 1) == pytest.approx(0.0703, abs=1e-4)


def test_matched_scenes_compare_the_episodes_that_ran_one_scene(tmp_path):
    def scened(episode_id, attempt, success, instruction="Put the apple on the plate."):
        return {**episode(episode_id, success=success), "instruction": instruction, "scenario": {"attempt": attempt, "placements": [{"name": "apple", "x": 1.0}]}}

    write_episodes(tmp_path / "a", scened("T1-s0", 0, True), scened("T1-s1", 0, True), scened("T1-s2", 0, True), {**episode("T1-s3", success=True), "infrastructure_failure": {"stage": "world"}})
    write_episodes(tmp_path / "b", scened("T1-s0", 0, False), scened("T1-s1", 2, False, "Put the pear on the plate."), scened("T1-s2", 0, True), episode("T1-s3", success=True))
    found = pairs(tmp_path / "a", tmp_path / "b")
    assert [(pair.episode, pair.same_scene) for pair in found] == [("T1-s0", True), ("T1-s1", False), ("T1-s2", True)]
    assert comparison_lines("a", "b", found) == [
        "all: n=3; a 3, b 1; only a 2, only b 0; exact McNemar p=0.500",
        "matched scenes: n=2; a 2, b 1; only a 1, only b 0; exact McNemar p=1.000",
        "differing scenes: T1-s1 (attempt 0 vs 2, other instruction)",
    ]


def test_rejudge_finds_a_stored_verdict_the_judge_no_longer_gives(tmp_path, capsys):
    scenario = generate("T1", 0)
    world = planned_snapshot(scenario.placements).to_dict()
    stored = {"success": True, "checks": [{"name": "goal", "passed": True}]}
    record = {"episode_id": "T1-s0", "scenario": scenario.to_dict(), "initial": world, "final": world, "final_earlier": world, "judgement": stored, "brain": {"result": {"outcome": "success"}}}
    write_episodes(tmp_path / "run", record, {"episode_id": "T1-s1", "status": "infrastructure_failure"})
    (row,) = rejudge_run(tmp_path / "run")
    assert row["episode"] == "T1-s0" and row["declared"] == "success"
    assert row["stored_success"] is True and row["new_success"] is False and row["new_failed"]
    assert main(["rejudge", str(tmp_path / "run"), "--out", str(tmp_path / "rows.json")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("1 episodes judged again; 1 verdicts differ") and "stored successes: 1 now: 0" in printed
    assert json.loads((tmp_path / "rows.json").read_text()) == [row]
