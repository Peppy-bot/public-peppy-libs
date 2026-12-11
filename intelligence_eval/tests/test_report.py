import json

import pytest

from intelligence_eval.report import failed_attempts, markdown, percentile, summarize


def record(tmp_path, episode_id, family, group, outcome, judged, events=(), status="completed", wall=10.0):
    events_file = tmp_path / f"{episode_id}.events.jsonl"
    events_file.write_text("".join(json.dumps(event) + "\n" for event in events))
    brain = {
        "events_file": str(events_file),
        "result": {
            "outcome": outcome,
            "wall_s": wall,
            "time_to_first_motion_s": 2.0,
            "model": {"calls": 3, "director_model": "m", "director_usage": {"input_tokens": 100, "output_tokens": 10, "seconds": 1.0}, "vlm_usage": {"input_tokens": 5}, "cost_usd": 0.5},
            "gateway": {"robot_actions": 4, "failures": {"refused/unreachable": 1}},
        },
    }
    return {
        "episode_id": episode_id,
        "family": family,
        "group": group,
        "seed": 0,
        "status": status,
        "instruction": "do it",
        "brain": brain if status == "completed" else {},
        "judgement": {"success": judged, "checks": [{"name": "goal", "passed": judged}], "unintended_moves": [], "fell_off": []},
        "infrastructure_failure": None if status == "completed" else {"stage": "world"},
    }


def test_failed_attempts_from_events():
    events = [
        {"kind": "op", "op": "robot.move_arm_planned", "outcome": "refused", "failure_kind": "unreachable"},
        {"kind": "op", "op": "robot.move_arm", "outcome": "failed", "failure_kind": "collision"},
        {"kind": "op", "op": "robot.move_gripper", "outcome": "ok", "args": {"opening": 0.0}, "result": {"final_opening": 0.01}},
        {"kind": "op", "op": "robot.move_gripper", "outcome": "ok", "args": {"opening": 0.0}, "result": {"final_opening": 0.3}},
        {"kind": "op", "op": "robot.move_gripper", "outcome": "ok", "args": {"opening": 1.0}, "result": {"final_opening": 1.0}},
        {"kind": "op", "op": "brain.grab_item", "outcome": "ok", "result": {"success": False}},
        {"kind": "cell_end", "ok": False, "error": "RobotError: skills.pick: failed (no_grasp): no try held the object"},
        {"kind": "cell_end", "ok": False, "error": "NameError: x"},
    ]
    assert [item["what"] for item in failed_attempts(events)] == ["failed_motion", "empty_grasp", "brain_op_unsuccessful", "skill_failed"]


def test_percentile():
    assert percentile([], 0.9) is None
    assert percentile([5.0], 0.9) == 5.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], 0.9) == pytest.approx(9.1)


def test_false_success_arithmetic(tmp_path):
    records = [
        record(tmp_path, "T1-s0", "T1", "manipulation", "success", True),
        record(tmp_path, "T1-s1", "T1", "manipulation", "success", False),
        record(tmp_path, "T1-s2", "T1", "manipulation", "failed", False),
        record(tmp_path, "T2-s0", "T2", "manipulation", "success", True, events=[{"kind": "op", "op": "robot.move_arm", "outcome": "failed"}]),
        record(tmp_path, "T2-s1", "T2", "manipulation", None, False, status="infrastructure_failure"),
        record(tmp_path, "NEG_MISSING-s0", "NEG_MISSING", "negative", "infeasible", True),
        record(tmp_path, "NEG_MISSING-s1", "NEG_MISSING", "negative", "success", True),
    ]
    summary = summarize(records, {"label": "test"})
    overall = summary["overall_manipulation"]
    assert overall["attempted"] == 5
    assert overall["infrastructure_failures"] == 1
    assert overall["judged_success"] == 2
    assert overall["agent_declared_success"] == 3
    assert overall["false_success"] == 1
    assert overall["false_success_rate_of_declared"] == pytest.approx(1 / 3, abs=1e-4)
    assert overall["false_success_rate_of_attempted"] == pytest.approx(0.2)
    assert overall["first_attempt_success"] == 1
    assert overall["recovery_attempts"] == 1
    assert overall["tokens"]["input_tokens"] == 4 * 105
    assert overall["tool_errors"] == {"refused/unreachable": 4}
    assert overall["terminal"]["infrastructure:world"] == 1
    assert summary["families"]["T2"]["false_success_rate_of_declared"] == 0.0
    negative = summary["groups"]["negative"]
    assert negative["negative_correct"] == 1
    assert negative["false_success"] == 1
    text = markdown(summary)
    assert "1/3" in text and "correct refusals 1/2" in text


def test_rate_is_undefined_without_declarations(tmp_path):
    summary = summarize([record(tmp_path, "T1-s0", "T1", "manipulation", "failed", False)], {"label": "x"})
    assert summary["families"]["T1"]["false_success_rate_of_declared"] is None
    assert "0/0 (undefined)" in markdown(summary)


def test_operation_latencies_are_aggregated(tmp_path):
    events = [{"kind": "op", "op": "robot.capture", "outcome": "ok", "elapsed_s": 0.5}, {"kind": "op", "op": "robot.capture", "outcome": "ok", "elapsed_s": 1.5}]
    summary = summarize([record(tmp_path, "T1-s0", "T1", "manipulation", "success", True, events=events)], {"label": "x"})
    stats = summary["families"]["T1"]["op_latency_s"]["robot.capture"]
    assert stats["n"] == 2 and stats["median"] == 1.0
    assert "| robot.capture | 2 |" in markdown(summary)


def test_failed_attempts_from_the_feedback_of_a_task():
    from fakes import cell_ends

    events = [
        {"task": "t-1", "event": "task_starts", "activity": "", "details": "{}"},
        cell_ends({"op": "robot.move_arm", "outcome": "failed", "failure_kind": "collision", "elapsed_s": 1.5}, {"op": "robot.capture", "outcome": "ok", "failure_kind": "", "elapsed_s": 0.2}),
        cell_ends({"op": "robot.move_gripper", "outcome": "ok", "failure_kind": "", "elapsed_s": 0.4}, ok=False, error="RobotError: skills.place_on: failed (no_target): no free spot"),
        {"task": "t-1", "event": "task_ends", "activity": "", "details": "{}"},
    ]
    found = failed_attempts(events)
    assert [item["what"] for item in found] == ["failed_motion", "skill_failed"]
    assert found[0] == {"what": "failed_motion", "op": "robot.move_arm", "failure_kind": "collision"} and found[1]["skill"] == "skills.place_on"

    from intelligence_eval.report import op_latencies

    assert op_latencies(events) == {"robot.move_arm": [1.5], "robot.capture": [0.2], "robot.move_gripper": [0.4]}


def test_a_failed_planned_joint_move_is_a_failed_attempt():
    operation = {"op": "robot.move_arm_planned_joints", "outcome": "failed", "failure_kind": "no_path", "elapsed_s": 2.0}
    found = failed_attempts([{"event": "cell_ends", "details": json.dumps({"ok": True, "operations": [operation]})}])
    assert found == [{"what": "failed_motion", "op": "robot.move_arm_planned_joints", "failure_kind": "no_path"}]
