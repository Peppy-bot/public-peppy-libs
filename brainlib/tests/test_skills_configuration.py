"""Offline checks of how the skills choose the arm configuration above a
grasp or release point (scripted planner answers, no robot)."""

import math

from brainlib import api, geometry, skills

DOWN = [1.0, 0.0, 0.0, 0.0]


class _ScriptedTransport:
    """Answers `robot.plan_arm_move` and `robot.check_line` from lists, in order."""

    def __init__(self, plans: list[dict], lines: list[dict]) -> None:
        self.plans = list(plans)
        self.lines = list(lines)
        self.calls: list[tuple[str, dict]] = []

    def call(self, op: str, args: dict):
        self.calls.append((op, args))
        if op == "robot.plan_arm_move":
            return self.plans.pop(0)
        if op == "robot.check_line":
            return self.lines.pop(0)
        return {}


def _plan(joints: list[float]) -> dict:
    return {"reachable": True, "final_joint_positions": joints, "final_pose": {"position": [0.3, 0.0, 0.45], "orientation": DOWN}}


def _line(fraction: float, z: float) -> dict:
    return {"reachable": fraction >= 0.999, "fraction": fraction, "final_pose": {"position": [0.3, 0.0, z], "orientation": DOWN}}


def _choose(transport: _ScriptedTransport, notes: list[str]) -> dict | None:
    api.set_transport(transport)
    try:
        return skills._configuration_for_line("right_arm", [0.3, 0.0, 0.45], DOWN, "z", [0.3, 0.0, 0.36], notes)
    finally:
        api.set_transport(None)


def test_the_first_sample_whose_line_reaches_is_kept() -> None:
    transport = _ScriptedTransport([_plan([0.1] * 7)], [_line(1.0, 0.36)])
    notes: list[str] = []
    choice = _choose(transport, notes)
    assert choice is not None and choice["full"] and choice["samples"] == 1
    assert choice["joints"] == [0.1] * 7 and choice["orientation"] == DOWN
    (_, line_args) = transport.calls[1]
    assert line_args["start_joint_positions"] == [0.1] * 7
    assert line_args["waypoints"][0]["orientation"] == DOWN and line_args["avoid_collisions"] is False
    assert notes == []


def test_a_configuration_whose_line_leaves_the_limits_is_passed_over() -> None:
    transport = _ScriptedTransport([_plan([0.1] * 7), _plan([0.2] * 7)], [_line(0.4, 0.42), _line(1.0, 0.36)])
    notes: list[str] = []
    choice = _choose(transport, notes)
    assert choice is not None and choice["full"] and choice["joints"] == [0.2] * 7 and choice["samples"] == 2
    assert len(notes) == 1 and "sampled 2 arm configurations" in notes[0]


def test_without_a_full_line_the_deepest_sample_is_returned() -> None:
    plans = [_plan([0.1 * k] * 7) for k in range(1, 5)]
    lines = [_line(0.3, 0.43), _line(0.7, 0.39), _line(0.5, 0.41), _line(0.0, 0.45)]
    notes: list[str] = []
    choice = _choose(_ScriptedTransport(plans, lines), notes)
    assert choice is not None and not choice["full"] and choice["samples"] == skills.CONFIGURATION_SAMPLES
    assert choice["joints"] == [0.2] * 7 and abs(choice["line_z"] - 0.39) < 1e-9
    assert "the deepest line down ends at 0.390" in notes[0]


def test_no_path_on_the_first_dry_run_leaves_it_to_the_planned_move() -> None:
    transport = _ScriptedTransport([{"reachable": False, "failure_kind": "unreachable", "message": "IK found no configuration"}], [])
    assert _choose(transport, []) is None
    assert [op for op, _ in transport.calls] == ["robot.plan_arm_move"]


def test_a_later_sample_without_a_path_is_skipped() -> None:
    plans = [_plan([0.1] * 7), {"reachable": False, "failure_kind": "unreachable", "message": "deadline"}, _plan([0.3] * 7)]
    lines = [_line(0.5, 0.41), _line(1.0, 0.36)]
    choice = _choose(_ScriptedTransport(plans, lines), [])
    assert choice is not None and choice["full"] and choice["joints"] == [0.3] * 7 and choice["samples"] == 3


def _heading_error(orientation, heading: float) -> float:
    return abs(geometry.wrap_angle(skills._heading_of(orientation) - heading))


def test_further_samples_turn_the_jaw_heading_of_the_first() -> None:
    """The planner answers one start and goal with the same configuration,
    so the samples after the first ask for other jaw headings: the first
    plan's heading turned by +90, -90 and 180 degrees, each fixed."""
    plans = [_plan([0.1 * k] * 7) for k in range(1, 5)]
    lines = [_line(0.3, 0.43), _line(0.4, 0.42), _line(0.5, 0.41), _line(0.6, 0.40)]
    transport = _ScriptedTransport(plans, lines)
    assert _choose(transport, [])["samples"] == skills.CONFIGURATION_SAMPLES == 4
    asked = [args for op, args in transport.calls if op == "robot.plan_arm_move"]
    assert asked[0]["free_axis"] == "z" and asked[0]["orientation"] == DOWN and asked[0]["planning_time_s"] == skills.PLANNING_TIME_S
    first = skills._heading_of(DOWN)  # the first plan's reached heading
    for args, turn in zip(asked[1:], (math.pi / 2, -math.pi / 2, math.pi), strict=True):
        assert args["free_axis"] == "none" and args["planning_time_s"] == skills.DRY_RUN_TIME_S
        assert _heading_error(args["orientation"], first + turn) < 1e-6


def test_a_fixed_heading_samples_only_its_half_turn() -> None:
    heading = 0.3
    orientation = list(geometry.gripper_down_quaternion(heading))
    transport = _ScriptedTransport([_plan([0.1] * 7), _plan([0.2] * 7)], [_line(0.3, 0.43), _line(0.5, 0.41)])
    api.set_transport(transport)
    try:
        choice = skills._configuration_for_line("right_arm", [0.3, 0.0, 0.45], orientation, "none", [0.3, 0.0, 0.36], [])
    finally:
        api.set_transport(None)
    assert choice is not None and choice["samples"] == 2 and not choice["full"] and choice["joints"] == [0.2] * 7
    asked = [args for op, args in transport.calls if op == "robot.plan_arm_move"]
    assert len(asked) == 2 and all(args["free_axis"] == "none" for args in asked)
    assert _heading_error(asked[0]["orientation"], heading) < 1e-6
    # The half turn of the asked heading (the jaws close along the same line).
    assert _heading_error(asked[1]["orientation"], heading + math.pi) < 1e-6


class _CarryTransport(_ScriptedTransport):
    """Also answers `robot.state` (the arm's joints and grasp point) and records the moves."""

    def __init__(self, plans: list[dict], lines: list[dict], joints: list[float]) -> None:
        super().__init__(plans, lines)
        self.joints = joints

    def call(self, op: str, args: dict):
        if op == "robot.state":
            self.calls.append((op, args))
            return {"arms": {"right_arm": {"joints": self.joints, "position": [0.3, 0.0, 0.45], "orientation": DOWN}}, "grippers": {"right_gripper": 0.3}}
        return super().call(op, args)


def test_a_carried_move_to_a_chosen_configuration_is_slowed_to_the_joint_speed() -> None:
    transport = _CarryTransport([], [], joints=[0.0] * 7)
    api.set_transport(transport)
    try:
        assert skills._move_to_configuration("right_arm", {"joints": [0.0, 1.5, 0, 0, 0, 0, -0.5]}, [], carrying=True)
        assert skills._move_to_configuration("right_arm", {"joints": [0.2] * 7}, [])
    finally:
        api.set_transport(None)
    moves = [args for op, args in transport.calls if op == "robot.move_arm_planned_joints"]
    assert abs(moves[0]["duration_s"] - 1.5 / skills.CARRY_JOINT_SPEED_RAD_S) < 1e-9
    assert moves[1]["duration_s"] == 0.0  # not carrying: the fastest


def test_a_place_moves_to_a_sampled_configuration_only_when_its_line_reaches() -> None:
    held = skills._Held("right_arm", "right_gripper", DOWN, 0.05, 0.08, 0.06, 0.3, length_m=0.06)
    lines = [_line(0.5, 0.41)] * skills.CONFIGURATION_SAMPLES
    transport = _CarryTransport([_plan([0.1 * k] * 7) for k in range(1, 5)], lines, joints=[0.0] * 7)
    api.set_transport(transport)
    try:
        assert skills._plan_carried(held, [0.3, 0.0, 0.45], None, [], [0.3, 0.0, 0.36]) is not None
    finally:
        api.set_transport(None)
    ops = [op for op, _ in transport.calls]
    assert "robot.move_arm_planned_joints" not in ops and "robot.move_arm_planned" in ops

    transport = _CarryTransport([_plan([0.1] * 7), _plan([0.4] * 7)], [_line(0.5, 0.41), _line(1.0, 0.36)], joints=[0.0] * 7)
    api.set_transport(transport)
    try:
        assert skills._plan_carried(held, [0.3, 0.0, 0.45], None, [], [0.3, 0.0, 0.36]) is not None
    finally:
        api.set_transport(None)
    moves = [args for op, args in transport.calls if op == "robot.move_arm_planned_joints"]
    assert len(moves) == 1 and moves[0]["joint_positions"] == [0.4] * 7 and moves[0]["duration_s"] > 0
    assert "robot.move_arm_planned" not in [op for op, _ in transport.calls]
