"""Offline checks of where `skills.pick` closes on an object (pure numbers,
and a scripted one-armed robot, no simulator)."""

import math

import pytest

from brainlib import api, geometry, skills
from brainlib.errors import RobotError


def _numbers(top: float, bottom: float, width: float, length: float) -> dict:
    return {"x": 0.2, "y": -0.1, "top": top, "bottom": bottom, "width": width, "length": length, "yaw": 0.0, "label": "test"}


def test_an_apple_is_grasped_under_its_middle() -> None:
    """Scene A's apple as the chest camera measured it live
    (logs/slip_probe_1.log): grasped 4 mm above its middle it slid out of
    the jaws in 30 s; 8 mm under its middle it stayed in the hand."""
    apple = _numbers(0.4103, 0.3295, 0.0907, 0.0950)
    grasp_z, highest = skills._grasp_heights(apple, skills.GRASP_DEPTH_M)
    middle = (0.4103 + 0.3295) / 2
    assert math.isclose(grasp_z, middle - skills.ROUND_GRASP_UNDER_MIDDLE_M)
    assert math.isclose(grasp_z, 0.3619, abs_tol=5e-4)
    # The palm stays clear of the top.
    assert 0.4103 - grasp_z <= skills.PALM_ABOVE_GRASP_M
    # No higher: a line cut short closes 5 mm above where it stops, at the
    # middle or above it (`pick` goes there only as a last resort).
    assert highest == grasp_z
    assert highest + skills.LINE_REACH_MARGIN_M > middle - 0.5 * skills.ROUND_GRASP_UNDER_MIDDLE_M
    # A shallower depth asked for does not lift a round object's grasp above its middle.
    assert skills._grasp_heights(apple, 0.01) == (grasp_z, highest)


def test_a_tall_round_object_is_grasped_as_low_as_the_palm_allows() -> None:
    tall = _numbers(0.45, 0.33, 0.10, 0.10)  # 12 cm tall, 10 cm across
    grasp_z, highest = skills._grasp_heights(tall, skills.GRASP_DEPTH_M)
    assert math.isclose(grasp_z, 0.45 - skills.PALM_ABOVE_GRASP_M)
    assert math.isclose(highest, grasp_z)


def test_a_low_round_object_is_grasped_at_its_middle() -> None:
    tuna = _numbers(0.363, 0.33, 0.085, 0.086)  # a tuna can: 3.3 cm tall, 8.5 cm across
    grasp_z, highest = skills._grasp_heights(tuna, skills.GRASP_DEPTH_M)
    assert math.isclose(grasp_z, 0.3465)
    assert math.isclose(highest, 0.363 - skills.MIN_GRASP_DEPTH_M)


def test_other_objects_keep_the_depth_under_the_top() -> None:
    can = _numbers(0.431, 0.33, 0.068, 0.070)  # a soup can, taller than 1.3 times its width
    assert skills._grasp_heights(can, skills.GRASP_DEPTH_M) == (0.431 - skills.GRASP_DEPTH_M, 0.431 - skills.MIN_GRASP_DEPTH_M)
    box = _numbers(0.38, 0.33, 0.05, 0.15)  # elongated: across the narrow side, at most half the height down
    grasp_z, highest = skills._grasp_heights(box, skills.GRASP_DEPTH_M)
    assert math.isclose(grasp_z, 0.38 - 0.025) and math.isclose(highest, 0.38 - skills.MIN_GRASP_DEPTH_M)
    flat = _numbers(0.345, 0.33, 0.05, 0.15)  # 1.5 cm high: half its height, at least 1 cm above the bottom
    assert math.isclose(skills._grasp_heights(flat, skills.GRASP_DEPTH_M)[0], 0.34)


def test_a_small_ball_stays_a_centimetre_above_its_bottom() -> None:
    marble = _numbers(0.35, 0.33, 0.02, 0.02)
    assert math.isclose(skills._grasp_heights(marble, skills.GRASP_DEPTH_M)[0], 0.34)


class _PickTransport:
    """A one-armed robot for `skills.pick`: every pose is reachable by a
    plan, the straight line down from any arm configuration stops at
    `line_reach_z` (the joint limits), and the jaws close on the object at
    opening 0.33."""

    def __init__(self, line_reach_z: float) -> None:
        self.line_reach_z = line_reach_z
        self.position = [0.3, -0.2, 0.55]
        self.orientation = list(geometry.gripper_down_quaternion(0.0))
        self.opening = 1.0
        self.poses: dict[tuple, tuple[list, list]] = {}
        self.calls: list[tuple[str, dict]] = []

    def call(self, op: str, args: dict):
        self.calls.append((op, args))
        if op == "robot.info":
            return {"arms": [{"name": "right_arm", "gripper": "right_gripper", "grasp_link": "right_grasp", "gripper_links": ["right_finger"]}]}
        if op == "robot.state":
            arm = {"position": list(self.position), "orientation": list(self.orientation), "joints": [0.0] * 7}
            return {"arms": {"right_arm": arm}, "grippers": {"right_gripper": self.opening}}
        if op == "robot.move_gripper":
            self.opening = args["opening"] if args["opening"] > 0 else 0.33
            return {"final_opening": self.opening, "settled": True}
        if op == "robot.plan_arm_move":
            joints = [0.01 * (len(self.poses) + 1)] * 7
            orientation = list(args["orientation"] or self.orientation)
            self.poses[tuple(joints)] = (list(args["position"]), orientation)
            return {"reachable": True, "final_joint_positions": joints, "final_pose": {"position": list(args["position"]), "orientation": orientation}}
        if op == "robot.check_line":
            end = args["waypoints"][0]["position"]
            full = float(end[2]) >= self.line_reach_z
            z = float(end[2]) if full else self.line_reach_z
            return {"reachable": full, "fraction": 1.0 if full else 0.5, "final_pose": {"position": [end[0], end[1], z]}}
        if op == "robot.move_arm_planned_joints":
            self.position, self.orientation = self.poses[tuple(args["joint_positions"])]
            return {}
        if op in ("robot.move_arm_planned", "robot.move_arm"):
            self.position = list(args["position"])
            self.orientation = list(args["orientation"] or self.orientation)
            return {"final_pose": {"position": list(self.position), "orientation": list(self.orientation)}, "ended_on_contact": False}
        return {}  # the planner's scene

    def lines_down(self) -> list[dict]:
        return [args for op, args in self.calls if op == "robot.move_arm" and args["contact_gap_m"] > 0]


@pytest.fixture
def one_arm(monkeypatch):
    def install(line_reach_z: float) -> _PickTransport:
        transport = _PickTransport(line_reach_z)
        monkeypatch.setattr(api, "_transport", transport)
        monkeypatch.setattr(skills, "_arms", None)
        monkeypatch.setattr(skills, "_held", {})
        monkeypatch.setattr(skills, "_last_scene", None)
        monkeypatch.setattr(skills.time, "sleep", lambda seconds: None)
        return transport

    return install


# Scene A's apple, put down at (0.302, -0.200) by the first place of
# tests/live/test_brainlib_live.py::test_place_at_release_and_clear; there
# the right arm's line down stops at 0.381 in every jaw heading (live run 9).
APPLE_AT_THE_RIGHT_EDGE = {"center": [0.302, -0.200, 0.37], "top_z": 0.4103, "bottom_z": 0.3295, "size_minor": 0.0907, "size_major": 0.0950, "yaw": 0.0, "label": "apple"}


def test_a_round_object_whose_lines_stop_above_its_middle_is_grasped_as_a_last_resort(one_arm) -> None:
    transport = one_arm(line_reach_z=0.381)
    result = skills.pick(APPLE_AT_THE_RIGHT_EDGE, arm="right_arm")
    shallow = 0.381 + skills.LINE_REACH_MARGIN_M
    assert math.isclose(result["grasp_point"][2], shallow, abs_tol=1e-6)
    assert [down["position"][2] for down in transport.lines_down()] == [pytest.approx(shallow)]
    notes = result["attempts"]
    skipped = [index for index, note in enumerate(notes) if "deep enough" in note]
    last = [index for index, note in enumerate(notes) if "last resort" in note]
    # The three tries (free heading, 0 and 180 deg) first skip it; then the
    # deepest runs again with the configuration sampled before.
    assert len(skipped) == 3 and len(last) == 1 and last[0] > skipped[-1]
    assert "+0.016 m from the middle" in notes[last[0]]
    plans = [op for op, _ in transport.calls if op == "robot.plan_arm_move"]
    assert len(plans) == skills.CONFIGURATION_SAMPLES + 2 + 2
    assert "right_gripper" in skills._held


def test_a_round_object_whose_lines_stop_too_near_its_top_is_not_grasped(one_arm) -> None:
    transport = one_arm(line_reach_z=0.392)  # closing 0.397, 1.3 cm under the top
    with pytest.raises(RobotError) as raised:
        skills.pick(APPLE_AT_THE_RIGHT_EDGE, arm="right_arm")
    assert raised.value.failure_kind == "no_grasp"
    assert transport.lines_down() == []
    assert "last resort" not in raised.value.message


def test_a_line_that_reaches_under_the_middle_needs_no_last_resort(one_arm) -> None:
    transport = one_arm(line_reach_z=0.300)
    result = skills.pick(APPLE_AT_THE_RIGHT_EDGE, arm="right_arm")
    grasp_z, _ = skills._grasp_heights(skills._target_numbers(APPLE_AT_THE_RIGHT_EDGE), skills.GRASP_DEPTH_M)
    assert math.isclose(result["grasp_point"][2], grasp_z, abs_tol=1e-6)
    assert not any("last resort" in note or "deep enough" in note for note in result["attempts"])
    assert len(transport.lines_down()) == 1
    # The first sample's line reached: one dry run, no other heading.
    assert [op for op, _ in transport.calls].count("robot.plan_arm_move") == 1


BOX = {"center": [0.30, -0.20, 0.36], "top_z": 0.41, "bottom_z": 0.33, "size_minor": 0.05, "size_major": 0.15, "yaw": 0.0, "label": "box"}


def test_an_elongated_object_closes_where_its_line_stops(one_arm) -> None:
    """Not round, asked 4 cm deep (grasp point 0.370): a line cut short at
    0.380 closes 5 mm above it (0.385, 2.5 cm under the top, within
    MIN_GRASP_DEPTH_M), on the first try."""
    transport = one_arm(line_reach_z=0.38)
    result = skills.pick(BOX, arm="right_arm", grasp_depth_m=0.04)
    assert math.isclose(result["grasp_point"][2], 0.385, abs_tol=1e-6)
    assert not any("last resort" in note for note in result["attempts"])
    assert len(transport.lines_down()) == 1
    assert any("stays inside the joint limits to 0.380 only" in note for note in result["attempts"])


def test_with_the_default_depth_a_line_short_of_the_grasp_point_is_skipped(one_arm) -> None:
    """Default depth (grasp point 0.385): a line that stops at 0.387 would
    close at 0.392, under 2 cm from the top, so no try goes down."""
    transport = one_arm(line_reach_z=0.387)
    with pytest.raises(RobotError) as raised:
        skills.pick(BOX, arm="right_arm")
    assert raised.value.failure_kind == "no_grasp"
    assert transport.lines_down() == []
