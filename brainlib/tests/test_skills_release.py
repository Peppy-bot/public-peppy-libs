"""Offline checks of how `skills.place_on` orders release points (pure geometry, no robot)."""

import math

from brainlib import skills
from brainlib.skills import _Held, _obstacle_numbers, _rect_distance, _release_points


def test_rect_distance_is_zero_inside_and_grows_outside() -> None:
    can = {"x": 0.0, "y": 0.0, "yaw": 0.0, "length": 0.08, "width": 0.04, "top": 0.43}
    assert _rect_distance(0.01, 0.01, can) == 0.0
    assert math.isclose(_rect_distance(0.10, 0.0, can), 0.06)
    assert math.isclose(_rect_distance(0.0, 0.10, can), 0.08)
    turned = dict(can, yaw=math.pi / 2)
    assert math.isclose(_rect_distance(0.0, 0.10, turned), 0.06)


def test_release_points_keep_clear_of_a_tall_neighbour_and_favour_the_arm_side() -> None:
    """Scene A as measured live (logs/diag_place_1.log): the right arm carries
    the apple (9 cm box) to the plate at (0.283, 0.140); the soup can's box at
    (0.166, 0.019), top 0.431, stands beside it. The planner refused (0.283,
    0.072) for the 4 cm clearance to the can; the first points must keep it."""
    can = {"x": 0.166, "y": 0.019, "yaw": -0.309, "length": 0.075, "width": 0.068, "top": 0.431}
    _obstacle_numbers["test-can"] = can
    try:
        held = _Held("right_arm", "right_gripper", [1.0, 0.0, 0.0, 0.0], 0.055, 0.08, 0.091, 0.3, obstacles=["test-can"], length_m=0.092)
        approach_bottom = 0.356 + skills.RELEASE_GAP_M + 0.06
        points = _release_points(held, 0.283, 0.140, 0.068, approach_bottom)
        clearance = skills.PLANNER_CLEARANCE_M
        for x, y in points[1:8]:
            assert _rect_distance(x, y, can) - 0.046 >= clearance, (x, y)
            assert math.hypot(x - 0.283, y - 0.140) <= 0.068 + 1e-9
        # Among the points clear of the can, the right arm's side (lower y) comes first.
        assert points[0] == (0.283, 0.140)  # the centre first
        # Then the points clear of the can, the right arm's side (lower y) first.
        assert points[1][1] < 0.140 - 0.05, points[1]
        assert all(y < 0.140 for _, y in points[1:6]), points[1:6]
        # The refused point is not among the first ones.
        assert all(math.hypot(x - 0.283, y - 0.072) > 0.01 for x, y in points[:8])
    finally:
        _obstacle_numbers.pop("test-can", None)


def test_a_low_neighbour_only_needs_room_beside_the_line_down() -> None:
    low = {"x": 0.0, "y": -0.10, "yaw": 0.0, "length": 0.06, "width": 0.06, "top": 0.34}
    _obstacle_numbers["test-low"] = low
    try:
        held = _Held("left_arm", "left_gripper", [1.0, 0.0, 0.0, 0.0], 0.05, 0.08, 0.06, 0.3, obstacles=["test-low"], length_m=0.06)
        points = _release_points(held, 0.0, 0.0, 0.05, approach_bottom=0.45)
        assert points[0] == (0.0, 0.0)
        # The left arm prefers higher y next.
        assert points[1][1] > 0.0
    finally:
        _obstacle_numbers.pop("test-low", None)


class _RecordingTransport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def call(self, op: str, args: dict):
        self.calls.append((op, args))
        return {}


def test_shrink_keeps_a_smaller_box_then_removes_it() -> None:
    from brainlib import api

    transport = _RecordingTransport()
    api.set_transport(transport)
    numbers = {"x": 0.2, "y": 0.0, "yaw": 0.0, "length": 0.10, "width": 0.08, "top": 0.43, "bottom": 0.33, "label": "can"}
    _obstacle_numbers["box-a"] = numbers
    skills._obstacle_xy["box-a"] = (0.2, 0.0)
    held = _Held("right_arm", "right_gripper", [1.0, 0.0, 0.0, 0.0], 0.05, 0.08, 0.06, 0.3, obstacles=["box-a", "box-b"], length_m=0.06)
    try:
        assert skills._shrink_obstacles(held, ["box-a"]) == 1
        (new_id,) = [object_id for object_id in held.obstacles if object_id != "box-b"]
        small = _obstacle_numbers[new_id]
        by = skills.PLANNER_CLEARANCE_M - skills.SHRUNK_CLEARANCE_M
        assert math.isclose(small["length"], 0.10 - 2 * by) and math.isclose(small["width"], 0.08 - 2 * by)
        assert math.isclose(small["top"], 0.43 - by)
        ops = [(op, [o["operation"] for o in args["objects"]]) for op, args in transport.calls]
        assert ops == [("planner.apply_collision_objects", ["remove", "add"])]  # one all-or-none batch
        added = transport.calls[0][1]["objects"][1]
        assert added["id"] == new_id and math.isclose(added["shapes"][0]["dimensions"][2], 0.43 - by - 0.33)
        # A second shrink of the same object removes it.
        transport.calls.clear()
        assert skills._shrink_obstacles(held, [new_id]) == 1
        assert held.obstacles == ["box-b"]
        assert [o["operation"] for o in transport.calls[0][1]["objects"]] == ["remove"]
    finally:
        api.set_transport(None)
        for key in list(_obstacle_numbers):
            if key == "box-a" or _obstacle_numbers[key].get("label") == "can":
                _obstacle_numbers.pop(key, None)
        skills._obstacle_xy.pop("box-a", None)


def test_points_overlapping_a_neighbour_are_left_out() -> None:
    """A flat item already lies at the plate's centre: no release point puts
    the held object on it."""
    flat = {"x": 0.30, "y": 0.10, "yaw": 0.0, "length": 0.06, "width": 0.06, "top": 0.345, "bottom": 0.335}
    _obstacle_numbers["test-flat"] = flat
    try:
        held = _Held("left_arm", "left_gripper", [1.0, 0.0, 0.0, 0.0], 0.05, 0.08, 0.06, 0.3, obstacles=["test-flat"], length_m=0.06)
        points = _release_points(held, 0.30, 0.10, 0.07, approach_bottom=0.42)
        assert (0.30, 0.10) not in points
        assert points and all(_rect_distance(x, y, flat) >= 0.03 for x, y in points)
    finally:
        _obstacle_numbers.pop("test-flat", None)


def test_reset_puts_the_full_size_boxes_back() -> None:
    from brainlib import api

    transport = _RecordingTransport()
    api.set_transport(transport)
    can = {"x": 0.2, "y": 0.0, "yaw": 0.0, "length": 0.07, "width": 0.07, "top": 0.43, "bottom": 0.33, "label": "can"}
    held = _Held("right_arm", "right_gripper", [1.0, 0.0, 0.0, 0.0], 0.05, 0.08, 0.06, 0.3, obstacles=["shrunk-can"], length_m=0.06)
    _obstacle_numbers["shrunk-can"] = dict(can, length=0.01, width=0.01, shrunk=True)
    try:
        skills._reset_obstacles(held, [can])
        (call,) = transport.calls
        assert [o["operation"] for o in call[1]["objects"]] == ["remove", "add"]
        (new_id,) = held.obstacles
        assert new_id != "shrunk-can" and _obstacle_numbers[new_id] == can
        assert call[1]["objects"][1]["shapes"][0]["dimensions"][:2] == [0.07, 0.07]
    finally:
        api.set_transport(None)
        for key in [k for k, v in _obstacle_numbers.items() if v.get("label") == "can"]:
            _obstacle_numbers.pop(key, None)


def test_a_shrink_that_changes_nothing_falls_through_to_the_bounded_path(monkeypatch) -> None:
    # The planner refuses the shrink's batch: `_move_planned` must not plan
    # from the same start again and again, but empty the map once and then
    # give up.
    import pytest

    from brainlib.errors import FAILED, RobotError

    plans: list[int] = []
    refreshed: list[int] = []

    def move_arm_planned(*args, **kwargs):
        plans.append(1)
        if len(plans) > 20:
            raise AssertionError("planned from the same start without end")
        raise RobotError("robot.move_arm_planned", FAILED, "start_in_collision", "the start touches box-a")

    monkeypatch.setattr(skills.robot, "move_arm_planned", move_arm_planned)
    monkeypatch.setattr(skills, "_shrink_obstacles", lambda held, touched: 0)
    monkeypatch.setattr(skills, "_refresh_map", lambda: refreshed.append(1))
    monkeypatch.setattr(skills, "_grasp_point", lambda state, arm: None)
    monkeypatch.setattr(skills.robot, "state", lambda: {})
    monkeypatch.setattr(skills.time, "sleep", lambda seconds: None)
    held = _Held("right_arm", "right_gripper", [1.0, 0.0, 0.0, 0.0], 0.05, 0.08, 0.06, 0.3, object_id="held", map_exempt=True, obstacles=["box-a"], length_m=0.06)
    with pytest.raises(RobotError) as caught:
        skills._move_planned("right_arm", [0.3, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0], free_axis="z", held=held)
    assert caught.value.failure_kind == "start_in_collision"
    assert len(plans) == 2 and len(refreshed) == 1
