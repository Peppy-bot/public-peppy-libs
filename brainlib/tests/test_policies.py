"""The `peppy_brain.pick_place` policy's verification, with a fake host for the
backend's answers and fake chest observations: a separate instance on the
target, and a stack (the item on a small target, merged into one instance)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from brainlib import api, policies, skills
from brainlib.errors import RobotError

TABLE_Z = 0.313
ITEM_POINT = [0.337, 0.142, 0.380]
TARGET_POINT = [0.303, -0.032, 0.359]


def instance(id: int, x: float, y: float, height: float, size: float = 0.05) -> SimpleNamespace:
    return SimpleNamespace(
        id=id,
        center=np.array([x, y, TABLE_Z + height / 2]),
        top_z=TABLE_Z + height,
        bottom_z=TABLE_Z,
        height_m=height,
        size_major=size,
        size_minor=size,
    )


def observation(capture: int, *instances: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(scene=SimpleNamespace(capture_index=capture, instances=list(instances)))


def mug() -> SimpleNamespace:
    return instance(9, 0.293, -0.188, 0.080, 0.09)


def before_scene(item_height: float = 0.050) -> SimpleNamespace:
    """Scene E before the grab: the cube, the tuna can (3.3 cm tall), the mug."""
    return observation(100, instance(1, 0.352, 0.147, item_height), instance(2, 0.311, -0.032, 0.033, 0.085), mug())


class Host:
    """Answers the backend's operations as a successful grab and place would."""

    def __init__(self, calls: list[str]):
        self.calls = calls

    def call(self, op, args):
        self.calls.append(op)
        if op == "session.capabilities":
            return {"brain_backend": "on", "brain_backend_reason": ""}
        if op == "brain.identify_item":
            cube = "block" in args["description"]
            point = ITEM_POINT if cube else TARGET_POINT
            return {"item_id": "red_block_1" if cube else "tuna_can_1", "item_point": {"position": point}}
        if op == "brain.grab_item":
            return {"gripper_name": "right_gripper"}
        if op == "brain.place_item":
            return {"ok": True}
        return None


@pytest.fixture
def run_policy(monkeypatch):
    calls: list[str] = []
    api.set_transport(Host(calls))

    def run(*observations):
        queue = list(observations)

        def observe(**kwargs):
            calls.append(f"observe: {kwargs.get('caption', '')}")
            if not queue:
                raise AssertionError("an observation more than expected")
            next_one = queue.pop(0)
            if isinstance(next_one, Exception):
                raise next_one
            return next_one

        monkeypatch.setattr(skills, "observe", observe)
        result = policies.run("peppy_brain.pick_place", item="red block", target="tuna can")
        assert not queue, "an expected observation was not taken"
        return result

    yield run, calls
    api.set_transport(None)


def test_the_observation_before_comes_before_the_grab(run_policy) -> None:
    run, calls = run_policy
    run(before_scene(), observation(101, instance(2, 0.312, -0.031, 0.083, 0.085), mug()))
    order = [call for call in calls if call.startswith(("observe", "brain.grab_item", "brain.place_item"))]
    assert order == ["observe: before the Peppy brain backend's grab", "brain.grab_item", "brain.place_item", "observe: after the Peppy brain backend's place"]


def test_a_stack_merged_into_one_instance_is_recognised(run_policy) -> None:
    run, _ = run_policy
    result = run(before_scene(), observation(101, instance(2, 0.312, -0.031, 0.083, 0.085), mug()))
    assert result.outcome == "success", result.evidence
    for text in ("capture 100", "capture 101", "top at 0.346 m", "top at 0.396 m", "0.050 m tall", "(0.352, 0.147)", "no instance within 0.025 m of the item's starting place"):
        assert text in result.evidence


def test_a_merged_instance_without_enough_rise_is_uncertain(run_policy) -> None:
    run, _ = run_policy
    result = run(before_scene(), observation(101, instance(2, 0.312, -0.031, 0.045, 0.085), mug()))
    assert result.outcome == "uncertain"
    assert "no separate object" in result.evidence and "rose 0.012 m" in result.evidence and "less than half the item's height 0.050 m" in result.evidence


def test_the_item_still_at_its_start_is_uncertain(run_policy) -> None:
    run, _ = run_policy
    result = run(before_scene(), observation(101, instance(1, 0.351, 0.146, 0.050), instance(2, 0.312, -0.031, 0.083, 0.085), mug()))
    assert result.outcome == "uncertain"
    assert "instance 1 remains at the item's starting place" in result.evidence


def test_a_tall_item_merged_beside_the_target_is_uncertain(run_policy) -> None:
    """An 8 cm item standing against the 3.3 cm can: the merged top rises more
    than half the item's height, but the instance is no taller than the item."""
    run, _ = run_policy
    result = run(before_scene(item_height=0.080), observation(101, instance(2, 0.330, -0.010, 0.080, 0.11), mug()))
    assert result.outcome == "uncertain"
    assert "the item may stand beside the target" in result.evidence


def test_a_merged_instance_off_the_target_is_uncertain(run_policy) -> None:
    run, _ = run_policy
    result = run(before_scene(), observation(101, instance(2, 0.311, 0.020, 0.083, 0.085), mug()))
    assert result.outcome == "uncertain"
    assert "from the target's centre before" in result.evidence


def test_items_merged_before_the_grab_give_no_stack() -> None:
    """Item and target close enough to be the nearest instance to both points."""
    merged = instance(1, 0.320, 0.050, 0.050, 0.15)
    stacked, why = policies._stack_check(observation(100, merged), merged, merged, observation(101, instance(2, 0.320, 0.050, 0.083, 0.15)), instance(2, 0.320, 0.050, 0.083, 0.15))
    assert not stacked
    assert why == "capture 100 before the grab shows the item and the target as one instance"


def test_no_object_at_the_item_point_before_gives_no_stack(run_policy) -> None:
    run, _ = run_policy
    without_item = observation(100, instance(2, 0.311, -0.032, 0.033, 0.085), mug())
    result = run(without_item, observation(101, instance(2, 0.312, -0.031, 0.083, 0.085), mug()))
    assert result.outcome == "uncertain"
    assert "capture 100 before the grab shows no object where the backend saw the item" in result.evidence


def test_no_observation_before_the_grab_gives_no_stack(run_policy) -> None:
    run, _ = run_policy
    failure = RobotError("robot.capture", "failed", "timeout", "no frame")
    result = run(failure, observation(101, instance(2, 0.312, -0.031, 0.083, 0.085), mug()))
    assert result.outcome == "uncertain"
    assert "no observation before the grab to check a stack" in result.evidence
    assert result.details["before_error"]["operation"] == "robot.capture"


def test_a_separate_instance_on_the_target_is_success_as_before(run_policy) -> None:
    run, _ = run_policy
    after = observation(101, instance(1, 0.320, -0.025, 0.050, 0.03), instance(2, 0.311, -0.032, 0.033, 0.085), mug())
    result = run(before_scene(), after)
    assert result.outcome == "success"
    assert result.evidence.startswith("capture 101: instance 1 stands at (0.320, -0.025), within the target's footprint")


def test_skills_pick_place_places_with_the_arm_that_picked_and_skips_a_busy_arm(monkeypatch) -> None:
    # The left gripper still holds an object from an earlier pick and the
    # target is on the left: the pick is left to `skills.pick` (which takes
    # the free right arm), and the place names the arm the pick used.
    calls: list[tuple] = []
    monkeypatch.setattr(skills, "holding", lambda: {"left_gripper": {"arm": "left_arm"}})
    monkeypatch.setattr(api.robot, "plan_arm_move", lambda *args, **kwargs: {"reachable": True})

    def pick(item, *, arm=None):
        calls.append(("pick", arm))
        return {"arm": "right_arm", "gripper": "right_gripper"}

    def place_on(target, *, arm=None):
        calls.append(("place_on", arm))
        return {"arm": arm}

    monkeypatch.setattr(skills, "pick", pick)
    monkeypatch.setattr(skills, "place_on", place_on)
    monkeypatch.setattr(skills, "observe", lambda **kwargs: observation(101, instance(1, 0.30, 0.10, 0.05), instance(5, 0.30, 0.10, 0.03, 0.085)))
    item = instance(1, 0.35, -0.10, 0.05)
    target = instance(2, 0.30, 0.10, 0.03, 0.085)
    result = policies.skills_pick_place(item, target)
    assert calls == [("pick", None), ("place_on", "right_arm")]
    assert result.details["arm"] is None
