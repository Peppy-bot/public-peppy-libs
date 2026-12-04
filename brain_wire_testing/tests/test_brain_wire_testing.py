"""The helpers apart from a node: each harness has its own limbs, a
target's defaults, the end of a goal, the answers to the lookups, and the
wait for the robot, which reads each answer of the brain. A fake peppygen
stands in for the generated modules of a node; the suites of the brain
nodes run every helper against their own."""

import asyncio
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Optional

import pytest

import brain_wire_testing as wire
from brain_core.perception.geometry import NOT_DESCRIBED


class Harness:
    """A harness as the limbs know it: a key, held weakly."""


def test_each_harness_has_its_own_limbs_from_the_rest_pose():
    first, second = Harness(), Harness()
    wire.limbs_of(first).left_opening = 0.2
    assert wire.limbs_of(first) is wire.limbs_of(first)
    assert wire.limbs_of(second) == wire.FakeLimbs() and wire.limbs_of(first).left_opening == 0.2


@dataclass
class Target:
    frame: Optional[str]
    timestamp: Optional[float]
    position: list
    orientation: Optional[list]


def test_a_target_is_in_the_robot_frame_at_the_latest_time_unless_it_names_others():
    assert wire.target((0.5, 0.1, 0.75), record=Target) == Target("base_link", None, [0.5, 0.1, 0.75], None)
    assert wire.target([1, 2, 3], (0, 0, 0, 1), "odom", 2.5, record=Target) == Target("odom", 2.5, [1, 2, 3], [0, 0, 0, 1])


@dataclass(frozen=True)
class Failure:
    kind: str
    message: str


class FakeGoal:
    """A goal the fake fixture sent: accepted with the result `data`, or
    refused with `refusal`."""

    def __init__(self, *, data=None, refusal=None) -> None:
        self.accepted = refusal is None
        self.refusal = refusal
        self._data = data

    async def get_result(self, timeout: float):
        return SimpleNamespace(status="completed", data=self._data, failure=None, cancel_reason=None)


class FakeGrabFixture:
    """grab_item's fixture: each goal sent takes the next of `goals`, and
    the requests are kept in `sent`."""

    ResultStatus = SimpleNamespace(COMPLETED="completed")
    Failure = Failure

    def __init__(self, *goals: FakeGoal) -> None:
        self.goals = list(goals)
        self.sent: list = []

    async def send_goal(self, h, request, timeout: float) -> FakeGoal:
        self.sent.append(request)
        return self.goals.pop(0)


def test_a_completed_goal_gives_its_result_and_a_refused_one_its_failure():
    done = SimpleNamespace(success=True, message="")
    assert asyncio.run(wire.result_of(FakeGrabFixture(FakeGoal(data=done)), None, "request")) is done
    refused = Failure("rejected", "gripper 'claw' is unknown")
    assert asyncio.run(wire.refusal_of(FakeGrabFixture(FakeGoal(refusal=refused)), None, "request")) == refused


@pytest.fixture
def fake_peppygen(monkeypatch):
    """The two generated modules the wait for the robot reads, grab_item's
    request records and its fixture, installed as peppygen's; the fixture's
    goals are the test's to give."""
    grab_item = SimpleNamespace(
        GoalRequestData=lambda **fields: SimpleNamespace(**fields),
        GoalRequestDataTarget=lambda **fields: SimpleNamespace(**fields),
    )
    fixture = FakeGrabFixture()
    modules = {
        "peppygen": ModuleType("peppygen"),
        "peppygen.exposed_actions": ModuleType("peppygen.exposed_actions"),
        "peppygen.exposed_actions.item_manipulation": ModuleType("peppygen.exposed_actions.item_manipulation"),
        "peppygen.fixtures": ModuleType("peppygen.fixtures"),
        "peppygen.fixtures.exposed_actions": ModuleType("peppygen.fixtures.exposed_actions"),
        "peppygen.fixtures.exposed_actions.item_manipulation": ModuleType("peppygen.fixtures.exposed_actions.item_manipulation"),
    }
    modules["peppygen.exposed_actions.item_manipulation"].grab_item = grab_item
    modules["peppygen.fixtures.exposed_actions.item_manipulation"].grab_item = fixture
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return fixture


NOT_YET = SimpleNamespace(success=False, message=NOT_DESCRIBED)
UNKNOWN_ODOM = Failure("unknown_frame", "the target: no transform names odom")


def test_the_wait_for_the_robot_sends_a_grab_in_an_unplaced_frame_until_the_brain_refuses_it_for_that_frame(fake_peppygen):
    fake_peppygen.goals = [FakeGoal(data=NOT_YET), FakeGoal(data=NOT_YET), FakeGoal(refusal=UNKNOWN_ODOM)]
    asyncio.run(wire.once_the_brain_knows_the_robot(None))
    assert len(fake_peppygen.sent) == 3
    assert {(request.target.frame, request.target.timestamp) for request in fake_peppygen.sent} == {("odom", 1.0)}


def test_the_wait_for_the_robot_fails_naming_what_the_brain_never_said(fake_peppygen, monkeypatch):
    monkeypatch.setattr(wire, "ATTEMPTS", 3)
    fake_peppygen.goals = [FakeGoal(data=NOT_YET)] * 3
    with pytest.raises(AssertionError, match=f"never refused a grab in 'odom' with unknown_frame: each of 3 grabs ended with '{NOT_DESCRIBED}'"):
        asyncio.run(wire.once_the_brain_knows_the_robot(None))


@pytest.mark.parametrize("answer", [
    FakeGoal(refusal=Failure("rejected", "gripper 'left_gripper' is unknown")),
    FakeGoal(data=SimpleNamespace(success=False, message="grab_item is running")),
])
def test_the_wait_for_the_robot_fails_at_any_other_answer(fake_peppygen, answer):
    fake_peppygen.goals = [answer]
    with pytest.raises(AssertionError):
        asyncio.run(wire.once_the_brain_knows_the_robot(None))


class FakeLookups:
    """transform_lookup's mocked service: each request the brain makes takes
    the next of `requests`, the answers are kept in `answers`, and an empty
    queue is the harness stopping its mocks."""

    def __init__(self, *requests) -> None:
        self.requests = list(requests)
        self.answers: list = []

    async def next_request(self, timeout: float):
        if not self.requests:
            raise TimeoutError("the harness stopped its mocks")
        return self.requests.pop(0), self

    async def respond(self, response) -> None:
        self.answers.append(response)

    async def respond_failure(self, kind, message: str) -> None:
        self.answers.append((kind, message))


def test_the_lookups_place_each_camera_and_the_robot_frame_and_no_other(monkeypatch):
    lookup_transform = SimpleNamespace(
        FailureKind=SimpleNamespace(UNKNOWN_FRAME="unknown_frame"), ResponseData=lambda **fields: SimpleNamespace(**fields)
    )
    modules = {
        "peppygen": ModuleType("peppygen"),
        "peppygen.consumed_services": ModuleType("peppygen.consumed_services"),
        "peppygen.consumed_services.transform_lookup": ModuleType("peppygen.consumed_services.transform_lookup"),
    }
    modules["peppygen.consumed_services.transform_lookup"].lookup_transform = lookup_transform
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    lookups = FakeLookups(
        SimpleNamespace(target_frame="base_link", source_frame="chest_optical", target_timestamp=2.5),
        SimpleNamespace(target_frame="base_link", source_frame="base_link", target_timestamp=None),
        SimpleNamespace(target_frame="base_link", source_frame="odom", target_timestamp=2.5),
    )
    harness = Harness()
    harness.mocks = SimpleNamespace(deps=SimpleNamespace(transform_lookup=SimpleNamespace(lookup_transform=lookups)))

    async def answered():
        await wire.answer_lookups(harness, {"chest": ("chest_optical", [0.1, 0.0, 0.5], [0.0, 0.0, 0.0, 1.0])})

    asyncio.run(answered())
    camera, robot, odom = lookups.answers
    assert (camera.child_frame, camera.timestamp, camera.position) == ("chest_optical", 2.5, [0.1, 0.0, 0.5])
    assert (robot.child_frame, robot.position, robot.orientation) == ("base_link", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    assert odom == ("unknown_frame", "no transform names odom")
