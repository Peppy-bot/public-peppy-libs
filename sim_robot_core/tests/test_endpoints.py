"""The endpoints of the parts of the robots standing, and the commands their driven parts take."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from robot_description_py import model
from turns import Turn

from sim_robot_core.endpoints import RobotEndpoints, parts_of
from sim_robot_core.models import shipped_entry
from sim_robot_core.registry import Caller, Robot
from sim_robot_core.setpoints import Setpoints
from sim_robot_core.slots import (
    ARMS,
    BASES,
    DRIVEN_SLOTS,
    GRIPPERS,
    LIDARS,
    RGB_CAMERAS,
    RGBD_CAMERAS,
)


def robot(name: str, of_model: str, caller: str = "init_inst") -> Robot:
    entry = shipped_entry(of_model, model(of_model).description())
    return Robot(name=name, entry=entry, caller=Caller("sim16", caller))


@dataclass(frozen=True)
class Name:
    slot: str
    copy: str | None
    part: str


@dataclass
class Endpoint:
    name: Name
    linked: bool = False
    # The commands of the endpoint, as its subscription receives them.
    arrivals: asyncio.Queue = field(default_factory=asyncio.Queue)

    def is_linked(self) -> bool:
        return self.linked


@dataclass
class Group:
    runner: "Runner"
    copy: str | None
    opened: list[Endpoint]
    may_end: asyncio.Event = field(default_factory=asyncio.Event)

    def endpoints(self) -> list[Endpoint]:
        return self.opened

    async def offer(self) -> None:
        if self.runner.refuses is not None:
            raise self.runner.refuses
        self.runner.log.append(("offer", self.copy))

    async def withdraw(self) -> None:
        self.runner.log.append(("withdraw", self.copy))
        await self.may_end.wait()
        self.runner.groups.pop(self.copy)


class Runner:
    """A node whose endpoints of one copy are open once, as peppylib's are."""

    def __init__(self) -> None:
        self.groups: dict[str | None, Group] = {}
        self.log: list = []
        self.refuses: Exception | None = None

    def open_endpoints(self, copy, parts) -> Group:
        if copy in self.groups:
            raise RuntimeError(f"the endpoints of {copy} are open already")
        opened = [Endpoint(Name(slot, copy, part)) for slot in parts for part in parts[slot]]
        self.groups[copy] = Group(self, copy, opened)
        return self.groups[copy]

    def endpoint(self, slot: str, copy: str | None, part: str) -> Endpoint:
        name = Name(slot, copy, part)
        (endpoint,) = [e for e in self.groups[copy].opened if e.name == name]
        return endpoint

    def link(self, slot: str, copy: str | None, part: str, linked: bool = True) -> None:
        self.endpoint(slot, copy, part).linked = linked

    def cancellation_token(self) -> "Token":
        return Token()


class Token:
    def is_cancelled(self) -> bool:
        return False

    async def cancelled(self) -> None:
        await asyncio.Event().wait()


class Topic:
    def __init__(self, name: str) -> None:
        self._name = name

    async def declare_publisher(self, runner: Runner, endpoint: Endpoint) -> tuple:
        runner.log.append(("declare", self._name, endpoint.name))
        return (self._name, endpoint.name)


class Commands:
    """The generated module of a command topic, whose subscription hands over
    what the endpoint's queue receives."""

    async def subscribe(self, runner: Runner, endpoint: Endpoint) -> SimpleNamespace:
        runner.log.append(("subscribe", endpoint.name))
        return SimpleNamespace(next=endpoint.arrivals.get)


@pytest.fixture(name="runner")
def runner_fixture() -> Runner:
    return Runner()


@pytest.fixture(name="setpoints")
def setpoints_fixture() -> Setpoints:
    return Setpoints(lambda now_s: (round(now_s * 1e9), round(now_s * 1e9)))


@pytest.fixture(name="parts")
def parts_fixture(runner, setpoints) -> RobotEndpoints:
    topics = {
        ARMS: ("joint_states",),
        GRIPPERS: ("gripper_states",),
        BASES: ("joint_states",),
        RGB_CAMERAS: ("video_stream", "stream_info"),
        RGBD_CAMERAS: ("video_stream", "depth_stream"),
        LIDARS: ("scan_stream",),
    }
    return RobotEndpoints(
        runner,
        {slot: {name: Topic(name) for name in names} for slot, names in topics.items()},
        {slot: Commands() for slot in DRIVEN_SLOTS},
        setpoints,
    )


async def settle() -> None:
    """Lets every task take what is ready for it."""
    for _ in range(20):
        await asyncio.sleep(0)


def test_an_engine_that_renders_no_camera_offers_every_other_part():
    base = shipped_entry("botshare_base", model("botshare_base").description())
    assert parts_of(base, renders=False) == {
        ARMS: [],
        GRIPPERS: [],
        BASES: ["base"],
        RGB_CAMERAS: [],
        RGBD_CAMERAS: [],
        LIDARS: ["lidar"],
    }


def test_a_robots_parts_are_offered_together_once_each_of_their_topics_is_declared(runner, parts):
    asyncio.run(parts.offer(robot("alpha", "openarm_v2"), renders=True))

    assert runner.log[-1] == ("offer", "alpha")
    assert runner.log.count(("offer", "alpha")) == 1
    arms = {Name(ARMS, "alpha", arm) for arm in ("left_arm", "right_arm")}
    grippers = {Name(GRIPPERS, "alpha", gripper) for gripper in ("left_gripper", "right_gripper")}
    wrists = {Name(RGB_CAMERAS, "alpha", wrist) for wrist in ("wrist_left", "wrist_right")}
    chest = Name(RGBD_CAMERAS, "alpha", "chest")
    assert {entry[1:] for entry in runner.log if entry[0] == "declare"} == {
        *(("joint_states", arm) for arm in arms),
        *(("gripper_states", gripper) for gripper in grippers),
        *((topic, wrist) for topic in ("video_stream", "stream_info") for wrist in wrists),
        *((topic, chest) for topic in ("video_stream", "depth_stream")),
    }
    assert {entry[1] for entry in runner.log if entry[0] == "subscribe"} == arms | grippers
    assert parts.of(RGBD_CAMERAS, "alpha", "chest").publishers == {
        "video_stream": ("video_stream", chest),
        "depth_stream": ("depth_stream", chest),
    }
    assert parts.of(RGB_CAMERAS, "alpha", "chest") is None


def test_a_command_reaches_the_part_of_its_own_endpoint_alone(runner, parts, setpoints):
    """Two robots of one model with two arms each stand on one engine."""

    async def commanded() -> None:
        for name in ("alpha", "bravo"):
            await parts.offer(robot(name, "openarm_v2"), renders=True)
        arm = SimpleNamespace(positions=[0.5] * 7, velocities=[], timestamp=1.0)
        runner.endpoint(ARMS, "bravo", "left_arm").arrivals.put_nowait((Turn(), arm))
        gripper = SimpleNamespace(opening=0.25, max_effort=0.0)
        runner.endpoint(GRIPPERS, "alpha", "right_gripper").arrivals.put_nowait((Turn(), gripper))
        await settle()

    asyncio.run(commanded())
    arms = [(name, arm) for name in ("alpha", "bravo") for arm in ("left_arm", "right_arm")]
    assert [limb for limb in arms if setpoints.arm(*limb) is not None] == [("bravo", "left_arm")]
    grippers = [(name, side) for name in ("alpha", "bravo") for side in ("left_gripper", "right_gripper")]
    assert [limb for limb in grippers if setpoints.gripper(*limb) is not None] == [
        ("alpha", "right_gripper")
    ]


def test_a_robot_that_leaves_takes_no_command_from_then_on(runner, parts, setpoints):
    alpha = robot("alpha", "so101")

    async def commanded_as_it_leaves() -> None:
        await parts.offer(alpha, renders=True)
        endpoint = runner.endpoint(GRIPPERS, "alpha", "gripper")
        endpoint.arrivals.put_nowait((Turn(), SimpleNamespace(opening=0.5, max_effort=0.0)))
        parts.withdraw(alpha)
        await settle()

    asyncio.run(commanded_as_it_leaves())
    assert setpoints.gripper("alpha", "gripper") is None


def test_robots_of_one_model_are_linked_each_on_their_own(runner, parts):
    async def both() -> None:
        await parts.offer(robot("alpha", "so101"), renders=True)
        await parts.offer(robot("bravo", "so101"), renders=True)

    asyncio.run(both())
    assert not parts.is_linked(RGB_CAMERAS, "alpha", "wrist")

    runner.link(RGB_CAMERAS, "alpha", "wrist")
    assert parts.is_linked(RGB_CAMERAS, "alpha", "wrist")
    assert not parts.is_linked(RGB_CAMERAS, "bravo", "wrist")

    runner.link(RGB_CAMERAS, "alpha", "wrist", linked=False)
    assert not parts.is_linked(RGB_CAMERAS, "alpha", "wrist")
    assert not parts.is_linked(RGB_CAMERAS, "charlie", "wrist")


def test_every_part_something_is_linked_to_is_listed_with_its_robot(runner, parts):
    async def offer() -> None:
        await parts.offer(robot("alpha", "openarm_v2"), renders=True)
        await parts.offer(robot("delta", "botshare_base"), renders=True)

    asyncio.run(offer())
    assert parts.linked(RGB_CAMERAS, RGBD_CAMERAS, LIDARS) == set()

    runner.link(RGB_CAMERAS, "alpha", "wrist_left")
    runner.link(RGBD_CAMERAS, "alpha", "chest")
    runner.link(LIDARS, "delta", "lidar")
    assert parts.linked(RGB_CAMERAS, RGBD_CAMERAS) == {("alpha", "wrist_left"), ("alpha", "chest")}
    assert parts.linked(LIDARS) == {("delta", "lidar")}


def test_a_robot_outside_a_copy_offers_its_parts_under_their_own_names(runner, parts):
    asyncio.run(parts.offer(robot("init_inst", "so101"), renders=True))
    runner.link(RGB_CAMERAS, None, "wrist")
    assert parts.is_linked(RGB_CAMERAS, "init_inst", "wrist")


def test_a_robot_that_comes_back_waits_for_the_end_of_the_endpoints_it_had(runner, parts):
    alpha = robot("alpha", "so101")

    async def leaves_and_comes_back() -> None:
        await parts.offer(robot("bravo", "so101"), renders=True)
        await parts.offer(alpha, renders=True)
        runner.link(RGB_CAMERAS, "alpha", "wrist")
        left = runner.groups["alpha"]

        parts.withdraw(alpha)
        assert not parts.is_linked(RGB_CAMERAS, "alpha", "wrist")
        assert parts.of(RGB_CAMERAS, "bravo", "wrist") is not None

        coming_back = asyncio.create_task(parts.offer(alpha, renders=True))
        while ("withdraw", "alpha") not in runner.log:
            await asyncio.sleep(0)
        assert runner.groups["alpha"] is left

        left.may_end.set()
        await coming_back
        assert runner.groups["alpha"] is not left

    asyncio.run(leaves_and_comes_back())
    assert parts.of(RGB_CAMERAS, "alpha", "wrist") is not None
    assert not parts.is_linked(RGB_CAMERAS, "alpha", "wrist")


def test_a_robot_whose_offer_failed_is_withdrawn(runner, parts):
    alpha = robot("alpha", "so101")

    async def refused_then_offered() -> None:
        runner.refuses = RuntimeError("the daemon does not answer")
        with pytest.raises(RuntimeError, match="the daemon does not answer"):
            await parts.offer(alpha, renders=True)
        runner.groups["alpha"].may_end.set()
        parts.withdraw(alpha)
        runner.refuses = None
        await parts.offer(alpha, renders=True)

    asyncio.run(refused_then_offered())
    assert runner.log[-1] == ("offer", "alpha")


def test_a_robot_that_was_never_offered_leaves_nothing_behind(runner, parts):
    parts.withdraw(robot("alpha", "so101"))
    assert runner.log == []
