"""The endpoints of the cameras and the lidars of the robots standing."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest
from robot_description_py import model

from sim_robot_core.models import shipped_entry
from sim_robot_core.registry import Caller, Robot
from sim_robot_core.sensors import LIDARS, RGB_CAMERAS, RGBD_CAMERAS, SensorEndpoints, sensors_of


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

    def link(self, slot: str, copy: str | None, part: str, linked: bool = True) -> None:
        name = Name(slot, copy, part)
        (endpoint,) = [e for e in self.groups[copy].opened if e.name == name]
        endpoint.linked = linked


class Topic:
    def __init__(self, name: str) -> None:
        self._name = name

    async def declare_publisher(self, runner: Runner, endpoint: Endpoint) -> tuple:
        runner.log.append(("declare", self._name, endpoint.name))
        return (self._name, endpoint.name)


@pytest.fixture(name="runner")
def runner_fixture() -> Runner:
    return Runner()


@pytest.fixture(name="sensors")
def sensors_fixture(runner) -> SensorEndpoints:
    topics = {
        RGB_CAMERAS: ("video_stream", "stream_info"),
        RGBD_CAMERAS: ("video_stream", "depth_stream"),
        LIDARS: ("scan_stream",),
    }
    return SensorEndpoints(
        runner, {slot: {name: Topic(name) for name in names} for slot, names in topics.items()}
    )


def test_an_engine_that_renders_no_camera_offers_its_lidars_alone():
    base = shipped_entry("botshare_base", model("botshare_base").description())
    assert sensors_of(base, renders=False) == {
        RGB_CAMERAS: [],
        RGBD_CAMERAS: [],
        LIDARS: ["lidar"],
    }


def test_a_robots_sensors_are_offered_once_each_of_their_topics_is_declared(runner, sensors):
    asyncio.run(sensors.offer(robot("alpha", "openarm_v2"), renders=True))

    assert runner.log[-1] == ("offer", "alpha")
    declared = {entry[1:] for entry in runner.log[:-1]}
    wrists = {Name(RGB_CAMERAS, "alpha", wrist) for wrist in ("wrist_left", "wrist_right")}
    chest = Name(RGBD_CAMERAS, "alpha", "chest")
    assert declared == {
        *((topic, wrist) for topic in ("video_stream", "stream_info") for wrist in wrists),
        *((topic, chest) for topic in ("video_stream", "depth_stream")),
    }
    assert sensors.of(RGBD_CAMERAS, "alpha", "chest").publishers == {
        "video_stream": ("video_stream", chest),
        "depth_stream": ("depth_stream", chest),
    }
    assert sensors.of(RGB_CAMERAS, "alpha", "chest") is None


def test_robots_of_one_model_are_linked_each_on_their_own(runner, sensors):
    async def both() -> None:
        await sensors.offer(robot("alpha", "so101"), renders=True)
        await sensors.offer(robot("bravo", "so101"), renders=True)

    asyncio.run(both())
    assert not sensors.is_linked(RGB_CAMERAS, "alpha", "wrist")

    runner.link(RGB_CAMERAS, "alpha", "wrist")
    assert sensors.is_linked(RGB_CAMERAS, "alpha", "wrist")
    assert not sensors.is_linked(RGB_CAMERAS, "bravo", "wrist")

    runner.link(RGB_CAMERAS, "alpha", "wrist", linked=False)
    assert not sensors.is_linked(RGB_CAMERAS, "alpha", "wrist")
    assert not sensors.is_linked(RGB_CAMERAS, "charlie", "wrist")


def test_every_sensor_something_reads_is_listed_with_its_robot(runner, sensors):
    async def offer() -> None:
        await sensors.offer(robot("alpha", "openarm_v2"), renders=True)
        await sensors.offer(robot("delta", "botshare_base"), renders=True)

    asyncio.run(offer())
    assert sensors.linked(RGB_CAMERAS, RGBD_CAMERAS, LIDARS) == set()

    runner.link(RGB_CAMERAS, "alpha", "wrist_left")
    runner.link(RGBD_CAMERAS, "alpha", "chest")
    runner.link(LIDARS, "delta", "lidar")
    assert sensors.linked(RGB_CAMERAS, RGBD_CAMERAS) == {("alpha", "wrist_left"), ("alpha", "chest")}
    assert sensors.linked(LIDARS) == {("delta", "lidar")}


def test_a_robot_outside_a_copy_offers_its_sensors_under_their_own_names(runner, sensors):
    asyncio.run(sensors.offer(robot("init_inst", "so101"), renders=True))
    runner.link(RGB_CAMERAS, None, "wrist")
    assert sensors.is_linked(RGB_CAMERAS, "init_inst", "wrist")


def test_a_robot_that_comes_back_waits_for_the_end_of_the_endpoints_it_had(runner, sensors):
    alpha = robot("alpha", "so101")

    async def leaves_and_comes_back() -> None:
        await sensors.offer(robot("bravo", "so101"), renders=True)
        await sensors.offer(alpha, renders=True)
        runner.link(RGB_CAMERAS, "alpha", "wrist")
        left = runner.groups["alpha"]

        sensors.withdraw(alpha)
        assert not sensors.is_linked(RGB_CAMERAS, "alpha", "wrist")
        assert sensors.of(RGB_CAMERAS, "bravo", "wrist") is not None

        coming_back = asyncio.create_task(sensors.offer(alpha, renders=True))
        while ("withdraw", "alpha") not in runner.log:
            await asyncio.sleep(0)
        assert runner.groups["alpha"] is left

        left.may_end.set()
        await coming_back
        assert runner.groups["alpha"] is not left

    asyncio.run(leaves_and_comes_back())
    assert sensors.of(RGB_CAMERAS, "alpha", "wrist") is not None
    assert not sensors.is_linked(RGB_CAMERAS, "alpha", "wrist")


def test_a_robot_whose_offer_failed_is_withdrawn(runner, sensors):
    alpha = robot("alpha", "so101")

    async def refused_then_offered() -> None:
        runner.refuses = RuntimeError("the daemon does not answer")
        with pytest.raises(RuntimeError, match="the daemon does not answer"):
            await sensors.offer(alpha, renders=True)
        runner.groups["alpha"].may_end.set()
        sensors.withdraw(alpha)
        runner.refuses = None
        await sensors.offer(alpha, renders=True)

    asyncio.run(refused_then_offered())
    assert runner.log[-1] == ("offer", "alpha")


def test_a_robot_that_was_never_offered_leaves_nothing_behind(runner, sensors):
    sensors.withdraw(robot("alpha", "so101"))
    assert runner.log == []
