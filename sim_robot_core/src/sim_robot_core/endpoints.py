"""The endpoints that a simulation engine offers for the robots it stands.

An engine implements one contract per kind of part, each in a slot that offers
any number of named endpoints (sim_robot_core.slots): `joint_link` for the
arms and for the wheels of the bases, `gripper_link` for the grippers, and one
contract per kind of camera and lidar. An endpoint is one part of one robot,
named by the robot's copy and the part (`alpha.left_arm`), or by the part alone
for a robot launched outside a copy (`left_arm`). A backbone or a relay names
it in its link, `simulation_inst/arms/alpha.left_arm`.

The endpoints of a robot are offered as the robot stands and withdrawn as it
leaves (RobotEndpoints), and nothing else ends them: a scene that is composed
again around the robot, an initializer that takes its robot over, and a writer
or a reader that comes or goes leave them as they are. A sensor is rendered or
swept only while something is linked to its endpoint. A driven part takes the
commands of the one writer that has its endpoint, and gives its measurements
whether something writes or not.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field

from sim_robot_core.cameras import CameraConfig
from sim_robot_core.models import ModelEntry
from sim_robot_core.registry import Robot
from sim_robot_core.setpoints import Setpoints
from sim_robot_core.slots import DRIVEN_SLOTS, LIDARS, RGB_CAMERAS, RGBD_CAMERAS


def camera_slot(camera: CameraConfig) -> str:
    """The slot that offers `camera`, by whether it measures depth."""
    return RGB_CAMERAS if camera.depth is None else RGBD_CAMERAS


def parts_of(entry: ModelEntry, renders: bool) -> dict[str, list[str]]:
    """The names of the parts that a robot of the model `entry` offers, by
    slot. An engine that renders no camera offers none, so a relay linked to
    one is told so."""
    offered: dict[str, list[str]] = {
        **{slot: list(entry.driven_parts(slot)) for slot in DRIVEN_SLOTS},
        RGB_CAMERAS: [],
        RGBD_CAMERAS: [],
        LIDARS: [lidar.name for lidar in entry.lidars],
    }
    for camera in entry.cameras if renders else ():
        offered[camera_slot(camera)].append(camera.name)
    return offered


@dataclass(frozen=True)
class PartEndpoint:
    """One part of a robot standing, as the nodes linked to it reach it."""

    # The engine's endpoint, peppylib's DeviceEndpoint.
    endpoint: object
    # The publisher of each topic the engine emits of the part's contract, by
    # topic name.
    publishers: Mapping[str, object]

    def is_linked(self) -> bool:
        """Whether something is linked to the part now."""
        return self.endpoint.is_linked()


@dataclass(frozen=True)
class _Offered:
    """What one robot offers: its group of endpoints, and the tasks that take
    the commands of its driven parts."""

    group: object
    commands: list[asyncio.Task] = field(default_factory=list)


class RobotEndpoints:
    """The endpoints of every robot standing, by slot, robot and part.

    `topics` gives the generated modules of the topics the engine emits at each
    slot, by topic name, and `commands` the generated module of the topic each
    driven slot takes its commands on, which go to `setpoints`. Robots are
    offered and withdrawn on the node loop, and any thread reads the
    endpoints."""

    def __init__(
        self,
        node_runner,
        topics: Mapping[str, Mapping[str, object]],
        commands: Mapping[str, object],
        setpoints: Setpoints,
    ) -> None:
        self._node_runner = node_runner
        self._topics = topics
        self._commands = commands
        self._setpoints = setpoints
        # Replaced whole on the node loop, so the threads that render and step
        # the scene read it without a lock.
        self._parts: dict[tuple[str, str, str], PartEndpoint] = {}
        self._offered: dict[str, _Offered] = {}
        # The withdrawal in progress of each copy, whose endpoints open again
        # only once it is done.
        self._leaving: dict[str | None, asyncio.Future] = {}

    async def offer(self, robot: Robot, renders: bool) -> None:
        """Opens the endpoints of the parts of `robot`, which now stands, and
        offers them. A link that names a part the robot lacks is refused by
        then, and every other one of the robot's links reaches its endpoint."""
        leaving = self._leaving.get(robot.copy)
        if leaving is not None:
            await asyncio.wait({leaving})
        group = self._node_runner.open_endpoints(robot.copy, parts_of(robot.entry, renders))
        offered = self._offered[robot.name] = _Offered(group)
        endpoints = group.endpoints()
        parts = await asyncio.gather(*(self._declare(endpoint) for endpoint in endpoints))
        for endpoint in endpoints:
            if endpoint.name.slot in DRIVEN_SLOTS:
                offered.commands.append(await self._take_commands(robot, endpoint))
        self._parts = {
            **self._parts,
            **{
                (endpoint.name.slot, robot.name, endpoint.name.part): part
                for endpoint, part in zip(endpoints, parts, strict=True)
            },
        }
        await group.offer()

    def withdraw(self, robot: Robot) -> None:
        """Takes the parts of `robot` out: from this call on none of them is
        read as linked and none takes a command. The end of their endpoints
        goes on by itself, and `offer` waits for it when the copy comes
        back."""
        self._parts = {key: part for key, part in self._parts.items() if key[1] != robot.name}
        offered = self._offered.pop(robot.name, None)
        if offered is None:
            return
        for commands in offered.commands:
            commands.cancel()
        leaving = asyncio.ensure_future(offered.group.withdraw())
        self._leaving[robot.copy] = leaving
        leaving.add_done_callback(lambda ended: self._left(robot.copy, ended))

    def of(self, slot: str, robot: str, part: str) -> PartEndpoint | None:
        """The endpoint of `robot`'s `part` on `slot`, or None while the robot
        offers none by that name."""
        return self._parts.get((slot, robot, part))

    def is_linked(self, slot: str, robot: str, part: str) -> bool:
        """Whether something is linked to `robot`'s `part` now."""
        offered = self.of(slot, robot, part)
        return offered is not None and offered.is_linked()

    def linked(self, *slots: str) -> set[tuple[str, str]]:
        """Every part of `slots` that something is linked to now, as (robot,
        part)."""
        return {
            (robot, name)
            for (slot, robot, name), part in self._parts.items()
            if slot in slots and part.is_linked()
        }

    async def _declare(self, endpoint) -> PartEndpoint:
        topics = self._topics[endpoint.name.slot]
        publishers = await asyncio.gather(
            *(topic.declare_publisher(self._node_runner, endpoint) for topic in topics.values())
        )
        return PartEndpoint(endpoint, dict(zip(topics, publishers, strict=True)))

    async def _take_commands(self, robot: Robot, endpoint) -> asyncio.Task:
        """Subscribes to the commands of a driven part, and starts the task
        that hands them to the setpoints until the endpoint is withdrawn."""
        slot, part = endpoint.name.slot, endpoint.name.part
        subscription = await self._commands[slot].subscribe(self._node_runner, endpoint)
        return asyncio.create_task(
            self._setpoints.follow(
                slot,
                robot.name,
                part,
                len(robot.entry.driven_parts(slot)[part]),
                subscription,
                self._node_runner.cancellation_token(),
            )
        )

    def _left(self, copy: str | None, ended: asyncio.Future) -> None:
        if self._leaving.get(copy) is ended:
            del self._leaving[copy]
