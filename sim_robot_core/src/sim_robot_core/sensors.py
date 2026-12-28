"""The cameras and the lidars that a simulation engine offers for the robots
it stands.

An engine implements one contract per kind of sensor, each in a slot that
offers any number of named endpoints: `rgb_cameras` and `rgbd_cameras` for the
cameras it renders and `lidars` for the 2-D lidars it sweeps. An endpoint is
one sensor of one robot, named by the robot's copy and the sensor
(`alpha.wrist_left`), or by the sensor alone for a robot launched outside a
copy (`wrist_left`). A relay names it in its link,
`simulation_inst/rgb_cameras/alpha.wrist_left`.

The endpoints of a robot are offered as the robot stands and withdrawn as it
leaves (SensorEndpoints), and nothing else ends them: a scene that is composed
again around the robot, and an initializer that takes its robot over, leave
them as they are. A sensor is rendered or swept only while something is linked
to its endpoint.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass

from sim_robot_core.cameras import CameraConfig
from sim_robot_core.models import ModelEntry
from sim_robot_core.registry import Robot

RGB_CAMERAS = "rgb_cameras"
RGBD_CAMERAS = "rgbd_cameras"
LIDARS = "lidars"


def camera_slot(camera: CameraConfig) -> str:
    """The slot that offers `camera`, by whether it measures depth."""
    return RGB_CAMERAS if camera.depth is None else RGBD_CAMERAS


def sensors_of(entry: ModelEntry, renders: bool) -> dict[str, list[str]]:
    """The names of the sensors that a robot of the model `entry` offers, by
    slot. An engine that renders no camera offers none, so a relay linked to
    one is told so."""
    offered: dict[str, list[str]] = {
        RGB_CAMERAS: [],
        RGBD_CAMERAS: [],
        LIDARS: [lidar.name for lidar in entry.lidars],
    }
    for camera in entry.cameras if renders else ():
        offered[camera_slot(camera)].append(camera.name)
    return offered


@dataclass(frozen=True)
class SensorEndpoint:
    """One camera or lidar of a robot standing, as its readers reach it."""

    # The engine's endpoint, peppylib's DeviceEndpoint.
    endpoint: object
    # The publisher of each topic of the sensor's contract, by topic name.
    publishers: Mapping[str, object]

    def is_linked(self) -> bool:
        """Whether something reads the sensor now."""
        return self.endpoint.is_linked()


class SensorEndpoints:
    """The endpoints of every robot standing, by slot, robot and sensor.

    `topics` gives the generated topic modules of each slot, by topic name.
    Robots are offered and withdrawn on the node loop, and any thread reads
    the endpoints."""

    def __init__(self, node_runner, topics: Mapping[str, Mapping[str, object]]) -> None:
        self._node_runner = node_runner
        self._topics = topics
        # Replaced whole on the node loop, so the threads that render and step
        # the scene read it without a lock.
        self._sensors: dict[tuple[str, str, str], SensorEndpoint] = {}
        self._groups: dict[str, object] = {}
        # The withdrawal in progress of each copy, whose endpoints open again
        # only once it is done.
        self._leaving: dict[str | None, asyncio.Future] = {}

    async def offer(self, robot: Robot, renders: bool) -> None:
        """Opens the endpoints of the sensors of `robot`, which now stands,
        and offers them. A link that names a sensor the robot lacks is refused
        by then, and every other one of the robot's links reaches its
        endpoint."""
        leaving = self._leaving.get(robot.copy)
        if leaving is not None:
            await asyncio.wait({leaving})
        group = self._node_runner.open_endpoints(robot.copy, sensors_of(robot.entry, renders))
        self._groups[robot.name] = group
        endpoints = group.endpoints()
        sensors = await asyncio.gather(*(self._declare(endpoint) for endpoint in endpoints))
        self._sensors = {
            **self._sensors,
            **{
                (endpoint.name.slot, robot.name, endpoint.name.part): sensor
                for endpoint, sensor in zip(endpoints, sensors, strict=True)
            },
        }
        await group.offer()

    def withdraw(self, robot: Robot) -> None:
        """Takes the sensors of `robot` out: from this call on none of them is
        read as linked. The end of their endpoints goes on by itself, and
        `offer` waits for it when the copy comes back."""
        self._sensors = {
            key: sensor for key, sensor in self._sensors.items() if key[1] != robot.name
        }
        group = self._groups.pop(robot.name, None)
        if group is None:
            return
        leaving = asyncio.ensure_future(group.withdraw())
        self._leaving[robot.copy] = leaving
        leaving.add_done_callback(lambda ended: self._left(robot.copy, ended))

    def of(self, slot: str, robot: str, sensor: str) -> SensorEndpoint | None:
        """The endpoint of `robot`'s `sensor` on `slot`, or None while the
        robot offers none by that name."""
        return self._sensors.get((slot, robot, sensor))

    def is_linked(self, slot: str, robot: str, sensor: str) -> bool:
        """Whether something reads `robot`'s `sensor` now."""
        offered = self.of(slot, robot, sensor)
        return offered is not None and offered.is_linked()

    def linked(self, *slots: str) -> set[tuple[str, str]]:
        """Every sensor of `slots` that something reads now, as (robot,
        sensor)."""
        return {
            (robot, name)
            for (slot, robot, name), sensor in self._sensors.items()
            if slot in slots and sensor.is_linked()
        }

    async def _declare(self, endpoint) -> SensorEndpoint:
        topics = self._topics[endpoint.name.slot]
        publishers = await asyncio.gather(
            *(topic.declare_publisher(self._node_runner, endpoint) for topic in topics.values())
        )
        return SensorEndpoint(endpoint, dict(zip(topics, publishers, strict=True)))

    def _left(self, copy: str | None, ended: asyncio.Future) -> None:
        if self._leaving.get(copy) is ended:
            del self._leaving[copy]
