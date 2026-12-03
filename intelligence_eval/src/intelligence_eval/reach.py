"""Dry-run reach probe of a scenario: can an arm grasp each object the task
must pick, and reach above each place target?

For each object to pick, for one arm and then the other: plan the
collision-aware path to the pre-grasp pose (the grasp point 7.5 cm over the
grasp height, pointing down, free to turn about the vertical) with
`planner.plan_joint_path` through the Brain's own `RobotGateway`
(`plan_arm_move`), then check the straight line down to the grasp height (2.5
cm under the object's top, at most half its height) from the planned pose
with `planner.plan_cartesian_path`. The line is checked for reach alone: the
object itself stands in its way in the planner's depth map. Each place
target needs a plan to a point 12 cm over its top. Nothing moves the robot.

A positive scenario whose required pick or place no arm reaches is rejected
(see `runner.prepare`).
"""

from __future__ import annotations

import math

import numpy as np
from brainlib.errors import RobotError
from brainlib.geometry import gripper_down_quaternion
from intelligence_brain.events import EventLog
from intelligence_brain.gateway import RobotGateway
from intelligence_brain.mcp import McpClient, McpToolError

from .geometry import rotation_matrix
from .snapshot import Snapshot

PRE_GRASP_M = 0.075
GRASP_DEPTH_M = 0.025
PLACE_CLEARANCE_M = 0.12
PLANNING_TIME_S = 3.0
LINE_REACHED = 0.999
ARMS = ("left_arm", "right_arm")


def required_picks(check: dict) -> list[str]:
    kind = check["kind"]
    if kind == "place":
        return [check["item"]]
    if kind == "sort":
        return sorted(check["assignments"])
    if kind == "order":
        return list(check["objects"])
    if kind == "row":
        return list(check["blocks"])
    if kind == "stack":
        return [check["top"]]
    if kind == "swap":
        return [check["a"], check["b"]]
    if kind == "between":
        return [check["item"]]
    return []


def required_places(check: dict) -> list[str]:
    kind = check["kind"]
    if kind == "place":
        return [check["container"]]
    if kind == "sort":
        return sorted(check["containers"])
    if kind == "stack":
        return [check["base"]]
    return []


def to_base(point: tuple[float, float, float], base_position: list[float], base_orientation: list[float]) -> list[float]:
    rotation = rotation_matrix(base_orientation)
    return [float(value) for value in rotation.T @ (np.asarray(point, dtype=float) - np.asarray(base_position, dtype=float))]


class ReachProbe:
    def __init__(self, robot: McpClient, robot_name: str = "alpha"):
        self.robot = robot
        self.robot_name = robot_name
        self.gateway = RobotGateway(robot, robot_name, EventLog(None))

    async def _grasp_link(self, arm: str) -> str:
        info = await self.gateway.info()
        return next(item["grasp_link"] for item in info["arms"] if item["name"] == arm)

    async def plan(self, arm: str, position: list[float]) -> dict:
        try:
            answer = await self.gateway.plan_arm_move(arm, position, list(gripper_down_quaternion(math.pi / 2)), free_axis="z", planning_time_s=PLANNING_TIME_S)
        except RobotError as error:
            return {"reachable": False, "failure_kind": error.failure_kind, "message": error.message[:300]}
        return answer

    async def line(self, arm: str, start_joints: list[float], position: list[float], orientation: list[float]) -> dict:
        request = {
            "robot": self.robot_name,
            "arm_name": arm,
            "start_joint_positions": list(start_joints),
            "link_name": await self._grasp_link(arm),
            "waypoints": [{"position": position, "orientation": orientation}],
            "avoid_collisions": False,
        }
        try:
            answer = await self.robot.run_tool("planner.plan_cartesian_path", request, deadline_s=30.0)
        except McpToolError as error:
            return {"reachable": False, "fraction": 0.0, "failure_kind": error.failure_kind, "message": error.message[:300]}
        fraction = float(answer.get("fraction") or 0.0)
        return {"reachable": fraction >= LINE_REACHED, "fraction": round(fraction, 4)}

    async def pick(self, snapshot: Snapshot, name: str, base_position: list[float], base_orientation: list[float]) -> dict:
        state = snapshot[name]
        x, y = state.centre_xy
        depth = min(GRASP_DEPTH_M, 0.5 * state.height)
        grasp = to_base((x, y, state.top_z - depth), base_position, base_orientation)
        pre = [grasp[0], grasp[1], grasp[2] + PRE_GRASP_M]
        tries = []
        for arm in sorted(ARMS, key=lambda arm: (arm == "left_arm") != (grasp[1] >= 0)):
            planned = await self.plan(arm, pre)
            attempt: dict = {"arm": arm, "pre_grasp": [round(v, 4) for v in pre], "plan": {k: planned.get(k) for k in ("reachable", "failure_kind", "message", "planning_s")}}
            tries.append(attempt)
            if not planned.get("reachable"):
                continue
            orientation = (planned.get("final_pose") or {}).get("orientation") or list(gripper_down_quaternion(math.pi / 2))
            attempt["line"] = await self.line(arm, planned.get("final_joint_positions") or [], grasp, orientation)
            if attempt["line"]["reachable"]:
                return {"object": name, "ok": True, "arm": arm, "grasp": [round(v, 4) for v in grasp], "tries": tries}
        return {"object": name, "ok": False, "grasp": [round(v, 4) for v in grasp], "tries": tries}

    async def place(self, snapshot: Snapshot, name: str, base_position: list[float], base_orientation: list[float]) -> dict:
        state = snapshot[name]
        x, y = state.centre_xy
        point = to_base((x, y, state.top_z + PLACE_CLEARANCE_M), base_position, base_orientation)
        tries = []
        for arm in sorted(ARMS, key=lambda arm: (arm == "left_arm") != (point[1] >= 0)):
            planned = await self.plan(arm, point)
            tries.append({"arm": arm, "plan": {k: planned.get(k) for k in ("reachable", "failure_kind", "message", "planning_s")}})
            if planned.get("reachable"):
                return {"target": name, "ok": True, "arm": arm, "point": [round(v, 4) for v in point], "tries": tries}
        return {"target": name, "ok": False, "point": [round(v, 4) for v in point], "tries": tries}

    async def scenario(self, check: dict, snapshot: Snapshot, base_position: list[float], base_orientation: list[float]) -> dict:
        picks = [await self.pick(snapshot, name, base_position, base_orientation) for name in required_picks(check)]
        places = [await self.place(snapshot, name, base_position, base_orientation) for name in required_places(check)]
        failed = [item["object"] for item in picks if not item["ok"]] + [item["target"] for item in places if not item["ok"]]
        return {"ok": not failed, "unreachable": failed, "picks": picks, "places": places}
