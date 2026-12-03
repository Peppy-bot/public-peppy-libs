"""Dry-run reach probe of a scenario: can an arm grasp each object the task
must pick, and reach above each place target?

Each pick is probed the way the Brain's `skills.pick` tries it: a box for the
object in the planner's scene (which clears the object's cubes from the
planner's depth map) with the grippers allowed to touch it; the box is
removed after the probe. Then, for up to six (arm, jaw heading) tries, the
arm on the object's side first, each arm with any heading and then its two
preferred headings: up to four dry-run plans (`planner.plan_joint_path`
through the Brain's own `RobotGateway`, `plan_arm_move`) to the pre-grasp
pose (the grasp point 7.5 cm over the grasp height, pointing down), each
followed by the straight line down to the grasp height from that plan's end
joints (`planner.plan_cartesian_path`), until one line is full. The grasp
height is 2.5 cm under the object's top, or 45 % of its height for a squat
round object, at most half its height. The line is checked for reach alone:
the object itself stands in its way in the planner's depth map. Each place
target needs a plan to a point 12 cm over its top. Nothing moves the robot.

A positive scenario whose required pick or place no arm reaches is rejected
(see `runner.prepare`). T5's hidden item stands closer to its occluder than
the planner's clearance, so `runner.t5_reach` probes the occluder's pick in
place and the item's pick with the occluder parked away.
"""

from __future__ import annotations

import asyncio
import math
import uuid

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
SQUAT_ROUND_DEPTH = 0.45
# Dry-run arm configurations sampled per (arm, heading) try for a line down.
CONFIGURATION_SAMPLES = 4
PLACE_CLEARANCE_M = 0.12
PLANNING_TIME_S = 3.0
LINE_REACHED = 0.999
ARMS = ("left_arm", "right_arm")
# The tries of `skills.pick`: at most this many (arm, jaw heading) pairs, the
# arm on the object's side first; its preferred headings per arm (degrees).
MAX_PICK_TRIES = 6
PREFERRED_HEADINGS_DEG = {"left": (0, 315), "right": (0, 180)}
# Tries and wait while the planner's depth map fills again after a refresh.
MAP_FILL_TRIES = 12
MAP_FILL_WAIT_S = 0.5
# Ids of the boxes the probe adds to the planner's scene start with this.
SCENE_PREFIX = "intelligence_eval/"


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


def grasp_height(state) -> float:
    """The grasp point's height, as `skills.pick` chooses it: 2.5 cm under
    the top, or 45 % of the height for a squat round object (footprint
    length under 1.15 times its width, height under 1.3 times its width),
    at most half the height and at least 1 cm over the bottom."""
    length, width = max(state.half_extent_xy) * 2.0, min(state.half_extent_xy) * 2.0
    height = state.height
    depth = GRASP_DEPTH_M
    if length < 1.15 * max(width, 1e-6) and height < 1.3 * max(width, 1e-6):
        depth = max(depth, SQUAT_ROUND_DEPTH * height)
    depth = min(depth, 0.5 * height)
    return max(state.bottom_z + 0.01, state.top_z - depth)


def pick_headings(arm: str) -> list[float | None]:
    """The jaw headings `skills.pick` tries for a round footprint: any
    heading first (None), then the arm's two most often planned headings."""
    preferred = PREFERRED_HEADINGS_DEG["left" if "left" in arm else "right"]
    return [None] + [math.radians(value) for value in preferred[:2]]


def to_base(point: tuple[float, float, float], base_position: list[float], base_orientation: list[float]) -> list[float]:
    rotation = rotation_matrix(base_orientation)
    return [float(value) for value in rotation.T @ (np.asarray(point, dtype=float) - np.asarray(base_position, dtype=float))]


class ReachProbe:
    def __init__(self, robot: McpClient, robot_name: str = "alpha"):
        self.robot = robot
        self.robot_name = robot_name
        self.gateway = RobotGateway(robot, robot_name, EventLog(None))
        self._cleared = False

    async def _arm(self, arm: str) -> dict:
        info = await self.gateway.info()
        return next(item for item in info["arms"] if item["name"] == arm)

    async def _grasp_link(self, arm: str) -> str:
        return (await self._arm(arm))["grasp_link"]

    async def _add_box(self, name: str, state, base_position: list[float], base_orientation: list[float]) -> str | None:
        """A box for the object in the planner's scene, grippers allowed to
        touch it; its id, or None when the planner refused it."""
        object_id = f"{SCENE_PREFIX}{uuid.uuid4().hex[:8]}-{name}"
        low = np.asarray(state.bounds_min, dtype=float)
        high = np.asarray(state.bounds_max, dtype=float)
        box = {
            "id": object_id,
            "operation": "add",
            "position": to_base(tuple((low + high) / 2.0), base_position, base_orientation),
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "shapes": [
                {
                    "kind": "box",
                    "dimensions": [max(float(v), 0.01) for v in high - low],
                    "position": [0.0, 0.0, 0.0],
                    "orientation": [0.0, 0.0, 0.0, 1.0],
                    "mesh_vertices": [],
                    "mesh_triangles": [],
                }
            ],
        }
        try:
            await self.gateway.apply_collision_objects([box])
            for arm in ARMS:
                await self.gateway.set_allowed_collision(object_id, list((await self._arm(arm)).get("gripper_links") or []), True)
        except RobotError:
            await self._remove_box(object_id)
            return None
        return object_id

    async def _remove_box(self, object_id: str | None) -> None:
        if object_id is None:
            return
        try:
            await self.gateway.apply_collision_objects([{"id": object_id, "operation": "remove", "shapes": []}])
        except RobotError:
            pass

    async def refresh_map(self) -> None:
        """Empty the planner's depth map so that it fills again from fresh
        depth frames (after the evaluator moved an object)."""
        await self.gateway.clear_occupancy_map()

    async def plan(self, arm: str, position: list[float], heading: float | None = None) -> dict:
        """A dry-run plan pointing down: any jaw heading (`heading` None, the
        planner's free z axis) or that heading. A planner whose depth map is
        filling again (`precondition_failed`) is asked again."""
        orientation = list(gripper_down_quaternion(0.0 if heading is None else heading))
        for _ in range(MAP_FILL_TRIES):
            try:
                return await self.gateway.plan_arm_move(arm, position, orientation, free_axis="z" if heading is None else "none", planning_time_s=PLANNING_TIME_S)
            except RobotError as error:
                if error.failure_kind == "precondition_failed":
                    await asyncio.sleep(MAP_FILL_WAIT_S)
                    continue
                return {"reachable": False, "failure_kind": error.failure_kind, "message": error.message[:300]}
        return {"reachable": False, "failure_kind": "precondition_failed", "message": "the planner's depth map did not fill again"}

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

    async def clear_stale_boxes(self) -> list[str]:
        """Remove boxes that an earlier probe left in the planner's scene
        (a probe that was interrupted); their ids."""
        try:
            scene = await self.gateway.get_planning_scene()
        except RobotError:
            return []
        stale = [str(entry.get("id")) for entry in scene.get("objects") or [] if str(entry.get("id", "")).startswith(SCENE_PREFIX)]
        for object_id in stale:
            await self._remove_box(object_id)
        return stale

    async def pick(self, snapshot: Snapshot, name: str, base_position: list[float], base_orientation: list[float]) -> dict:
        if not self._cleared:
            self._cleared = True
            await self.clear_stale_boxes()
        state = snapshot[name]
        x, y = state.centre_xy
        grasp = to_base((x, y, grasp_height(state)), base_position, base_orientation)
        pre = [grasp[0], grasp[1], grasp[2] + PRE_GRASP_M]
        box = await self._add_box(name, state, base_position, base_orientation)
        try:
            return await self._pick_tries(name, grasp, pre, box is not None)
        finally:
            await self._remove_box(box)

    async def _configuration(self, arm: str, pre: list[float], heading: float | None, grasp: list[float]) -> dict:
        """Up to CONFIGURATION_SAMPLES dry-run plans to the pre-grasp, each
        with the line down from its end joints, stopping at the first full
        line (as `skills._configuration_for_line`). No path on the first
        plan ends the try; a later sample without a path is skipped."""
        samples = []
        for sample in range(1, CONFIGURATION_SAMPLES + 1):
            planned = await self.plan(arm, pre, heading)
            entry: dict = {"plan": {k: planned.get(k) for k in ("reachable", "failure_kind", "message", "planning_s")}}
            samples.append(entry)
            joints = planned.get("final_joint_positions")
            orientation = (planned.get("final_pose") or {}).get("orientation")
            if not planned.get("reachable") or not joints or not orientation:
                if sample == 1:
                    return {"path": False, "full": False, "samples": samples}
                continue
            entry["line"] = await self.line(arm, joints, grasp, orientation)
            if entry["line"]["reachable"]:
                return {"path": True, "full": True, "samples": samples}
        return {"path": True, "full": False, "samples": samples}

    async def _pick_tries(self, name: str, grasp: list[float], pre: list[float], boxed: bool) -> dict:
        tries = []
        order = sorted(ARMS, key=lambda arm: (arm == "left_arm") != (grasp[1] >= 0))
        for arm, heading in [(arm, heading) for arm in order for heading in pick_headings(arm)][:MAX_PICK_TRIES]:
            choice = await self._configuration(arm, pre, heading, grasp)
            tries.append({"arm": arm, "heading_deg": None if heading is None else round(math.degrees(heading)), "pre_grasp": [round(v, 4) for v in pre], **choice})
            if choice["full"]:
                return {"object": name, "ok": True, "arm": arm, "grasp": [round(v, 4) for v in grasp], "scene_box": boxed, "tries": tries}
        return {"object": name, "ok": False, "grasp": [round(v, 4) for v in grasp], "scene_box": boxed, "tries": tries}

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
