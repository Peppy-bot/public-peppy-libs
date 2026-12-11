"""Dry-run reach probe of a scenario: can an arm grasp each object the task
must pick, and reach above each place target?

Each pick is probed the way the director's `skills.pick` (brainlib.skills,
`_grasp_heights`, `_grasp_yaws`, `_configuration_for_line` and `pick`)
tries it, with the planner tools of robot_control that the director's dry runs
call (`planner.plan_joint_path` with the settings of `robot.plan_arm_move`,
`planner.plan_cartesian_path`) and its scene tools: a box for the object in the planner's scene (which clears the
object's cubes from the planner's depth map) with the grippers allowed to
touch it; the box is removed after the probe. The grasp point stands 2.5 cm
under the top (at most half the height); a round object about as tall as it
is wide (0.6 to 1.3 times its width) min(that, max(middle - 8 mm, top -
5 cm)), closing no higher than that; a lower round object at its middle;
never under bottom + 1 cm. Then, for up to six (arm, jaw heading) tries, the
arm on the object's side first (a round footprint: any heading, then the
arm's two preferred headings; an elongated one: across its narrow side in
both wrist turns, the one nearer a preferred heading first), dry-run
arm configurations at the pre-grasp (7.5 cm over the grasp point, pointing
down): the first with the try's heading (free z for "any", 3 s), the others
turning the first's reached heading by +90, -90 and 180 degrees (a fixed
heading: 180 only; heading fixed, 1.5 s), each followed by the straight line
down to the grasp point from that plan's end joints
(`planner.plan_cartesian_path`, reach only), keeping the deepest line and
stopping at the first full one. A try with no full line grasps 5 mm above
the deepest line's end if that is no higher than the highest it may close
at; a round object's tries whose line ends higher but still 2 cm or more
under its top are its last resort, which `skills.pick` runs only after
every other try failed: the probe counts such a pick as pickable and marks
it `last_resort`. Each place target needs a plan to a point 12 cm over its
top. Nothing moves the robot.

A box whose removal the planner refuses is recorded: in `removal_failures`
and in its pick's record (`scene_box_removal_failed`). Such a box holds an
object's ground-truth centre and size, so `clear_scene` removes every probe
box still in the scene before the system under test starts, and says
whether the scene is clean (see `runner.run_episode`).

A positive scenario whose required pick or place no arm reaches is rejected
(see `runner.prepare`). T5's hidden item stands closer to its occluder than
the planner's clearance, so `runner.t5_reach` probes the occluder's pick in
place and the item's pick with the occluder parked away.
"""

from __future__ import annotations

import asyncio
import math
import time
import uuid

import numpy as np
from brainlib.errors import FAILED, REFUSED, UNAVAILABLE, RobotError
from brainlib.geometry import gripper_down_quaternion, quat_rotate, wrap_angle

from .assets import asset_by_id
from .geometry import rotation_matrix, yaw_of
from .mcp import McpClient, McpTaskLost, McpToolError
from .snapshot import Snapshot

PRE_GRASP_M = 0.075
GRASP_DEPTH_M = 0.025
ROUND_GRASP_UNDER_MIDDLE_M = 0.008
ROUND_TALL_RATIO = 0.6
PALM_ABOVE_GRASP_M = 0.05
# The samples after the first turn its jaw heading by these (radians); a
# fixed heading gets only the half turn.
SAMPLE_TURNS = (math.pi / 2, -math.pi / 2, math.pi)
CONFIGURATION_SAMPLES = 1 + len(SAMPLE_TURNS)
DRY_RUN_TIME_S = 1.5
# A line cut short ends the grasp this far above where it stops, if that is
# no higher than the grasp may close (at least MIN_GRASP_DEPTH_M under the top).
LINE_REACH_MARGIN_M = 0.005
MIN_GRASP_DEPTH_M = 0.02
PLACE_CLEARANCE_M = 0.12
PLANNING_TIME_S = 3.0
# The planner settings of the director's dry-run plan (`robot.plan_arm_move`).
PLAN_POSITION_TOLERANCE_M = 0.005
PLAN_ORIENTATION_TOLERANCE_RAD = 0.05
PLANNER = "rrt_connect"
REFINER = "none"
# The longest one planner or scene call of the probe may take.
OPERATION_DEADLINE_S = 120.0
LINE_REACHED = 0.999
ARMS = ("left_arm", "right_arm")
# The tries of `skills.pick`: at most this many (arm, jaw heading) pairs, the
# arm on the object's side first; its preferred headings per arm (degrees).
MAX_PICK_TRIES = 6
PREFERRED_HEADINGS_DEG = {"left": (0, 315, 180, 225, 270, 45), "right": (0, 180, 225, 135, 315, 270)}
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


def footprint_numbers(state) -> dict:
    """The numbers `skills.pick` reads of its target: top, bottom, width
    (across the jaws), length and the world yaw of the major side; from the
    pinned asset's size and the object's yaw, else from its bounds."""
    spec = asset_by_id(state.asset_id) if state.asset_id else None
    if spec is not None:
        length, width = max(spec.size[:2]), min(spec.size[:2])
        yaw = yaw_of(state.orientation) + (math.pi / 2 if spec.size[1] > spec.size[0] else 0.0)
    else:
        length, width = max(state.half_extent_xy) * 2.0, min(state.half_extent_xy) * 2.0
        yaw = 0.0 if state.half_extent_xy[0] >= state.half_extent_xy[1] else math.pi / 2
    return {"top": state.top_z, "bottom": state.bottom_z, "width": width, "length": length, "yaw": wrap_angle(yaw)}


def grasp_heights(numbers: dict, grasp_depth_m: float = GRASP_DEPTH_M) -> tuple[float, float]:
    """`skills._grasp_heights`: the grasp point's height and the highest the
    jaws may close at when the line down cannot go that deep."""
    top, bottom = numbers["top"], numbers["bottom"]
    height = max(top - bottom, 0.0)
    width = max(numbers["width"], 1e-6)
    middle = bottom + 0.5 * height
    grasp_z = top - min(grasp_depth_m, 0.5 * height)
    highest = top - MIN_GRASP_DEPTH_M
    if numbers["length"] < 1.15 * width and height < 1.3 * width:
        if height >= ROUND_TALL_RATIO * width:
            grasp_z = min(grasp_z, max(middle - ROUND_GRASP_UNDER_MIDDLE_M, top - PALM_ABOVE_GRASP_M))
            highest = min(highest, grasp_z)
        else:
            grasp_z = middle
    return max(bottom + 0.01, grasp_z), highest


def grasp_height(state) -> float:
    return grasp_heights(footprint_numbers(state))[0]


def preferred_headings(arm: str) -> list[float]:
    return [math.radians(value) for value in PREFERRED_HEADINGS_DEG["left" if "left" in arm else "right"]]


def pick_headings(arm: str, numbers: dict | None = None, base_yaw: float = 0.0) -> list[float | None]:
    """`skills._grasp_yaws` with no fixed yaw, in the robot's frame: a round
    footprint any heading first (None), then the arm's two preferred
    headings; an elongated one across its narrow side, in both wrist turns,
    the one nearer a preferred heading first."""
    preferred = preferred_headings(arm)
    if numbers is None or numbers["length"] < 1.15 * max(numbers["width"], 1e-6):
        return [None] + preferred[:2]
    across = numbers["yaw"] - base_yaw + math.pi / 2
    options = [wrap_angle(across), wrap_angle(across + math.pi)]
    return sorted(options, key=lambda heading: min(abs(wrap_angle(heading - p)) for p in preferred))


def heading_of(orientation) -> float:
    """`skills._heading_of`: the jaw heading of a pointing-down orientation."""
    closing = quat_rotate(orientation, [0.0, 1.0, 0.0])
    return math.atan2(float(closing[1]), float(closing[0]))


def to_base(point: tuple[float, float, float], base_position: list[float], base_orientation: list[float]) -> list[float]:
    rotation = rotation_matrix(base_orientation)
    return [float(value) for value in rotation.T @ (np.asarray(point, dtype=float) - np.asarray(base_position, dtype=float))]


def probe_boxes(scene: dict) -> list[str]:
    """The ids of the probe's boxes in a planning scene."""
    return [str(entry.get("id")) for entry in scene.get("objects") or [] if str(entry.get("id", "")).startswith(SCENE_PREFIX)]


class ReachProbe:
    def __init__(self, robot: McpClient, robot_name: str = "alpha"):
        self.robot = robot
        self.robot_name = robot_name
        self._arms: dict[str, dict] | None = None
        self._cleared = False
        # Every box removal the planner refused: {id, failure_kind, message}.
        self.removal_failures: list[dict] = []

    async def _tool(self, name: str, args: dict, deadline_s: float = OPERATION_DEADLINE_S) -> dict:
        """A tool of the robot; every failure is an McpToolError (a RobotError)."""
        return await self.robot.run_tool(name, {**args, "robot": self.robot_name}, deadline_s=deadline_s)

    async def _arm(self, arm: str) -> dict:
        """The planner's description of `arm` (`planner.describe_arms`, read once)."""
        if self._arms is None:
            answer = await self._tool("planner.describe_arms", {})
            self._arms = {str(item.get("name")): item for item in answer.get("arms") or []}
        return self._arms[arm]

    async def _get_planning_scene(self) -> dict:
        return await self._tool("planner.get_planning_scene", {})

    async def _apply_collision_objects(self, objects: list[dict]) -> dict:
        return await self._tool("planner.apply_collision_objects", {"objects": objects})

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
            await self._apply_collision_objects([box])
            for arm in ARMS:
                other_names = list((await self._arm(arm)).get("gripper_links") or [])
                await self._tool("planner.set_allowed_collision", {"name": object_id, "other_names": other_names, "allowed": True})
        except RobotError:
            await self._remove_box(object_id)
            return None
        return object_id

    async def _remove_box(self, object_id: str | None) -> dict | None:
        """Remove a box of the probe; the failure when the planner refused
        (also kept in `removal_failures`), else None."""
        if object_id is None:
            return None
        try:
            await self._apply_collision_objects([{"id": object_id, "operation": "remove", "shapes": []}])
        except RobotError as error:
            failure = {"id": object_id, "failure_kind": error.failure_kind, "message": error.message[:300]}
            self.removal_failures.append(failure)
            return failure
        return None

    async def refresh_map(self) -> None:
        """Empty the planner's depth map so that it fills again from fresh
        depth frames (after the evaluator moved an object)."""
        await self._tool("planner.clear_occupancy_map", {})

    async def plan(self, arm: str, position: list[float], heading: float | None = None, planning_time_s: float = PLANNING_TIME_S) -> dict:
        """A dry-run plan pointing down: any jaw heading (`heading` None, the
        planner's free z axis) or that heading. A planner whose depth map is
        filling again (`precondition_failed`) is asked again; another refusal
        is marked `error` (`skills.pick` stops sampling on it)."""
        orientation = list(gripper_down_quaternion(0.0 if heading is None else heading))
        for _ in range(MAP_FILL_TRIES):
            try:
                return await self._plan_arm_move(arm, position, orientation, "z" if heading is None else "none", planning_time_s)
            except RobotError as error:
                if error.failure_kind == "precondition_failed":
                    await asyncio.sleep(MAP_FILL_WAIT_S)
                    continue
                return {"reachable": False, "error": True, "failure_kind": error.failure_kind, "message": error.message[:300]}
        return {"reachable": False, "error": True, "failure_kind": "precondition_failed", "message": "the planner's depth map did not fill again"}

    async def _plan_arm_move(self, arm: str, position: list[float], orientation: list[float], free_axis: str, planning_time_s: float) -> dict:
        """The director's dry-run plan (`robot.plan_arm_move`): the collision-aware
        path that brings the arm's grasp link to the pose
        (`planner.plan_joint_path`), never executed. A plan the planner could
        not make (outcome `failed`) is an answer, `reachable` false; a refusal
        or an endpoint that does not answer raises RobotError."""
        link = (await self._arm(arm))["grasp_link"]
        if not link:
            raise RobotError("robot.plan_arm_move", REFUSED, "rejected", f"arm {arm} has no grasp link to plan for")
        request = {
            "arms": [{"arm_name": arm, "start_joint_positions": []}],
            "goal_joint_constraints": [],
            "goal_position_constraints": [{"link_name": link, "position": list(position), "tolerance_m": PLAN_POSITION_TOLERANCE_M}],
            "goal_orientation_constraints": [
                {"link_name": link, "orientation": list(orientation), "tolerance_rad": PLAN_ORIENTATION_TOLERANCE_RAD, "free_axis": free_axis}
            ],
            "path_orientation_constraints": [],
            "planner": PLANNER,
            "refiner": REFINER,
            "allowed_planning_time_s": planning_time_s,
        }
        started = time.monotonic()
        try:
            planned = await self._tool("planner.plan_joint_path", request)
        except McpTaskLost as error:
            raise RobotError("robot.plan_arm_move", UNAVAILABLE, "no_answer", error.message) from None
        except McpToolError as error:
            if error.outcome != FAILED:
                raise
            return {"reachable": False, "failure_kind": error.failure_kind, "message": error.message, "planning_s": round(time.monotonic() - started, 3)}
        path = next((item for item in planned.get("arms") or [] if item.get("arm_name") == arm), None)
        waypoints = (path or {}).get("waypoints") or []
        planning_s = round(time.monotonic() - started, 3)
        if not waypoints:
            return {"reachable": False, "failure_kind": "no_path", "message": "the planner answered no waypoints", "planning_s": planning_s}
        last = waypoints[-1]
        return {
            "reachable": True,
            "failure_kind": "",
            "message": "",
            "planning_s": planning_s,
            "final_pose": {"frame": planned.get("frame"), "position": last.get("position"), "orientation": last.get("orientation")},
            "final_joint_positions": last.get("joint_positions"),
        }

    async def line(self, arm: str, start_joints: list[float], position: list[float], orientation: list[float]) -> dict:
        request = {
            "arm_name": arm,
            "start_joint_positions": list(start_joints),
            "link_name": await self._grasp_link(arm),
            "waypoints": [{"position": position, "orientation": orientation}],
            "avoid_collisions": False,
        }
        try:
            answer = await self._tool("planner.plan_cartesian_path", request, deadline_s=30.0)
        except McpToolError as error:
            return {"reachable": False, "fraction": 0.0, "failure_kind": error.failure_kind, "message": error.message[:300]}
        fraction = float(answer.get("fraction") or 0.0)
        path = answer.get("waypoints") or []
        end = (path[-1] or {}).get("position") if path else None
        record = {"reachable": fraction >= LINE_REACHED, "fraction": round(fraction, 4)}
        if fraction > 0.0 and end:
            record["end_z"] = round(float(end[2]), 4)
        return record

    async def clear_stale_boxes(self) -> list[str]:
        """Remove boxes that an earlier probe left in the planner's scene
        (a probe that was interrupted); their ids."""
        try:
            scene = await self._get_planning_scene()
        except RobotError:
            return []
        stale = [str(entry.get("id")) for entry in scene.get("objects") or [] if str(entry.get("id", "")).startswith(SCENE_PREFIX)]
        for object_id in stale:
            await self._remove_box(object_id)
        return stale

    async def clear_scene(self) -> dict:
        """Remove every probe box (`SCENE_PREFIX`) still in the planner's
        scene and read the scene again. `remaining`: the probe boxes still
        there; `error`: why the scene could not be read or changed;
        `failed_removals`: every removal of this probe the planner refused,
        earlier ones included; `clean`: the scene holds no probe box."""
        record: dict = {"removed": [], "remaining": [], "error": None}
        try:
            found = probe_boxes(await self._get_planning_scene())
            for object_id in found:
                if await self._remove_box(object_id) is None:
                    record["removed"].append(object_id)
            if found:
                record["remaining"] = probe_boxes(await self._get_planning_scene())
        except RobotError as error:
            record["error"] = f"{error.operation}: {error.outcome} {error.failure_kind}: {error.message[:300]}"
        record["failed_removals"] = list(self.removal_failures)
        record["clean"] = record["error"] is None and not record["remaining"]
        return record

    async def pick(self, snapshot: Snapshot, name: str, base_position: list[float], base_orientation: list[float]) -> dict:
        if not self._cleared:
            self._cleared = True
            await self.clear_stale_boxes()
        state = snapshot[name]
        x, y = state.centre_xy
        numbers = footprint_numbers(state)
        grasp_z, highest_z = grasp_heights(numbers)
        grasp = to_base((x, y, grasp_z), base_position, base_orientation)
        pre = [grasp[0], grasp[1], grasp[2] + PRE_GRASP_M]
        # Heights in the base frame (the base stands upright).
        dz = grasp[2] - grasp_z
        heights = {"top": numbers["top"] + dz, "highest": highest_z + dz}
        box = await self._add_box(name, state, base_position, base_orientation)
        try:
            result = await self._pick_tries(name, grasp, pre, heights, box is not None, numbers, yaw_of(base_orientation))
        finally:
            removal = await self._remove_box(box)
        if removal is not None:
            result["scene_box_removal_failed"] = removal
        return result

    async def _configuration(self, arm: str, pre: list[float], heading: float | None, grasp: list[float]) -> dict:
        """`skills._configuration_for_line`: dry-run plans to the pre-grasp,
        the first with `heading` (None: free z, PLANNING_TIME_S), the others
        turning the first's reached heading by SAMPLE_TURNS (a fixed heading:
        the half turn only) with a fixed heading for DRY_RUN_TIME_S, each with
        the line down from its end joints; the deepest line is kept, the
        first full one ends the sampling. `path` False: the first plan found
        no path (the skill then makes a plain planned move; the probe counts
        the try as failed). A later sample with no path is skipped; a refused
        request ends the sampling."""
        samples: list[dict] = []
        best: dict | None = None
        turns = SAMPLE_TURNS if heading is None else (math.pi,)
        base = heading
        for sample in range(1, 2 + len(turns)):
            if sample == 1:
                planned = await self.plan(arm, pre, heading, PLANNING_TIME_S)
            else:
                planned = await self.plan(arm, pre, wrap_angle(base + turns[sample - 2]), DRY_RUN_TIME_S)
            entry: dict = {"heading_deg": None if sample == 1 and heading is None else round(math.degrees(heading if sample == 1 else wrap_angle(base + turns[sample - 2]))), "plan": {k: planned.get(k) for k in ("reachable", "failure_kind", "message", "planning_s")}}
            samples.append(entry)
            if planned.get("error"):
                break
            joints = planned.get("final_joint_positions")
            orientation = (planned.get("final_pose") or {}).get("orientation")
            if not planned.get("reachable") or not joints or not orientation:
                if best is None:
                    break
                continue
            if base is None:
                base = heading_of(orientation)
            entry["line"] = line = await self.line(arm, joints, grasp, orientation)
            if line.get("failure_kind") and not line.get("fraction"):
                break
            full = bool(line["reachable"])
            line_z = grasp[2] if full else (float(line["end_z"]) if "end_z" in line else float(pre[2]))
            if best is None or line_z < best["line_z"] - 1e-4:
                best = {"line_z": round(line_z, 4), "full": full, "sample": sample}
            if full:
                break
        if best is None:
            return {"path": False, "full": False, "samples": samples}
        return {"path": True, **best, "samples": samples}

    async def _pick_tries(self, name: str, grasp: list[float], pre: list[float], heights: dict, boxed: bool, numbers: dict | None = None, base_yaw: float = 0.0) -> dict:
        """`skills.pick`'s tries, dry: the first usable try picks; with none,
        a round object's last resort (deepest line first) picks."""
        tries = []
        top, highest = heights["top"], heights["highest"]
        deep_enough = top - MIN_GRASP_DEPTH_M
        last_resort: list[tuple[float, str]] = []
        order = sorted(ARMS, key=lambda arm: (arm == "left_arm") != (grasp[1] >= 0))
        result = {"object": name, "grasp": [round(v, 4) for v in grasp], "highest_z": round(highest, 4), "top_z": round(top, 4), "scene_box": boxed, "tries": tries}
        for arm, heading in [(arm, heading) for arm in order for heading in pick_headings(arm, numbers, base_yaw)][:MAX_PICK_TRIES]:
            choice = await self._configuration(arm, pre, heading, grasp)
            entry = {"arm": arm, "heading_deg": None if heading is None else round(math.degrees(heading)), "pre_grasp": [round(v, 4) for v in pre], **choice}
            tries.append(entry)
            if not choice["path"]:
                continue
            if choice["full"]:
                return {**result, "ok": True, "arm": arm, "grasp_z": round(grasp[2], 4), "full_line": True, "last_resort": False}
            shallow = choice["line_z"] + LINE_REACH_MARGIN_M
            entry["shallow_z"] = round(shallow, 4)
            if shallow > highest + 1e-9:
                if highest < deep_enough and shallow <= deep_enough + 1e-9:
                    last_resort.append((shallow, arm))
                continue
            return {**result, "ok": True, "arm": arm, "grasp_z": round(shallow, 4), "full_line": False, "last_resort": False}
        if last_resort:
            shallow, arm = min(last_resort)
            return {**result, "ok": True, "arm": arm, "grasp_z": round(shallow, 4), "full_line": False, "last_resort": True}
        return {**result, "ok": False}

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
        last_resort = [item["object"] for item in picks if item.get("last_resort")]
        return {"ok": not failed, "unreachable": failed, "last_resort": last_resort, "picks": picks, "places": places}
