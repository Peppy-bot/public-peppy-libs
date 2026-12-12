"""Tested routines for top-down pick and place and for looking, built from the
robot API only (`brainlib.api`), so a cell can read, copy and change them.

Every routine moves the robot through gateway operations, measures the result
(gripper openings, grasp-point poses, fresh frames) and raises `RobotError`
with operation `skills.<name>` when the measured result is not the goal. The
numbers come from the OpenArm v2 in Waldo (the scripted grasp of brain_core):
a pre-grasp 7.5 cm above the grasp point, a slow line down that stops on
contact, a grasp point 2.5 cm under the object's top (under the widest part
of a round object, see `_grasp_heights`), a close that must stop above 0.05
of the jaw travel, and a lift checked for slip.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from brainlib import geometry
from brainlib.api import RobotError, robot, show
from brainlib.errors import BLOCKED, CANCELLED, FAILED, UNAVAILABLE

__all__ = [
    "JAW_TRAVEL_M",
    "Observation",
    "arm_names",
    "arms_to_ready",
    "catalog",
    "clear_planning_scene",
    "holding",
    "look_from_above",
    "observe",
    "pick",
    "place_at",
    "place_on",
    "release",
]

# The OpenArm v2 jaws span 0.148 m fully open (opening 1.0).
JAW_TRAVEL_M = 0.148
# The jaws open to the object's width and this margin on each side.
APPROACH_MARGIN_M = 0.02
# The pre-grasp point stands this far above the grasp point.
CLEARANCE_M = 0.075
# The grasp point stands this far under the object's top.
GRASP_DEPTH_M = 0.025
# A round object about as tall as it is wide (an apple, a ball, a lemon, an
# orange) is grasped with the grasp point this far under the middle of its
# height, where it is widest. The OpenArm jaws are fingers that turn about
# hinges in the hand, and the grasp point is their pinch line, where the
# tapering pads stand narrowest: closed under the widest part, the squeeze
# holds the object up; closed above it, the squeeze pushes the object down
# out of the jaws. Live (logs/slip_probe_1.log), an apple grasped 4 mm above
# its middle slid down 1 mm/s with the arm still and fell after 30 s; 4 mm
# under its middle it sank 0.6 mm in 60 s; 8 mm under it, it rose 5 mm into
# the hand and stayed there, a planned carry included.
ROUND_GRASP_UNDER_MIDDLE_M = 0.008
# A round footprint at least this share of its width tall is grasped as
# above; a lower one (a tuna can, a puck) at the middle of its height.
ROUND_TALL_RATIO = 0.6
# The palm's lowest point over the jaws stands about 5.6 cm above the grasp
# point: an object's measured top stays at most this far above it.
PALM_ABOVE_GRASP_M = 0.05
# A close that stops below this opening met nothing.
HOLD_OPENING_MIN = 0.05
# An opening that falls more than this after the lift lost the object.
HOLD_DROP_MAX = 0.05
# Lines down stop on contact at this lag and go at this speed.
CONTACT_GAP_M = 0.02
LINE_DOWN_SPEED_M_S = 0.05
LIFT_M = 0.12
# The planner's name of its voxel map, for allowed collision pairs.
OCCUPANCY_MAP = "occupancy_map"
# The planner keeps this distance from the map and the scene's boxes.
PLANNER_CLEARANCE_M = 0.04
# A neighbour's box shrunk for a tight release leaves this much room.
SHRUNK_CLEARANCE_M = 0.01
# A released object falls at most this far.
RELEASE_GAP_M = 0.015
# A target lower than this (a plate, a tray) or one whose middle is lower
# than its rim (a bowl) takes the object down to FLOOR_GAP_M above its bottom.
LOW_TARGET_M = 0.035
# How far a hand that starts a plan in collision goes straight up first.
CLEAR_LIFT_M = 0.06
FLOOR_GAP_M = 0.015
# A dry-run plan to a release point gets this long before the real move.
DRY_RUN_TIME_S = 1.5
# A dry run cut short by its deadline is tried again this long, for at most
# MAX_SLOW_DRY_RUNS release points.
SLOW_DRY_RUN_TIME_S = 4.0
MAX_SLOW_DRY_RUNS = 3
# Release points keep the planner's clearance from other objects' boxes plus
# this; only this many of the best release points are tried.
CLEARANCE_MARGIN_M = 0.005
MAX_RELEASE_POINTS = 16
# A line cut short by the joint limits ends this far above where it stops.
LINE_REACH_MARGIN_M = 0.005
# The planner says this when its goal sampling ran out of time.
MORE_TIME_MAY_HELP = "more time may find a goal"
# Arm configurations sampled above a grasp or release point: a pose reached
# in one configuration can leave the joint limits on the straight line down.
# The planner answers one start and goal with the same configuration every
# time (10 of 10 live dry runs), so the samples after the first turn its jaw
# heading by these angles (radians); a fixed heading (across an elongated
# object) gets only the half turn, whose jaws close along the same line.
SAMPLE_TURNS = (math.pi / 2, -math.pi / 2, math.pi)
CONFIGURATION_SAMPLES = 1 + len(SAMPLE_TURNS)
# A pick whose line down stops above the grasp point (the joint limits) still
# closes there when that is this far under the object's top (a round object
# about as tall as it is wide only as a last resort, see `pick`).
MIN_GRASP_DEPTH_M = 0.02
# Joint speed (rad/s, the largest joint change over the move's time) of a
# move to a chosen arm configuration while the hand holds an object: a fast
# swing to another configuration threw a held apple out of the hand.
CARRY_JOINT_SPEED_RAD_S = 0.5
MAX_CARRY_MOVE_S = 30.0


@dataclass
class _Held:
    arm: str
    gripper: str
    orientation: list[float]
    # Grasp point height above the object's bottom when it was taken.
    grasp_above_bottom_m: float
    height_m: float
    width_m: float
    opening: float
    label: str = ""
    object_id: str | None = None
    map_exempt: bool = False
    # Boxes of the other objects of the last observation, in the planner's
    # scene while this object is carried (see `_add_obstacles`).
    obstacles: list[str] = field(default_factory=list)
    # The object's longer footprint side (m).
    length_m: float = 0.0


_held: dict[str, _Held] = {}
# The scene of the last `observe()`: the objects a carried object must not hit.
_last_scene: Any = None
# Robot-frame XY of each obstacle box (`_add_obstacles`).
_obstacle_xy: dict[str, tuple[float, float]] = {}
# Footprint and top of each obstacle box (`_target_numbers` of its object).
_obstacle_numbers: dict[str, dict] = {}
_arms: list[dict] | None = None
_ready_points: dict[str, np.ndarray] = {}


def arm_names() -> list[dict]:
    """The robot's arms from `robot.info()`: a list of dicts with `name`,
    `gripper`, `grasp_link` and `gripper_links`."""
    global _arms
    if _arms is None:
        info = robot.info()
        _arms = [
            {"name": arm["name"], "gripper": arm.get("gripper", ""), "grasp_link": arm.get("grasp_link", ""), "gripper_links": list(arm.get("gripper_links") or [])}
            for arm in info.get("arms", [])
        ]
    return _arms


def _arm_entry(arm: str) -> dict:
    for entry in arm_names():
        if entry["name"] == arm:
            return entry
    raise ValueError(f"unknown arm {arm!r}")


_object_count = 0
# The ids of the objects the skills add to the planner's scene start with this;
# a random part per worker keeps them apart from objects of earlier tasks.
SCENE_PREFIX = "brainlib/"
_SESSION = uuid.uuid4().hex[:8]


def clear_planning_scene() -> list[str]:
    """Detach and remove every object that skills of this or an earlier task
    left in the planner's scene (ids starting with `brainlib/`); returns
    their ids. The planner's scene outlives a task, and a box left attached
    to a hand blocks plans. Other clients' objects stay."""
    removed: list[str] = []
    scene = robot.planner.get_planning_scene()
    for attached in scene.get("attached_objects") or []:
        if str(attached.get("id", "")).startswith(SCENE_PREFIX):
            robot.planner.apply_attached_collision_object(attached["id"], attached.get("frame", ""), touch_links=[], operation="detach")
    scene = robot.planner.get_planning_scene()
    stale = [str(entry["id"]) for entry in scene.get("objects") or [] if str(entry.get("id", "")).startswith(SCENE_PREFIX)]
    if stale:
        robot.planner.apply_collision_objects([{"id": object_id, "operation": "remove", "shapes": []} for object_id in stale])
        removed.extend(stale)
    _held.clear()
    return removed


def _new_object_id(kind: str = "") -> str:
    global _object_count
    _object_count += 1
    return f"{SCENE_PREFIX}{_SESSION}-{kind}{_object_count}"


def _box(object_id: str, numbers: dict) -> dict:
    height = max(numbers["top"] - numbers["bottom"], 0.01)
    return {
        "id": object_id,
        "operation": "add",
        "position": [numbers["x"], numbers["y"], numbers["bottom"] + height / 2],
        "orientation": list(geometry.quat_from_yaw(numbers["yaw"])),
        "shapes": [
            {
                "kind": "box",
                "dimensions": [max(numbers["length"], 0.01), max(numbers["width"], 0.01), height],
                "position": [0.0, 0.0, 0.0],
                "orientation": [0.0, 0.0, 0.0, 1.0],
                "mesh_vertices": [],
                "mesh_triangles": [],
            }
        ],
    }


def _scene_object(numbers: dict) -> str | None:
    """Add a box for the object to the planner's scene (which clears the
    object's cubes from the planner's depth map) and return its id; None when
    the planner refused it (the pick goes on without it)."""
    object_id = _new_object_id()
    try:
        robot.planner.apply_collision_objects([_box(object_id, numbers)])
    except RobotError as error:
        if _fatal(error):
            raise
        return None
    return object_id


def _add_obstacles(exclude_xy: Sequence[float], exclude_radius: float) -> list[str]:
    """Boxes for the objects of the last observation, except the one within
    `exclude_radius` of `exclude_xy` (the object being carried), in the
    planner's scene; returns their ids.

    The held object's box is exempted from the depth map while carried (the
    map sees the object in the hand); these boxes keep the carried object
    clear of the other objects all the same."""
    if _last_scene is None:
        return []
    boxes = []
    for instance in _last_scene.instances:
        numbers = _target_numbers(instance)
        if math.hypot(numbers["x"] - float(exclude_xy[0]), numbers["y"] - float(exclude_xy[1])) <= exclude_radius:
            continue
        box = _box(_new_object_id("obstacle-"), numbers)
        _obstacle_xy[box["id"]] = (numbers["x"], numbers["y"])
        _obstacle_numbers[box["id"]] = numbers
        boxes.append(box)
    if not boxes:
        return []
    try:
        robot.planner.apply_collision_objects(boxes)
    except RobotError as error:
        if _fatal(error):
            raise
        return []
    return [box["id"] for box in boxes]


def _remove_objects(object_ids: Sequence[str]) -> None:
    if not object_ids:
        return
    try:
        robot.planner.apply_collision_objects([{"id": object_id, "operation": "remove", "shapes": []} for object_id in object_ids])
    except RobotError as error:
        if _fatal(error):
            raise


def _remove_obstacles_near(held: _Held, x: float, y: float, radius: float) -> None:
    """Drop the obstacle boxes of `held` whose objects stand within `radius`
    of (`x`, `y`): the target the held object goes onto."""
    drop = [object_id for object_id in held.obstacles if object_id in _obstacle_xy and math.hypot(_obstacle_xy[object_id][0] - x, _obstacle_xy[object_id][1] - y) <= radius]
    _remove_objects(drop)
    held.obstacles = [object_id for object_id in held.obstacles if object_id not in drop]


def _shrink_obstacles(held: _Held, object_ids: Sequence[str]) -> int:
    """Replace the boxes `object_ids` of `held.obstacles` with boxes smaller by
    the planner's clearance less `SHRUNK_CLEARANCE_M` on each side and on
    top: the carried object may then pass those objects 1 cm apart instead of
    4 cm, and is still kept off them (the depth map does not guard it: its
    box is exempt from the map). A box shrunk before is removed. Returns how
    many boxes changed."""
    by = PLANNER_CLEARANCE_M - SHRUNK_CLEARANCE_M
    replace: list[tuple[str, dict, dict]] = []
    remove: list[str] = []
    for object_id in object_ids:
        numbers = _obstacle_numbers.get(object_id)
        if numbers is None or numbers.get("shrunk"):
            remove.append(object_id)
            continue
        small = dict(
            numbers,
            length=max(numbers["length"] - 2 * by, 0.01),
            width=max(numbers["width"] - 2 * by, 0.01),
            top=max(numbers["top"] - by, numbers["bottom"] + 0.01),
            shrunk=True,
        )
        replace.append((object_id, _box(_new_object_id("obstacle-"), small), small))
    gone = set(remove) | {old for old, _, _ in replace}
    if not gone:
        return 0
    # One all-or-none batch: the boxes go and their smaller ones come in.
    batch = [{"id": object_id, "operation": "remove", "shapes": []} for object_id in sorted(gone)] + [box for _, box, _ in replace]
    try:
        robot.planner.apply_collision_objects(batch)
    except RobotError as error:
        if _fatal(error):
            raise
        return 0
    for _, box, small in replace:
        _obstacle_numbers[box["id"]] = small
        _obstacle_xy[box["id"]] = (small["x"], small["y"])
    held.obstacles = [object_id for object_id in held.obstacles if object_id not in gone] + [box["id"] for _, box, _ in replace]
    return len(gone)


def _reset_obstacles(held: _Held, numbers: list[dict]) -> None:
    """Put back the full-size boxes `numbers` (taken before a place changed
    them) for the carried object, in place of its boxes now."""
    boxes = [_box(_new_object_id("obstacle-"), item) for item in numbers]
    batch = [{"id": object_id, "operation": "remove", "shapes": []} for object_id in held.obstacles] + boxes
    if not batch:
        return
    try:
        robot.planner.apply_collision_objects(batch)
    except RobotError as error:
        if _fatal(error):
            raise
        return
    for box, item in zip(boxes, numbers):
        _obstacle_numbers[box["id"]] = item
        _obstacle_xy[box["id"]] = (item["x"], item["y"])
    held.obstacles = [box["id"] for box in boxes]


def _refresh_map() -> None:
    """Empty the planner's depth map so that it fills again from the next
    depth frames: cubes it kept where the arm carried an object (the object
    seen in the hand) go away."""
    robot.planner.clear_occupancy_map()


def _move_planned(arm: str, point: Sequence[float], orientation: Sequence[float], *, free_axis: str, held: _Held | None = None, notes: list[str] | None = None) -> dict:
    """`robot.move_arm_planned` with the recoveries for a start in collision.

    In order: when carrying, exempt the held object's box from the depth map
    (the map sees the object in the hand); lift the hand straight up by
    `CLEAR_LIFT_M` (a hand left low over an object after a failed try starts
    next to its cubes); when carrying, shrink the other objects' boxes the
    start still touches to a 1 cm clearance (remove a box shrunk before);
    last, empty the depth map (cubes left where the
    hand carried an object) and plan again once it has filled from fresh
    depth frames."""
    notes = notes if notes is not None else []
    attempt = 0
    lifted = False
    planning_time = PLANNING_TIME_S
    while True:
        try:
            return robot.move_arm_planned(arm, list(point), list(orientation), free_axis=free_axis, planning_time_s=planning_time)
        except RobotError as error:
            if error.failure_kind == "unreachable" and MORE_TIME_MAY_HELP in error.message and planning_time == PLANNING_TIME_S:
                # The goal sampling ran out of time; it samples at random, so
                # a longer search can find a goal at the edge of the reach.
                planning_time = 2 * PLANNING_TIME_S
                continue
            if error.failure_kind == "precondition_failed" and attempt in range(1, 12):
                # The depth map is filling again after `_refresh_map`.
                attempt += 1
                time.sleep(0.5)
                continue
            if error.failure_kind != "start_in_collision":
                raise
            if held is not None and held.object_id is not None and not held.map_exempt:
                robot.planner.set_allowed_collision(held.object_id, [OCCUPANCY_MAP], True)
                held.map_exempt = True
                notes.append("the held object's box was exempted from the depth map (the map sees the object in the hand)")
                continue
            if not lifted:
                lifted = True
                state = robot.state()
                start = _grasp_point(state, arm)
                if start is not None:
                    try:
                        _line(arm, [float(start[0]), float(start[1]), float(start[2]) + CLEAR_LIFT_M], _grasp_orientation(state, arm), contact=False)
                        notes.append(f"the start was in collision ({error.message[:100]}); lifted the hand {CLEAR_LIFT_M} m and planned again")
                        continue
                    except RobotError as lift_error:
                        if _fatal(lift_error):
                            raise
            touched = [object_id for object_id in (held.obstacles if held is not None else []) if object_id in error.message]
            if touched and _shrink_obstacles(held, touched):
                # Shrink only the boxes the start touches (removed when
                # shrunk before); the others still keep the carried object
                # 4 cm clear. A refused batch changes nothing: fall through
                # instead of planning from the same start again.
                notes.append(f"the start stayed within the clearance of {len(touched)} other object box(es) ({error.message[:120]}); shrank them to a 1 cm clearance and planned again")
                continue
            if attempt > 0:
                raise
            _refresh_map()
            notes.append(f"the start was in collision with the depth map ({error.message[:120]}); emptied the map and planned again")
            attempt = 1
            time.sleep(0.5)


def _configuration_for_line(
    arm: str, pre: Sequence[float], orientation: Sequence[float], free_axis: str, line_end: Sequence[float], notes: list[str]
) -> dict | None:
    """Sample arm configurations at `pre` for the straight line down to
    `line_end`: dry-run plans (`robot.plan_arm_move`), each followed by the
    line's reach from the plan's end joints (`robot.check_line` with
    `start_joint_positions`, reach only: the line stops on contact anyway).
    The planner answers one start and goal with the same configuration
    every time, so the samples differ in jaw heading: the first asks for
    `orientation` with `free_axis` (with "z", the planner's own heading);
    the others turn the first's heading by `SAMPLE_TURNS` (+90, -90 and 180
    degrees) with a fixed heading, each planned for `DRY_RUN_TIME_S`; a
    fixed heading (`free_axis` "none") gets only its half turn, whose jaws
    close along the same line. Stops at the first sample whose line reaches
    `line_end`.

    Returns None when the first dry run finds no path (out of reach, a start
    in collision, a refused request: the planned move and its recoveries go
    as before; a later sample without a path is skipped), else a dict for
    the sample whose line goes deepest: `joints`, `orientation` (the planned
    grasp-point orientation, whose heading can differ from the one asked),
    `line_z` (how deep its line goes), `full` (it reaches `line_end`) and
    `samples` (dry runs made)."""
    best: dict | None = None
    end = [float(v) for v in line_end]
    turns = SAMPLE_TURNS if free_axis == "z" else (math.pi,)
    base = None if free_axis == "z" else _heading_of(orientation)
    for sample in range(1, 2 + len(turns)):
        if sample == 1:
            goal, axis, planning_time = list(orientation), free_axis, PLANNING_TIME_S
        else:
            goal = list(geometry.gripper_down_quaternion(geometry.wrap_angle(base + turns[sample - 2])))
            axis, planning_time = "none", DRY_RUN_TIME_S
        try:
            plan = robot.plan_arm_move(arm, list(pre), goal, free_axis=axis, planning_time_s=planning_time)
        except RobotError as error:
            if _fatal(error):
                raise
            return best
        joints = plan.get("final_joint_positions")
        reached = (plan.get("final_pose") or {}).get("orientation")
        if not plan.get("reachable") or not joints or not reached:
            if best is None:
                return None
            best["samples"] = sample
            continue
        if base is None:
            base = _heading_of(reached)
        try:
            line = robot.check_line(arm, [{"position": end, "orientation": list(reached)}], avoid_collisions=False, start_joint_positions=joints)
        except RobotError as error:
            if _fatal(error):
                raise
            return best
        full = bool(line.get("reachable"))
        final = (line.get("final_pose") or {}).get("position")
        if full:
            line_z = end[2]
        elif final and float(line.get("fraction") or 0.0) > 0.0:
            line_z = float(final[2])
        else:
            line_z = float(pre[2])
        if best is None or line_z < best["line_z"] - 1e-4:
            best = {"joints": [float(v) for v in joints], "orientation": [float(v) for v in reached], "line_z": line_z, "full": full}
        best["samples"] = sample
        if full:
            break
    if best is not None and best["samples"] > 1:
        notes.append(
            f"sampled {best['samples']} arm configurations (jaw headings) above ({end[0]:.3f}, {end[1]:.3f}): "
            + (f"the line down to {end[2]:.3f} stays inside the joint limits from the last" if best["full"] else f"the deepest line down ends at {best['line_z']:.3f} (wanted {end[2]:.3f})")
        )
    return best


def _move_to_configuration(arm: str, choice: dict, notes: list[str], *, carrying: bool = False) -> bool:
    """`robot.move_arm_planned_joints` to `choice`'s joints; False (noted) when
    the move failed in a way a planned move to the pose may get around. While
    `carrying`, the move takes at least the time that keeps the largest joint
    change at `CARRY_JOINT_SPEED_RAD_S`."""
    duration = 0.0
    if carrying:
        now = _state_arm(robot.state(), arm).get("joints") or []
        if len(now) == len(choice["joints"]):
            travel = max((abs(float(a) - float(b)) for a, b in zip(now, choice["joints"])), default=0.0)
            duration = min(MAX_CARRY_MOVE_S, travel / CARRY_JOINT_SPEED_RAD_S)
    try:
        robot.move_arm_planned_joints(arm, choice["joints"], planning_time_s=PLANNING_TIME_S, duration_s=duration)
    except RobotError as error:
        # "not_allowed": a gateway without joint-goal moves.
        if _fatal(error) and error.failure_kind != "not_allowed":
            raise
        notes.append(f"the move to the chosen arm configuration failed ({error.failure_kind}: {error.message[:100]}); planned to the pose instead")
        return False
    return True


def _allow_gripper(object_id: str | None, arm: str) -> None:
    if object_id is None:
        return
    try:
        robot.planner.set_allowed_collision(object_id, _arm_entry(arm)["gripper_links"], True)
    except RobotError as error:
        if _fatal(error):
            raise


def _attach(object_id: str | None, arm: str) -> None:
    if object_id is None:
        return
    entry = _arm_entry(arm)
    try:
        robot.planner.apply_attached_collision_object(object_id, entry["grasp_link"], touch_links=entry["gripper_links"], operation="attach")
    except RobotError as error:
        if _fatal(error):
            raise


def _exempt_from_map(object_id: str | None) -> bool:
    """Let the attached object's box touch the depth map, which sees the
    object in the hand (every carried plan would start in collision); the
    other objects' boxes (`_add_obstacles`) keep it clear of them."""
    if object_id is None:
        return False
    try:
        robot.planner.set_allowed_collision(object_id, [OCCUPANCY_MAP], True)
    except RobotError as error:
        if _fatal(error):
            raise
        return False
    return True


def _drop_scene_object(object_id: str | None, arm: str | None = None) -> None:
    """Detach the object from the hand (when attached) and remove it from the
    planner's scene; the depth map sees the real object again."""
    if object_id is None:
        return
    if arm is not None:
        entry = _arm_entry(arm)
        try:
            robot.planner.apply_attached_collision_object(object_id, entry["grasp_link"], touch_links=[], operation="detach")
        except RobotError as error:
            if _fatal(error):
                raise
    try:
        robot.planner.apply_collision_objects([{"id": object_id, "operation": "remove", "shapes": []}])
    except RobotError as error:
        if _fatal(error):
            raise


def _gripper_of(arm: str) -> str:
    for entry in arm_names():
        if entry["name"] == arm:
            return entry["gripper"]
    raise ValueError(f"unknown arm {arm!r}; the arms are {[entry['name'] for entry in arm_names()]}")


def _arm_order(y: float, arm: str | None) -> list[str]:
    names = [entry["name"] for entry in arm_names()]
    if arm is not None:
        if arm not in names:
            raise ValueError(f"unknown arm {arm!r}; the arms are {names}")
        return [arm]
    left = [name for name in names if "left" in name]
    right = [name for name in names if "right" in name]
    order = (left + right) if y >= 0 else (right + left)
    return order + [name for name in names if name not in order]


def holding() -> dict:
    """What the skills believe each gripper holds (from their own picks): a dict
    gripper -> {arm, label, width_m, height_m, opening}. Check it against a
    measurement (`robot.state()` openings, a wrist picture) before you rely on it."""
    return {
        gripper: {"arm": held.arm, "label": held.label, "width_m": held.width_m, "height_m": held.height_m, "opening": held.opening}
        for gripper, held in _held.items()
    }


def _state_arm(state: dict, arm: str) -> dict:
    arms = state.get("arms", {})
    if isinstance(arms, dict):
        return arms.get(arm, {})
    for entry in arms:
        if entry.get("name") == arm:
            return entry
    return {}


def _pose_of(state: dict, arm: str) -> dict:
    """The grasp-point pose of `arm` in a `robot.state()` answer: the arm entry
    holds `position` and `orientation`."""
    entry = _state_arm(state, arm)
    return entry if "position" in entry else (entry.get("grasp_pose") or entry.get("pose") or {})


def _grasp_point(state: dict, arm: str) -> np.ndarray | None:
    pose = _pose_of(state, arm)
    if pose.get("position") is None:
        return None
    return np.asarray(pose["position"], dtype=float)


def _grasp_orientation(state: dict, arm: str) -> list[float] | None:
    pose = _pose_of(state, arm)
    if pose.get("orientation") is None:
        return None
    return [float(value) for value in pose["orientation"]]


def _opening(state: dict, gripper: str) -> float | None:
    grippers = state.get("grippers", {})
    entry = grippers.get(gripper) if isinstance(grippers, dict) else next((g for g in grippers if g.get("name") == gripper), None)
    if entry is None:
        return None
    if isinstance(entry, (int, float)):
        return float(entry)
    value = entry.get("opening")
    return None if value is None else float(value)


def _line(arm: str, position: Sequence[float], orientation: Sequence[float] | None, *, contact: bool) -> dict:
    """A straight move of the grasp point, slow and stopping on contact when `contact`."""
    state = robot.state()
    start = _grasp_point(state, arm)
    length = float(np.linalg.norm(np.asarray(position, dtype=float) - start)) if start is not None else 0.1
    duration = max(0.8, length / LINE_DOWN_SPEED_M_S) if contact else 0.0
    return robot.move_arm(arm, position, orientation, duration_s=duration, contact_gap_m=CONTACT_GAP_M if contact else 0.0)


def arms_to_ready(force: bool = False) -> None:
    """Move both arms to the ready pose (raised in front of the body, out of the
    chest camera's view of the table), unless they already stand there."""
    if not force and _ready_points:
        state = robot.state()
        if all(
            (point := _grasp_point(state, arm)) is not None and float(np.linalg.norm(point - ready)) < 0.03
            for arm, ready in _ready_points.items()
        ):
            return
    robot.move_to_ready()
    state = robot.state()
    for entry in arm_names():
        point = _grasp_point(state, entry["name"])
        if point is not None:
            _ready_points[entry["name"]] = point


def catalog() -> str:
    """The skill catalogue: each skill's version, what it does, when it
    applies, what it is not for, and the evidence it rests on."""
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).with_name("catalog.json")).read_text())
    lines = [f"skills catalogue {data['catalog_version']}"]
    for entry in data["skills"]:
        lines.append(
            f"- {entry['name']} v{entry['version']}: {entry['description']} Applies: {entry['applies_when']} Not for: {entry['not_for']} Evidence: {entry['evidence']}"
        )
    return "\n".join(lines)


def _note_observation(scene: Any) -> None:
    """Tell the task session what the latest observation measured (no pictures)."""
    from brainlib import api

    try:
        api._call(
            "session.observed",
            {
                "camera": scene.camera,
                "capture_index": scene.capture_index,
                "timestamp": scene.timestamp,
                "plane_z": round(float(scene.plane.height_z), 4),
                "objects": [
                    {key: value for key, value in instance.to_dict().items() if key in ("id", "color", "center", "size_major", "size_minor", "height_m", "notes")}
                    for instance in scene.instances
                ],
            },
        )
    except Exception:
        pass


@dataclass
class Observation:
    """A fresh chest observation: `frame` (the RGB-D Frame), `scene` (the
    `perception.Scene` measured from it: plane, instances, floating groups)
    and `picture` (the annotated colour picture with the instance numbers)."""

    frame: Any
    scene: Any
    picture: np.ndarray
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        """The instance table of the scene (robot frame, meters)."""
        return self.scene.describe()

    def instance(self, instance_id: int):
        """The instance with this number in the picture."""
        return self.scene.get(instance_id)


def observe(*, clear_view: bool = True, show_picture: bool = True, caption: str = "chest observation", **segment_options) -> Observation:
    """Capture a fresh chest RGB-D frame after the robot stands still and measure
    the table top in it.

    `clear_view` first moves the arms to the ready pose (out of the view) when
    they are not there. The capture is taken after the last motion ended. With
    `show_picture` the annotated picture goes to the Director and the instance
    table is printed. `segment_options` go to `perception.segment_tabletop`.
    """
    from brainlib import perception

    if clear_view:
        arms_to_ready()
    stamp = robot.state().get("timestamp")
    frame = robot.capture("chest", after=stamp)
    notes: list[str] = []
    scene = perception.segment_tabletop(frame, **segment_options)
    picture = perception.annotate(frame, scene)
    global _last_scene
    _last_scene = scene
    _note_observation(scene)
    if show_picture:
        show(picture, caption)
        print(scene.describe())
    return Observation(frame, scene, picture, notes)


# Where a table point should appear in a wrist picture taken pointing down:
# the middle of the band above the jaws (fractions of the picture's width and
# height). The hand and the jaws cover the lower part of the picture, so a
# point straight under the grasp point is hidden.
WRIST_VIEW_PIXEL = (0.5, 0.15)


def _view_shift(frame: Any, x: float, y: float, z: float) -> np.ndarray:
    """The XY shift of the hand that brings table point (`x`, `y`, `z`) to
    `WRIST_VIEW_PIXEL` in a wrist picture taken with the same height and
    orientation as `frame` (a translation of the camera moves the point its
    ray meets on the table by the same amount)."""
    intrinsics = frame.color_intrinsics
    origin, direction = geometry.camera_ray_base(frame, WRIST_VIEW_PIXEL[0] * intrinsics.width, WRIST_VIEW_PIXEL[1] * intrinsics.height)
    if direction[2] > -1e-3:
        return np.zeros(2)
    ground = origin + (z - origin[2]) / direction[2] * direction
    return np.array([x - ground[0], y - ground[1]])


def look_from_above(x: float, y: float, *, height_m: float = 0.22, arm: str | None = None, surface_z: float | None = None, yaw: float | None = None) -> Any:
    """Move a wrist camera above robot-frame point (`x`, `y`) looking down and
    return a fresh colour Frame from it (shown to the Director).

    `height_m` is the grasp point's height above `surface_z` (the table plane z;
    measured from a chest frame when None). `arm` chooses the arm (default: the
    arm on the point's side). After the first move the hand shifts so that the
    point appears above the jaws in the picture (near `WRIST_VIEW_PIXEL`),
    not under them; the pixel where the point projects is printed. The wrist
    cameras have no depth: use the picture to see what the chest camera
    cannot, then measure with the chest camera."""
    if surface_z is None:
        surface_z = observe(clear_view=False, show_picture=False).scene.plane.height_z
    last_error: RobotError | None = None
    for name in _arm_order(y, arm):
        reached = False
        for heading in ([yaw] if yaw is not None else [None] + _preferred(name)[:2]):
            try:
                _move_planned(
                    name,
                    [x, y, surface_z + height_m],
                    geometry.gripper_down_quaternion(0.0 if heading is None else heading),
                    free_axis="z" if heading is None else "none",
                )
            except RobotError as error:
                if _fatal(error):
                    raise
                last_error = error
                continue
            reached = True
            break
        if not reached:
            continue
        camera = _camera_of(name)
        stamp = robot.state().get("timestamp")
        frame = robot.capture(camera, after=stamp)
        shift = _view_shift(frame, x, y, surface_z)
        if float(np.linalg.norm(shift)) > 0.01:
            state = robot.state()
            point, orientation = _grasp_point(state, name), _grasp_orientation(state, name)
            if point is not None and orientation is not None:
                try:
                    _move_planned(name, [float(point[0] + shift[0]), float(point[1] + shift[1]), float(point[2])], orientation, free_axis="none")
                    stamp = robot.state().get("timestamp")
                    frame = robot.capture(camera, after=stamp)
                except RobotError as error:
                    if _fatal(error):
                        raise
                    print(f"look_from_above: the hand could not shift by ({shift[0]:.3f}, {shift[1]:.3f}) m to bring the point above the jaws ({error.failure_kind}); the jaws may hide it")
        uv, _, visible = geometry.project(frame.color_intrinsics, frame.T_base_camera, [x, y, surface_z])
        where = f"({uv[0][0]:.0f}, {uv[0][1]:.0f})" if visible[0] else "outside the picture"
        print(f"{camera}: table point ({x:.3f}, {y:.3f}) projects at pixel {where} of {frame.color_intrinsics.width}x{frame.color_intrinsics.height}")
        show(frame, f"{camera} from above ({x:.2f}, {y:.2f})")
        return frame
    raise RobotError("skills.look_from_above", FAILED, "unreachable", f"no arm reached above ({x:.3f}, {y:.3f}): {last_error}")


def _camera_of(arm: str) -> str:
    info = robot.info()
    for camera in info.get("cameras", []):
        if camera.get("carried_by") == arm:
            return camera["name"]
    raise ValueError(f"no camera rides on {arm}")


def _target_numbers(target: Any) -> dict:
    """x, y, top, bottom, width (across the jaws), length, yaw of the major
    side, from a perception Instance or a dict with the same names."""
    if hasattr(target, "center") and hasattr(target, "top_z"):
        return {
            "x": float(target.center[0]),
            "y": float(target.center[1]),
            "top": float(target.top_z),
            "bottom": float(target.bottom_z),
            "width": float(target.size_minor),
            "length": float(target.size_major),
            "yaw": float(target.yaw),
            "label": f"instance {target.id} ({target.color_name})",
        }
    if isinstance(target, dict):
        center = target.get("center") or target.get("position")
        return {
            "x": float(center[0]),
            "y": float(center[1]),
            "top": float(target["top_z"]),
            "bottom": float(target["bottom_z"]),
            "width": float(target.get("size_minor", target.get("width", 0.06))),
            "length": float(target.get("size_major", target.get("length", 0.06))),
            "yaw": float(target.get("yaw", 0.0)),
            "label": str(target.get("label", "")),
        }
    raise TypeError("target must be a perception Instance or a dict with center, top_z, bottom_z (and size_minor, size_major, yaw)")


# Jaw headings (degrees, `geometry.gripper_down_quaternion`) for which the
# OpenArm v2 planner found pointing-down plans over the table, most often
# first (a plan-only survey of both arms over the reachable table area;
# heading 90 had none for either arm).
PREFERRED_HEADINGS_DEG = {"left": (0, 315, 180, 225, 270, 45), "right": (0, 180, 225, 135, 315, 270)}
PLANNING_TIME_S = 3.0


def _preferred(arm: str) -> list[float]:
    side = "left" if "left" in arm else "right"
    return [math.radians(value) for value in PREFERRED_HEADINGS_DEG[side]]


def _circular_distance(a: float, b: float) -> float:
    return abs(geometry.wrap_angle(a - b))


def _grasp_yaws(numbers: dict, yaw: float | None, arm: str) -> list[float | None]:
    """Jaw headings to try with `arm`: the given one; for a round footprint
    any heading first (None), then the arm's preferred headings; else across
    the narrow side, in both wrist turns, the one nearer a preferred heading
    first."""
    if yaw is not None:
        return [yaw]
    preferred = _preferred(arm)
    round_footprint = numbers["length"] < 1.15 * max(numbers["width"], 1e-6)
    if round_footprint:
        # None: any heading about the approach (the planner's free z axis).
        return [None] + preferred[:2]
    across = numbers["yaw"] + math.pi / 2
    options = [geometry.wrap_angle(across), geometry.wrap_angle(across + math.pi)]
    return sorted(options, key=lambda heading: min(_circular_distance(heading, p) for p in preferred))


def _grasp_heights(numbers: dict, grasp_depth_m: float) -> tuple[float, float]:
    """Where `pick` closes on an object (`_target_numbers`): the grasp
    point's height, and the highest it may close at when the line down
    cannot go that deep (the joint limits).

    The grasp point stands `grasp_depth_m` (at most half the height) under
    the top, and a line cut short closes at least `MIN_GRASP_DEPTH_M` under
    it. A round object about as tall as it is wide (`ROUND_TALL_RATIO` to
    1.3 times its width: an apple, a ball, a lemon) is grasped
    `ROUND_GRASP_UNDER_MIDDLE_M` under the middle of its height, where it is
    widest, with its top at most `PALM_ABOVE_GRASP_M` above the grasp point,
    and closes no higher than that: a line cut short (it closes
    `LINE_REACH_MARGIN_M` above where it stops) would close at its middle or
    above it, where the squeeze pushes it out of the jaws (`pick` closes
    there only as a last resort, when no other try held it). A lower round
    object (a tuna can) is grasped at the middle of its height. Never lower
    than 1 cm above the bottom."""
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


def pick(target: Any, *, arm: str | None = None, yaw: float | None = None, grasp_depth_m: float = GRASP_DEPTH_M, lift_m: float = LIFT_M, max_attempts: int = 6) -> dict:
    """Pick `target` from above and lift it.

    `target` is a `perception.Instance` from a fresh observation, or a dict with
    `center` [x, y, z], `top_z`, `bottom_z`, `size_minor` (the width the jaws
    close across), `size_major` and `yaw` (heading of the major side).

    Adds a box for the object to the planner's scene, then tries the arm on
    the object's side first, then the other arm, with jaw headings the arm
    reaches (across the narrow side for an elongated object; `yaw` fixes the
    heading). The grasp point stands `grasp_depth_m` under the object's top
    (at most half its height); a round object about as tall as it is wide,
    such as an apple or a ball, is grasped `ROUND_GRASP_UNDER_MIDDLE_M` under
    the middle of its height, where it is widest, since jaws closed above
    the widest part squeeze it out of the hand; a lower round object (a tuna
    can) at the middle (`_grasp_heights`). For each try: open the jaws to
    the width plus a margin; a planned move to 7.5 cm above the grasp point
    in an arm configuration from which the line down stays inside the joint
    limits (up to `CONFIGURATION_SAMPLES` dry runs at different jaw
    headings, a half turn only for a fixed heading; when none reaches the
    grasp point, the grasp goes as deep as the deepest line if it closes
    (`LINE_REACH_MARGIN_M` above where the line stops) at least
    `MIN_GRASP_DEPTH_M` under the top, except for a round object about as
    tall as it is wide, else the try is skipped: with the default
    `grasp_depth_m` that leaves no room, so the line must reach the grasp
    point, and a deeper `grasp_depth_m` leaves room for a shorter line; when every other try
    failed, such a round object's skipped tries run again as a last resort,
    deepest line first, closing at least `MIN_GRASP_DEPTH_M` under the top,
    with a note in `attempts` that the object can slide out of such a grasp
    within tens of seconds); a slow line down that stops on
    contact, a close (an opening under 0.05 means the jaws met nothing:
    open, back up, next try), the box attached to the hand, a lift by
    `lift_m`, and a slip check of the opening after the lift.

    Pass `arm` when the object then goes where only one arm reaches: the arm
    on the object's side often cannot reach the other side of the table
    (check both points with `robot.plan_arm_move` first).

    Returns a dict: `arm`, `gripper`, `grasp_point`, `yaw`, `opening_closed`,
    `opening_lifted`, `attempts` (what each try did). Raises `RobotError`
    (operation `skills.pick`, outcome `failed`) when no try holds the object
    or the object slipped during the lift (observe again: it moved); a stop,
    a spent budget or a robot leased by another client or halted is raised as
    it came.
    """
    numbers = _target_numbers(target)
    height = max(numbers["top"] - numbers["bottom"], 0.0)
    grasp_z, highest_z = _grasp_heights(numbers, grasp_depth_m)
    width = max(numbers["width"], 0.01)
    if width + 2 * APPROACH_MARGIN_M > JAW_TRAVEL_M + 1e-6:
        raise RobotError("skills.pick", FAILED, "too_wide", f"the object is {width:.3f} m across its narrow side; the jaws open {JAW_TRAVEL_M} m")
    opening = float(np.clip((width + 2 * APPROACH_MARGIN_M) / JAW_TRAVEL_M, 0.3, 1.0))
    grasp = [numbers["x"], numbers["y"], grasp_z]
    pre = [numbers["x"], numbers["y"], grasp_z + CLEARANCE_M]
    attempts: list[str] = []
    tries = [(name, heading) for name in _arm_order(numbers["y"], arm) for heading in _grasp_yaws(numbers, yaw, name)][:max_attempts]
    # A round object's tries whose line down stops above `highest_z` but at
    # least MIN_GRASP_DEPTH_M under the top, with their sampled arm
    # configuration: the last resort, deepest line first, once every other
    # try failed.
    deep_enough = numbers["top"] - MIN_GRASP_DEPTH_M
    middle = 0.5 * (numbers["top"] + numbers["bottom"])
    shallow_tries: list[tuple[float, str, float | None, dict]] = []

    def passes():
        for name, heading in tries:
            yield name, heading, highest_z, None
        for _, name, heading, sampled_before in sorted(shallow_tries, key=lambda item: item[0]):
            yield name, heading, deep_enough, sampled_before

    object_id = _scene_object(numbers)
    attached_to: str | None = None
    allowed: set[str] = set()
    try:
        for name, heading, limit, sampled_before in passes():
            gripper = _gripper_of(name)
            if gripper in _held:
                attempts.append(f"{name}: its gripper already holds {_held[gripper].label or 'an object'}")
                continue
            if name not in allowed:
                _allow_gripper(object_id, name)
                allowed.add(name)
            orientation = list(geometry.gripper_down_quaternion(0.0 if heading is None else heading))
            label = f"{name} jaw heading {'free' if heading is None else f'{math.degrees(heading):.0f} deg'}"
            free_axis = "none" if heading is not None else "z"
            line_to, line_z = grasp, grasp_z
            try:
                robot.move_gripper(gripper, opening)
                choice = sampled_before or _configuration_for_line(name, pre, orientation, free_axis, grasp, attempts)
                if choice is not None and not choice["full"]:
                    shallow = choice["line_z"] + LINE_REACH_MARGIN_M
                    if shallow > limit:
                        attempts.append(
                            f"{label}: from no sampled arm configuration above the grasp point does the line down stay inside the joint limits deep enough (to {choice['line_z']:.3f}, closing no higher than {limit:.3f}, the top at {numbers['top']:.3f})"
                        )
                        if limit < deep_enough and shallow <= deep_enough:
                            shallow_tries.append((shallow, name, heading, choice))
                        continue
                    line_to, line_z = [grasp[0], grasp[1], shallow], shallow
                    attempts.append(f"{label}: the line down stays inside the joint limits to {choice['line_z']:.3f} only; grasping at {shallow:.3f}, {numbers['top'] - shallow:.3f} m under the top")
                    if shallow > highest_z:
                        # Only a round object's second pass gets here.
                        attempts.append(
                            f"{label}: the last resort for a round object: no line down reaches under its widest part from here, so the jaws close "
                            f"{shallow - middle:+.3f} m from the middle of its height, where the squeeze can push it out of the jaws "
                            "(live, an apple held still 4 mm above its middle fell after 30 s): carry it at once"
                        )
                sampled = choice is not None and _move_to_configuration(name, choice, attempts)
                if not sampled:
                    _move_planned(name, pre, orientation, free_axis=free_axis, notes=attempts)
                if heading is None or sampled:
                    # The hand's heading now: a sampled configuration can
                    # hold the jaws at another heading (a fixed one turned
                    # by a half turn closes along the same line).
                    orientation = _grasp_orientation(robot.state(), name) or orientation
                    heading = _heading_of(orientation)
            except RobotError as error:
                if _fatal(error):
                    raise
                attempts.append(f"{label}: no way to the pre-grasp point ({error.failure_kind}: {error.message[:160]})")
                continue
            try:
                down = _line(name, line_to, orientation, contact=True)
            except RobotError as error:
                if _fatal(error):
                    raise
                attempts.append(f"{label}: the line down failed ({error.failure_kind}: {error.message[:160]})")
                # The planned move ended in a configuration from which the
                # line cannot be tracked; the next try plans from ready.
                _clear_arm(name)
                continue
            reached = np.asarray((down.get("final_pose") or {}).get("position", line_to), dtype=float)
            if down.get("ended_on_contact") and reached[2] > line_z + 0.02:
                attempts.append(f"{label}: touched something {reached[2] - line_z:.3f} m above the grasp point")
                _back_up(name, pre, orientation)
                continue
            closed = robot.move_gripper(gripper, 0.0)
            closed_opening = float(closed.get("final_opening", 0.0))
            if closed_opening < HOLD_OPENING_MIN:
                attempts.append(f"{label}: the jaws closed on nothing (opening {closed_opening:.3f})")
                robot.move_gripper(gripper, opening)
                _back_up(name, pre, orientation)
                continue
            _attach(object_id, name)
            attached_to = name
            map_exempt = _exempt_from_map(object_id)
            lift_to = [reached[0], reached[1], reached[2] + lift_m]
            try:
                _line(name, lift_to, orientation, contact=False)
            except RobotError as error:
                if _fatal(error):
                    raise
                lift_to = [reached[0], reached[1], reached[2] + lift_m / 2]
                _line(name, lift_to, orientation, contact=False)
            time.sleep(0.5)
            lifted = _opening(robot.state(), gripper)
            if lifted is None or lifted < HOLD_OPENING_MIN or closed_opening - lifted > HOLD_DROP_MAX:
                robot.move_gripper(gripper, opening)
                _drop_scene_object(object_id, name)
                object_id = None
                attached_to = None
                attempts.append(f"{label}: the object slipped during the lift (opening {closed_opening:.3f} then {lifted})")
                raise RobotError("skills.pick", FAILED, "slipped", "; ".join(attempts) + "; the object moved: observe again before another try")
            obstacles = _add_obstacles((numbers["x"], numbers["y"]), max(0.04, 0.5 * numbers["length"]))
            _held[gripper] = _Held(
                name, gripper, orientation, float(reached[2] - numbers["bottom"]), height, width, closed_opening, numbers["label"], object_id,
                map_exempt=map_exempt, obstacles=obstacles, length_m=float(numbers["length"]),
            )
            attempts.append(f"{label}: holding (opening {closed_opening:.3f} closed, {lifted:.3f} lifted)")
            return {
                "arm": name,
                "gripper": gripper,
                "grasp_point": [round(float(v), 4) for v in reached],
                "yaw": round(heading, 4),
                "opening_closed": round(closed_opening, 4),
                "opening_lifted": round(float(lifted), 4),
                "attempts": attempts,
            }
    except BaseException:
        if object_id is not None and not any(held.object_id == object_id for held in _held.values()):
            try:
                # Detach first when attached: the planner refuses to remove an attached object.
                _drop_scene_object(object_id, attached_to)
            except RobotError:
                pass
        raise
    _drop_scene_object(object_id)
    raise RobotError("skills.pick", FAILED, "no_grasp", "no try held the object: " + "; ".join(attempts))


def _fatal(error: RobotError) -> bool:
    """A failure no other try can get around: a stop, a spent budget, a lost
    endpoint, or a robot leased by another client or halted."""
    return error.outcome in (CANCELLED, BLOCKED, UNAVAILABLE) or error.failure_kind in ("leased", "halted")


def _clear_arm(arm: str) -> None:
    """Lift the hand of `arm` straight up by `CLEAR_LIFT_M`, then move the
    arms to the ready pose."""
    state = robot.state()
    start = _grasp_point(state, arm)
    if start is not None:
        _back_up(arm, [float(start[0]), float(start[1]), float(start[2]) + CLEAR_LIFT_M], _grasp_orientation(state, arm))
    try:
        arms_to_ready(force=True)
    except RobotError as error:
        if _fatal(error):
            raise


def _back_up(arm: str, point: Sequence[float], orientation: Sequence[float]) -> None:
    try:
        _line(arm, point, orientation, contact=False)
    except RobotError as error:
        if _fatal(error):
            raise


def _held_by(arm: str | None) -> _Held:
    candidates = [held for held in _held.values() if arm is None or held.arm == arm]
    if not candidates:
        raise RobotError("skills.place", FAILED, "not_holding", "no gripper holds an object picked by skills.pick" + (f" on {arm}" if arm else ""))
    if len(candidates) > 1:
        raise ValueError("both grippers hold an object: name the arm")
    return candidates[0]


def _heading_of(orientation: Sequence[float]) -> float:
    """The jaw heading of a pointing-down grasp orientation (its +Y in the robot XY plane)."""
    closing = geometry.quat_rotate(orientation, [0.0, 1.0, 0.0])
    return math.atan2(float(closing[1]), float(closing[0]))


def _lower_and_open(
    held: _Held, points_for: Callable[[], list[tuple[float, float]]], line_ends: Sequence[float], *, approach_m: float, around: tuple[float, float, float]
) -> dict:
    """Set the held object down at the first release point of `points_for()`
    (best first, for the carried object's obstacle boxes now) that works, then
    open and back up.

    The approach stands `approach_m` above the highest of `line_ends` (the
    grasp point heights to descend to, deepest first). For each release
    point: a dry-run plan with any jaw heading (`robot.plan_arm_move`; points
    it finds out of reach are skipped; one whose start is inside a
    neighbour's clearance first lifts the hand); a planned move above the
    point (to a sampled arm configuration whose line down reaches the
    deepest height when there is one, at a carrying speed); a slow line down to each of `line_ends` in turn, stopping on
    contact (a line that leaves the joint limits goes as deep as it can, then
    the next height); then the held jaw heading when it differs. Points whose
    dry run ran out of time get one longer dry run (the best few). When
    planning, not the lines, blocked every point, the boxes of the
    neighbours that can block a release point are shrunk to a 1 cm clearance
    once and the points not yet planned are tried again."""
    failures: list[str] = []
    _check_still_held(held, "before the place")
    approach_z = max(line_ends) + approach_m
    planned: set[tuple[float, float]] = set()
    for attempt in range(2):
        planning_blocked = False
        slow: list[tuple[float, float]] = []
        for x, y in [point for point in points_for()[:MAX_RELEASE_POINTS] if point not in planned]:
            verdict = _dry_run_carried(held, [x, y, approach_z], failures, DRY_RUN_TIME_S)
            if verdict == "maybe":
                slow.append((x, y))
                continue
            if verdict == "no":
                planning_blocked = True
                continue
            result, plan_failed = _release_at(held, x, y, approach_z, line_ends, approach_m, failures, planned)
            if result is not None:
                return result
            planning_blocked = planning_blocked or plan_failed
        for x, y in slow[:MAX_SLOW_DRY_RUNS]:
            if _dry_run_carried(held, [x, y, approach_z], failures, SLOW_DRY_RUN_TIME_S) != "yes":
                planning_blocked = True
                continue
            result, plan_failed = _release_at(held, x, y, approach_z, line_ends, approach_m, failures, planned)
            if result is not None:
                return result
            planning_blocked = planning_blocked or plan_failed
        if attempt == 1 or not planning_blocked:
            break
        # The planner keeps 4 cm from every box: a release point next to
        # another object can be out of reach only for that. Shrink, once,
        # the full-size boxes of the objects that can block a release point
        # (footprint within `around`: centre x, y and radius).
        cx, cy, radius = around
        near = [
            object_id
            for object_id in held.obstacles
            if object_id in _obstacle_numbers and not _obstacle_numbers[object_id].get("shrunk") and _rect_distance(cx, cy, _obstacle_numbers[object_id]) <= radius
        ]
        if not near or not _shrink_obstacles(held, near):
            break
        failures.append(f"planned again with the boxes of {len(near)} neighbouring object(s) shrunk to a 1 cm clearance")
    raise RobotError("skills.place", FAILED, "unreachable", "no release point worked with the held object: " + "; ".join(failures))


def _release_at(
    held: _Held, x: float, y: float, approach_z: float, line_ends: Sequence[float], approach_m: float, failures: list[str], planned: set[tuple[float, float]]
) -> tuple[dict | None, bool]:
    """Above (`x`, `y`) with any jaw heading, then down; then with the held
    heading when the first one differs from it. Returns (the result, or None;
    whether planning failed)."""
    pre = [x, y, approach_z]
    deepest = [x, y, min(line_ends)]
    orientation = _plan_carried(held, pre, None, failures, deepest)
    if orientation is None:
        return None, True
    planned.add((x, y))
    _check_still_held(held, f"above the release point ({x:.3f}, {y:.3f})")
    result = _descend(held, x, y, line_ends, orientation, approach_m, failures)
    if result is not None:
        return result, False
    held_heading = _heading_of(held.orientation)
    if _circular_distance(_heading_of(orientation), held_heading) > math.radians(10):
        orientation = _plan_carried(held, pre, held_heading, failures, deepest)
        if orientation is not None:
            _check_still_held(held, f"above the release point ({x:.3f}, {y:.3f})")
            result = _descend(held, x, y, line_ends, orientation, approach_m, failures)
            if result is not None:
                return result, False
    return None, False


def _check_still_held(held: _Held, where: str) -> None:
    """Raise `RobotError` (skills.place, failed, `dropped`) when the gripper's
    opening shows the object left the hand during the carry: the jaws closed
    further (under `HOLD_OPENING_MIN`, or by more than `HOLD_DROP_MAX`). The
    skills then forget the object and its boxes; observe again to find it."""
    opening = _opening(robot.state(), held.gripper)
    if opening is None or (opening >= HOLD_OPENING_MIN and held.opening - opening <= HOLD_DROP_MAX):
        return
    _held.pop(held.gripper, None)
    _drop_scene_object(held.object_id, held.arm)
    _remove_objects(held.obstacles)
    held.obstacles = []
    raise RobotError(
        "skills.place",
        FAILED,
        "dropped",
        f"the object left the hand during the carry ({where}: gripper opening {opening:.3f}, {held.opening:.3f} when it closed on it); observe again to find where it is",
    )


def _descend(held: _Held, x: float, y: float, line_ends: Sequence[float], orientation: list[float], approach_m: float, failures: list[str]) -> dict | None:
    """Lines down to `line_ends` in turn (deepest first) and the release at the
    first that works; a line that leaves the joint limits goes as deep as the
    limits let it when that is lower than the next height. None when no line
    worked."""
    for index, z in enumerate(line_ends):
        try:
            down = _line(held.arm, [x, y, z], orientation, contact=True)
        except RobotError as error:
            if _fatal(error) or error.failure_kind != "unreachable":
                raise
            failures.append(f"line down to ({x:.3f}, {y:.3f}, {z:.3f}): {error.message[:90]}")
            if index + 1 < len(line_ends):
                reach = _line_reach_z(held.arm, [x, y, z], orientation)
                if reach is not None and reach + LINE_REACH_MARGIN_M < line_ends[index + 1]:
                    aim = reach + LINE_REACH_MARGIN_M
                    try:
                        down = _line(held.arm, [x, y, aim], orientation, contact=True)
                    except RobotError as reach_error:
                        if _fatal(reach_error) or reach_error.failure_kind != "unreachable":
                            raise
                        failures.append(f"line down to the reachable depth {aim:.3f}: {reach_error.message[:90]}")
                        continue
                    failures.append(f"descended to {aim:.3f}, as deep as the line stays inside the joint limits")
                    return _open_and_back_up(held, down, [x, y, aim], orientation, approach_m, failures)
            continue
        return _open_and_back_up(held, down, [x, y, z], orientation, approach_m, failures)
    return None


def _line_reach_z(arm: str, target: Sequence[float], orientation: Sequence[float]) -> float | None:
    """The height where a straight line from the grasp point now toward
    `target` leaves the joint limits (`robot.check_line`, reach only: the line
    stops on contact anyway); None when it cannot tell."""
    try:
        result = robot.check_line(arm, [{"position": [float(v) for v in target], "orientation": list(orientation)}], avoid_collisions=False)
    except RobotError as error:
        if _fatal(error):
            raise
        return None
    final = (result.get("final_pose") or {}).get("position")
    if not final or float(result.get("fraction") or 0.0) <= 0.0:
        return None
    return float(final[2])


def _dry_run_carried(held: _Held, pre: list[float], failures: list[str], planning_time_s: float) -> str:
    """A dry-run plan of the held object to `pre` (any jaw heading): "yes"
    (reachable), "no" (out of reach, or inside the planner's clearance) or
    "maybe" (the goal sampling ran out of time, or the dry run cannot tell).

    A start inside the clearance of another object's box (the hand lifted
    the object next to a neighbour) is cleared first, as `_move_planned`
    would: lift the hand by `CLEAR_LIFT_M`, then shrink the full-size boxes
    the planner names, then lift once more; then the dry run goes again."""
    orientation = list(geometry.gripper_down_quaternion(_heading_of(held.orientation)))
    for attempt in range(4):
        try:
            result = robot.plan_arm_move(held.arm, pre, orientation, free_axis="z", planning_time_s=planning_time_s)
        except RobotError as error:
            if _fatal(error):
                raise
            return "maybe"
        if result.get("reachable"):
            return "yes"
        message = str(result.get("message") or "")
        if result.get("start_in_collision") or result.get("failure_kind") == "start_in_collision":
            touched = [object_id for object_id in held.obstacles if object_id in message and not _obstacle_numbers.get(object_id, {}).get("shrunk")]
            if attempt == 1 and touched and _shrink_obstacles(held, touched):
                failures.append(f"the start stayed within the clearance of {len(touched)} other object box(es); shrank them to a 1 cm clearance")
                continue
            if attempt in (0, 2) and _lift_hand(held.arm):
                failures.append(f"the start was in collision ({message[:100]}); lifted the hand {CLEAR_LIFT_M} m")
                continue
            if attempt < 3:
                continue
            return "maybe"
        failures.append(f"above ({pre[0]:.3f}, {pre[1]:.3f}): dry run {result.get('failure_kind')} ({message[:110]})")
        return "maybe" if MORE_TIME_MAY_HELP in message and planning_time_s < SLOW_DRY_RUN_TIME_S else "no"
    return "maybe"


def _lift_hand(arm: str) -> bool:
    """Straight up by `CLEAR_LIFT_M`; whether it moved."""
    state = robot.state()
    start = _grasp_point(state, arm)
    if start is None:
        return False
    try:
        _line(arm, [float(start[0]), float(start[1]), float(start[2]) + CLEAR_LIFT_M], _grasp_orientation(state, arm), contact=False)
    except RobotError as error:
        if _fatal(error):
            raise
        return False
    return True


def _rect_distance(x: float, y: float, numbers: dict) -> float:
    """Distance (m) from robot-frame (`x`, `y`) to an object's footprint
    rectangle (`_target_numbers`: centre, yaw of the length side); 0 inside."""
    c, s = math.cos(numbers["yaw"]), math.sin(numbers["yaw"])
    dx, dy = x - numbers["x"], y - numbers["y"]
    u, v = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(max(abs(u) - numbers["length"] / 2, 0.0), max(abs(v) - numbers["width"] / 2, 0.0))


def _release_points(held: _Held, x: float, y: float, room: float, approach_bottom: float) -> list[tuple[float, float]]:
    """Release points on rings within `room` of (`x`, `y`), best first.

    Points where the held object would overlap another object's footprint
    are left out (the centre too). First the points where the held object,
    at the approach height (its bottom at `approach_bottom`), keeps the
    planner's clearance from the other objects' boxes (a box lower than the
    approach by the clearance only needs a centimetre beside the line down);
    then by distance from the centre with a strong bias toward the holding
    arm's side, which it reaches better (the centre always comes first)."""
    clearance = PLANNER_CLEARANCE_M + CLEARANCE_MARGIN_M
    radius = 0.5 * max(held.length_m, held.width_m)
    side = 1.0 if "left" in held.arm else -1.0
    points = [(x, y)]
    if room > 0.01:
        for fraction in (0.35, 0.7, 1.0):
            for k in range(12):
                angle = 2.0 * math.pi * k / 12
                points.append((x + room * fraction * math.cos(angle), y + room * fraction * math.sin(angle)))
    neighbours = [_obstacle_numbers[object_id] for object_id in held.obstacles if object_id in _obstacle_numbers]

    def margin(point: tuple[float, float]) -> float:
        worst = math.inf
        for numbers in neighbours:
            need = clearance if numbers["top"] + clearance > approach_bottom else 0.01
            worst = min(worst, _rect_distance(point[0], point[1], numbers) - radius - need)
        return worst

    def overlaps(point: tuple[float, float]) -> bool:
        return any(_rect_distance(point[0], point[1], numbers) < radius for numbers in neighbours)

    def order(point: tuple[float, float]) -> tuple[bool, float]:
        return (margin(point) < 0.0, math.hypot(point[0] - x, point[1] - y) - 2.0 * side * (point[1] - y))

    points = [point for point in points if not overlaps(point)]
    return points[:1] + sorted(points[1:], key=order) if points and points[0] == (x, y) else sorted(points, key=order)


def _plan_carried(held: _Held, pre: list[float], heading: float | None, failures: list[str], line_end: Sequence[float] | None = None) -> list[float] | None:
    """A planned move of the held object to `pre` pointing down (`heading`
    None: any jaw heading); the reached orientation, or None. With
    `line_end`, a sampled arm configuration at `pre` whose line down reaches
    it is chosen first, and moved to slowly; without one, the planned move."""
    candidate = list(geometry.gripper_down_quaternion(_heading_of(held.orientation) if heading is None else heading))
    free_axis = "z" if heading is None else "none"
    if line_end is not None:
        choice = _configuration_for_line(held.arm, pre, candidate, free_axis, line_end, failures)
        # Only a configuration whose line reaches: a move to another one
        # swings the held object through a reconfiguration for nothing (the
        # planned move below and the descent as deep as the limits let it
        # do as well).
        if choice is not None and choice["full"] and _move_to_configuration(held.arm, choice, failures, carrying=True):
            return _grasp_orientation(robot.state(), held.arm) or choice["orientation"]
    try:
        _move_planned(held.arm, pre, candidate, free_axis=free_axis, held=held, notes=failures)
    except RobotError as error:
        if _fatal(error) or error.failure_kind == "start_in_collision":
            raise
        failures.append(f"above ({pre[0]:.3f}, {pre[1]:.3f}) heading {'free' if heading is None else f'{math.degrees(heading):.0f} deg'}: {error.failure_kind} ({error.message[:150]})")
        return None
    return _grasp_orientation(robot.state(), held.arm) or candidate


def _open_and_back_up(held: _Held, down: dict, aim: list[float], orientation: list[float], approach_m: float, failures: list[str]) -> dict:
    released = robot.move_gripper(held.gripper, min(1.0, held.opening + 0.35))
    _held.pop(held.gripper, None)
    _drop_scene_object(held.object_id, held.arm)
    _remove_objects(held.obstacles)
    reached = (down.get("final_pose") or {}).get("position", aim)
    up = [float(reached[0]), float(reached[1]), float(reached[2]) + approach_m]
    _back_up(held.arm, up, orientation)
    return {
        "arm": held.arm,
        "released_at": [round(float(v), 4) for v in reached],
        "ended_on_contact": bool(down.get("ended_on_contact")),
        "opening_after_release": released.get("final_opening"),
        "tries": failures,
    }


def place_on(target: Any, *, arm: str | None = None, offset_xy: Sequence[float] = (0.0, 0.0), approach_m: float = 0.06, margin_m: float = 0.015) -> dict:
    """Put the held object on (or into) `target`: a `perception.Instance` (a
    plate, a bowl, a box, another object) or a dict with `center`, `top_z`
    (and `size_minor`).

    The release point stands over the target's footprint centre plus
    `offset_xy`, with the held object's bottom `RELEASE_GAP_M` above the
    target's top; for a low target (under `LOW_TARGET_M`, a plate) or a
    container-like one (a bowl) the bottom goes down to near the target's
    floor instead, so that the object does not roll off. Release points on
    rings inside the target's footprint (by the held object's half size,
    `margin_m` and the offset), never overlapping another object, are tried
    best first: the centre, then those where the held object keeps the
    planner's clearance from the other objects, nearer the holding arm's
    side first; a dry-run plan skips the ones the arm cannot reach with the
    object. The line down stops early on contact. Then the jaws open and the
    arm backs up. When the place fails, the carried object's obstacle boxes
    are put back as before. Check the result with a fresh `observe()`.

    Returns a dict: `arm`, `released_at`, `ended_on_contact`,
    `opening_after_release`, `tries` (the release points the arm could not
    reach). Raises `RobotError` with failure kind `unreachable` when no
    release point worked (the object is still held), or `dropped` when the
    gripper shows the object left the hand during the carry (observe again)."""
    held = _held_by(arm)
    if isinstance(target, dict) and "bottom_z" not in target:
        numbers = {"x": float(target["center"][0]), "y": float(target["center"][1]), "top": float(target["top_z"]), "width": float(target.get("size_minor", 0.0))}
    else:
        numbers = _target_numbers(target)
    container = bool(getattr(target, "is_container_like", False)) or (isinstance(target, dict) and bool(target.get("is_container_like")))
    x = numbers["x"] + float(offset_xy[0])
    y = numbers["y"] + float(offset_xy[1])
    before = [_obstacle_numbers[object_id] for object_id in held.obstacles if object_id in _obstacle_numbers]
    # The target's own obstacle box goes: the held object sets down on it.
    _remove_obstacles_near(held, numbers["x"], numbers["y"], 0.03)
    height = numbers["top"] - numbers.get("bottom", numbers["top"])
    if "bottom" in numbers and (container or height < LOW_TARGET_M):
        # A plate, a tray or a bowl: its floor is lower than its rim. Set
        # the object down near the floor (the line stops on contact first)
        # instead of dropping it from above the rim, from where it can roll.
        bottoms = [max(numbers["bottom"] + FLOOR_GAP_M, min(numbers["top"] + RELEASE_GAP_M, numbers["bottom"] + 0.6 * height)), numbers["top"] + RELEASE_GAP_M]
    else:
        bottoms = [numbers["top"] + RELEASE_GAP_M]
    line_ends = [bottom + held.grasp_above_bottom_m for bottom in dict.fromkeys(bottoms)]
    room = max(0.0, numbers.get("width", 0.0) / 2 - max(held.width_m, held.length_m) / 2 - margin_m - math.hypot(float(offset_xy[0]), float(offset_xy[1])))
    approach_bottom = max(line_ends) - held.grasp_above_bottom_m + approach_m
    around = (x, y, room + 0.5 * max(held.width_m, held.length_m) + PLANNER_CLEARANCE_M + CLEARANCE_MARGIN_M)
    return _guarded(held, before, lambda: _lower_and_open(held, lambda: _release_points(held, x, y, room, approach_bottom), line_ends, approach_m=approach_m, around=around))


def _guarded(held: _Held, before: list[dict], place: Callable[[], dict]) -> dict:
    """Run a place; when it fails with the object still held, put the
    carried object's full-size obstacle boxes back as they were before it
    (a place removes the target's box and may shrink its neighbours')."""
    try:
        return place()
    except RobotError as error:
        if not _fatal(error) and _held.get(held.gripper) is held:
            _reset_obstacles(held, before)
        raise


def place_at(x: float, y: float, *, surface_z: float, arm: str | None = None, approach_m: float = 0.06) -> dict:
    """Set the held object down with its footprint centre at robot-frame (`x`,
    `y`) on a surface at height `surface_z` (the table plane:
    `observation.scene.plane.z_at(x, y)`).

    Returns a dict like `place_on`."""
    held = _held_by(arm)
    release_z = float(surface_z) + held.grasp_above_bottom_m + RELEASE_GAP_M * 0.5
    around = (float(x), float(y), 0.5 * max(held.width_m, held.length_m) + PLANNER_CLEARANCE_M + CLEARANCE_MARGIN_M)
    before = [_obstacle_numbers[object_id] for object_id in held.obstacles if object_id in _obstacle_numbers]
    return _guarded(
        held, before, lambda: _lower_and_open(held, lambda: [(float(x), float(y))], [release_z, release_z + RELEASE_GAP_M], approach_m=approach_m, around=around)
    )


def release(arm: str | None = None) -> dict:
    """Open the gripper of `arm` (or of the one arm the skills believe holds an
    object) where it stands and forget the held object."""
    if arm is None:
        held = _held_by(None)
        arm, gripper = held.arm, held.gripper
    else:
        gripper = _gripper_of(arm)
    result = robot.move_gripper(gripper, 1.0)
    held = _held.pop(gripper, None)
    if held is not None:
        _drop_scene_object(held.object_id, held.arm)
        _remove_objects(held.obstacles)
    return result
