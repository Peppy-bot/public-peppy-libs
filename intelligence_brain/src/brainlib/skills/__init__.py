"""Tested routines for top-down pick and place and for looking, built from the
robot API only (`brainlib.api`), so a cell can read, copy and change them.

Every routine moves the robot through gateway operations, measures the result
(gripper openings, grasp-point poses, fresh frames) and raises `RobotError`
with operation `skills.<name>` when the measured result is not the goal. The
numbers come from the OpenArm v2 in Waldo (the scripted grasp of brain_core):
a pre-grasp 7.5 cm above the grasp point, a slow line down that stops on
contact, a grasp point 2.5 cm under the object's top, a close that must stop
above 0.05 of the jaw travel, and a lift checked for slip.
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from brainlib import geometry
from brainlib.api import RobotError, progress, robot, show
from brainlib.errors import BLOCKED, CANCELLED, FAILED, UNAVAILABLE

__all__ = [
    "Observation",
    "observe",
    "look_from_above",
    "pick",
    "place_on",
    "place_at",
    "release",
    "arms_to_ready",
    "clear_planning_scene",
    "catalog",
    "holding",
    "arm_names",
    "JAW_TRAVEL_M",
]

# The OpenArm v2 jaws span 0.148 m fully open (opening 1.0).
JAW_TRAVEL_M = 0.148
# The jaws open to the object's width and this margin on each side.
APPROACH_MARGIN_M = 0.02
# The pre-grasp point stands this far above the grasp point.
CLEARANCE_M = 0.075
# The grasp point stands this far under the object's top.
GRASP_DEPTH_M = 0.025
# A close that stops below this opening met nothing.
HOLD_OPENING_MIN = 0.05
# An opening that falls more than this after the lift lost the object.
HOLD_DROP_MAX = 0.05
# Lines down stop on contact at this lag and go at this speed.
CONTACT_GAP_M = 0.02
LINE_DOWN_SPEED_M_S = 0.05
LIFT_M = 0.09
# The planner's name of its voxel map, for allowed collision pairs.
OCCUPANCY_MAP = "occupancy_map"
# A released object falls at most this far.
RELEASE_GAP_M = 0.015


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


_held: dict[str, _Held] = {}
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


def _scene_object(numbers: dict) -> str | None:
    """Add a box for the object to the planner's scene (which clears the
    object's cubes from the planner's depth map) and return its id; None when
    the planner refused it (the pick goes on without it)."""
    global _object_count
    _object_count += 1
    object_id = f"{SCENE_PREFIX}{_SESSION}-{_object_count}"
    height = max(numbers["top"] - numbers["bottom"], 0.01)
    box = {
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
    try:
        robot.planner.apply_collision_objects([box])
    except RobotError as error:
        if _fatal(error):
            raise
        return None
    return object_id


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
    _note_observation(scene)
    if show_picture:
        show(picture, caption)
        print(scene.describe())
    return Observation(frame, scene, picture, notes)


def look_from_above(x: float, y: float, *, height_m: float = 0.22, arm: str | None = None, surface_z: float | None = None, yaw: float | None = None) -> Any:
    """Move a wrist camera above robot-frame point (`x`, `y`) looking down and
    return a fresh colour Frame from it (shown to the Director).

    `height_m` is the grasp point's height above `surface_z` (the table plane z;
    measured from a chest frame when None). `arm` chooses the arm (default: the
    arm on the point's side). The wrist cameras have no depth: use the picture
    to see what the chest camera cannot, then measure with the chest camera."""
    if surface_z is None:
        surface_z = observe(clear_view=False, show_picture=False).scene.plane.height_z
    last_error: RobotError | None = None
    for name in _arm_order(y, arm):
        reached = False
        for heading in ([yaw] if yaw is not None else [None] + _preferred(name)[:2]):
            try:
                robot.move_arm_planned(
                    name,
                    [x, y, surface_z + height_m],
                    geometry.gripper_down_quaternion(0.0 if heading is None else heading),
                    free_axis="z" if heading is None else "none",
                    planning_time_s=PLANNING_TIME_S,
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


def pick(target: Any, *, arm: str | None = None, yaw: float | None = None, grasp_depth_m: float = GRASP_DEPTH_M, lift_m: float = LIFT_M, max_attempts: int = 6) -> dict:
    """Pick `target` from above and lift it.

    `target` is a `perception.Instance` from a fresh observation, or a dict with
    `center` [x, y, z], `top_z`, `bottom_z`, `size_minor` (the width the jaws
    close across), `size_major` and `yaw` (heading of the major side).

    Adds a box for the object to the planner's scene, then tries the arm on
    the object's side first, then the other arm, with jaw headings the arm
    reaches (across the narrow side for an elongated object; `yaw` fixes the
    heading). For each try: open the jaws to the width plus a margin, a
    planned move to 7.5 cm above the grasp point, a slow line down that stops
    on contact, a close (an opening under 0.05 means the jaws met nothing:
    open, back up, next try), the box attached to the hand, a lift by
    `lift_m`, and a slip check of the opening after the lift.

    Returns a dict: `arm`, `gripper`, `grasp_point`, `yaw`, `opening_closed`,
    `opening_lifted`, `attempts` (what each try did). Raises `RobotError`
    (operation `skills.pick`, outcome `failed`) when no try holds the object
    or the object slipped during the lift (observe again: it moved); a stop,
    a spent budget or a robot leased by another client or halted is raised as
    it came.
    """
    numbers = _target_numbers(target)
    height = max(numbers["top"] - numbers["bottom"], 0.0)
    depth = min(grasp_depth_m, 0.5 * height)
    grasp_z = max(numbers["bottom"] + 0.01, numbers["top"] - depth)
    width = max(numbers["width"], 0.01)
    if width + 2 * APPROACH_MARGIN_M > JAW_TRAVEL_M + 1e-6:
        raise RobotError("skills.pick", FAILED, "too_wide", f"the object is {width:.3f} m across its narrow side; the jaws open {JAW_TRAVEL_M} m")
    opening = float(np.clip((width + 2 * APPROACH_MARGIN_M) / JAW_TRAVEL_M, 0.3, 1.0))
    grasp = [numbers["x"], numbers["y"], grasp_z]
    pre = [numbers["x"], numbers["y"], grasp_z + CLEARANCE_M]
    attempts: list[str] = []
    tries = [(name, heading) for name in _arm_order(numbers["y"], arm) for heading in _grasp_yaws(numbers, yaw, name)][:max_attempts]
    object_id = _scene_object(numbers)
    allowed: set[str] = set()
    try:
        for name, heading in tries:
            gripper = _gripper_of(name)
            if gripper in _held:
                attempts.append(f"{name}: its gripper already holds {_held[gripper].label or 'an object'}")
                continue
            if name not in allowed:
                _allow_gripper(object_id, name)
                allowed.add(name)
            orientation = list(geometry.gripper_down_quaternion(0.0 if heading is None else heading))
            label = f"{name} jaw heading {'free' if heading is None else f'{math.degrees(heading):.0f} deg'}"
            try:
                robot.move_gripper(gripper, opening)
                robot.move_arm_planned(name, pre, orientation, free_axis="none" if heading is not None else "z", planning_time_s=PLANNING_TIME_S)
                if heading is None:
                    orientation = _grasp_orientation(robot.state(), name) or orientation
                    heading = _heading_of(orientation)
            except RobotError as error:
                if _fatal(error):
                    raise
                attempts.append(f"{label}: no way to the pre-grasp point ({error.failure_kind}: {error.message[:160]})")
                continue
            try:
                down = _line(name, grasp, orientation, contact=True)
            except RobotError as error:
                if _fatal(error):
                    raise
                attempts.append(f"{label}: the line down failed ({error.failure_kind}: {error.message[:160]})")
                _back_up(name, pre, orientation)
                continue
            reached = np.asarray((down.get("final_pose") or {}).get("position", grasp), dtype=float)
            if down.get("ended_on_contact") and reached[2] > grasp_z + 0.02:
                attempts.append(f"{label}: touched something {reached[2] - grasp_z:.3f} m above the grasp point")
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
                attempts.append(f"{label}: the object slipped during the lift (opening {closed_opening:.3f} then {lifted})")
                raise RobotError("skills.pick", FAILED, "slipped", "; ".join(attempts) + "; the object moved: observe again before another try")
            _held[gripper] = _Held(name, gripper, orientation, float(reached[2] - numbers["bottom"]), height, width, closed_opening, numbers["label"], object_id)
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
                _drop_scene_object(object_id)
            except RobotError:
                pass
        raise
    _drop_scene_object(object_id)
    raise RobotError("skills.pick", FAILED, "no_grasp", "no try held the object: " + "; ".join(attempts))


def _fatal(error: RobotError) -> bool:
    """A failure no other try can get around: a stop, a spent budget, a lost
    endpoint, or a robot leased by another client or halted."""
    return error.outcome in (CANCELLED, BLOCKED, UNAVAILABLE) or error.failure_kind in ("leased", "halted")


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


def _plan_above(held: _Held, pre: list[float]) -> tuple[list[float] | None, list[str]]:
    """A planned move of the held object above `pre`: any jaw heading first,
    then the held heading and the arm's preferred ones. Returns the reached
    orientation (None when no plan) and what each try met."""
    held_heading = _heading_of(held.orientation)
    headings: list[float | None] = [None, held_heading]
    failures: list[str] = []
    for heading in headings:
        candidate = list(geometry.gripper_down_quaternion(held_heading if heading is None else heading))
        free_axis = "z" if heading is None else "none"
        try:
            try:
                robot.move_arm_planned(held.arm, pre, candidate, free_axis=free_axis, planning_time_s=PLANNING_TIME_S)
            except RobotError as error:
                if error.failure_kind != "start_in_collision" or held.object_id is None or held.map_exempt:
                    raise
                # The depth map sees the held object itself (in the hand) next
                # to its box. Exempt the box from the map while it is carried;
                # the arm's links stay checked against the map.
                robot.planner.set_allowed_collision(held.object_id, [OCCUPANCY_MAP], True)
                held.map_exempt = True
                failures.append("the held object's box was exempted from the depth map (the map sees the object in the hand)")
                robot.move_arm_planned(held.arm, pre, candidate, free_axis=free_axis, planning_time_s=PLANNING_TIME_S)
        except RobotError as error:
            if _fatal(error) or error.failure_kind == "start_in_collision":
                raise
            failures.append(f"above ({pre[0]:.3f}, {pre[1]:.3f}) heading {'free' if heading is None else f'{math.degrees(heading):.0f} deg'}: {error.failure_kind}")
            continue
        return _grasp_orientation(robot.state(), held.arm) or candidate, failures
    return None, failures


def _lower_and_open(held: _Held, points: list[tuple[float, float]], release_z: float, *, approach_m: float) -> dict:
    """A planned move above the first release point of `points` the arm
    reaches, a slow line down, open, back up."""
    failures: list[str] = []
    orientation = None
    x = y = 0.0
    for index, (x, y) in enumerate(points):
        orientation, tried = _plan_above(held, [x, y, release_z + approach_m]) if index == 0 else _plan_free_only(held, [x, y, release_z + approach_m])
        failures.extend(tried)
        if orientation is not None:
            break
    if orientation is None:
        raise RobotError("skills.place", FAILED, "unreachable", "no way above the release point with the held object: " + "; ".join(failures))
    down = _line(held.arm, [x, y, release_z], orientation, contact=True)
    released = robot.move_gripper(held.gripper, min(1.0, held.opening + 0.35))
    _held.pop(held.gripper, None)
    _drop_scene_object(held.object_id, held.arm)
    reached = (down.get("final_pose") or {}).get("position", [x, y, release_z])
    up = [float(reached[0]), float(reached[1]), float(reached[2]) + approach_m]
    _back_up(held.arm, up, orientation)
    return {
        "arm": held.arm,
        "released_at": [round(float(v), 4) for v in reached],
        "ended_on_contact": bool(down.get("ended_on_contact")),
        "opening_after_release": released.get("final_opening"),
        "tries": failures,
    }


def _plan_free_only(held: _Held, pre: list[float]) -> tuple[list[float] | None, list[str]]:
    candidate = list(geometry.gripper_down_quaternion(_heading_of(held.orientation)))
    try:
        robot.move_arm_planned(held.arm, pre, candidate, free_axis="z", planning_time_s=PLANNING_TIME_S)
    except RobotError as error:
        if _fatal(error) or error.failure_kind == "start_in_collision":
            raise
        return None, [f"above ({pre[0]:.3f}, {pre[1]:.3f}) heading free: {error.failure_kind}"]
    return _grasp_orientation(robot.state(), held.arm) or candidate, []


def place_on(target: Any, *, arm: str | None = None, offset_xy: Sequence[float] = (0.0, 0.0), approach_m: float = 0.06, margin_m: float = 0.015) -> dict:
    """Put the held object on (or into) `target`: a `perception.Instance` (a
    plate, a bowl, a box, another object) or a dict with `center`, `top_z`
    (and `size_minor`).

    The release point stands over the target's footprint centre plus
    `offset_xy`, with the held object's bottom `RELEASE_GAP_M` above the
    target's top (the rim of a container), so the object drops in or sets
    down. When the arm cannot reach above the centre, release points nearer
    the holding arm's side are tried, inside the target's footprint by the
    held object's half width and `margin_m`. The line down stops early on
    contact. Then the jaws open and the arm backs up. Check the result with a
    fresh `observe()`.

    Returns a dict: `arm`, `released_at`, `ended_on_contact`,
    `opening_after_release`, `tries` (the release points the arm could not
    reach)."""
    held = _held_by(arm)
    if isinstance(target, dict) and "bottom_z" not in target:
        numbers = {"x": float(target["center"][0]), "y": float(target["center"][1]), "top": float(target["top_z"]), "width": float(target.get("size_minor", 0.0))}
    else:
        numbers = _target_numbers(target)
    x = numbers["x"] + float(offset_xy[0])
    y = numbers["y"] + float(offset_xy[1])
    release_z = numbers["top"] + held.grasp_above_bottom_m + RELEASE_GAP_M
    room = max(0.0, numbers.get("width", 0.0) / 2 - held.width_m / 2 - margin_m)
    side = 1.0 if "left" in held.arm else -1.0
    points = [(x, y)]
    if room > 0.01:
        points += [(x, y + side * room / 2), (x, y + side * room), (x - room * 0.7, y + side * room * 0.7)]
    return _lower_and_open(held, points, release_z, approach_m=approach_m)


def place_at(x: float, y: float, *, surface_z: float, arm: str | None = None, approach_m: float = 0.06) -> dict:
    """Set the held object down with its footprint centre at robot-frame (`x`,
    `y`) on a surface at height `surface_z` (the table plane:
    `observation.scene.plane.z_at(x, y)`).

    Returns a dict like `place_on`."""
    held = _held_by(arm)
    release_z = float(surface_z) + held.grasp_above_bottom_m + RELEASE_GAP_M * 0.5
    return _lower_and_open(held, [(float(x), float(y))], release_z, approach_m=approach_m)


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
    return result
