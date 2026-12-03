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


_held: dict[str, _Held] = {}
_arms: list[dict] | None = None
_ready_points: dict[str, np.ndarray] = {}


def arm_names() -> list[dict]:
    """The robot's arms from `robot.info()`: a list of dicts with `name` and `gripper`."""
    global _arms
    if _arms is None:
        info = robot.info()
        _arms = [{"name": arm["name"], "gripper": arm.get("gripper", "")} for arm in info.get("arms", [])]
    return _arms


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
    if show_picture:
        show(picture, caption)
        print(scene.describe())
    return Observation(frame, scene, picture, notes)


def look_from_above(x: float, y: float, *, height_m: float = 0.22, arm: str | None = None, surface_z: float | None = None, yaw: float = math.pi / 2) -> Any:
    """Move a wrist camera above robot-frame point (`x`, `y`) looking down and
    return a fresh colour Frame from it (shown to the Director).

    `height_m` is the grasp point's height above `surface_z` (the table plane z;
    measured from a chest frame when None). `arm` chooses the arm (default: the
    arm on the point's side). The wrist cameras have no depth: use the picture
    to see what the chest camera cannot, then measure with the chest camera."""
    if surface_z is None:
        surface_z = observe(clear_view=False, show_picture=False).scene.plane.height_z
    orientation = geometry.gripper_down_quaternion(yaw)
    last_error: RobotError | None = None
    for name in _arm_order(y, arm):
        try:
            robot.move_arm_planned(name, [x, y, surface_z + height_m], orientation, planning_time_s=2.0)
        except RobotError as error:
            last_error = error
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


def _grasp_yaws(numbers: dict, yaw: float | None) -> list[float]:
    """Jaw-line headings to try: across the narrow side first, then turned."""
    if yaw is not None:
        return [yaw]
    round_footprint = numbers["length"] < 1.15 * max(numbers["width"], 1e-6)
    across = numbers["yaw"] + math.pi / 2
    if round_footprint:
        return [math.pi / 2, 0.0, math.pi / 4]
    return [across, across + math.pi / 2]


def pick(target: Any, *, arm: str | None = None, yaw: float | None = None, grasp_depth_m: float = GRASP_DEPTH_M, lift_m: float = LIFT_M, max_attempts: int = 3) -> dict:
    """Pick `target` from above and lift it.

    `target` is a `perception.Instance` from a fresh observation, or a dict with
    `center` [x, y, z], `top_z`, `bottom_z`, `size_minor` (the width the jaws
    close across), `size_major` and `yaw` (heading of the major side).

    Tries the arm on the object's side first, then the other arm, and jaw
    headings across the narrow side (`yaw` fixes the heading). For each try:
    open the jaws to the width plus a margin, a planned move to 7.5 cm above
    the grasp point, a slow line down that stops on contact, a close (an
    opening under 0.05 means the jaws met nothing: open, back up, next try),
    a lift by `lift_m`, and a slip check of the opening after the lift.

    Returns a dict: `arm`, `gripper`, `grasp_point`, `yaw`, `opening_closed`,
    `opening_lifted`, `attempts` (what each try did). Raises `RobotError`
    (operation `skills.pick`, outcome `failed`) when no try holds the object;
    a stop, a spent budget or a robot leased by another client or halted is
    raised as it came.
    """
    numbers = _target_numbers(target)
    height = max(numbers["top"] - numbers["bottom"], 0.0)
    depth = min(grasp_depth_m, 0.5 * height)
    grasp_z = max(numbers["bottom"] + 0.01, numbers["top"] - depth)
    width = max(numbers["width"], 0.01)
    opening = float(np.clip((width + 2 * APPROACH_MARGIN_M) / JAW_TRAVEL_M, 0.3, 1.0))
    if width + 2 * APPROACH_MARGIN_M > JAW_TRAVEL_M + 1e-6:
        raise RobotError("skills.pick", FAILED, "too_wide", f"the object is {width:.3f} m across its narrow side; the jaws open {JAW_TRAVEL_M} m")
    grasp = [numbers["x"], numbers["y"], grasp_z]
    pre = [numbers["x"], numbers["y"], grasp_z + CLEARANCE_M]
    attempts: list[str] = []
    tries = [(name, heading) for name in _arm_order(numbers["y"], arm) for heading in _grasp_yaws(numbers, yaw)][:max_attempts]
    for name, heading in tries:
        gripper = _gripper_of(name)
        if gripper in _held:
            attempts.append(f"{name}: its gripper already holds {_held[gripper].label or 'an object'}")
            continue
        orientation = list(geometry.gripper_down_quaternion(heading))
        label = f"{name} jaw heading {math.degrees(heading):.0f} deg"
        try:
            robot.move_gripper(gripper, opening)
            robot.move_arm_planned(name, pre, orientation, planning_time_s=2.0)
        except RobotError as error:
            if _fatal(error):
                raise
            attempts.append(f"{label}: no way to the pre-grasp point ({error.failure_kind}: {error.message})")
            continue
        try:
            down = _line(name, grasp, orientation, contact=True)
        except RobotError as error:
            if _fatal(error):
                raise
            attempts.append(f"{label}: the line down failed ({error.failure_kind}: {error.message})")
            _back_up(name, pre, orientation)
            continue
        reached = np.asarray(down.get("final_pose", {}).get("position", grasp), dtype=float)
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
            attempts.append(f"{label}: the object slipped during the lift (opening {closed_opening:.3f} then {lifted})")
            robot.move_gripper(gripper, opening)
            continue
        _held[gripper] = _Held(name, gripper, orientation, float(reached[2] - numbers["bottom"]), height, width, closed_opening, numbers["label"])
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


def _lower_and_open(held: _Held, x: float, y: float, release_z: float, *, approach_m: float) -> dict:
    """Planned move above the release point, slow line down, open, back up."""
    pre = [x, y, release_z + approach_m]
    try:
        robot.move_arm_planned(held.arm, pre, held.orientation, planning_time_s=2.0)
    except RobotError as error:
        if _fatal(error):
            raise
        # A free heading about the vertical often has a plan where the held one has none.
        robot.move_arm_planned(held.arm, pre, None, planning_time_s=2.0)
    orientation = _grasp_orientation(robot.state(), held.arm)
    down = _line(held.arm, [x, y, release_z], orientation, contact=True)
    released = robot.move_gripper(held.gripper, min(1.0, held.opening + 0.35))
    _held.pop(held.gripper, None)
    reached = down.get("final_pose", {}).get("position", [x, y, release_z])
    up = [float(reached[0]), float(reached[1]), float(reached[2]) + approach_m]
    _back_up(held.arm, up, orientation)
    return {
        "arm": held.arm,
        "released_at": [round(float(v), 4) for v in reached],
        "ended_on_contact": bool(down.get("ended_on_contact")),
        "opening_after_release": released.get("final_opening"),
    }


def place_on(target: Any, *, arm: str | None = None, offset_xy: Sequence[float] = (0.0, 0.0), approach_m: float = 0.06) -> dict:
    """Put the held object on (or into) `target`: a `perception.Instance` (a
    plate, a bowl, a box, another object) or a dict with `center` and `top_z`.

    The release point stands over the target's footprint centre plus
    `offset_xy`, with the held object's bottom `RELEASE_GAP_M` above the
    target's top (the rim of a container), so the object drops in or sets
    down. The line down stops early on contact. Then the jaws open and the arm
    backs up. Check the result with a fresh `observe()`.

    Returns a dict: `arm`, `released_at`, `ended_on_contact`,
    `opening_after_release`."""
    held = _held_by(arm)
    numbers = _target_numbers(target) if not isinstance(target, dict) or "bottom_z" in target else {"x": float(target["center"][0]), "y": float(target["center"][1]), "top": float(target["top_z"])}
    x = numbers["x"] + float(offset_xy[0])
    y = numbers["y"] + float(offset_xy[1])
    release_z = numbers["top"] + held.grasp_above_bottom_m + RELEASE_GAP_M
    return _lower_and_open(held, x, y, release_z, approach_m=approach_m)


def place_at(x: float, y: float, *, surface_z: float, arm: str | None = None, approach_m: float = 0.06) -> dict:
    """Set the held object down with its footprint centre at robot-frame (`x`,
    `y`) on a surface at height `surface_z` (the table plane:
    `observation.scene.plane.z_at(x, y)`).

    Returns a dict like `place_on`."""
    held = _held_by(arm)
    release_z = float(surface_z) + held.grasp_above_bottom_m + RELEASE_GAP_M * 0.5
    return _lower_and_open(held, float(x), float(y), release_z, approach_m=approach_m)


def release(arm: str | None = None) -> dict:
    """Open the gripper of `arm` (or of the one arm the skills believe holds an
    object) where it stands and forget the held object."""
    if arm is None:
        held = _held_by(None)
        arm, gripper = held.arm, held.gripper
    else:
        gripper = _gripper_of(arm)
    _held.pop(gripper, None)
    return robot.move_gripper(gripper, 1.0)
