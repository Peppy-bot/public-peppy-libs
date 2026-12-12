"""Policies: whole sub-tasks behind one callable interface.

`run(name, **context)` runs the policy `name` through the same robot API (and
so the same gateway, budgets and stop) as any cell, and returns a
`PolicyResult`: an outcome (success, failed, infeasible, uncertain), the
evidence for it from a fresh observation, and details. A policy never claims
success that its own observation does not show.

Policies here:

- `peppy_brain.pick_place`: the robot's existing Peppy brain backend
  (brain_core's detector and scripted grasp): `brain.identify_item` for the
  item and the target, `brain.grab_item`, `brain.place_item`.
- `skills.pick_place`: `skills.pick` and `skills.place_on` on instances of
  an observation.

Code-as-policy cells are the third kind; they need no entry here.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from brainlib import geometry, skills
from brainlib.api import RobotError, _brain_backend_withheld, brain, progress, robot
from brainlib.errors import brain_backend_withheld

__all__ = ["PolicyResult", "names", "on_target", "peppy_brain_pick_place", "run", "skills_pick_place"]


@dataclass
class PolicyResult:
    policy: str
    outcome: str
    evidence: str
    details: dict = field(default_factory=dict)


def on_target(observation: Any, target_xy: tuple[float, float], target_radius: float, *, exclude_xy: tuple[float, float] | None = None) -> Any | None:
    """The instance of `observation` (other than the one at `exclude_xy`, the
    target itself) whose footprint centre lies within `target_radius` of
    `target_xy` and that stands higher than the target's surface; None when
    there is none."""
    best = None
    for instance in observation.scene.instances:
        x, y = float(instance.center[0]), float(instance.center[1])
        if exclude_xy is not None and math.hypot(x - exclude_xy[0], y - exclude_xy[1]) < 0.02 and instance.size_major > 1.5 * target_radius:
            continue
        distance = math.hypot(x - target_xy[0], y - target_xy[1])
        if distance <= target_radius and instance.height_m > 0.02 and (best is None or distance < best[0]):
            best = (distance, instance)
    return None if best is None else best[1]


def _nearest(observation: Any, point: list[float]) -> Any | None:
    best = None
    for instance in observation.scene.instances:
        distance = math.hypot(float(instance.center[0]) - point[0], float(instance.center[1]) - point[1])
        if best is None or distance < best[0]:
            best = (distance, instance)
    return None if best is None or best[0] > 0.08 else best[1]


def peppy_brain_pick_place(item: str, target: str, gripper: str = "") -> PolicyResult:
    """Pick the item described by `item` and place it on the item described by
    `target` (both in plain words, such as "the red apple", "the plate") with
    the robot's existing Peppy brain backend, then verify from a fresh chest
    observation that an object stands on the target.

    `gripper` chooses the hand; by default the gripper on the target's side
    takes the item (the backend's own choice is the item's side, from where
    the other side of the table can be out of reach), and the backend's
    choice is tried when that grab fails. When the place fails, the backend
    puts the item back where it took it.

    A chest observation before the grab records the instances nearest to the
    backend's item point and target point. After the place, success needs a
    separate instance within the target's footprint, or else a stack: objects
    that touch merge into one instance, so the instance now at the target's
    place counts as the item on the target only when its top rises above the
    target's top before by at least half the item's height before, its height
    exceeds the item's height before by at least half the target's height
    before (the item standing beside the target and merged with it does not
    reach that), and no instance remains at the item's starting place.

    Outcome infeasible when the backend finds no item matching a description,
    failed when its grab or place fails (its own message is kept), uncertain
    when the observations cannot tell, success when an object stands within
    the target's footprint or the observations show the stack."""
    name = "peppy_brain.pick_place"
    withheld = _brain_backend_withheld()
    if withheld is not None:
        raise brain_backend_withheld(name, withheld)
    progress(f"Asking the Peppy brain backend for {item} and {target}.")
    try:
        found = brain.identify_item(item)
        goal = brain.identify_item(target)
    except RobotError as error:
        if error.failure_kind == "not_found" or "not_found" in error.message:
            return PolicyResult(name, "infeasible", f"the backend found nothing matching: {error.message}", {"error": error.to_wire()})
        return PolicyResult(name, "failed", f"identify_item failed: {error.message}", {"error": error.to_wire()})
    details: dict = {"item": found, "target": goal}
    goal_point = goal.get("item_point", {}).get("position") or [0.0, 0.0, 0.0]
    chosen = gripper or ("left_gripper" if float(goal_point[1]) >= 0 else "right_gripper")
    item_point = found.get("item_point", {}).get("position") or [0.0, 0.0, 0.0]
    try:
        before = skills.observe(caption="before the Peppy brain backend's grab")
    except RobotError as error:
        before = None
        details["before_error"] = error.to_wire()
    item_before = None if before is None else _nearest(before, item_point)
    target_before = None if before is None else _nearest(before, goal_point)
    grabbed = None
    for hand in dict.fromkeys([chosen, ""]):
        try:
            grabbed = brain.grab_item(item_id=found["item_id"], gripper=hand)
            details["grab"] = grabbed
            break
        except RobotError as error:
            details.setdefault("grab_failures", []).append(error.to_wire())
            if error.outcome in ("cancelled", "blocked", "unavailable") or error.failure_kind in ("leased", "halted"):
                break
    if grabbed is None:
        last = details["grab_failures"][-1]
        return PolicyResult(name, "failed", f"brain.grab_item failed: {last.get('message', '')}", details)
    held_by = grabbed.get("gripper_name", "") or chosen
    try:
        details["place"] = brain.place_item(gripper=held_by, target_item_id=goal["item_id"])
    except RobotError as error:
        details["error"] = error.to_wire()
        back = (found.get("item_point") or {}).get("position")
        if back is not None and error.outcome not in ("cancelled", "blocked", "unavailable"):
            try:
                details["put_back"] = brain.place_item(gripper=held_by, target=back)
            except RobotError as put_back_error:
                details["put_back_error"] = put_back_error.to_wire()
        return PolicyResult(name, "failed", f"{error.operation} failed: {error.message}" + ("; the item was put back where it was taken" if "put_back" in details else ""), details)
    observation = skills.observe(caption="after the Peppy brain backend's place")
    target_point = goal.get("item_point", {}).get("position") or [0.0, 0.0, 0.0]
    target_instance = _nearest(observation, target_point)
    if target_instance is None:
        return PolicyResult(name, "uncertain", "the fresh observation shows no object where the backend saw the target", details)
    radius = target_instance.size_minor / 2
    on = on_target(observation, (float(target_instance.center[0]), float(target_instance.center[1])), radius, exclude_xy=(float(target_instance.center[0]), float(target_instance.center[1])))
    if on is None or on.id == target_instance.id:
        no_separate = f"capture {observation.scene.capture_index}: no separate object within {radius:.3f} m of the target's centre (objects that touch can merge into one instance)"
        if before is None:
            return PolicyResult(name, "uncertain", f"{no_separate}; no observation before the grab to check a stack", details)
        stacked, why = _stack_check(before, item_before, target_before, observation, target_instance)
        if not stacked:
            return PolicyResult(name, "uncertain", f"{no_separate}; not a stack: {why}", details)
        return PolicyResult(name, "success", why, details)
    return PolicyResult(
        name,
        "success",
        f"capture {observation.scene.capture_index}: instance {on.id} stands at ({on.center[0]:.3f}, {on.center[1]:.3f}), within the target's footprint (centre ({target_instance.center[0]:.3f}, {target_instance.center[1]:.3f}), radius {radius:.3f} m)",
        details,
    )


def _stack_check(before: Any, item: Any, target: Any, after: Any, stacked: Any) -> tuple[bool, str]:
    """Whether the instance `stacked` of the observation `after` is the item
    standing on the target, from the instances `item` and `target` of the
    observation `before` the grab; the evidence or the reason it is not."""
    first, second = before.scene.capture_index, after.scene.capture_index
    if item is None or target is None:
        return False, f"capture {first} before the grab shows no object where the backend saw the {'item' if item is None else 'target'}"
    if item.id == target.id:
        return False, f"capture {first} before the grab shows the item and the target as one instance"
    shift = math.hypot(float(stacked.center[0]) - float(target.center[0]), float(stacked.center[1]) - float(target.center[1]))
    if shift > target.size_major / 2:
        return False, f"capture {second}: the instance nearest the target point has its centre {shift:.3f} m from the target's centre before (more than {target.size_major / 2:.3f} m)"
    rise = float(stacked.top_z) - float(target.top_z)
    if rise < 0.5 * item.height_m:
        return False, f"capture {second}: the top at the target rose {rise:.3f} m from capture {first} (top {target.top_z:.3f} to {stacked.top_z:.3f} m), less than half the item's height {item.height_m:.3f} m"
    above_item = float(stacked.height_m) - float(item.height_m)
    if above_item < 0.5 * target.height_m:
        return False, f"capture {second}: the instance at the target is {stacked.height_m:.3f} m tall, less than the item's height {item.height_m:.3f} m plus half the target's height {target.height_m:.3f} m (the item may stand beside the target)"
    start = (float(item.center[0]), float(item.center[1]))
    start_radius = max(item.size_major / 2, 0.02)
    for instance in after.scene.instances:
        if math.hypot(float(instance.center[0]) - start[0], float(instance.center[1]) - start[1]) <= start_radius:
            return False, f"capture {second}: instance {instance.id} remains at the item's starting place ({start[0]:.3f}, {start[1]:.3f})"
    return True, (
        f"stack: capture {first} before the grab shows the target's top at {target.top_z:.3f} m and the item {item.height_m:.3f} m tall at ({start[0]:.3f}, {start[1]:.3f}); "
        f"capture {second} after the place shows one instance {stacked.id} at the target with its top at {stacked.top_z:.3f} m (a rise of {rise:.3f} m, {stacked.height_m:.3f} m tall) "
        f"and no instance within {start_radius:.3f} m of the item's starting place"
    )


def _arm_for_both(item: Any, target: Any) -> str | None:
    """The arm on the target's side when a dry-run plan reaches above both
    the item and the target with it (so that it does not carry the item to
    a target only the other arm reaches); None lets `skills.pick` choose,
    also when that arm's gripper already holds an object."""
    arm = "left_arm" if float(target.center[1]) >= 0 else "right_arm"
    if any(held["arm"] == arm for held in skills.holding().values()):
        return None
    down = list(geometry.gripper_down_quaternion(0.0))
    for instance, above in ((item, 0.10), (target, 0.15)):
        point = [float(instance.center[0]), float(instance.center[1]), float(instance.top_z) + above]
        try:
            plan = robot.plan_arm_move(arm, point, down, free_axis="z", planning_time_s=2.0)
        except RobotError:
            return None
        if not plan.get("reachable"):
            return None
    return arm


def skills_pick_place(item: Any, target: Any) -> PolicyResult:
    """Pick the perception instance `item` with `skills.pick` and put it on the
    instance `target` with `skills.place_on`, then verify from a fresh chest
    observation. Both instances come from one recent observation."""
    name = "skills.pick_place"
    target_xy = (float(target.center[0]), float(target.center[1]))
    details: dict = {"arm": _arm_for_both(item, target)}
    try:
        details["pick"] = skills.pick(item, arm=details["arm"])
        details["place"] = skills.place_on(target, arm=details["pick"]["arm"])
    except RobotError as error:
        details["error"] = error.to_wire()
        return PolicyResult(name, "failed", f"{error.operation} failed: {error.message}", details)
    observation = skills.observe(caption="after skills.pick_place")
    radius = target.size_minor / 2
    on = on_target(observation, target_xy, radius, exclude_xy=target_xy)
    if on is None:
        return PolicyResult(name, "uncertain", f"capture {observation.scene.capture_index}: no separate object within {radius:.3f} m of the target's centre", details)
    return PolicyResult(name, "success", f"capture {observation.scene.capture_index}: instance {on.id} at ({on.center[0]:.3f}, {on.center[1]:.3f}) within {radius:.3f} m of the target's centre", details)


_POLICIES: dict[str, Callable[..., PolicyResult]] = {
    "peppy_brain.pick_place": peppy_brain_pick_place,
    "skills.pick_place": skills_pick_place,
}
# The policies that need the robot's existing Peppy brain backend.
BRAIN_BACKEND_POLICIES = frozenset({"peppy_brain.pick_place"})


def names() -> list[str]:
    """The policies `run` can run in this deployment."""
    if _brain_backend_withheld() is not None:
        return sorted(set(_POLICIES) - BRAIN_BACKEND_POLICIES)
    return sorted(_POLICIES)


def run(name: str, **context: Any) -> PolicyResult:
    """Run the policy `name` with its context (its keyword arguments) and return its result."""
    if name not in _POLICIES:
        raise ValueError(f"unknown policy {name!r}; known: {', '.join(names())}")
    if name in BRAIN_BACKEND_POLICIES:
        withheld = _brain_backend_withheld()
        if withheld is not None:
            raise brain_backend_withheld(name, withheld)
    return _POLICIES[name](**context)
