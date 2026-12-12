"""Clear what earlier clients left behind, before each episode.

The planner's scene, the robot brain backend's memory and the grippers
outlive a task and a world.apply. A task that ends while it holds an object
leaves behind the planner objects it added, one of them attached to a
hand. This happens with a task of the robot's task director (`brainlib/…` ids) or with a workflow
or test of the robot brain backend `vlm_router_brain` (`brain/…` ids, plus
the backend's held-item memory and closed jaws). Every pick that the reach
probe and the system under test plan afterwards meets them. In final-batch1,
21 ablation episodes failed setup this way.

`clear_leftovers` runs before an episode's setup (before its world.apply),
for every system, and returns a record of what it found and did:

- each planner object whose id starts with `LEFTOVER_PREFIXES`: detached if
  attached, then removed (other clients' objects stay);
- the backend: `brain.abort` if a goal runs (`current_action`), then
  `brain.forget`;
- each gripper closed below `CLOSED_OPENING` (its opening as
  `brain.get_state` reads it) while the backend, after the forget, holds
  nothing in it: opened to `READY_OPENING`, the opening of the ready pose. The
  world.apply that follows clears anything that was in it.

None of this is seen by the system under test once its episode starts: it
finds the scene, the backend and the jaws as a clean start leaves them.
A failed call is recorded and does not stop the episode.
"""

from __future__ import annotations

from typing import Any

from .mcp import McpClient, McpToolError

LEFTOVER_PREFIXES = ("brainlib/", "brain/", "intelligence_eval/")
CLOSED_OPENING = 0.05
# Both grippers' opening at the ready pose (robot.state, 2026-12-04 05:12
# and 14:42 UTC: 0.6126).
READY_OPENING = 0.6126
GRIPPER_SETTLE_S = 2.0
DEADLINE_S = 30.0


async def _call(robot: McpClient, name: str, args: dict, record: dict) -> Any:
    try:
        return await robot.run_tool(name, args, deadline_s=DEADLINE_S)
    except (McpToolError, OSError) as error:
        record["errors"].append(f"{name}: {type(error).__name__}: {str(error)[:200]}")
        return None


async def clear_leftovers(robot: McpClient, robot_name: str = "alpha") -> dict:
    """Clear the leftovers (see the module); what was found and done."""
    record: dict = {"detached": [], "removed": [], "brain_aborted": False, "brain_forgot": False, "grippers_opened": [], "errors": []}
    who = {"robot": robot_name}

    scene = await _call(robot, "planner.get_planning_scene", who, record) or {}
    for entry in scene.get("attached_objects") or []:
        object_id = str(entry.get("id", ""))
        if object_id.startswith(LEFTOVER_PREFIXES):
            detached = await _call(
                robot, "planner.apply_attached_collision_object", {**who, "object_id": object_id, "link_name": str(entry.get("frame", "")), "touch_links": [], "operation": "detach"}, record
            )
            if detached is not None:
                record["detached"].append(object_id)
    scene = await _call(robot, "planner.get_planning_scene", who, record) or {}
    stale = [str(entry.get("id", "")) for entry in scene.get("objects") or [] if str(entry.get("id", "")).startswith(LEFTOVER_PREFIXES)]
    if stale:
        removed = await _call(robot, "planner.apply_collision_objects", {**who, "objects": [{"id": object_id, "operation": "remove", "shapes": []} for object_id in stale]}, record)
        if removed is not None:
            record["removed"] = stale

    brain = await _call(robot, "brain.get_state", who, record)
    record["brain_before"] = brain
    after = brain
    if isinstance(brain, dict):
        if brain.get("current_action"):
            record["brain_aborted"] = await _call(robot, "brain.abort", {**who, "reason": "intelligence_eval: clearing leftovers before an episode"}, record) is not None
        record["brain_forgot"] = await _call(robot, "brain.forget", who, record) is not None
        after = await _call(robot, "brain.get_state", who, record)
        record["brain_after"] = after

    # The backend's state names the grippers with their openings and whether
    # it holds something in each (after the forget).
    state = after if isinstance(after, dict) else {}
    names = list(state.get("gripper_names") or [])
    openings = list(state.get("gripper_openings") or [])
    holding = list(state.get("holding") or [])
    record["grippers_before"] = dict(zip(names, openings))
    for index, name in enumerate(names):
        opening = openings[index] if index < len(openings) else None
        held = bool(holding[index]) if index < len(holding) else False
        if opening is None or float(opening) >= CLOSED_OPENING or held:
            continue
        moved = await _call(robot, "robot.move_gripper", {**who, "gripper_name": name, "opening": READY_OPENING, "max_effort": 0.0, "settle_timeout_s": GRIPPER_SETTLE_S}, record)
        if moved is not None:
            record["grippers_opened"].append(name)
    record["cleared"] = bool(record["detached"] or record["removed"] or record["brain_aborted"] or record["grippers_opened"])
    return record
