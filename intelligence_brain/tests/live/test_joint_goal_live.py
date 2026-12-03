"""Joint goals against the running stack (robot alpha, scene A): a line checked
from the end joints of a dry-run plan, a planned move to those joints, and a
joint target past a limit.

Run under the shared simulation lock:
`flock /tmp/claude-1000/s/640017825447/scratchpad/sim.lock uv run pytest -m live tests/live/test_joint_goal_live.py -v -s`.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from test_gateway_live import DOWN
from test_tools_live import endpoint_now, joints_now, our_calls_since

from brainlib.errors import REFUSED, RobotError

pytestmark = pytest.mark.live

ARM = "right_arm"
# A pointing-down pose over the table (top near 0.325 m in scene A) that the
# right arm reaches and from whose planned joints a line 5 cm down is clear.
# Probed on 2026-12-03: at [0.25, -0.15, 0.45] no goal keeps the depth map
# clearance; at [0.25, -0.15, 0.50] the line down collides (fraction 0.6,
# 1.0 without collisions); at [0.40, -0.20, 0.50] it leaves the arm's reach
# (0.2 either way). The plan from the ready posture is the same on every call.
TARGET = [0.30, -0.20, 0.50]


async def plan_down(gateway) -> dict:
    """A reachable dry-run plan to TARGET, pointing down, any jaw heading."""
    started = time.monotonic()
    plan = await gateway.plan_arm_move(ARM, TARGET, DOWN, orientation_tolerance_rad=0.1, free_axis="z", planning_time_s=2.0)
    print(f"plan to {TARGET}: {time.monotonic() - started:.2f} s, planning {plan['planning_s']} s, {plan['waypoints']} waypoints")
    assert plan["reachable"] is True, plan
    assert np.linalg.norm(np.array(plan["final_pose"]["position"]) - TARGET) < 0.006
    assert len(plan["final_joint_positions"]) == 7
    return plan


async def arm_joints(gateway) -> np.ndarray:
    return np.asarray((await gateway.state())["arms"][ARM]["joints"], dtype=np.float64)


async def test_check_line_from_planned_joints(gateway, raw_mcp) -> None:
    await gateway.move_to_ready(2.0)
    plan = await plan_down(gateway)
    start = plan["final_joint_positions"]
    pose = plan["final_pose"]
    here = (await gateway.state())["arms"][ARM]
    before = await joints_now(raw_mcp)
    since = await endpoint_now(raw_mcp)
    actions = gateway.metrics()["robot_actions"]
    # The arm stands at ready, away from the plan's end.
    assert np.linalg.norm(np.array(here["position"]) - pose["position"]) > 0.05

    down = (np.array(pose["position"]) + [0.0, 0.0, -0.05]).tolist()
    started = time.monotonic()
    short = await gateway.check_line(ARM, [{"position": down, "orientation": pose["orientation"]}], start_joint_positions=start)
    print(f"5 cm down from the plan's end joints: {time.monotonic() - started:.2f} s, fraction {short['fraction']:.3f}")
    assert short["reachable"] is True and short["fraction"] >= 0.999
    # The line started at the plan's end, not where the arm stands.
    assert np.linalg.norm(np.array(short["final_pose"]["position"]) - down) < 0.002

    far_target = [1.2, -0.20, 0.45]
    started = time.monotonic()
    far = await gateway.execute(
        "robot.check_line",
        {"arm": ARM, "waypoints": [{"position": far_target, "orientation": pose["orientation"]}], "start_joint_positions": start},
    )
    print(f"to {far_target} from the plan's end joints: {time.monotonic() - started:.2f} s, fraction {far['fraction']:.3f}")
    assert far["reachable"] is False and far["fraction"] < 1.0 and far["failure_kind"] == "partial"

    assert np.max(np.abs(await joints_now(raw_mcp) - before)) < 1e-3
    calls = await our_calls_since(raw_mcp, since)
    assert [call["tool"] for call in calls if call["tool"] != "planner.plan_cartesian_path"] == []
    assert sum(call["tool"] == "planner.plan_cartesian_path" for call in calls) == 2
    assert gateway.metrics()["robot_actions"] == actions


async def test_move_arm_planned_joints_reaches_the_plan(gateway) -> None:
    await gateway.move_to_ready(2.0)
    plan = await plan_down(gateway)
    goal = np.asarray(plan["final_joint_positions"], dtype=np.float64)
    started = time.monotonic()
    result = await gateway.execute("robot.move_arm_planned_joints", {"arm": ARM, "joint_positions": goal.tolist(), "duration_s": 3.0})
    elapsed = time.monotonic() - started
    final = np.asarray(result["final_joint_positions"], dtype=np.float64)
    measured = await arm_joints(gateway)
    position = np.array(result["final_pose"]["position"])
    print(
        f"planned joint move: {elapsed:.2f} s, planning {result['planning_s']} s, {result['waypoints']} waypoints, "
        f"joint error at the end {np.max(np.abs(final - goal)):.4f} rad, after {np.max(np.abs(measured - goal)):.4f} rad, "
        f"grasp point {np.linalg.norm(position - plan['final_pose']['position']) * 1000:.1f} mm from the plan"
    )
    assert np.max(np.abs(final - goal)) < 0.02
    assert np.max(np.abs(measured - goal)) < 0.02
    assert np.linalg.norm(position - plan["final_pose"]["position"]) < 0.01
    assert result["ended_on_contact"] is False
    await gateway.move_to_ready(3.0)


async def test_joint_target_beyond_a_limit_is_rejected(gateway, raw_mcp) -> None:
    await gateway.move_to_ready(2.0)
    arm = next(item for item in (await gateway.info())["arms"] if item["name"] == ARM)
    target = (await arm_joints(gateway)).tolist()
    target[3] = arm["joint_upper_limits"][3] + 0.05
    before = await joints_now(raw_mcp)
    since = await endpoint_now(raw_mcp)
    actions = gateway.metrics()["robot_actions"]
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints(ARM, target)
    print(f"past the limit: {raised.value}")
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "rejected")
    assert "joint_positions[3]" in raised.value.message
    assert np.max(np.abs(await joints_now(raw_mcp) - before)) < 1e-3
    assert await our_calls_since(raw_mcp, since) == []
    assert gateway.metrics()["robot_actions"] == actions
    await gateway.move_to_ready(2.0)
