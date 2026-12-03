"""The gateway against the running stack (robot alpha, openarm_v2, scene A).

Run with `uv run pytest -m live tests/live -v`. The tests move the robot;
each leaves it at its ready posture or a small step from it.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from brainlib.errors import CANCELLED, FAILED, RobotError
from intelligence_brain.gateway import time_ns

pytestmark = pytest.mark.live

DOWN = [0.0, 1.0, 0.0, 0.0]


def table_height(frame) -> float:
    """The height of the table top in the robot frame: the most common height
    of the chest camera's points in front of the robot."""
    depth = frame.depth
    intr = frame.depth_intrinsics
    rows, cols = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    valid = np.isfinite(depth)
    z = depth[valid]
    x = (cols[valid] - intr.cx) * z / intr.fx
    y = (rows[valid] - intr.cy) * z / intr.fy
    points = np.stack([x, y, z], axis=1) @ frame.T_base_camera[:3, :3].T + frame.T_base_camera[:3, 3]
    ahead = points[(points[:, 0] > 0.25) & (points[:, 0] < 0.8) & (np.abs(points[:, 1]) < 0.4)]
    counts, edges = np.histogram(ahead[:, 2], bins=np.arange(-0.2, 0.8, 0.01))
    peak = int(np.argmax(counts))
    return float((edges[peak] + edges[peak + 1]) / 2)


async def test_info_and_state(gateway) -> None:
    info = await gateway.info()
    assert info["robot"] == "alpha" and info["model"] == "openarm_v2" and info["robot_frame"] == "base_link"
    assert [arm["name"] for arm in info["arms"]] == ["left_arm", "right_arm"]
    assert all(arm["joints"] == 7 and arm["grasp_link"] for arm in info["arms"])
    assert info["arms"][1]["gripper"] == "right_gripper" and info["arms"][1]["approach_axis"] == "+z"
    cameras = {camera["name"]: camera for camera in info["cameras"]}
    assert cameras["chest"]["kind"] == "rgbd" and cameras["chest"]["depth_intrinsics"]["width"] == 640
    assert cameras["chest"]["color_intrinsics"]["width"] == 1280
    assert cameras["wrist_left"]["kind"] == "rgb" and cameras["wrist_left"]["carried_by"] == "left_arm"
    assert cameras["wrist_right"]["kind"] == "rgb" and cameras["wrist_right"]["carried_by"] == "right_arm"
    assert len(info["park_pose"]["right_arm"]) == 7
    state = await gateway.state()
    assert set(state["arms"]) == {"left_arm", "right_arm"}
    assert len(state["arms"]["right_arm"]["joints"]) == 7 and len(state["arms"]["right_arm"]["position"]) == 3
    assert set(state["grippers"]) == {"left_gripper", "right_gripper"}
    assert "distance" in state["collision"]
    time_ns(state["timestamp"])


async def test_capture_chest_synchronized(gateway) -> None:
    started = time.monotonic()
    frame = await gateway.capture("chest")
    elapsed = time.monotonic() - started
    print(f"chest capture {elapsed:.2f} s, index {frame.capture_index}, {frame.timestamp}, notes {frame.notes}")
    assert frame.rgb.shape == (720, 1280, 3) and frame.rgb.dtype == np.uint8
    assert frame.depth.shape == (360, 640) and frame.depth.dtype == np.float32
    assert frame.depth_intrinsics.width == 640 and frame.color_intrinsics.width == 1280
    assert frame.notes == ()
    valid = float(np.mean(np.isfinite(frame.depth)))
    assert valid > 0.8, valid
    centre = frame.depth[150:210, 290:350]
    table_depth = float(np.nanmedian(centre))
    print(f"valid depth {valid:.3f}, centre depth {table_depth:.3f} m")
    assert 0.5 < table_depth < 0.9
    assert abs(frame.T_base_camera[2, 3] - 0.79) < 0.05  # the chest camera's height
    # The optical axis looks forward and down.
    view = frame.T_base_camera[:3, :3] @ np.array([0.0, 0.0, 1.0])
    assert view[0] > 0.3 and view[2] < -0.3
    height = table_height(frame)
    print(f"table top at z {height:.3f} m in base_link")
    assert 0.0 < height < 0.6
    # The gateway's events hold no arrays.
    event = gateway.events.recent("op")[-1]
    assert event["result"]["capture_index"] == frame.capture_index


async def test_capture_wrist_cameras_and_after(gateway) -> None:
    for camera, arm in (("wrist_left", "left_arm"), ("wrist_right", "right_arm")):
        frame = await gateway.capture(camera)
        assert frame.rgb.shape == (600, 960, 3) and frame.depth is None and frame.carried_by == arm
        assert frame.frame_id == f"{camera}_optical_frame"
        newer = await gateway.capture(camera, after=frame.timestamp)
        assert time_ns(newer.timestamp) > time_ns(frame.timestamp) and newer.capture_index > frame.capture_index
        # The camera sits near its arm's grasp point.
        state = await gateway.state()
        distance = np.linalg.norm(newer.T_base_camera[:3, 3] - np.array(state["arms"][arm]["position"]))
        assert distance < 0.2, distance


async def test_lookup_transform(gateway) -> None:
    T = np.asarray(await gateway.lookup_transform("base_link", "chest_optical_frame"))
    assert T.shape == (4, 4) and np.allclose(T[3], [0, 0, 0, 1])
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-6)
    assert abs(T[2, 3] - 0.79) < 0.05


async def test_move_to_ready(gateway) -> None:
    started = time.monotonic()
    result = await gateway.move_to_ready(3.0)
    elapsed = time.monotonic() - started
    print(f"move_to_ready 3 s took {elapsed:.2f} s")
    assert result["arm_names"] == ["left_arm", "right_arm"] and elapsed < 8.0
    event = gateway.events.recent("op")[-1]
    assert event["limb_state_start_ts"] and event["limb_state_end_ts"]
    assert time_ns(event["limb_state_end_ts"]) > time_ns(event["limb_state_start_ts"])


async def test_check_arm_move_reachable_and_unreachable(gateway) -> None:
    await gateway.move_to_ready(2.0)
    state = await gateway.state()
    here = state["arms"]["right_arm"]
    near = (np.array(here["position"]) + [0.0, 0.0, -0.03]).tolist()
    reachable = await gateway.check_arm_move("right_arm", near, here["orientation"], 1.0)
    assert reachable["reachable"] is True and reachable["duration_s"] > 0
    far = await gateway.check_arm_move("right_arm", [0.30, -0.15, 0.48], DOWN, 3.0)
    assert far["reachable"] is False and "plan_joint_path" in far["reason"]


async def test_move_arm_straight_line(gateway) -> None:
    await gateway.move_to_ready(2.0)
    here = (await gateway.state())["arms"]["right_arm"]
    target = (np.array(here["position"]) + [0.03, 0.0, -0.04]).tolist()
    result = await gateway.move_arm("right_arm", target, here["orientation"], duration_s=1.5)
    final = np.array(result["final_pose"]["position"])
    assert np.linalg.norm(final - target) < 0.02 and result["ended_on_contact"] is False
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm("right_arm", [0.30, -0.15, 0.48], DOWN, duration_s=3.0)
    assert (raised.value.outcome, raised.value.failure_kind) == (FAILED, "unreachable")
    assert not gateway.motion_locked
    await gateway.move_to_ready(2.0)


async def test_move_arm_planned_where_no_line_reaches(gateway) -> None:
    await gateway.move_to_ready(2.0)
    chest = await gateway.capture("chest")
    table = table_height(chest)
    target = [0.40, -0.20, round(table + 0.12, 3)]
    line = await gateway.check_arm_move("right_arm", target, DOWN, 3.0)
    assert line["reachable"] is False
    started = time.monotonic()
    result = await gateway.move_arm_planned(
        "right_arm", target, DOWN, orientation_tolerance_rad=0.1, free_axis="z", planning_time_s=2.0, duration_s=4.0
    )
    elapsed = time.monotonic() - started
    final = np.array(result["final_pose"]["position"])
    print(f"planned move to {target} (table {table:.3f}) took {elapsed:.2f} s, planning {result['planning_s']} s, {result['waypoints']} waypoints, final {final.round(3).tolist()}")
    assert np.linalg.norm(final - target) < 0.02
    # The approach axis (+z of the grasp link) points down.
    x, y, z, w = result["final_pose"]["orientation"]
    approach = np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])
    assert approach[2] < -0.9, approach
    back = await gateway.move_arm_planned("right_arm", [0.40, -0.28, 0.56], None, planning_time_s=2.0, duration_s=4.0)
    assert back["final_pose"] is not None
    await gateway.move_to_ready(3.0)


async def test_gripper_open_and_close(gateway) -> None:
    opened = await gateway.move_gripper("right_gripper", 1.0)
    assert opened["final_opening"] > 0.9
    closed = await gateway.move_gripper("right_gripper", 0.0)
    assert closed["final_opening"] < 0.1
    state = await gateway.state()
    assert state["grippers"]["right_gripper"] < 0.1


async def test_cancel_during_long_move(gateway, raw_mcp) -> None:
    await gateway.move_to_ready(2.0)
    start = (await gateway.state())["arms"]["right_arm"]["joints"]
    target = list(start)
    target[3] = start[3] - 0.9  # open the elbow over 6 s
    move = asyncio.create_task(gateway.move_arm_joints("right_arm", target, duration_s=6.0))
    await asyncio.sleep(1.0)
    cancelled_at = time.monotonic()
    gateway.cancel("live test cancel")
    with pytest.raises(RobotError) as raised:
        await move
    ended = time.monotonic() - cancelled_at
    print(f"cancel to terminal {ended:.2f} s: {raised.value.message[:120]}")
    assert raised.value.outcome == CANCELLED
    assert ended < 3.0
    reconcile_started = time.monotonic()
    state = await gateway.reconcile()
    print(f"reconciled in {time.monotonic() - reconcile_started:.2f} s")
    joints = state["arms"]["right_arm"]["joints"]
    # The arm stopped partway.
    assert abs(joints[3] - start[3]) > 0.02 and abs(joints[3] - target[3]) > 0.1, (start[3], joints[3], target[3])
    await asyncio.sleep(1.0)
    later = (await raw_mcp.run_tool("robot.list", {}))  # any read; the endpoint is alive
    assert later["robots"]
    held = await raw_mcp.read_resource("alpha/robot.limb_state")
    assert np.max(np.abs(np.array(held[0]["joint_positions"][7:]) - np.array(joints))) < 1e-3
    calls = (await raw_mcp.run_tool("robot.recent_calls", {}))["calls"]
    ours = [call for call in calls if (call.get("client") or {}).get("name") == "intelligence-brain"]
    cancelled = next(call for call in ours if call["tool"] == "robot.move_arm_joints")
    assert cancelled["outcome"] == "cancelled", cancelled
    after_cancel = [call for call in ours if call["started_at"] > cancelled["started_at"]]
    assert after_cancel == [], after_cancel
    # Stopping blocks new operations until the runner resumes.
    with pytest.raises(RobotError) as blocked:
        await gateway.move_to_ready(2.0)
    assert blocked.value.failure_kind == "stopping"
    gateway.resume()
    await gateway.move_to_ready(3.0)


async def test_brain_scan_items(gateway) -> None:
    await gateway.move_to_ready(2.0)
    started = time.monotonic()
    try:
        scan = await gateway.execute("brain.scan_items", {})
    except RobotError as error:
        if "RESOURCE_EXHAUSTED" in error.message or "RateLimitError" in error.message:
            assert error.outcome == FAILED
            pytest.skip(f"the brain backend's model provider is rate limited: {error.outcome} ({error.failure_kind})")
        raise
    print(f"scan in {time.monotonic() - started:.2f} s: {list(zip(scan['item_ids'], scan['labels']))}")
    assert scan["item_ids"] and len(scan["points"]) == len(scan["item_ids"])
    assert scan["frame"] == "base_link"


@pytest.mark.skip(reason="a leased refusal needs another lease holder on alpha; world.apply holds the lease only while it rebuilds the world")
async def test_refusal_is_surfaced() -> None:
    pass
