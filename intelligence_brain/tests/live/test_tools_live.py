"""The gateway's dry-run planning, stop, posture, planner-scene, brain and halt
paths against the running stack (robot alpha, scene A).

Run under the shared simulation lock:
`flock /tmp/claude-1000/s/640017825447/scratchpad/sim.lock uv run pytest -m live tests/live -v`.
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from brainlib.errors import CANCELLED, FAILED, REFUSED, RobotError
from test_gateway_live import DOWN, table_height

pytestmark = pytest.mark.live

PEPPY = os.environ.get("PEPPY_BIN", str(Path.home() / "workspace/peppy/peppy-superproject/peppy/target/debug/peppy"))


async def joints_now(raw_mcp) -> np.ndarray:
    metadata, _ = await raw_mcp.read_resource("alpha/robot.limb_state")
    return np.asarray(metadata["joint_positions"], dtype=np.float64)


async def held_still(raw_mcp, interval_s: float = 0.5) -> float:
    """The largest joint change between two limb-state reads `interval_s` apart."""
    before = await joints_now(raw_mcp)
    await asyncio.sleep(interval_s)
    return float(np.max(np.abs(await joints_now(raw_mcp) - before)))


async def our_calls_since(raw_mcp, since: str) -> list[dict]:
    calls = (await raw_mcp.run_tool("robot.recent_calls", {}))["calls"]
    return [call for call in calls if (call.get("client") or {}).get("name") == "intelligence-brain" and call["started_at"] > since]


async def endpoint_now(raw_mcp) -> str:
    """The newest started_at of the endpoint's record, as a lower bound for later calls."""
    calls = (await raw_mcp.run_tool("robot.recent_calls", {}))["calls"]
    return calls[0]["started_at"] if calls else ""


# --- Dry-run planning ------------------------------------------------------------------


async def test_plan_arm_move_never_moves(gateway, raw_mcp) -> None:
    await gateway.move_to_ready(2.0)
    table = table_height(await gateway.capture("chest"))
    before = await joints_now(raw_mcp)
    since = await endpoint_now(raw_mcp)
    target = [0.30, -0.20, round(table + 0.12, 3)]
    started = time.monotonic()
    reachable = await gateway.execute(
        "robot.plan_arm_move", {"arm": "right_arm", "position": target, "orientation": DOWN, "orientation_tolerance_rad": 0.1, "free_axis": "z", "planning_time_s": 2.0}
    )
    print(f"plan to {target}: {time.monotonic() - started:.2f} s, {reachable}")
    assert reachable["reachable"] is True and reachable["waypoints"] >= 1 and reachable["start_in_collision"] is False
    assert np.linalg.norm(np.array(reachable["final_pose"]["position"]) - target) < 0.006
    far = await gateway.plan_arm_move("right_arm", [1.2, -0.6, 0.9], DOWN, planning_time_s=1.0)
    print(f"far plan: {far}")
    assert far["reachable"] is False and far["failure_kind"] in ("unreachable", "no_path") and far["message"]
    after = await joints_now(raw_mcp)
    assert np.max(np.abs(after - before)) < 1e-3
    calls = await our_calls_since(raw_mcp, since)
    assert [call["tool"] for call in calls if call["tool"] != "planner.plan_joint_path"] == []
    assert sum(call["tool"] == "planner.plan_joint_path" for call in calls) == 2
    assert gateway.metrics()["robot_actions"] == 1  # the move_to_ready alone


async def test_check_line(gateway, raw_mcp) -> None:
    await gateway.move_to_ready(2.0)
    here = (await gateway.state())["arms"]["right_arm"]
    before = await joints_now(raw_mcp)
    down = (np.array(here["position"]) + [0.0, 0.0, -0.05]).tolist()
    short = await gateway.check_line("right_arm", [down])
    print(f"5 cm down: {short}")
    assert short["reachable"] is True and short["fraction"] >= 0.999
    assert np.linalg.norm(np.array(short["final_pose"]["position"]) - down) < 0.002
    far = await gateway.execute("robot.check_line", {"arm": "right_arm", "waypoints": [{"position": [1.2, -0.28, 0.56], "orientation": here["orientation"]}]})
    print(f"to x 1.2: {far}")
    assert far["reachable"] is False and far["fraction"] < 0.999 and far["failure_kind"] == "partial"
    free = await gateway.check_line("right_arm", [down], avoid_collisions=False)
    assert free["reachable"] is True
    assert np.max(np.abs(await joints_now(raw_mcp) - before)) < 1e-3


async def test_check_joint_path(gateway) -> None:
    await gateway.move_to_ready(2.0)
    joints = (await gateway.state())["arms"]["right_arm"]["joints"]
    nearby = list(joints)
    nearby[3] -= 0.2
    clear = await gateway.check_joint_path("right_arm", [nearby, joints])
    print(f"elbow 0.2 rad and back: {clear}")
    assert clear["clear"] is True and clear["clear_waypoints"] == 2 and clear["reason"] == ""
    # Shoulder pitched far down: the hand sweeps into the table.
    into_table = list(joints)
    into_table[1] = 0.0
    into_table[3] = 0.3
    blocked = await gateway.check_joint_path("right_arm", [into_table])
    print(f"into the table: {blocked}")
    assert isinstance(blocked["clear"], bool) and (blocked["clear"] or blocked["reason"])


# --- Stop, postures --------------------------------------------------------------------


async def test_robot_stop_ends_a_move(gateway, raw_mcp) -> None:
    await gateway.move_to_ready(2.0)
    start = (await gateway.state())["arms"]["right_arm"]["joints"]
    target = list(start)
    target[3] = start[3] - 0.9
    move = asyncio.create_task(gateway.move_arm_joints("right_arm", target, duration_s=6.0))
    await asyncio.sleep(1.0)
    stopped_at = time.monotonic()
    answer = await gateway.execute("robot.stop", {"reason": "live stop test"})
    with pytest.raises(RobotError) as raised:
        await move
    ended = time.monotonic() - stopped_at
    print(f"robot.stop answered {answer}; move ended {ended:.2f} s after the stop: {raised.value.outcome} {raised.value.message[:100]}")
    assert "right_arm" in answer["stopped"]
    assert raised.value.outcome == CANCELLED and ended < 3.0
    assert not gateway.stopping and not gateway.motion_locked
    change = await held_still(raw_mcp)
    assert change < 1e-3, change
    joints = (await gateway.state())["arms"]["right_arm"]["joints"]
    assert abs(joints[3] - start[3]) > 0.02 and abs(joints[3] - target[3]) > 0.1
    await gateway.move_to_ready(3.0)


async def test_move_to_home_then_ready(gateway, raw_mcp) -> None:
    """The rest posture lies below the table top of scene A (move_to_home's path
    sees nothing of the scene), so the arms stop on the table and the move
    fails `timeout`; the gateway reports that failure, the arms hold where the
    table stopped them, and move_to_ready brings them back."""
    await gateway.move_to_ready(2.0)
    table = table_height(await gateway.capture("chest"))
    ready_state = await gateway.state()
    started = time.monotonic()
    try:
        home = await gateway.move_to_home(3.0)
        home_outcome = ("completed", home["grasp_points"])
    except RobotError as error:
        home_outcome = (error.outcome, error.failure_kind, error.message)
    home_s = time.monotonic() - started
    state = await gateway.state()
    print(f"home {home_s:.2f} s: {home_outcome}; table {table:.3f}; hands at {[arm['position'] for arm in state['arms'].values()]}")
    for name, arm in state["arms"].items():
        assert arm["position"][2] < ready_state["arms"][name]["position"][2] - 0.1  # the arms went down
    assert all(opening < 0.1 for opening in state["grippers"].values())  # home closes the grippers
    if home_outcome[0] != "completed":
        assert home_outcome[:2] == (FAILED, "timeout")
        assert all(arm["position"][2] > table for arm in state["arms"].values())  # held on the table, not through it
    assert not gateway.motion_locked
    changes = [await held_still(raw_mcp) for _ in range(3)]
    started = time.monotonic()
    reconciled = await gateway.reconcile()
    print(f"joint change per 0.5 s after home: {changes}; reconciled in {time.monotonic() - started:.2f} s at {reconciled['timestamp']}")
    started = time.monotonic()
    ready = await gateway.move_to_ready(3.0)
    print(f"ready from there {time.monotonic() - started:.2f} s")
    for index, name in enumerate(ready["arm_names"]):
        assert np.linalg.norm(np.array(ready["grasp_points"][index]["position"]) - ready_state["arms"][name]["position"]) < 0.02


async def test_workspace_and_positions(gateway) -> None:
    table = table_height(await gateway.capture("chest"))
    workspace = await gateway.describe_workspace(table)
    print(f"workspace at {table:.3f}: {workspace}")
    assert workspace["frame"] == "base_link" and "workable" in workspace
    checked = await gateway.check_positions([[0.35, -0.15, table + 0.03], [2.0, 0.0, table]])
    print(f"positions: {checked}")
    assert len(checked["results"]) == 2 and checked["all_workable"] is False


# --- Planner scene ---------------------------------------------------------------------


async def test_planner_scene_round_trip(gateway) -> None:
    await gateway.move_to_ready(2.0)
    info = await gateway.info()
    arm = next(item for item in info["arms"] if item["name"] == "right_arm")
    box = {
        "id": "test/box",
        "operation": "add",
        "position": [0.55, -0.45, 0.60],
        "orientation": [0, 0, 0, 1],
        "shapes": [{"kind": "box", "dimensions": [0.04, 0.04, 0.04], "mesh_vertices": [], "mesh_triangles": [], "position": [0, 0, 0], "orientation": [0, 0, 0, 1]}],
    }
    try:
        await gateway.execute("planner.apply_collision_objects", {"objects": [box]})
        scene = await gateway.get_planning_scene()
        assert any(item["id"] == "test/box" for item in scene["objects"])
        await gateway.set_allowed_collision("test/box", arm["gripper_links"], True)
        scene = await gateway.get_planning_scene()
        pairs = [sorted(pair) if isinstance(pair, list) else pair for pair in scene["allowed_pairs"]]
        print(f"allowed pairs: {scene['allowed_pairs']}")
        assert any("test/box" in str(pair) and arm["gripper_links"][0] in str(pair) for pair in pairs)
        await gateway.execute(
            "planner.apply_attached_collision_object",
            {"object_id": "test/box", "link_name": arm["grasp_link"], "touch_links": arm["gripper_links"], "operation": "attach"},
        )
        scene = await gateway.get_planning_scene()
        attached = [item for item in scene["attached_objects"] if item["id"] == "test/box"]
        print(f"attached: {attached}")
        assert attached and not any(item["id"] == "test/box" for item in scene["objects"])
        await gateway.execute("planner.apply_attached_collision_object", {"object_id": "test/box", "link_name": arm["grasp_link"], "touch_links": [], "operation": "detach"})
        scene = await gateway.get_planning_scene()
        assert not scene["attached_objects"] and any(item["id"] == "test/box" for item in scene["objects"])
    finally:
        scene = await gateway.get_planning_scene()
        if any(item["id"] == "test/box" for item in scene["attached_objects"]):
            await gateway.apply_attached_collision_object(object_id="test/box", link_name=arm["grasp_link"], touch_links=[], operation="detach")
        await gateway.apply_collision_objects([{"id": "test/box", "operation": "remove"}])
    scene = await gateway.get_planning_scene()
    assert not any(item["id"].startswith("test/") for item in scene["objects"] + scene["attached_objects"])
    assert "test/box" not in str(scene["allowed_pairs"])


async def test_clear_occupancy_map(gateway) -> None:
    await gateway.move_to_ready(2.0)
    table = table_height(await gateway.capture("chest"))
    target = [0.40, -0.20, round(table + 0.12, 3)]
    assert await gateway.execute("planner.clear_occupancy_map", {}) == {}
    # The map fills again from the next depth frames; a plan right away may
    # be refused precondition_failed until the first one.
    outcomes = []
    for _ in range(10):
        try:
            plan = await gateway.plan_arm_move("right_arm", target, DOWN, orientation_tolerance_rad=0.1, free_axis="z", planning_time_s=2.0)
            outcomes.append("planned" if plan["reachable"] else plan["failure_kind"])
            if plan["reachable"]:
                break
        except RobotError as error:
            outcomes.append(f"{error.outcome}/{error.failure_kind}")
        await asyncio.sleep(0.5)
    print(f"plans after the clear: {outcomes}")
    assert outcomes[-1] == "planned"


# --- Brain -------------------------------------------------------------------------------


async def test_brain_state_abort_forget(gateway) -> None:
    state = await gateway.execute("brain.get_state", {})
    assert state["gripper_names"] == ["left_gripper", "right_gripper"]
    aborted = await gateway.execute("brain.abort", {"reason": "live test"})
    assert aborted["success"] is True and aborted["aborted_action"] == ""
    forgot = await gateway.execute("brain.forget", {})
    assert isinstance(forgot["item_ids"], list)


async def test_brain_identify_grab_place(gateway, raw_mcp) -> None:
    """Pick the apple and place it on the plate with the brain's own skills;
    the gateway's outcome must follow the brain's own success flag."""
    raw: dict[str, dict] = {}
    run_tool = gateway.mcp.run_tool

    async def recording(name, args, **kwargs):
        value = await run_tool(name, args, **kwargs)
        raw[name] = value
        return value

    gateway.mcp.run_tool = recording  # type: ignore[method-assign]
    await gateway.move_to_ready(2.0)
    await gateway.execute("brain.forget", {})
    started = time.monotonic()
    try:
        apple = await gateway.execute("brain.identify_item", {"description": "red apple"})
    except RobotError as error:
        skip_if_rate_limited(error)
        raise
    print(f"identify {time.monotonic() - started:.2f} s: {apple.get('item_id')} {apple.get('label')} {apple.get('item_point')}")
    assert apple["item_id"] and "apple" in apple["label"]
    try:
        scan = await gateway.execute("brain.scan_items", {})
    except RobotError as error:
        skip_if_rate_limited(error)
        raise
    plates = [item for item, label in zip(scan["item_ids"], scan["labels"]) if "plate" in label]
    assert plates, scan["labels"]
    # identify_item and scan_items mint ids; grab the apple by the scan's id.
    apples = [item for item, label in zip(scan["item_ids"], scan["labels"]) if "apple" in label]
    assert apples

    results = {}
    started = time.monotonic()
    try:
        grabbed = await gateway.execute("brain.grab_item", {"item_id": apples[0]})
        results["grab"] = ("success", grabbed)
    except RobotError as error:
        results["grab"] = (error.outcome, error.failure_kind, error.message)
    grab_s = time.monotonic() - started
    brain_grab = raw.get("brain.grab_item")
    print(f"grab {grab_s:.1f} s: gateway {results['grab']}; brain {brain_grab}")
    if brain_grab is not None:
        assert (results["grab"][0] == "success") == (brain_grab.get("success") is True)
    if results["grab"][0] == "success":
        started = time.monotonic()
        try:
            placed = await gateway.execute("brain.place_item", {"target_item_id": plates[0]})
            results["place"] = ("success", placed)
        except RobotError as error:
            results["place"] = (error.outcome, error.failure_kind, error.message)
        brain_place = raw.get("brain.place_item")
        print(f"place {time.monotonic() - started:.1f} s: gateway {results['place']}; brain {brain_place}")
        if brain_place is not None:
            assert (results["place"][0] == "success") == (brain_place.get("success") is True)
    state = await gateway.execute("brain.get_state", {})
    print(f"brain state after: {state}")
    scene = await gateway.get_planning_scene()
    print(f"planning scene after: objects {[item['id'] for item in scene['objects']]}, attached {[item['id'] for item in scene['attached_objects']]}")
    if results.get("place", ("",))[0] == "success":
        assert not any(state["holding"]), state
        assert scene["attached_objects"] == [], scene["attached_objects"]
    elif results["grab"][0] == "success":
        # The place failed: the brain still holds the item, and the planner
        # carries it on the hand.
        assert state["holding"][state["gripper_names"].index(results["grab"][1]["gripper_name"])] is True
        assert [item["id"] for item in scene["attached_objects"]] == [f"brain/{results['grab'][1]['item_id']}"]
        try:
            dropped = await gateway.execute("brain.drop_item", {})
            results["drop"] = ("success", dropped)
        except RobotError as error:
            results["drop"] = (error.outcome, error.failure_kind, error.message)
        brain_drop = raw.get("brain.drop_item")
        print(f"drop after the failed place: gateway {results['drop']}; brain {brain_drop}")
        if brain_drop is not None:
            assert (results["drop"][0] == "success") == (brain_drop.get("success") is True)
        state = await gateway.execute("brain.get_state", {})
        scene = await gateway.get_planning_scene()
        print(f"after the drop: holding {state['holding']}, attached {[item['id'] for item in scene['attached_objects']]}, objects {[item['id'] for item in scene['objects']]}")
        if results["drop"][0] == "success":
            assert not any(state["holding"]) and scene["attached_objects"] == []
    await gateway.move_to_ready(3.0)
    await gateway.execute("brain.forget", {})


# --- Halt --------------------------------------------------------------------------------


def peppy(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([PEPPY, *args], capture_output=True, text=True, timeout=60)


async def test_halted_robot_refuses_motion(gateway) -> None:
    if not Path(PEPPY).exists():
        pytest.skip(f"no peppy CLI at {PEPPY}")
    fleet = peppy("fleet", "list")
    listing = fleet.stdout + fleet.stderr
    print(listing.strip().splitlines()[-2:])
    if fleet.returncode != 0 or not re.search(r"alpha .*: no lease", listing) or re.search(r"halt", fleet.stdout, re.IGNORECASE):
        pytest.skip(f"fleet is not idle and unhalted, so a halt would affect another client: {fleet.stdout.strip()[-300:]}")
    await gateway.move_to_ready(2.0)
    halted = peppy("fleet", "halt")
    try:
        assert halted.returncode == 0, halted.stderr[-500:]
        print(f"halt: {(halted.stdout or halted.stderr).strip()[-200:]}")
        print(f"fleet while halted: {peppy('fleet', 'list').stdout.strip()}")
        with pytest.raises(RobotError) as raised:
            await gateway.move_gripper("right_gripper", 0.5)
        print(f"move while halted: {raised.value}")
        assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "halted")
        assert len([call for call in await gateway_calls(gateway, "robot.move_gripper")]) >= 1
    finally:
        cleared = peppy("fleet", "clear-halt")
        print(f"clear-halt: rc {cleared.returncode} {(cleared.stdout or cleared.stderr).strip()[-200:]}")
    assert cleared.returncode == 0
    moved = await gateway.move_gripper("right_gripper", 0.0)
    assert moved["final_opening"] < 0.1
    await gateway.move_to_ready(2.0)


def skip_if_rate_limited(error: RobotError) -> None:
    """Skip a brain test when the brain backend's model provider refused for
    its quota: the gateway mapped it (failed), the brain could not try."""
    if "RESOURCE_EXHAUSTED" in error.message or "RateLimitError" in error.message:
        pytest.skip(f"the brain backend's model provider is rate limited: {error.operation}: {error.outcome} ({error.failure_kind})")


async def gateway_calls(gateway, op: str) -> list[dict]:
    return [event for event in gateway.events.recent("op") if event["op"] == op]
