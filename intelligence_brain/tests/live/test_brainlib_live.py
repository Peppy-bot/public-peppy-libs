"""The brainlib layer that the Director's code uses, live: scripted cells (no
model) run in the real Apptainer worker through the live gateway, exactly as
a task's cells run, and the test checks them against the simulator's ground
truth. Only this test reads the simulation endpoint; the cells cannot.

Run under the shared simulation lock:
`flock /tmp/claude-1000/s/640017825447/scratchpad/sim.lock uv run pytest -m live tests/live/test_brainlib_live.py -v -s`.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path

import conftest
import numpy as np
import pytest
from conftest import ROBOT_CONTROL, SIMULATION, _apply_world

from brainlib.errors import RobotError
from intelligence_brain.cli import load_env_files
from intelligence_brain.mcp import McpClient
from intelligence_brain.model import ModelTurn, ToolCall, Usage, make_model
from intelligence_brain.runner import TaskOptions, TaskRun, TaskSpec

pytestmark = pytest.mark.live

# base_link of robot alpha in the world of the recorded scenes (no rotation).
BASE_IN_WORLD = (0.89775, 0.0, 0.47)
PLATE_RADIUS_M = 0.129
RESULT = "RESULT "


class Scripted:
    """A Director that sends the given cells and then finishes."""

    model = "scripted"

    def __init__(self, cells: list[str]):
        self.rounds = [[("python", {"code": code})] for code in cells]
        self.rounds.append([("finish", {"outcome": "success", "summary": "scripted cells ran", "evidence": "see the cells"})])
        self.calls = 0

    async def complete(self, *, system, messages, tools, max_tokens):
        self.calls += 1
        calls = self.rounds.pop(0)
        ids = [f"s{self.calls}_{n}" for n in range(len(calls))]
        content = [{"type": "tool_use", "id": i, "name": name, "input": args} for i, (name, args) in zip(ids, calls)]
        return ModelTurn(content, "", [ToolCall(i, name, args) for i, (name, args) in zip(ids, calls)], "tool_use", Usage(calls=1), "scripted")


def scripted_run(tmp_path: Path, cells: list[str], *, task: str = "live brainlib test") -> TaskRun:
    """A TaskRun on the live robot whose Director sends `cells`; vlm.ask goes to the real VLM."""
    load_env_files()
    director = Scripted(cells)
    options = TaskOptions(final_capture=False, max_wall_s=900, cell_timeout_s=400)

    def factory(provider: str, name: str, effort: str):
        return director if name == options.model else make_model(provider, name, effort)

    return TaskRun(TaskSpec(task=task, options=options, origin="live-test"), runs_root=tmp_path, robot_endpoint=ROBOT_CONTROL, model_factory=factory)


def cell_results(run: TaskRun) -> list[dict]:
    """The scripted cells' end events (the first observation cell left out), in order."""
    events = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
    return [event for event in events if event["kind"] == "cell_end" and event.get("label") != "first observation"]


def printed_result(cell: dict) -> dict:
    """The JSON a cell printed after `RESULT `."""
    for line in (cell.get("stdout") or "").splitlines():
        if line.startswith(RESULT):
            return json.loads(line[len(RESULT) :])
    raise AssertionError(f"cell printed no result; ok={cell['ok']} error={cell.get('error')} stdout={cell.get('stdout', '')[-1500:]}")


async def ground_truth() -> dict[str, np.ndarray]:
    """Object origins in the robot frame, from the simulation (test-only)."""
    simulation = McpClient(SIMULATION)
    try:
        listing = await simulation.run_tool("scene.get_objects_list", {})
    finally:
        await simulation.aclose()
    return {
        item["name"]: np.asarray(item["position"], dtype=np.float64) - np.asarray(BASE_IN_WORLD)
        for item in listing["objects"]
        if item["name"] not in ("table", "alpha_riser")
    }


def xy_distance(a, b) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def nearest_instance_code(name: str, xy) -> str:
    """Cell code that binds `name` to the observed instance nearest robot-frame `xy`."""
    return (
        f"{name} = min(o.scene.instances, key=lambda i: math.hypot(float(i.center[0]) - {float(xy[0])!r}, float(i.center[1]) - {float(xy[1])!r}))\n"
        f"assert math.hypot(float({name}.center[0]) - {float(xy[0])!r}, float({name}.center[1]) - {float(xy[1])!r}) < 0.05, {name}.center\n"
    )


SCENE_DUMP = """\
def _scene_now():
    s = robot.planner.get_planning_scene()
    return {"objects": [x["id"] for x in s.get("objects", [])], "attached": [x["id"] for x in s.get("attached_objects", [])]}
"""


async def fresh_scene_a() -> dict[str, np.ndarray]:
    applied = await _apply_world()
    print(f"\nscene A applied in {applied['_apply_s']} s")
    return await ground_truth()


async def fresh_scene(name: str) -> dict[str, np.ndarray]:
    """Apply the recorded world `tests/fixtures/scene_<name>/world.json5`."""
    recorded = conftest.WORLD
    conftest.WORLD = recorded.parents[1] / f"scene_{name}" / "world.json5"
    try:
        applied = await _apply_world()
    finally:
        conftest.WORLD = recorded
    print(f"\nscene {name.upper()} applied in {applied['_apply_s']} s")
    return await ground_truth()


# --- Observation, perception, spatial computation, calibration --------------------------


async def test_observe_measures_scene_a(tmp_path) -> None:
    truth = await fresh_scene_a()
    cell = """\
import json
o = skills.observe(caption="live test: chest observation")
f = o.frame
T_lookup = robot.lookup_transform(f.robot_frame, f.frame_id)
rows = []
for inst in o.scene.instances:
    u, v = inst.pixel_center
    p = geometry.pixel_to_base(f, u, v)
    uv, depth, visible = geometry.project(f.color_intrinsics, f.T_base_camera, np.array([inst.center[0], inst.center[1], inst.top_z]))
    rows.append({
        "id": inst.id, "center": [float(c) for c in inst.center], "height": float(inst.height_m), "size_major": float(inst.size_major),
        "bottom_z": float(inst.bottom_z), "top_z": float(inst.top_z), "bbox": [int(c) for c in inst.bbox],
        "color": inst.color_name, "pixel_base": None if p is None else [float(c) for c in p],
        "projected": [float(uv[0][0]), float(uv[0][1])], "projected_visible": bool(visible[0]),
        "valid_depth": float(inst.quality.get("valid_depth_fraction", 0.0)) if isinstance(inst.quality, dict) else None,
    })
print("RESULT " + json.dumps({
    "camera": f.camera, "capture_index": f.capture_index, "has_depth": f.has_depth,
    "rgb": list(f.rgb.shape), "depth": list(f.depth.shape),
    "plane_z": float(o.scene.plane.height_z), "tilt_deg": float(o.scene.plane.tilt_deg),
    "transform_gap": float(np.max(np.abs(T_lookup - f.T_base_camera))),
    "instances": rows,
}))
"""
    run = scripted_run(tmp_path, [cell])
    result = await run.run()
    (end,) = cell_results(run)
    assert end["ok"], end.get("error")
    measured = printed_result(end)
    print(json.dumps({key: value for key, value in measured.items() if key != "instances"}))
    assert measured["camera"] == "chest" and measured["has_depth"]
    assert abs(measured["plane_z"] - 0.33) < 0.01, measured["plane_z"]
    assert measured["tilt_deg"] < 2.0
    # The chest camera does not move: the transform at capture equals a fresh lookup.
    assert measured["transform_gap"] < 1e-3
    instances = measured["instances"]
    assert len(instances) == len(truth), (len(instances), sorted(truth))
    for name, position in truth.items():
        inst = min(instances, key=lambda i: xy_distance(i["center"], position))
        error = xy_distance(inst["center"], position)
        print(f"{name:6s} truth ({position[0]:.3f}, {position[1]:.3f})  measured ({inst['center'][0]:.3f}, {inst['center'][1]:.3f})  error {error * 1000:.1f} mm  height {inst['height']:.3f}  colour {inst['color']}")
        assert error < 0.03, (name, error)
        # Pixel -> robot frame lands on the object's visible surface.
        assert inst["pixel_base"] is not None
        assert xy_distance(inst["pixel_base"], inst["center"]) < max(0.03, inst["size_major"] / 2)
        assert inst["bottom_z"] - 0.005 <= inst["pixel_base"][2] <= inst["top_z"] + 0.01
        # Robot frame -> pixel lands inside the object's box in the picture.
        u, v = inst["projected"]
        u0, v0, u1, v1 = inst["bbox"]
        assert inst["projected_visible"] and u0 - 4 <= u <= u1 + 4 and v0 - 4 <= v <= v1 + 4, (name, inst["projected"], inst["bbox"])
    assert result["outcome"] == "success"


# --- Active perception and the VLM -------------------------------------------------------


async def test_look_from_above_and_vlm(tmp_path) -> None:
    truth = await fresh_scene_a()
    apple = truth["apple"]
    cell = f"""\
import json
o = skills.observe(caption="live test")
names = vlm.ask("Name the fruit on this table in one lowercase word.", [o.picture])
w = skills.look_from_above({float(apple[0])!r}, {float(apple[1])!r})
show(w, "live test: wrist view")
state = robot.state()
arm = "left_arm" if "left" in w.camera else "right_arm"
uv, _, visible = geometry.project(w.color_intrinsics, w.T_base_camera, [{float(apple[0])!r}, {float(apple[1])!r}, float(o.scene.plane.height_z) + 0.04])
seen = vlm.ask("This picture is taken from a wrist camera above a table, looking down; the robot's own gripper fills the lower part. Name the fruit you can see on the table in one lowercase word, or answer none.", [w])
robot.move_to_ready(duration_s=2.0)
print("RESULT " + json.dumps({{
    "chest_answer": names, "wrist_answer": seen, "camera": w.camera, "rgb": list(w.rgb.shape),
    "has_depth": w.has_depth, "grasp_point": [float(c) for c in state["arms"][arm]["position"]],
    "apple_pixel": [float(uv[0][0]), float(uv[0][1])], "apple_in_picture": bool(visible[0]),
}}))
"""
    run = scripted_run(tmp_path, [cell])
    await run.run()
    (end,) = cell_results(run)
    assert end["ok"], end.get("error")
    measured = printed_result(end)
    print(json.dumps(measured))
    assert "apple" in measured["chest_answer"].lower()
    assert measured["camera"] in ("wrist_left", "wrist_right") and measured["rgb"][2] == 3 and not measured["has_depth"]
    # The wrist camera looks at the apple from above, past the jaws: the apple
    # projects into the upper part of the picture and the VLM sees it there.
    assert measured["apple_in_picture"] and measured["apple_pixel"][1] < 0.45 * measured["rgb"][0], measured["apple_pixel"]
    assert xy_distance(measured["grasp_point"], apple) < 0.25, measured["grasp_point"]
    assert measured["grasp_point"][2] > apple[2] + 0.10
    assert "apple" in measured["wrist_answer"].lower()
    images = sorted((run.run_dir / "images").glob("*.jpg"))
    assert len(images) >= 3  # the first observation, the cell's observation, the wrist view
    print(f"wrist answer: {measured['wrist_answer']!r}; images {len(images)}")


# --- Manipulation skills ------------------------------------------------------------------


async def test_pick_and_place_on_the_plate(tmp_path) -> None:
    truth = await fresh_scene_a()
    cell = (
        "import json\n"
        + SCENE_DUMP
        + "o = skills.observe(caption='live test')\n"
        + nearest_instance_code("apple", truth["apple"])
        + nearest_instance_code("plate", truth["plate"])
        + """\
picked = skills.pick(apple)
holding = robot.state()["grippers"]
during = _scene_now()
placed = skills.place_on(plate)
after = _scene_now()
print("tries: " + str(len(placed.get("tries", []))))
placed["tries"] = placed.get("tries", [])[-3:]  # the cell's stdout keeps its last 4000 characters
print("RESULT " + json.dumps({"picked": picked, "placed": placed, "holding": holding, "during": during, "after": after}, default=str))
"""
    )
    started = time.monotonic()
    run = scripted_run(tmp_path, [cell])
    await run.run()
    (end,) = cell_results(run)
    assert end["ok"], end.get("error")
    measured = printed_result(end)
    after = await ground_truth()
    print(f"{time.monotonic() - started:.1f} s; picked {measured['picked']}; placed {measured['placed']}")
    print(f"scene during {measured['during']}; after {measured['after']}")
    distance = xy_distance(after["apple"], after["plate"])
    print(f"apple {after['apple'].round(3)} plate {after['plate'].round(3)}: {distance:.3f} m apart")
    assert distance < PLATE_RADIUS_M - 0.02
    assert after["apple"][2] > truth["apple"][2] + 0.003  # on the plate floor, not on the table
    # Held-state coherence: the box was attached while carrying and is gone after the release.
    assert any(item.startswith("brainlib/") for item in measured["during"]["attached"])
    assert not any(item.startswith("brainlib/") for item in measured["after"]["attached"] + measured["after"]["objects"])
    for name in ("can", "cube"):
        assert xy_distance(after[name], truth[name]) < 0.02, name


async def test_place_at_release_and_clear(tmp_path) -> None:
    """Scene A: the apple to a free spot of the table and back next to where it
    stood (two `place_at`s, the second from a fresh observation), then the can
    picked, the planner scene cleared while it is held, and `release`.

    (The cube at base x 0.34 is not used: a probe found no pointing-down
    grasp point below about 0.39 m there for either arm, under its 0.355 m
    grasp height; see logs/diag_reach_cube.log.)"""
    truth = await fresh_scene_a()
    target = (0.24, -0.13)  # beside where the apple stood in scene A
    cell = (
        "import json\n"
        + SCENE_DUMP
        + "o = skills.observe(caption='live test')\n"
        + nearest_instance_code("apple", truth["apple"])
        + f"""\
picked = skills.pick(apple)
placed = skills.place_at(0.30, -0.20, surface_z=o.scene.plane.z_at(0.30, -0.20))
o = skills.observe(caption='after the first place')
apple = min(o.scene.instances, key=lambda i: (i.center[0] - 0.30) ** 2 + (i.center[1] + 0.20) ** 2)
picked_again = skills.pick(apple)
placed_back = skills.place_at({target[0]!r}, {target[1]!r}, surface_z=o.scene.plane.z_at({target[0]!r}, {target[1]!r}))
"""
        + nearest_instance_code("can", truth["can"])
        + """\
picked_can = skills.pick(can)
holding = _scene_now()
cleared = skills.clear_planning_scene()
after_clear = _scene_now()
released = skills.release(picked_can.get("arm"))
robot.move_to_ready(duration_s=2.0)
for _p in (placed, placed_back):
    _p["tries"] = _p.get("tries", [])[-3:]  # the cell's stdout keeps its last 4000 characters
print("RESULT " + json.dumps({"placed": placed, "placed_back": placed_back, "picked_can": picked_can, "holding": holding, "cleared": cleared, "after_clear": after_clear, "released": released, "grippers": robot.state()["grippers"]}, default=str))
"""
    )
    run = scripted_run(tmp_path, [cell])
    await run.run()
    (end,) = cell_results(run)
    assert end["ok"], end.get("error")
    measured = printed_result(end)
    after = await ground_truth()
    print(json.dumps({key: measured[key] for key in ("placed", "placed_back", "holding", "cleared", "after_clear", "released", "grippers")}, default=str))
    apple_error = xy_distance(after["apple"], target)
    print(f"apple {after['apple'].round(3)} ({apple_error * 1000:.0f} mm from its target), can {after['can'].round(3)}")
    assert apple_error < 0.03
    assert abs(after["apple"][2] - truth["apple"][2]) < 0.01  # set down on the table
    # clear_planning_scene removed the held box; release opened the hand and the can is down.
    assert any(item.startswith("brainlib/") for item in measured["holding"]["attached"])
    assert not any(item.startswith("brainlib/") for item in measured["after_clear"]["attached"] + measured["after_clear"]["objects"])
    assert after["can"][2] < truth["can"][2] + 0.03
    assert max(measured["grippers"].values()) > 0.5


async def test_carrying_keeps_clear_of_other_objects(tmp_path) -> None:
    """Scene B: carry the tall beans can to the far right, past the soup can
    (the move that knocked the soup can over in a dev run when the held box
    was exempt from the whole depth map). The other objects' boxes keep the
    carried can clear: the soup can, tuna can and bowl do not move."""
    truth = await fresh_scene("b")
    cell = (
        "import json\n"
        + SCENE_DUMP
        + "o = skills.observe(caption='live test')\n"
        + nearest_instance_code("beans", truth["beans"])
        + """\
picked = skills.pick(beans, arm="right_arm")
carrying = _scene_now()
placed = skills.place_at(0.32, -0.17, surface_z=o.scene.plane.z_at(0.32, -0.17), arm="right_arm")
after = _scene_now()
placed["tries"] = placed.get("tries", [])[-3:]  # the cell's stdout keeps its last 4000 characters
print("RESULT " + json.dumps({"picked": picked, "carrying": carrying, "placed": placed, "after": after}, default=str))
"""
    )
    run = scripted_run(tmp_path, [cell])
    await run.run()
    (end,) = cell_results(run)
    assert end["ok"], end.get("error")
    measured = printed_result(end)
    after = await ground_truth()
    print(f"carrying {measured['carrying']}; placed {measured['placed']}")
    for name, position in after.items():
        print(f"{name:6s} before {truth[name].round(3)} after {position.round(3)}")
    obstacles = [item for item in measured["carrying"]["objects"] if "obstacle-" in item]
    assert len(obstacles) == 3, measured["carrying"]
    assert not any(item.startswith("brainlib/") for item in measured["after"]["objects"] + measured["after"]["attached"])
    for name in ("soup", "tuna", "bowl"):
        assert xy_distance(after[name], truth[name]) < 0.015 and abs(after[name][2] - truth[name][2]) < 0.01, name
    assert xy_distance(after["beans"], (0.32, -0.17)) < 0.03


# --- Policies -----------------------------------------------------------------------------


async def test_skills_pick_place_policy(tmp_path) -> None:
    truth = await fresh_scene_a()
    cell = (
        "import json\n"
        + "o = skills.observe(caption='live test')\n"
        + nearest_instance_code("apple", truth["apple"])
        + nearest_instance_code("plate", truth["plate"])
        + """\
r = policies.run("skills.pick_place", item=apple, target=plate)
print("RESULT " + json.dumps({"policy": r.policy, "outcome": r.outcome, "evidence": r.evidence}))
"""
    )
    run = scripted_run(tmp_path, [cell])
    await run.run()
    (end,) = cell_results(run)
    assert end["ok"], end.get("error")
    measured = printed_result(end)
    after = await ground_truth()
    on_plate = xy_distance(after["apple"], after["plate"]) < PLATE_RADIUS_M and after["apple"][2] > truth["apple"][2] + 0.003
    print(f"{measured}; ground truth on the plate: {on_plate}")
    assert measured["outcome"] == "success" and on_plate


def skip_if_rate_limited(text: str, where: str) -> None:
    """The existing brain backend's model provider (Gemini) out of quota is an
    external limit, not a result of the code under test: skip, saying so."""
    if "RESOURCE_EXHAUSTED" in text or "RateLimitError" in text:
        pytest.skip(f"the brain backend's model provider is rate limited ({where}): external quota")


def _apple_on_plate(truth: dict[str, np.ndarray], after: dict[str, np.ndarray]) -> bool:
    return xy_distance(after["apple"], after["plate"]) < PLATE_RADIUS_M and after["apple"][2] > truth["apple"][2] + 0.003


async def _peppy_brain_pick_place(tmp_path, truth: dict[str, np.ndarray], item: str = "red apple", target: str = "plate", placed=_apple_on_plate) -> None:
    """`item` onto `target` through the existing Peppy brain backend behind the
    policy interface; its claimed outcome must agree with the ground truth
    (`placed(truth, after)`), and it must succeed."""
    cell = f"""\
import json
r = policies.run("peppy_brain.pick_place", item={item!r}, target={target!r})
print("RESULT " + json.dumps({{"policy": r.policy, "outcome": r.outcome, "evidence": r.evidence, "details": r.details}}, default=str))
"""
    run = scripted_run(tmp_path, [cell])
    await run.run()
    (end,) = cell_results(run)
    assert end["ok"], end.get("error")
    measured = printed_result(end)
    after = await ground_truth()
    on_target = placed(truth, after)
    print(f"outcome {measured['outcome']}: {measured['evidence']}; ground truth on the {target}: {on_target}")
    print(f"details: {json.dumps(measured['details'], default=str)[:1500]}")
    skip_if_rate_limited(json.dumps(measured, default=str), "peppy_brain.pick_place")
    assert (measured["outcome"] == "success") == on_target, "the policy's outcome disagrees with the ground truth"
    assert measured["outcome"] == "success"


async def test_peppy_brain_pick_place_policy(tmp_path) -> None:
    """Scene A. The backend's place aims at the plate's centre. In the run of
    2026-12-04 the left arm found no plan to the apple's pre-grasp point, the
    right arm grabbed it and found no plan above the plate's centre, and the
    policy put the apple back and reported `failed`, as ground truth agreed:
    the test fails on its last assertion when the backend cannot reach."""
    await _peppy_brain_pick_place(tmp_path, await fresh_scene_a())


async def test_peppy_brain_pick_place_policy_in_reach(tmp_path) -> None:
    """Scene D: the apple and a plate whose centre the arm that grabs the apple
    reaches, so the backend can do the whole task with one arm."""
    await _peppy_brain_pick_place(tmp_path, await fresh_scene("d"))


def _cube_on_tuna_can(truth: dict[str, np.ndarray], after: dict[str, np.ndarray]) -> bool:
    """The cube rests on the can: its centre within 3.5 cm of the can's axis and
    raised by at least 2 cm (the can is about 3.3 cm tall)."""
    return xy_distance(after["cube"], after["tuna_can"]) < 0.035 and after["cube"][2] > truth["cube"][2] + 0.02


async def test_peppy_brain_pick_place_policy_stack(tmp_path) -> None:
    """Scene E, the layout of held-out episode U_STACK-s569312318, in which the
    backend completed a grab and a place in the Studio Chat baseline: the red
    block onto the tuna can."""
    await _peppy_brain_pick_place(tmp_path, await fresh_scene("e"), item="red block", target="tuna can", placed=_cube_on_tuna_can)


# --- Stop -------------------------------------------------------------------------------------


async def limb_joints() -> np.ndarray:
    client = McpClient(ROBOT_CONTROL, client_info={"name": "intelligence-tests-observer", "version": "0"})
    try:
        metadata, _ = await client.read_resource("alpha/robot.limb_state")
    finally:
        await client.aclose()
    return np.asarray(metadata["joint_positions"], dtype=np.float64)


async def test_stop_during_a_cell_motion(tmp_path) -> None:
    """A stop while a cell's motion runs cancels the cell and the robot goal: the
    arms stand still right after, and the task ends cancelled."""
    await fresh_scene_a()
    cell = """\
progress("moving home slowly")
robot.move_to_home(duration_s=12.0)
print("RESULT " + json.dumps({"finished": True}))
"""
    run = scripted_run(tmp_path, [cell])
    moving = asyncio.Event()

    def watch(event: dict) -> None:
        if event["kind"] == "progress" and event.get("message") == "moving home slowly":
            moving.set()

    run.events.subscribe(watch)
    task = asyncio.create_task(run.run())
    await asyncio.wait_for(moving.wait(), 120)
    await asyncio.sleep(3.0)
    before_stop = await limb_joints()
    started = time.monotonic()
    await run.stop("live test: stop during motion")
    result = await asyncio.wait_for(task, 120)
    stop_s = time.monotonic() - started
    first = await limb_joints()
    await asyncio.sleep(1.0)
    second = await limb_joints()
    drift = float(np.max(np.abs(second - first)))
    moved = float(np.max(np.abs(first - before_stop)))
    print(f"stop took {stop_s:.2f} s; outcome {result['outcome']}: {result.get('reason')}; joint change during the stop {moved:.3f} rad, drift after {drift:.4f} rad")
    assert result["outcome"] == "cancelled"
    assert drift < 0.005
    events = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
    assert not any(event["kind"] == "cell_end" and "finished" in (event.get("stdout") or "") for event in events)
    client = McpClient(ROBOT_CONTROL)
    try:
        await client.run_tool("robot.move_to_ready", {"robot": "alpha", "duration_s": 3.0}, deadline_s=60.0)
    finally:
        await client.aclose()


# --- Gateway operations no other live test covers -------------------------------------


async def test_move_arm_joints(gateway) -> None:
    """A joint-space move of the right arm lands on the asked joints, and a joint
    target beyond a limit is rejected before anything moves."""
    await gateway.move_to_ready(2.0)
    ready = (await gateway.state())["arms"]["right_arm"]["joints"]
    target = list(ready)
    target[0] += 0.15
    target[3] -= 0.15
    answer = await gateway.move_arm_joints("right_arm", target, duration_s=2.0)
    reached = (await gateway.state())["arms"]["right_arm"]["joints"]
    error = float(np.max(np.abs(np.asarray(reached) - np.asarray(target))))
    print(f"asked {np.round(target, 3).tolist()}, reached {np.round(reached, 3).tolist()} (max error {error:.4f} rad); answer {answer}")
    assert error < 0.02
    beyond = list(target)
    beyond[0] = 50.0
    with pytest.raises(Exception) as raised:
        await gateway.move_arm_joints("right_arm", beyond, duration_s=1.0)
    print(f"beyond the limit: {raised.value}")
    assert "limit" in str(raised.value)
    still = (await gateway.state())["arms"]["right_arm"]["joints"]
    assert float(np.max(np.abs(np.asarray(still) - np.asarray(reached)))) < 0.005
    await gateway.move_to_ready(2.0)


async def test_brain_grab_then_drop(gateway) -> None:
    """brain.grab_item, then brain.drop_item: the brain's own flags drive the
    outcome and the hand is empty after the drop."""
    truth = await fresh_scene_a()
    await gateway.move_to_ready(2.0)
    await gateway.execute("brain.forget", {})
    try:
        scan = await gateway.execute("brain.scan_items", {})
    except RobotError as error:
        skip_if_rate_limited(error.message, "brain.scan_items")
        raise
    cubes = [item for item, label in zip(scan["item_ids"], scan["labels"]) if "cube" in label or "block" in label]
    apples = [item for item, label in zip(scan["item_ids"], scan["labels"]) if "apple" in label]
    print(f"scan labels {scan['labels']}")
    item = (apples or cubes)[0]
    try:
        grabbed = await gateway.execute("brain.grab_item", {"item_id": item})
    except RobotError as error:
        skip_if_rate_limited(error.message, "brain.grab_item")
        raise
    held = await gateway.execute("brain.get_state", {})
    print(f"grabbed {grabbed}; brain state {held}")
    assert any(held["holding"])
    dropped = await gateway.execute("brain.drop_item", {"gripper_name": grabbed.get("gripper_name", "")})
    after = await gateway.execute("brain.get_state", {})
    scene = await gateway.get_planning_scene()
    print(f"dropped {dropped}; brain state {after}; attached {[x['id'] for x in scene['attached_objects']]}")
    assert not any(after["holding"])
    positions = await ground_truth()
    name = "apple" if apples else "cube"
    print(f"{name} truth before {truth[name].round(3)}, after {positions[name].round(3)}")
    assert positions[name][2] < truth[name][2] + 0.03  # back down on the table, not in the hand
    await gateway.move_to_ready(2.0)
