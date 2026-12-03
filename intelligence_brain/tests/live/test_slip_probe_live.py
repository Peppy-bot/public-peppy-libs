"""Live probe of how a held apple leaves the right gripper: a scripted cell
picks the apple of scene A, holds it still, carries it with one long planned
move and holds it again, while this test (never the cell) reads the apple's
pose from the simulation about twice a second. The gripper openings and the
grasp-point poses come from the cell's `robot.state()` calls in the run's
event log, so the two series line up on the wall clock.

Each variant changes one thing: the grasp height (the grasp point's height
above the apple's observed bottom), the grip effort after the close, or the
hold times. It is a diagnostic, about 90 s per variant, so it runs only with
SLIP_PROBE=1; run one variant or a few under the shared simulation lock:
`SLIP_PROBE=1 flock /tmp/claude-1000/s/640017825447/scratchpad/sim.lock uv run pytest -m live tests/live/test_slip_probe_live.py -k "default or tcp36" -s`.
A JSON record of each variant goes to `$SLIP_LOG_DIR` (default the workspace
logs directory).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from conftest import SIMULATION
from test_brainlib_live import BASE_IN_WORLD, cell_results, fresh_scene_a, scripted_run

from intelligence_brain.mcp import McpClient

pytestmark = [pytest.mark.live, pytest.mark.skipif(os.environ.get("SLIP_PROBE") != "1", reason="a diagnostic probe: set SLIP_PROBE=1 to run it")]

LOG_DIR = Path(os.environ.get("SLIP_LOG_DIR", str(Path.home() / "workspace/peppy/intelligence-workspace/logs")))
# The apple asset's centre of mass in its own frame (its origin is under it).
APPLE_COM = np.array([0.00054016, 0.00055628, 0.040290988])
# The release approach above the plate that the right arm reaches (run 8).
PLATE_APPROACH = (0.316, 0.082, 0.475)

VARIANTS = {
    # The skills' own grasp height. Until 2026-12-03 that was 45 % of the
    # height under the top (tcp44 for this apple; logs/slip_probe_1.log),
    # since then 8 mm under the middle (tcp32).
    "default": {"tcp_above": None, "effort": 0.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    # The grasp point this far (m) above the observed bottom.
    "tcp44": {"tcp_above": 0.044, "effort": 0.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    "tcp40": {"tcp_above": 0.040, "effort": 0.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    "tcp36": {"tcp_above": 0.036, "effort": 0.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    "tcp32": {"tcp_above": 0.032, "effort": 0.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    "tcp28": {"tcp_above": 0.028, "effort": 0.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    # The old grasp, 2.5 cm under the observed top.
    "old25": {"tcp_above": "top-0.025", "effort": 0.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    # The default grasp, then the grip capped (the finger actuator's own unit, N m).
    "effort3": {"tcp_above": None, "effort": 3.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
    "effort1": {"tcp_above": None, "effort": 1.0, "hold_s": 40.0, "move": True, "hold_after_s": 10.0},
}

CELL = """\
import json, math, time
o = skills.observe(caption='slip probe')
apple = min(o.scene.instances, key=lambda i: math.hypot(float(i.center[0]) - {ax!r}, float(i.center[1]) - {ay!r}))
top, bottom = float(apple.top_z), float(apple.bottom_z)
tcp_above = {tcp_above!r}
if tcp_above is not None:
    # This variant's grasp height in place of the skills' rule.
    grasp_z = top - float(tcp_above.split("-")[1]) if isinstance(tcp_above, str) else bottom + tcp_above
    skills._grasp_heights = lambda numbers, depth: (grasp_z, grasp_z)
picked = skills.pick(apple, arm="right_arm")
if {effort!r} > 0:
    robot.move_gripper("right_gripper", 0.0, max_effort={effort!r})
progress("hold start")
t0 = time.time()
while time.time() - t0 < {hold_s!r}:
    robot.state()
    time.sleep(1.0)
progress("hold end")
moved = None
if {move!r}:
    held = skills._held["right_gripper"]
    notes = []
    try:
        moved = skills._move_planned("right_arm", list({approach!r}), list(geometry.gripper_down_quaternion(skills._heading_of(held.orientation))), free_axis="z", held=held, notes=notes)
        moved = {{"ok": True, "notes": notes}}
    except Exception as error:
        moved = {{"ok": False, "error": str(error)[:300], "notes": notes}}
    progress("move end")
    t1 = time.time()
    while time.time() - t1 < {hold_after_s!r}:
        robot.state()
        time.sleep(1.0)
progress("release")
robot.move_gripper("right_gripper", 1.0)
skills.clear_planning_scene()
robot.move_to_ready()
print("RESULT " + json.dumps({{"observed": [round(top, 4), round(bottom, 4), round(float(apple.size_minor), 4)],
    "picked": {{k: picked[k] for k in ("grasp_point", "opening_closed", "opening_lifted", "yaw")}}, "attempts": picked["attempts"][-3:], "moved": moved}}))
"""


def _epoch(stamp: str) -> float:
    return datetime.fromisoformat(stamp).timestamp()


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


async def _poll_apple(samples: list[dict], stop: asyncio.Event, period_s: float = 0.5) -> None:
    """Ground truth (test-only): the apple's pose about every `period_s`."""
    simulation = McpClient(SIMULATION)
    try:
        while not stop.is_set():
            try:
                listing = await simulation.run_tool("scene.get_objects_list", {})
            except Exception as error:  # a slow answer must not end the probe
                samples.append({"t": time.time(), "error": str(error)[:120]})
            else:
                for item in listing["objects"]:
                    if item["name"] == "apple":
                        rotation = _quat_matrix(item["orientation"])
                        com = np.asarray(item["position"], dtype=float) + rotation @ APPLE_COM - np.asarray(BASE_IN_WORLD)
                        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rotation[2, 2])))))
                        samples.append({"t": time.time(), "sim_ts": listing.get("timestamp"), "com": com.round(5).tolist(), "tilt_deg": round(tilt, 2)})
            try:
                await asyncio.wait_for(stop.wait(), period_s)
            except TimeoutError:
                pass
    finally:
        await simulation.aclose()


def _timeline(events: list[dict], apple: list[dict]) -> list[dict]:
    """The cell's robot.state answers, each with the apple's pose read nearest in time."""
    rows = []
    poses = [sample for sample in apple if "com" in sample]
    times = np.array([sample["t"] for sample in poses]) if poses else np.array([])
    for event in events:
        if event["kind"] == "progress":
            rows.append({"t": _epoch(event["ts"]), "mark": event.get("message")})
        elif event["kind"] == "op" and event.get("op") != "robot.state" and str(event.get("op", "")).startswith("robot.move"):
            rows.append({"t": _epoch(event["ts"]), "mark": f"{event['op']} done in {event.get('elapsed_s')} s ({event.get('outcome')})"})
        elif event["kind"] == "op" and event.get("op") == "robot.state" and event.get("outcome") == "ok":
            result = event["result"]
            tcp = result["arms"]["right_arm"]["position"]
            row = {"t": _epoch(event["ts"]), "opening": float(result["grippers"]["right_gripper"]), "tcp": [float(v) for v in tcp]}
            if len(times):
                nearest = poses[int(np.argmin(np.abs(times - row["t"])))]
                row["com"] = nearest["com"]
                row["tilt_deg"] = nearest["tilt_deg"]
                row["com_minus_tcp"] = [round(float(a) - float(b), 4) for a, b in zip(nearest["com"], tcp)]
                row["pose_age_s"] = round(nearest["t"] - row["t"], 2)
            rows.append(row)
    return sorted(rows, key=lambda row: row["t"])


@pytest.mark.parametrize("name", list(VARIANTS))
async def test_slip_probe(tmp_path, name) -> None:
    variant = VARIANTS[name]
    truth = await fresh_scene_a()
    apple0 = truth["apple"]
    cell = CELL.format(ax=float(apple0[0]), ay=float(apple0[1]), approach=PLATE_APPROACH, **variant)
    run = scripted_run(tmp_path, [cell], task=f"slip probe {name}")
    samples: list[dict] = []
    stop = asyncio.Event()
    poller = asyncio.create_task(_poll_apple(samples, stop))
    started = time.time()
    try:
        await run.run()
    finally:
        stop.set()
        await poller
    events = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
    (end,) = cell_results(run)
    result = None
    for line in (end.get("stdout") or "").splitlines():
        if line.startswith("RESULT "):
            result = json.loads(line[len("RESULT ") :])
    rows = _timeline(events, samples)
    close = next((event for event in events if event["kind"] == "op" and event.get("op") == "robot.move_gripper" and event["args"].get("opening") == 0.0), None)
    t_close = _epoch(close["ts"]) if close else started
    table_z = float(np.median([sample["com"][2] for sample in samples[:4] if "com" in sample])) if samples else float("nan")
    release = next((event for event in events if event["kind"] == "progress" and event.get("message") == "release"), None)
    t_release = _epoch(release["ts"]) if release else math.inf
    dropped_at = next(
        (sample["t"] - t_close for sample in samples if "com" in sample and t_close + 8.0 < sample["t"] < t_release and sample["com"][2] < table_z + 0.02), None
    )
    record = {"variant": name, "spec": variant, "cell_ok": end["ok"], "error": end.get("error"), "result": result, "t_close": t_close,
              "apple_rest_com_z": table_z, "dropped_after_close_s": dropped_at, "rows": rows, "run_dir": str(run.run_dir)}
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"slip_probe_{name}_{int(started)}.json").write_text(json.dumps(record, default=str))
    print(f"\n=== {name} {variant}: cell ok {end['ok']}; result {json.dumps(result, default=str)[:600]}")
    if not end["ok"]:
        print(f"error: {str(end.get('error'))[:600]}")
    print(f"apple resting com z {table_z:.4f}; dropped {'never' if dropped_at is None else f'{dropped_at:.1f} s after the close'}")
    print("   t_s  opening  tcp_z   com_z  com-tcp(x,y,z mm)   tilt")
    for row in rows:
        if row["t"] < t_close - 1.0:
            continue
        if "mark" in row:
            print(f"{row['t'] - t_close:6.1f}  -- {row['mark']}")
        elif "com" in row:
            d = row["com_minus_tcp"]
            print(f"{row['t'] - t_close:6.1f}  {row['opening']:.4f}  {row['tcp'][2]:.4f}  {row['com'][2]:.4f}  ({1000 * d[0]:5.1f},{1000 * d[1]:5.1f},{1000 * d[2]:6.1f})  {row['tilt_deg']:5.1f}")
