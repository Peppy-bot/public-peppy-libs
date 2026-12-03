"""The robot lease of a task, live, through the stack's `brain_lease` node
(127.0.0.1:8911, deployed by the `simulation_mcp` launcher): a task takes
alpha's lease before its first motion, holds it (open, so its own MCP moves
go through) while it runs and releases it at its end; while another holder
has the lease, a task ends refused before any motion and names the holder.

Run under the shared simulation lock:
`flock /tmp/claude-1000/s/640017825447/scratchpad/sim.lock uv run pytest -m live tests/live/test_lease_live.py -v -s`.
"""

from __future__ import annotations

import asyncio
import json
import os

import httpx
import pytest
from conftest import ROBOT_CONTROL
from test_brainlib_live import Scripted

from intelligence_brain.cli import load_env_files
from intelligence_brain.model import make_model
from intelligence_brain.runner import TaskOptions, TaskRun, TaskSpec

pytestmark = pytest.mark.live

LEASE_URL = os.environ.get("BRAIN_LEASE_URL", "http://127.0.0.1:8911")
ROBOT = "alpha"
OTHER_HOLDER = "live test: another lease holder"


def lease_status() -> dict:
    return httpx.get(f"{LEASE_URL}/status", timeout=5.0).json()


def post(path: str, body: dict) -> httpx.Response:
    return httpx.post(f"{LEASE_URL}{path}", json=body, timeout=10.0)


def require_idle_lease_node() -> None:
    try:
        health = httpx.get(f"{LEASE_URL}/health", timeout=5.0).json()
    except httpx.HTTPError as error:
        pytest.skip(f"no brain_lease node at {LEASE_URL}: {error}")
    if not health.get("ok"):
        pytest.skip(f"the brain_lease node is not ready: {health}")
    status = lease_status()
    if status.get("held") or any(lease.get("robot") == ROBOT for lease in status["fleet"].get("leases", [])) or status["fleet"].get("halted"):
        pytest.skip(f"{ROBOT} is leased or the fleet is halted; the test would affect another client: {status['fleet']}")


def leased_run(tmp_path, cells: list[str]) -> TaskRun:
    load_env_files()
    director = Scripted(cells)
    options = TaskOptions(final_capture=False, max_wall_s=300, cell_timeout_s=120)

    def factory(provider: str, name: str, effort: str):
        return director if name == options.model else make_model(provider, name, effort)

    return TaskRun(
        TaskSpec(task="live lease test", options=options, origin="live-test"),
        runs_root=tmp_path,
        robot_endpoint=ROBOT_CONTROL,
        model_factory=factory,
        lease_url=LEASE_URL,
    )


def events_of(run: TaskRun) -> list[dict]:
    return [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines()]


async def test_a_task_holds_the_lease_while_it_runs(tmp_path) -> None:
    require_idle_lease_node()
    # The task's finish needs an observation after the last motion.
    run = leased_run(tmp_path, ["robot.move_to_ready()\nimport time\ntime.sleep(4.0)\nskills.observe(show_picture=False)\nprint('moved, waited and observed')"])
    seen: list[dict] = []

    async def watch() -> None:
        while True:
            held = (await asyncio.to_thread(lease_status)).get("held", {}).get(ROBOT)
            if held:
                seen.append(held)
            await asyncio.sleep(0.5)

    watcher = asyncio.create_task(watch())
    try:
        result = await run.run()
    finally:
        watcher.cancel()
    print(json.dumps({"outcome": result["outcome"], "lease": result.get("lease"), "seen": seen[:1]}, default=str))
    assert result["outcome"] == "success", result.get("reason")
    name = f"intelligence brain task {run.task_id}"
    assert seen and all(item["name"] == name and item["open"] for item in seen)
    events = events_of(run)
    kinds = [event["kind"] for event in events]
    assert kinds.index("lease_acquired") < kinds.index("cell_start") < kinds.index("lease_released")
    moves = [event for event in events if event["kind"] == "op" and event["op"] == "robot.move_to_ready"]
    assert moves and all("failure_kind" not in event for event in moves)
    assert result["lease"]["acquired"] is True and result["lease"]["released"] is True
    after = lease_status()
    assert ROBOT not in after.get("held", {}) and not any(lease.get("robot") == ROBOT for lease in after["fleet"].get("leases", []))


async def test_a_task_is_refused_while_another_holder_has_the_lease(tmp_path) -> None:
    require_idle_lease_node()
    taken = await asyncio.to_thread(post, "/hold", {"robot": ROBOT, "name": OTHER_HOLDER, "ttl_s": 60})
    assert taken.status_code == 200, taken.text
    try:
        run = leased_run(tmp_path, ["robot.move_to_ready()\nprint('must not run')"])
        result = await run.run()
    finally:
        released = await asyncio.to_thread(post, "/release", {"robot": ROBOT, "name": OTHER_HOLDER})
    print(json.dumps({"outcome": result["outcome"], "reason": result.get("reason"), "lease": result.get("lease")}, default=str))
    assert released.status_code == 200, released.text
    assert result["outcome"] == "refused"
    assert OTHER_HOLDER in result["reason"]
    events = events_of(run)
    kinds = [event["kind"] for event in events]
    assert "lease_refused" in kinds and "lease_acquired" not in kinds and "cell_start" not in kinds
    ops = [event["op"] for event in events if event["kind"] == "op"]
    assert "robot.info" in ops and not [op for op in ops if op.startswith("robot.move")], ops
    assert result["lease"]["refusal"]["kind"] == "held_by_another_task"
    assert ROBOT not in lease_status().get("held", {})
