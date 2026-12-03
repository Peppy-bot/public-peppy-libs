"""Live tests against the running stack: robot_control on 127.0.0.1:8900.

Run with `uv run pytest -m live tests/live`. Other clients share the Waldo
simulation, so take the shared lock around the run:
`flock /tmp/claude-1000/s/640017825447/scratchpad/sim.lock uv run pytest -m live tests/live`.
Before the first test the
session applies the recorded world `tests/fixtures/scene_a/world.json5`
through the simulation endpoint. That endpoint is privileged: only this
test helper uses it, never the gateway or the Brain.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path

import httpx
import pytest

from intelligence_brain.events import EventLog
from intelligence_brain.gateway import GatewayLimits, RobotGateway
from intelligence_brain.mcp import McpClient

ROBOT_CONTROL = os.environ.get("PEPPY_ROBOT_CONTROL_MCP", "http://127.0.0.1:8900/robot_control/v1/mcp")
SIMULATION = os.environ.get("PEPPY_SIMULATION_MCP", "http://127.0.0.1:8902/simulation/v1/mcp")
ROBOT = os.environ.get("PEPPY_ROBOT", "alpha")
WORLD = Path(__file__).resolve().parents[1] / "fixtures" / "scene_a" / "world.json5"
CATALOGUE = re.compile(r'catalogue:\s*"([0-9a-f]+)"')

_timings: list[tuple[str, str, float]] = []


def pytest_collection_modifyitems(config, items):
    here = Path(__file__).resolve().parent
    for item in items:
        if here in Path(str(item.fspath)).resolve().parents:
            item.add_marker(pytest.mark.live)


def pytest_runtest_logreport(report):
    if report.when == "call" and Path(report.fspath).parent.name == "live":
        _timings.append((report.nodeid.split("::")[-1], report.outcome, report.duration))


def pytest_terminal_summary(terminalreporter):
    if not _timings:
        return
    terminalreporter.section("live test timings")
    for name, outcome, duration in _timings:
        terminalreporter.write_line(f"{duration:7.2f} s  {outcome:7s}  {name}")


def _reachable(endpoint: str) -> bool:
    try:
        httpx.post(endpoint, content=b"{}", timeout=2.0)
        return True
    except httpx.HTTPError:
        return False


async def _apply_world() -> dict:
    simulation = McpClient(SIMULATION, timeout_s=60.0, max_poll_interval_s=0.5)
    try:
        probe = await simulation.run_tool("world.get", {"start": False, "name": "probe", "revision": 1})
        match = CATALOGUE.search(probe.get("world", ""))
        if match is None:
            raise RuntimeError("world.get named no catalogue release")
        world = WORLD.read_text().replace('"CATALOGUE"', f'"{match.group(1)}"')
        started = time.monotonic()
        applied = await simulation.run_tool("world.apply", {"started_by": "intelligence-tests", "world": world}, deadline_s=300.0)
        applied["_apply_s"] = round(time.monotonic() - started, 2)
    finally:
        await simulation.aclose()
    robot_control = McpClient(ROBOT_CONTROL)
    try:
        # The world changed while the robot's brain did not look.
        await robot_control.run_tool("brain.forget", {"robot": ROBOT})
    finally:
        await robot_control.aclose()
    return applied


@pytest.fixture(scope="session")
def live_world() -> dict:
    """The recorded scene A, applied once per session."""
    if not _reachable(ROBOT_CONTROL):
        pytest.skip(f"robot_control endpoint {ROBOT_CONTROL} is not reachable")
    if not _reachable(SIMULATION):
        pytest.skip(f"simulation endpoint {SIMULATION} is not reachable")
    applied = asyncio.run(_apply_world())
    print(f"\nworld applied in {applied['_apply_s']} s")
    yield applied
    asyncio.run(_ready())


async def _ready() -> None:
    client = McpClient(ROBOT_CONTROL)
    try:
        await client.run_tool("robot.move_to_ready", {"robot": ROBOT, "duration_s": 3.0}, deadline_s=60.0)
    finally:
        await client.aclose()


@pytest.fixture
async def gateway(live_world, tmp_path):
    """A fresh gateway for alpha with its run record in the test's tmp dir."""
    client = McpClient(ROBOT_CONTROL, timeout_s=30.0)
    events = EventLog(tmp_path / "events.jsonl", task_id="live")
    robot_gateway = RobotGateway(client, ROBOT, events, GatewayLimits(operation_deadline_s=90.0))
    try:
        yield robot_gateway
    finally:
        events.close()
        await client.aclose()


@pytest.fixture
async def raw_mcp(live_world):
    """A plain robot_control client for read-only checks the gateway does not offer."""
    client = McpClient(ROBOT_CONTROL, client_info={"name": "intelligence-tests-observer", "version": "0"})
    try:
        yield client
    finally:
        await client.aclose()
