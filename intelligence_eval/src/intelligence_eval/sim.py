"""Privileged access to the simulation, for the trusted evaluator only.

The evaluator reaches the simulation's MCP endpoint
(`/simulation/v1/mcp`, 127.0.0.1:8902) to stand worlds up, read ground truth
and inject disruptions. The Brain never gets this endpoint.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from intelligence_brain.mcp import McpClient, McpToolError

from .snapshot import ObjectState, Snapshot

SIM_ENDPOINT = "http://127.0.0.1:8902/simulation/v1/mcp"
CLIENT_INFO = {"name": "intelligence-eval", "version": "0.1.0"}
CATALOGUE_PATTERN = re.compile(r'catalogue:\s*"([0-9a-f]+)"')
# world.apply waits up to 660 s for the robots' brains to start.
APPLY_DEADLINE_S = 900.0
READ_DEADLINE_S = 30.0


class SimError(Exception):
    """A simulation tool that did not do what the evaluator asked."""

    def __init__(self, operation: str, outcome: str, failure_kind: str, message: str):
        super().__init__(f"{operation}: {outcome} ({failure_kind}): {message}")
        self.operation = operation
        self.outcome = outcome
        self.failure_kind = failure_kind
        self.message = message


def sim_seconds(timestamp: str) -> float:
    """Seconds since the epoch of a simulation timestamp such as
    `1970-01-01T02:03:58.660000598Z` (nanosecond digits allowed)."""
    text = timestamp.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    match = re.match(r"^(.*?T\d\d:\d\d:\d\d)(?:\.(\d+))?([+-]\d\d:\d\d)$", text)
    if match is None:
        raise ValueError(f"not an RFC 3339 time: {timestamp!r}")
    whole, fraction, offset = match.groups()
    base = datetime.fromisoformat(whole + offset)
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)
    return base.timestamp() + (float("0." + fraction) if fraction else 0.0)


@dataclass
class SettleResult:
    settled: bool
    # Simulated seconds the evaluator watched.
    waited_s: float
    # Largest motion of any dynamic object over the last window.
    max_motion_m: float
    moving: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Sim:
    """One simulation endpoint, as the evaluator uses it."""

    def __init__(self, endpoint: str = SIM_ENDPOINT, *, client: McpClient | None = None, started_by: str = "intelligence-eval"):
        self.endpoint = endpoint
        self.client = client or McpClient(endpoint, timeout_s=60.0, client_info=CLIENT_INFO)
        self.started_by = started_by
        self._catalogue: str | None = None
        self._ids: dict[str, str] = {}

    async def aclose(self) -> None:
        await self.client.aclose()

    async def __aenter__(self) -> "Sim":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def tool(self, name: str, args: dict | None = None, *, deadline_s: float = READ_DEADLINE_S) -> dict:
        try:
            return await self.client.run_tool(name, args or {}, deadline_s=deadline_s)
        except McpToolError as error:
            raise SimError(name, error.outcome, error.failure_kind, error.message) from error

    # --- Worlds ------------------------------------------------------------------

    async def catalogue(self) -> str:
        """The catalogue release the simulation runs, as a world document names it."""
        if self._catalogue is None:
            answer = await self.tool("world.get", {"start": False, "name": "probe", "revision": 1}, deadline_s=60.0)
            match = CATALOGUE_PATTERN.search(str(answer.get("world", "")))
            if match is None:
                raise SimError("world.get", "failed", "no_catalogue", "the live world names no catalogue")
            self._catalogue = match.group(1)
        return self._catalogue

    async def apply_world(self, world_text: str) -> dict:
        """Apply a world document; returns `apply_id` and the seconds it took."""
        started = time.monotonic()
        answer = await self.tool("world.apply", {"started_by": self.started_by, "world": world_text}, deadline_s=APPLY_DEADLINE_S)
        self._ids = {}
        return {"apply_id": answer.get("apply_id", ""), "elapsed_s": round(time.monotonic() - started, 2)}

    # --- Ground truth --------------------------------------------------------------

    async def list_objects(self) -> tuple[str, list[dict]]:
        answer = await self.tool("scene.get_objects_list", {})
        objects = [item for item in answer.get("objects") or [] if item.get("source") != "riser" and item.get("asset_id")]
        self._ids = {item["name"]: item["object_id"] for item in objects}
        return str(answer.get("timestamp", "")), objects

    async def object_id(self, name: str) -> str:
        if name not in self._ids:
            await self.list_objects()
        if name not in self._ids:
            raise SimError("scene.get_objects_list", "failed", "unknown_object", f"no object named {name}")
        return self._ids[name]

    async def object_state(self, name: str) -> ObjectState:
        answer = await self.tool("scene.get_object", {"object_id": await self.object_id(name)})
        return state_of(answer, physics="dynamic")

    async def snapshot(self) -> Snapshot:
        """Every object's pose and bounds. One `scene.get_object` per object,
        all at once; the snapshot's time is the latest of their timestamps."""
        _, listed = await self.list_objects()
        answers = await asyncio.gather(*(self.tool("scene.get_object", {"object_id": item["object_id"]}) for item in listed))
        objects = {}
        latest = ""
        for item, answer in zip(listed, answers):
            objects[item["name"]] = state_of(answer, physics=str(item.get("physics", "")))
            latest = max(latest, str(answer.get("timestamp", "")))
        return Snapshot(sim_time=latest, objects=objects)

    async def robot_pose(self, robot: str = "alpha") -> tuple[list[float], list[float]]:
        answer = await self.tool("scene.get_robots_list", {})
        for entry in answer.get("robots") or []:
            if entry.get("robot") == robot:
                return list(entry["position"]), list(entry["orientation"])
        raise SimError("scene.get_robots_list", "failed", "unknown_robot", f"the simulation lists no robot {robot}")

    # --- Clock -----------------------------------------------------------------------

    async def set_paused(self, paused: bool) -> dict:
        return await self.tool("clock.set_paused", {"paused": paused})

    async def now(self) -> float:
        answer = await self.tool("clock.get_clock", {})
        if answer.get("paused"):
            raise SimError("clock.get_clock", "failed", "paused", "the simulation is paused")
        return sim_seconds(str(answer["now"]))

    async def wait_sim(self, seconds: float, *, poll_s: float = 0.1, wall_limit_s: float | None = None) -> float:
        """Wait until the simulated clock advanced `seconds`; returns the
        simulated seconds that passed. Bounded in wall time."""
        start = await self.now()
        limit = wall_limit_s if wall_limit_s is not None else 5.0 * seconds + 10.0
        started = time.monotonic()
        current = start
        while current - start < seconds:
            if time.monotonic() - started > limit:
                raise SimError("clock.get_clock", "failed", "clock_stalled", f"the clock advanced {current - start:.2f} s in {limit:.0f} s of wall time")
            await asyncio.sleep(poll_s)
            current = await self.now()
        return current - start

    async def settle(self, *, still_m: float = 0.002, window_s: float = 1.0, max_wait_s: float = 15.0, poll_s: float = 0.2) -> SettleResult:
        """Wait until no dynamic object moved more than `still_m` over the last
        `window_s` simulated seconds, at most `max_wait_s` simulated seconds."""
        history: list[tuple[float, dict[str, tuple[float, float, float]]]] = []
        started = time.monotonic()
        first: float | None = None
        motion = math.inf
        moving: list[str] = []
        while True:
            timestamp, objects = await self.list_objects()
            now = sim_seconds(timestamp)
            positions = {item["name"]: tuple(item["position"]) for item in objects if item.get("physics") == "dynamic"}
            history.append((now, positions))
            first = now if first is None else first
            window = [entry for entry in history if entry[0] >= now - window_s]
            if now - first >= window_s and len(window) >= 2:
                motion, moving = _largest_motion(window, still_m)
                if motion < still_m:
                    return SettleResult(True, round(now - first, 3), round(motion, 5), [])
            if now - first >= max_wait_s or time.monotonic() - started > 3.0 * max_wait_s + 10.0:
                return SettleResult(False, round(now - first, 3), round(motion if math.isfinite(motion) else -1.0, 5), moving)
            history = [entry for entry in history if entry[0] >= now - window_s - 0.5]
            await asyncio.sleep(poll_s)

    # --- Edits -------------------------------------------------------------------------

    async def move_object(self, name: str, position: list[float], orientation: list[float] | None = None) -> None:
        target: dict = {"position": [float(value) for value in position]}
        if orientation is not None:
            target["orientation"] = [float(value) for value in orientation]
        await self.tool("scene.move_object", {"object_id": await self.object_id(name), "target": target})


def _largest_motion(window: list[tuple[float, dict]], still_m: float) -> tuple[float, list[str]]:
    """The largest distance any object moved between the window's snapshots."""
    names = set(window[0][1])
    for _, positions in window[1:]:
        names &= set(positions)
    largest = 0.0
    moving = []
    for name in sorted(names):
        points = [positions[name] for _, positions in window]
        reach = max(math.dist(a, b) for a in points for b in points)
        largest = max(largest, reach)
        if reach >= still_m:
            moving.append(name)
    return largest, moving


def state_of(answer: dict, *, physics: str) -> ObjectState:
    """An ObjectState from a `scene.get_object` answer."""
    bounds = answer.get("bounds") or {}
    return ObjectState(
        name=str(answer.get("name", "")),
        object_id=str(answer.get("object_id", "")),
        asset_id=str(answer.get("asset_id", "")),
        physics=physics,
        position=tuple(float(value) for value in answer["position"]),  # type: ignore[arg-type]
        orientation=tuple(float(value) for value in answer.get("orientation") or (0.0, 0.0, 0.0, 1.0)),  # type: ignore[arg-type]
        bounds_min=tuple(float(value) for value in bounds["min"]) if bounds.get("min") else None,  # type: ignore[arg-type]
        bounds_max=tuple(float(value) for value in bounds["max"]) if bounds.get("max") else None,  # type: ignore[arg-type]
    )
