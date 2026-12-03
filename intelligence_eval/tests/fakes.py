"""In-process fakes of the simulation and the Brain's task service."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx

from intelligence_eval.assets import asset_by_id
from intelligence_eval.geometry import yaw_quaternion
from intelligence_eval.snapshot import ObjectState, Snapshot
from intelligence_eval.sim import SimError

from helpers import TOP, table


class FakeSim:
    """A world that stands exactly as its document says and changes only
    when a test (or the evaluator) moves an object."""

    def __init__(self, *, refuse_applies: int = 0):
        self.objects: dict[str, ObjectState] = {}
        self.applied: list[str] = []
        self.moves: list[tuple[str, list[float], list[float] | None]] = []
        self.refuse_applies = refuse_applies
        self.clock = 100.0
        self.on_poll = None

    async def catalogue(self) -> str:
        return "cafe"

    async def apply_world(self, text: str) -> dict:
        self.applied.append(text)
        if self.refuse_applies:
            self.refuse_applies -= 1
            raise SimError("world.apply", "failed", "world_refused", "robot alpha would sink into the table")
        document = json.loads(text)
        self.objects = {"table": table()}
        for name, entry in document["objects"].items():
            if name == "table":
                continue
            spec = asset_by_id(entry["asset"])
            x, y, _ = entry["pose"]["position"]
            sx, sy, sz = spec.size
            self.objects[name] = ObjectState(
                name, f"obj_{name}", spec.asset_id, "dynamic", (x, y, TOP + spec.origin_z), tuple(yaw_quaternion(entry["pose"]["yaw"])), (x - sx / 2, y - sy / 2, TOP), (x + sx / 2, y + sy / 2, TOP + sz)
            )
        return {"apply_id": f"apply_{len(self.applied)}", "elapsed_s": 0.0}

    async def settle(self, **_):
        from intelligence_eval.sim import SettleResult

        return SettleResult(True, 1.0, 0.0, [])

    async def snapshot(self) -> Snapshot:
        self.clock += 0.1
        return Snapshot(sim_time=str(self.clock), objects=dict(self.objects))

    async def wait_sim(self, seconds: float, **_) -> float:
        self.clock += seconds
        return seconds

    async def now(self) -> float:
        return self.clock

    async def set_paused(self, paused: bool) -> dict:
        self.paused = paused
        return {"paused": paused}

    async def robot_pose(self, robot: str = "alpha"):
        raise SimError("scene.get_robots_list", "failed", "offline", "no robot in the fake")

    async def object_state(self, name: str) -> ObjectState:
        if self.on_poll is not None:
            self.on_poll(self, name)
        return self.objects[name]

    async def move_object(self, name: str, position: list[float], orientation: list[float] | None = None) -> None:
        self.moves.append((name, position, orientation))
        self.place(name, position[0], position[1], position[2] - self.objects[name].position[2] + self.objects[name].bottom_z)

    def place(self, name: str, x: float, y: float, bottom: float) -> None:
        """Move an object so its bounds centre is at (x, y) and its bottom at `bottom`."""
        state = self.objects[name]
        cx, cy = state.centre_xy
        dx, dy, dz = x - cx, y - cy, bottom - state.bottom_z
        self.objects[name] = replace(
            state,
            position=(state.position[0] + dx, state.position[1] + dy, state.position[2] + dz),
            bounds_min=(state.bounds_min[0] + dx, state.bounds_min[1] + dy, state.bounds_min[2] + dz),
            bounds_max=(state.bounds_max[0] + dx, state.bounds_max[1] + dy, state.bounds_max[2] + dz),
        )


class FakeRobot:
    """A robot endpoint the evaluator cannot read (chest pictures are skipped)."""

    async def read_resource(self, name: str):
        raise ConnectionError("no robot in the fake")

    async def run_tool(self, *args, **kwargs):
        raise ConnectionError("no robot in the fake")


def sse(events: list[dict]) -> bytes:
    return "".join(f"event: {event['kind']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


class FakeBrain:
    """The Brain's task service over httpx.MockTransport.

    `on_start` runs when a task starts (a test uses it to act on the fake
    world as the robot would). The event stream sends `events`, then waits
    for `release` (set by a test, or by a stop) and sends `task_end`."""

    def __init__(self, outcome: str = "success", events: list[dict] | None = None, on_start=None, hold: bool = False):
        self.outcome = outcome
        self.events = events or []
        self.on_start = on_start
        self.release = asyncio.Event()
        if not hold:
            self.release.set()
        self.started: list[dict] = []
        self.stops: list[dict] = []

    def result(self) -> dict:
        outcome = "cancelled" if self.stops else self.outcome
        return {
            "task_id": "task-1",
            "outcome": outcome,
            "reason": "done" if not self.stops else "stopped: " + self.stops[0]["reason"],
            "summary": "s",
            "wall_s": 12.5,
            "time_to_first_motion_s": 3.0,
            "model": {"calls": 2, "director_model": "fake-model", "director_usage": {"input_tokens": 10}, "vlm_usage": {}, "cost_usd": 0.01},
            "gateway": {"robot_actions": 3, "failures": {}},
        }

    async def _stream(self):
        yield sse(self.events)
        await self.release.wait()
        yield sse([{"kind": "task_end", "outcome": self.result()["outcome"]}])

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/health":
            return httpx.Response(200, json={"ok": True, "running": {}})
        if path == "/v1/tasks" and request.method == "POST":
            body = json.loads(request.content)
            self.started.append(body)
            if self.on_start is not None:
                self.on_start(body)
            return httpx.Response(202, json={"task_id": "task-1", "status": "running"})
        if path == "/v1/tasks/task-1/events":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=self._stream())
        if path == "/v1/tasks/task-1/stop":
            self.stops.append(json.loads(request.content))
            self.release.set()
            return httpx.Response(200, json={"task_id": "task-1", "status": "running", "stopped": True})
        if path == "/v1/tasks/task-1":
            return httpx.Response(200, json={"task_id": "task-1", "status": "finished", "result": self.result()})
        return httpx.Response(404, json={"error": "no such route"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
