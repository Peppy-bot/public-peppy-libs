"""In-process fakes of the simulation and the robot's task director on the robots' endpoint."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import httpx

from intelligence_eval.assets import asset_by_id
from intelligence_eval.geometry import yaw_quaternion
from intelligence_eval.snapshot import ObjectState, Snapshot
from intelligence_eval.sim import SimError
from intelligence_eval.task_client import TaskClient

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


def cell_ends(*operations: dict, ok: bool = True, error: str | None = None) -> dict:
    """A `cell_ends` feedback message whose cell ran `operations`."""
    cell = {"cell_id": 1, "label": "director", "ok": ok, "error": error, "operations": list(operations)}
    return {"event": "cell_ends", "activity": "", "details": json.dumps(cell)}


class FakeDirector:
    """The robot's task director on the robots' endpoint, over
    httpx.MockTransport.

    `task_director.run` answers on a stream: the progress of `task_starts`
    and of `events` (feedback messages without their task id), then it waits
    for `release` (set by a test, or by `task_director.abort`), gives
    `task_ends` with the result record and answers: the result message for
    the outcome success, a cancelled one after an abort, or the tool error
    of a failed goal: with `failure` that failure kind, else the verdict's
    kind (`task_failed` for the outcome failed). `on_start` runs when a task
    starts (a test uses it to act on the fake world as the robot would)."""

    TASK = "t-1"

    def __init__(self, outcome: str = "success", events: list[dict] | None = None, on_start=None, hold: bool = False, failure: str | None = None, after_stop: bool | None = None):
        self.outcome = outcome
        self.after_stop = after_stop
        self.events = events or []
        self.on_start = on_start
        self.failure = failure
        self.release = asyncio.Event()
        if not hold:
            self.release.set()
        self.started: list[dict] = []
        self.aborts: list[dict] = []
        self.state_reads = 0
        # How many reads of task_director.get_state name the task as running
        # before an abort.
        self.running_reads = 0

    def result(self) -> dict:
        outcome = "cancelled" if self.aborts else self.outcome
        return {
            "task_id": self.TASK,
            "outcome": outcome,
            "reason": "done" if not self.aborts else "stopped: " + self.aborts[0]["reason"],
            "summary": "s",
            "wall_s": 12.5,
            "time_to_first_motion_s": 3.0,
            "model": {"calls": 2, "director_model": "fake-model", "director_usage": {"input_tokens": 10}, "vlm_usage": {}, "cost_usd": 0.01},
            "gateway": {"robot_actions": 3, "failures": {}},
            **({} if self.after_stop is None else {"after_stop": self.after_stop}),
        }

    def answer(self) -> dict:
        result = self.result()
        kind = self.failure or ("task_stopped" if self.aborts else None) or (None if result["outcome"] == "success" else f"task_{result['outcome']}")
        if kind is not None:
            failure = {"outcome": "failed", "failure_kind": kind, "message": f"{kind}: s; {result['reason']}"}
            return {"resultType": "complete", "content": [{"type": "text", "text": failure["message"]}], "structuredContent": failure, "isError": True}
        message = {"task": self.TASK, "outcome": result["outcome"], "summary": result["summary"], "result": json.dumps(result)}
        return {"resultType": "complete", "content": [{"type": "text", "text": json.dumps(message)}], "structuredContent": message, "isError": False}

    async def _run(self, request_id: int, token: str):
        def progress(feedback: dict) -> bytes:
            note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": token, "progress": 1, "message": json.dumps({"task": self.TASK, **feedback})}}
            return ("event: message\ndata: " + json.dumps(note) + "\n\n").encode()

        yield progress({"event": "task_starts", "activity": "", "details": "{}"})
        for event in self.events:
            yield progress(event)
        await self.release.wait()
        yield progress({"event": "task_ends", "activity": "", "details": json.dumps(self.result())})
        yield ("event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "id": request_id, "result": self.answer()}) + "\n\n").encode()

    def tool(self, name: str, args: dict) -> dict:
        if name == "task_director.abort":
            self.aborts.append(args)
            self.release.set()
            return {"success": True, "message": "", "aborted_task": self.TASK}
        if name == "task_director.get_state":
            self.state_reads += 1
            if self.running_reads > 0 and not self.aborts:
                self.running_reads -= 1
                return {"current_task": self.TASK, "instruction": "t", "elapsed_s": 1.0, "model_provider": "anthropic"}
            return {"current_task": "", "instruction": "", "elapsed_s": 0.0, "model_provider": "anthropic"}
        raise AssertionError(f"no tool {name}")

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        params = body["params"]
        assert body["method"] == "tools/call"
        name, args = params["name"], params["arguments"]
        assert args.get("robot"), f"{name} without robot"
        if name == "task_director.run":
            self.started.append(args)
            if self.on_start is not None:
                self.on_start(args)
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=self._run(body["id"], params["_meta"]["progressToken"]))
        result = self.tool(name, args)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"resultType": "complete", "content": [], "structuredContent": result, "isError": False}})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def client(self) -> TaskClient:
        return TaskClient(ENDPOINT, transport=self.transport())


ENDPOINT = "http://robots/robot_control/v1/mcp"
