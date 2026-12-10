"""Offline tests of the async MCP client against a fake endpoint on
httpx.MockTransport: framing, task following, cancel, error mapping."""

from __future__ import annotations

import base64
import json
import threading
from typing import Any, Callable

import httpx
import pytest

from brainlib.errors import CANCELLED, FAILED, REFUSED, UNAVAILABLE
from intelligence_eval.mcp import (
    PROTOCOL_VERSION,
    McpClient,
    McpProtocolError,
    McpTaskLost,
    McpToolError,
    McpTransportError,
    header_value,
)

ENDPOINT = "http://fake.local/robot_control/v1/mcp"


class FakeEndpoint:
    """A scripted robot_control endpoint.

    `tools[name]` is a callable(args) answering a direct result dict, or a
    `Task` script. `resources[name]` is a callable() answering (metadata,
    bytes | None). Every request is recorded in `requests`.
    """

    def __init__(self, *, sse: bool = True):
        self.sse = sse
        self.tools: dict[str, Callable[[dict], Any]] = {}
        self.resources: dict[str, Callable[[], tuple[dict, bytes | None]]] = {}
        self.requests: list[dict] = []
        self.tasks: dict[str, "Task"] = {}
        self.fail_tasks_get = 0
        self.lock = threading.Lock()
        self._next = 0

    def methods(self, method: str) -> list[dict]:
        return [request for request in self.requests if request["method"] == method]

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        record = {"method": body["method"], "params": body.get("params", {}), "headers": dict(request.headers)}
        with self.lock:
            self.requests.append(record)
        method = body["method"]
        params = body.get("params", {})
        try:
            result = self.dispatch(method, params)
        except _RpcError as error:
            return self.answer(body["id"], error={"code": error.code, "message": error.message, **({"data": error.data} if error.data else {})})
        except _Drop as drop:
            raise httpx.ReadError(str(drop), request=request)
        return self.answer(body["id"], result=result)

    def answer(self, request_id: int, **message: Any) -> httpx.Response:
        payload = {"jsonrpc": "2.0", "id": request_id, **message}
        if not self.sse:
            return httpx.Response(200, json=payload)
        text = ": keepalive\n\n" + "event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "method": "notifications/progress"}) + "\n\n"
        text += "event: message\ndata: " + json.dumps(payload) + "\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=text.encode())

    def dispatch(self, method: str, params: dict) -> dict:
        if method == "tools/list":
            return {"tools": [{"name": name, "inputSchema": getattr(handler, "schema", {"type": "object"})} for name, handler in self.tools.items()]}
        if method == "tools/call":
            name = params["name"]
            if name not in self.tools:
                raise _RpcError(-32602, f"`{name}` is not a tool of this exposure")
            answer = self.tools[name](params.get("arguments", {}))
            if isinstance(answer, Task):
                with self.lock:
                    self._next += 1
                    task_id = f"task-{self._next}"
                answer.task_id = task_id
                answer.args = params.get("arguments", {})
                self.tasks[task_id] = answer
                return {"resultType": "task", "taskId": task_id, "status": "working", "pollIntervalMs": 10}
            return answer
        if method == "tasks/get":
            if self.fail_tasks_get > 0:
                self.fail_tasks_get -= 1
                raise _Drop("connection reset")
            task = self.tasks.get(params["taskId"])
            if task is None:
                raise _RpcError(-32602, "unknown task")
            return task.poll()
        if method == "tasks/cancel":
            task = self.tasks[params["taskId"]]
            task.cancelled = True
            return {"resultType": "complete"}
        if method == "resources/read":
            uri = params["uri"]
            name = uri.removeprefix("peppy://resource/")
            if name not in self.resources:
                raise _RpcError(-32602, f"`{uri}` is not a resource of this exposure")
            metadata, blob = self.resources[name]()
            contents = [{"uri": uri, "mimeType": "application/json", "text": json.dumps(metadata)}]
            if blob is not None:
                contents.append({"uri": uri, "mimeType": "image/png", "blob": base64.b64encode(blob).decode()})
            return {"resultType": "complete", "contents": contents}
        raise _RpcError(-32601, f"unknown method {method}")


class _RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        self.code, self.message, self.data = code, message, data


class _Drop(Exception):
    pass


class Task:
    """A scripted task: `polls` working answers, then `end` (a callable of
    the task answering the terminal fields), with cancel honoured after
    `cancel_after_polls` more polls unless `ignore_cancel`."""

    def __init__(
        self,
        *,
        polls: int = 2,
        result: dict | None = None,
        error: dict | None = None,
        status: str = "completed",
        input_required: dict | None = None,
        ignore_cancel: bool = False,
        never_ends: bool = False,
    ):
        self.polls = polls
        self.result = result or {}
        self.error = error
        self.status = status
        self.input_required = input_required
        self.ignore_cancel = ignore_cancel
        self.never_ends = never_ends
        self.cancelled = False
        self.inputs: list[dict] = []
        self.count = 0
        self.task_id = ""
        self.args: dict = {}

    def poll(self) -> dict:
        self.count += 1
        base = {"taskId": self.task_id, "pollIntervalMs": 10}
        if self.cancelled and not self.ignore_cancel:
            return {**base, "resultType": "complete", "status": "cancelled", "statusMessage": "the action was cancelled: cancelled by its caller"}
        if self.input_required is not None and not self.inputs:
            return {**base, "resultType": "complete", "status": "input_required", "inputRequests": self.input_required}
        if self.never_ends or self.count <= self.polls:
            return {**base, "resultType": "complete", "status": "working"}
        if self.status == "completed":
            return {
                **base,
                "resultType": "complete",
                "status": "completed",
                "result": {"resultType": "complete", "content": [{"type": "text", "text": json.dumps(self.result)}], "structuredContent": self.result, "isError": False},
            }
        return {**base, "resultType": "complete", "status": "failed", "error": self.error or {"code": -32603, "message": "the goal was abandoned"}}


def direct(structured: dict, *, is_error: bool = False, text: str | None = None) -> Callable[[dict], dict]:
    def answer(_args: dict) -> dict:
        return {
            "resultType": "complete",
            "content": [{"type": "text", "text": text if text is not None else json.dumps(structured)}],
            "structuredContent": structured,
            "isError": is_error,
        }

    return answer


def client_for(fake: FakeEndpoint, **kwargs: Any) -> McpClient:
    kwargs.setdefault("max_poll_interval_s", 0.01)
    kwargs.setdefault("min_poll_interval_s", 0.001)
    return McpClient(ENDPOINT, timeout_s=5.0, transport=fake.transport(), **kwargs)


# --- Framing -------------------------------------------------------------------


@pytest.mark.parametrize("sse", [True, False])
async def test_request_framing_and_headers(sse: bool) -> None:
    fake = FakeEndpoint(sse=sse)
    fake.tools["robot.list"] = direct({"robots": [{"robot": "alpha"}]})
    client = client_for(fake)
    value = await client.run_tool("robot.list", {})
    assert value == {"robots": [{"robot": "alpha"}]}
    request = fake.requests[-1]
    headers = request["headers"]
    assert headers["mcp-protocol-version"] == PROTOCOL_VERSION
    assert headers["mcp-method"] == "tools/call"
    assert headers["mcp-name"] == "robot.list"
    assert "text/event-stream" in headers["accept"]
    meta = request["params"]["_meta"]
    assert meta["io.modelcontextprotocol/protocolVersion"] == PROTOCOL_VERSION
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {"extensions": {"io.modelcontextprotocol/tasks": {}}}
    assert meta["io.modelcontextprotocol/clientInfo"]["name"] == "intelligence-eval"
    await client.aclose()


def test_header_value_base64_wrapping() -> None:
    assert header_value("robot.move_arm") == "robot.move_arm"
    wrapped = header_value("peppy://resource/alpha/caméra")
    assert wrapped.startswith("=?base64?") and wrapped.endswith("?=")
    assert base64.b64decode(wrapped[9:-2]).decode() == "peppy://resource/alpha/caméra"
    assert header_value(" lead").startswith("=?base64?")


async def test_resource_read_header_and_decode() -> None:
    fake = FakeEndpoint()
    fake.resources["alpha/robot.limb_state"] = lambda: ({"timestamp": "1970-01-01T00:00:01Z", "joint_positions": [0.1]}, None)
    fake.resources["alpha/chest/depth_camera.latest_frame"] = lambda: ({"header": {"capture_index": 3}}, b"\x01\x02\x03")
    client = client_for(fake)
    metadata, blob = await client.read_resource("alpha/robot.limb_state")
    assert metadata["joint_positions"] == [0.1] and blob is None
    assert fake.requests[-1]["headers"]["mcp-name"] == "peppy://resource/alpha/robot.limb_state"
    metadata, blob = await client.read_resource("peppy://resource/alpha/chest/depth_camera.latest_frame")
    assert metadata["header"]["capture_index"] == 3 and blob == b"\x01\x02\x03"
    with pytest.raises(McpProtocolError) as raised:
        await client.read_resource("alpha/nope")
    assert raised.value.code == -32602
    await client.aclose()


# --- Error mapping -----------------------------------------------------------------


async def test_invalid_arguments_are_refused_rejected() -> None:
    fake = FakeEndpoint()
    client = client_for(fake)
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.unknown", {})
    assert raised.value.outcome == REFUSED and raised.value.failure_kind == "rejected"
    await client.aclose()


async def test_failure_inside_structured_content_is_a_failure() -> None:
    fake = FakeEndpoint()
    fake.tools["camera_geometry.depth_intrinsics"] = direct(
        {"outcome": "failed", "failure_kind": "rejected", "message": "a colour camera has no depth stream"},
        is_error=True,
        text="the provider gave an error reply: rejected: a colour camera has no depth stream",
    )
    client = client_for(fake)
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("camera_geometry.depth_intrinsics", {"camera": "wrist_left"})
    error = raised.value
    assert (error.outcome, error.failure_kind) == (FAILED, "rejected")
    assert "colour camera" in error.message
    await client.aclose()


async def test_failure_inside_structured_content_without_is_error() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.x"] = direct({"outcome": "refused", "failure_kind": "leased", "message": "leased by bob"})
    client = client_for(fake)
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.x", {})
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "leased")
    await client.aclose()


async def test_is_error_without_structured_failure() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.x"] = lambda _args: {"resultType": "complete", "content": [{"type": "text", "text": "boom"}], "isError": True}
    client = client_for(fake)
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.x", {})
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.message) == (FAILED, "tool_error", "boom")
    await client.aclose()


async def test_unreachable_endpoint_is_unavailable() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = McpClient(ENDPOINT, transport=httpx.MockTransport(refuse))
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.list", {})
    assert raised.value.outcome == UNAVAILABLE and raised.value.failure_kind == "transport"
    assert not isinstance(raised.value, McpTaskLost)
    await client.aclose()


async def test_http_error_without_jsonrpc_is_transport_error() -> None:
    client = McpClient(ENDPOINT, transport=httpx.MockTransport(lambda request: httpx.Response(500, text="oops")))
    with pytest.raises(McpTransportError):
        await client.request("tools/list")
    await client.aclose()


async def test_lost_answer_of_a_call_may_have_been_delivered() -> None:
    def drop(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("no answer", request=request)

    client = McpClient(ENDPOINT, transport=httpx.MockTransport(drop))
    with pytest.raises(McpTaskLost):
        await client.run_tool("robot.move_arm", {})
    await client.aclose()


# --- Tasks -------------------------------------------------------------------------


async def test_task_followed_to_completion() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_to_ready"] = lambda _args: Task(polls=3, result={"frame": "base_link", "arm_names": ["left_arm"]})
    client = client_for(fake)
    statuses: list[str] = []
    value = await client.run_tool("robot.move_to_ready", {"duration_s": 1}, on_status=lambda task: statuses.append(task["status"]))
    assert value == {"frame": "base_link", "arm_names": ["left_arm"]}
    assert len(fake.methods("tasks/get")) == 4
    assert fake.methods("tasks/get")[0]["headers"]["mcp-name"] == "task-1"
    assert statuses == ["completed"]
    await client.aclose()


async def test_input_required_is_never_accepted_and_the_action_is_refused() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(polls=0, result={"ok": True}, input_required={"confirm": {"message": "sure?"}})
    client = client_for(fake)
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.move_arm", {})
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "confirmation_required")
    assert fake.methods("tasks/update") == []
    assert len(fake.methods("tasks/cancel")) == 1
    await client.aclose()


@pytest.mark.parametrize(
    "error, expected",
    [
        (
            {"code": -32603, "message": "x", "data": {"outcome": "failed", "failure_kind": "unreachable", "message": "no line"}},
            (FAILED, "unreachable", "no line"),
        ),
        (
            {"code": -32603, "message": "x", "data": {"outcome": "refused", "failure_kind": "leased", "message": "leased by s1"}},
            (REFUSED, "leased", "leased by s1"),
        ),
        (
            {"code": -32603, "message": "x", "data": {"outcome": "refused", "failure_kind": "halted", "message": "halted"}},
            (REFUSED, "halted", "halted"),
        ),
        ({"code": -32603, "message": "the goal was abandoned"}, (FAILED, "task_failed", "the goal was abandoned")),
    ],
)
async def test_failed_task_mapping(error: dict, expected: tuple) -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(polls=1, status="failed", error=error)
    client = client_for(fake)
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.move_arm", {})
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.message) == expected
    # A refusal is surfaced, never retried.
    assert len(fake.methods("tools/call")) == 1
    await client.aclose()


async def test_cancel_sends_one_cancel_and_follows_to_cancelled() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(never_ends=True)
    client = client_for(fake)
    cancel = threading.Event()
    statuses: list[str] = []

    def on_status(task: dict) -> None:
        statuses.append(task["status"])

    import asyncio

    async def cancel_soon() -> None:
        await asyncio.sleep(0.05)
        cancel.set()

    canceller = asyncio.create_task(cancel_soon())
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.move_arm", {}, cancel_event=cancel, on_status=on_status)
    await canceller
    assert raised.value.outcome == CANCELLED
    assert len(fake.methods("tasks/cancel")) == 1
    assert statuses[-1] == "cancelled"
    await client.aclose()


async def test_a_cancelled_follower_sends_one_cancel_and_re_raises() -> None:
    import asyncio

    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(never_ends=True)
    client = client_for(fake)
    started = asyncio.Event()
    follower = asyncio.ensure_future(client.run_tool("robot.move_arm", {}, on_task=lambda _task_id: started.set()))
    await started.wait()
    follower.cancel()
    with pytest.raises(asyncio.CancelledError):
        await follower
    cancels = fake.methods("tasks/cancel")
    assert len(cancels) == 1 and cancels[0]["params"]["taskId"] == "task-1"
    assert fake.tasks["task-1"].cancelled
    await client.aclose()


async def test_a_cancelled_follower_does_not_repeat_a_cancel_it_sent() -> None:
    import asyncio

    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(never_ends=True, ignore_cancel=True)
    client = client_for(fake)
    cancel = threading.Event()
    cancel.set()
    handle = await client.call_tool("robot.move_arm", {})
    follower = asyncio.ensure_future(client.follow_task(handle.task_id, task=handle.task, cancel_event=cancel))
    # The task ignores the cancel, so the follower keeps polling it.
    while not fake.methods("tasks/get"):
        await asyncio.sleep(0)
    follower.cancel()
    with pytest.raises(asyncio.CancelledError):
        await follower
    assert len(fake.methods("tasks/cancel")) == 1
    await client.aclose()


async def test_cancel_before_start_sends_nothing() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task()
    client = client_for(fake)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.move_arm", {}, cancel_event=cancel)
    assert raised.value.outcome == CANCELLED
    assert fake.requests == []
    await client.aclose()


async def test_robot_terminal_wins_over_cancel() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(polls=3, ignore_cancel=True, result={"ended_on_contact": False})
    client = client_for(fake)
    cancel = threading.Event()
    cancel.set()
    client_call = client.call_tool
    handle = await client_call("robot.move_arm", {})
    terminal, why = await client.follow_task(handle.task_id, task=handle.task, cancel_event=cancel)
    assert why == "cancel" and terminal["status"] == "completed"
    assert len(fake.methods("tasks/cancel")) == 1
    await client.aclose()


async def test_cancelled_task_that_fails_without_kind_is_cancelled() -> None:
    fake = FakeEndpoint()
    task = Task(polls=100, status="failed", error={"code": -32603, "message": "the goal was abandoned"})
    fake.tools["robot.move_arm"] = lambda _args: task

    def poll_failed_after_cancel() -> dict:
        task.count += 1
        if task.cancelled:
            return {"taskId": task.task_id, "status": "failed", "error": {"code": -32603, "message": "cancelled before start"}}
        return {"taskId": task.task_id, "status": "working", "pollIntervalMs": 10}

    task.poll = poll_failed_after_cancel  # type: ignore[method-assign]
    client = client_for(fake)
    cancel = threading.Event()
    cancel.set()
    handle = await client.call_tool("robot.move_arm", {})
    terminal, why = await client.follow_task(handle.task_id, task=handle.task, cancel_event=cancel)
    from intelligence_eval.mcp import task_result

    with pytest.raises(McpToolError) as raised:
        task_result("robot.move_arm", terminal, why)
    assert raised.value.outcome == CANCELLED
    await client.aclose()


async def test_deadline_cancels_and_fails_deadline() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(never_ends=True)
    client = client_for(fake)
    with pytest.raises(McpToolError) as raised:
        await client.run_tool("robot.move_arm", {}, deadline_s=0.05)
    assert (raised.value.outcome, raised.value.failure_kind) == (FAILED, "deadline")
    assert len(fake.methods("tasks/cancel")) == 1
    await client.aclose()


async def test_transport_loss_while_following_is_task_lost() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(never_ends=True)
    fake.fail_tasks_get = 100
    client = client_for(fake, poll_retries=2)
    with pytest.raises(McpTaskLost) as raised:
        await client.run_tool("robot.move_arm", {})
    assert raised.value.outcome == UNAVAILABLE and raised.value.failure_kind == "task_lost"
    await client.aclose()


async def test_transient_poll_errors_are_retried() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(polls=1, result={"ok": 1})
    fake.fail_tasks_get = 2
    client = client_for(fake, poll_retries=3)
    assert await client.run_tool("robot.move_arm", {}) == {"ok": 1}
    await client.aclose()


async def test_cancel_that_never_ends_is_task_lost() -> None:
    fake = FakeEndpoint()
    fake.tools["robot.move_arm"] = lambda _args: Task(never_ends=True, ignore_cancel=True)
    client = client_for(fake, cancel_grace_s=0.1)
    cancel = threading.Event()
    cancel.set()
    handle = await client.call_tool("robot.move_arm", {})
    with pytest.raises(McpTaskLost):
        await client.follow_task(handle.task_id, task=handle.task, cancel_event=cancel)
    await client.aclose()


# --- An action inside its call, with progress ------------------------------------


def progress_stream(token_of: Callable[[dict], str], messages: list[str], answer: dict | None, *, break_after: bool = False) -> Callable[[httpx.Request], httpx.Response]:
    """An endpoint that answers a call on a stream: a progress notification
    for each of `messages` under the call's token, one under another token,
    then `answer` (or a broken stream)."""

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        token = token_of(body)

        async def stream():
            yield b": keepalive\n\n"
            other = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": "someone-else", "progress": 1, "message": "not mine"}}
            yield ("data: " + json.dumps(other) + "\n\n").encode()
            for index, message in enumerate(messages, start=1):
                note = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": token, "progress": index, "message": message}}
                yield ("event: message\ndata: " + json.dumps(note) + "\n\n").encode()
            if break_after:
                raise httpx.ReadError("the connection broke", request=request)
            yield ("data: " + json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": answer}) + "\n\n").encode()

        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=stream())

    return handle


def progress_token(body: dict) -> str:
    return body["params"]["_meta"]["progressToken"]


async def test_a_call_with_progress_declares_no_tasks_and_relays_its_progress() -> None:
    seen: list[dict] = []
    requests: list[dict] = []
    answer = {"resultType": "complete", "content": [], "structuredContent": {"outcome": "success"}, "isError": False}
    handle = progress_stream(progress_token, ["first", "second"], answer)

    def recording(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return handle(request)

    client = McpClient(ENDPOINT, timeout_s=5.0, transport=httpx.MockTransport(recording))
    call = await client.call_with_progress("task.run", {"task": "t"}, seen.append, silence_s=5.0)
    assert call.structured == {"outcome": "success"} and not call.is_error
    assert [params["message"] for params in seen] == ["first", "second"]
    meta = requests[0]["params"]["_meta"]
    assert meta["io.modelcontextprotocol/clientCapabilities"] == {}
    assert meta["progressToken"].startswith("task.run-")
    assert requests[0]["params"]["arguments"] == {"task": "t"}
    await client.aclose()


async def test_a_call_with_progress_that_breaks_is_a_transport_error_after_its_progress() -> None:
    seen: list[dict] = []
    client = McpClient(ENDPOINT, timeout_s=5.0, transport=httpx.MockTransport(progress_stream(progress_token, ["first"], None, break_after=True)))
    with pytest.raises(McpTransportError) as raised:
        await client.call_with_progress("task.run", {}, seen.append, silence_s=5.0)
    assert raised.value.maybe_delivered and [params["message"] for params in seen] == ["first"]
    await client.aclose()
