"""Async MCP client of the evaluator for the endpoints it calls: the
simulation and robot_control (the robots and their task directors).

The endpoints speak MCP revision 2026-07-28 over stateless Streamable HTTP:
every request is one POST that carries its own protocol version, client
capabilities and client identity in `_meta`, the method in the
`Mcp-Method` header and, for the methods that route on a body value, that
value in `Mcp-Name`. An answer is one JSON-RPC message, as a JSON body or
as the first matching event of a text/event-stream.

`run_tool` declares the tasks extension: a tool either answers at once
(`resultType: complete`) or, for actions, with an MCP task (`resultType:
task`) that the client follows through `tasks/get` until it reaches
`completed`, `failed` or `cancelled`. A cancel sends `tasks/cancel` once and
keeps following the task: the robot's own terminal state decides how it
ended. A follower that is itself cancelled (an asyncio cancellation of its
caller) sends `tasks/cancel` before it ends, so an abandoned action does not
keep running on the robot. The client answers no input request: a task that
turns `input_required` (such as a person's confirmation of a safety-gated
action) is cancelled, and the call fails refused `confirmation_required`.

`call_with_progress` runs an action inside its `tools/call` instead: it
declares no tasks extension and gives a progress token, so the endpoint
relays each feedback message of the goal as a `notifications/progress` on
the call's stream and answers once the goal ended. Closing the call cancels
the goal.

Every failure of `run_tool` is an `McpToolError` (a `RobotError`) with the
outcome convention of `brainlib.errors`. `McpTaskLost` marks the one case
where the client cannot tell how an action ended.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

import httpx

from brainlib.errors import CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError

PROTOCOL_VERSION = "2026-07-28"
TASKS_EXTENSION = "io.modelcontextprotocol/tasks"
META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_PROGRESS_TOKEN = "progressToken"
CLIENT_CAPABILITIES = {"extensions": {TASKS_EXTENSION: {}}}
CLIENT_INFO = {"name": "intelligence-eval", "version": "0.1.0"}
PROGRESS_NOTIFICATION = "notifications/progress"

HEADER_PROTOCOL_VERSION = "MCP-Protocol-Version"
HEADER_METHOD = "Mcp-Method"
HEADER_NAME = "Mcp-Name"
NAME_FIELD_BY_METHOD = {
    "tools/call": "name",
    "tasks/get": "taskId",
    "tasks/update": "taskId",
    "tasks/cancel": "taskId",
    "resources/read": "uri",
}
BASE64_HEADER_PREFIX = "=?base64?"
BASE64_HEADER_SUFFIX = "?="

RESOURCE_URI_PREFIX = "peppy://resource/"

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
INPUT_REQUIRED = "input_required"
# The failure kind of an action whose task asked for input, which the client
# never gives on anyone's behalf.
CONFIRMATION_REQUIRED = "confirmation_required"

# JSON-RPC error codes that mean the endpoint would not take the request as
# sent: a malformed request, an unknown method, invalid arguments.
INVALID_REQUEST_CODES = frozenset({-32600, -32601, -32602})


class CancelSignal(Protocol):
    def is_set(self) -> bool: ...


StatusCallback = Callable[[dict], Any]
# Takes the params of one progress notification of a call.
ProgressCallback = Callable[[dict], None]


class McpTransportError(Exception):
    """The endpoint could not be reached or did not answer the request.

    `maybe_delivered` is False only when the request certainly never reached
    the endpoint (the connection was not made); otherwise the endpoint may
    have acted on it.
    """

    def __init__(self, message: str, *, maybe_delivered: bool = True):
        super().__init__(message)
        self.maybe_delivered = maybe_delivered


class McpProtocolError(Exception):
    """The endpoint answered the request with a JSON-RPC error."""

    def __init__(self, code: Any, message: str, data: Any = None):
        super().__init__(f"({code}) {message}")
        self.code = code
        self.message = message
        self.data = data


class McpToolError(RobotError):
    """A tool call that did not do what it was asked to do."""


class McpTaskLost(McpToolError):
    """An action task whose terminal state the client could not establish.

    The robot may still be moving, or may have ended the move in any way.
    """

    def __init__(self, operation: str, message: str, task_id: str | None = None):
        super().__init__(operation, UNAVAILABLE, "task_lost", message)
        self.task_id = task_id


@dataclass
class CallResult:
    """The answer to one `tools/call`: a direct result or the handle of a task."""

    result_type: str
    structured: dict | None = None
    content: list = field(default_factory=list)
    is_error: bool = False
    task: dict | None = None
    raw: dict = field(default_factory=dict)

    @property
    def is_task(self) -> bool:
        return self.result_type == "task"

    @property
    def task_id(self) -> str | None:
        return None if self.task is None else self.task.get("taskId")

    @classmethod
    def of(cls, result: dict) -> "CallResult":
        if result.get("resultType") == "task" or ("taskId" in result and "status" in result and "content" not in result):
            return cls(result_type="task", task=result, raw=result)
        return cls(
            result_type=str(result.get("resultType", "complete")),
            structured=result.get("structuredContent"),
            content=list(result.get("content") or []),
            is_error=bool(result.get("isError")),
            raw=result,
        )


def header_value(value: str) -> str:
    """The SEP-2243 header form of a body value: bare when it can travel as an
    HTTP header value, Base64-wrapped when it cannot."""
    needs_wrapping = (
        value.startswith((" ", "\t"))
        or value.endswith((" ", "\t"))
        or any(not 0x20 <= ord(char) <= 0x7E for char in value)
        or (value.startswith(BASE64_HEADER_PREFIX) and value.endswith(BASE64_HEADER_SUFFIX))
    )
    if not needs_wrapping:
        return value
    encoded = base64.b64encode(value.encode("utf-8")).decode("ascii")
    return f"{BASE64_HEADER_PREFIX}{encoded}{BASE64_HEADER_SUFFIX}"


def content_text(content: list) -> str:
    """The text blocks of a tool's content, joined."""
    return " ".join(str(block.get("text", "")) for block in content if isinstance(block, dict) and block.get("text"))


def structured_of(result: dict) -> dict:
    """The structured value of a completed tool result: `structuredContent`,
    or the JSON object in the first text block."""
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    for block in result.get("content") or []:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            try:
                value = json.loads(block["text"])
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return {}


def failure_in(structured: Any) -> tuple[str, str, str] | None:
    """The robot's failure that a structured value reports inside itself, as
    `{outcome: failed|refused, failure_kind, message}`, or None."""
    if not isinstance(structured, dict):
        return None
    outcome = structured.get("outcome")
    if outcome in (FAILED, REFUSED) and "failure_kind" in structured:
        return str(outcome), str(structured.get("failure_kind") or ""), str(structured.get("message") or "")
    return None


def is_set(signal: CancelSignal | None) -> bool:
    return signal is not None and signal.is_set()


class McpClient:
    """One endpoint, stateless requests, any number in flight at once."""

    def __init__(
        self,
        endpoint: str,
        timeout_s: float = 30.0,
        *,
        client_info: dict | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_poll_interval_s: float = 0.25,
        min_poll_interval_s: float = 0.05,
        cancel_grace_s: float = 15.0,
        poll_retries: int = 3,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        abandon_cancel_timeout_s: float = 5.0,
    ):
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.client_info = dict(client_info or CLIENT_INFO)
        self.max_poll_interval_s = max_poll_interval_s
        self.min_poll_interval_s = min_poll_interval_s
        self.cancel_grace_s = cancel_grace_s
        self.poll_retries = poll_retries
        self.abandon_cancel_timeout_s = abandon_cancel_timeout_s
        self._sleep = sleep
        self._ids = itertools.count(1)
        self._id_lock = threading.Lock()
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s), transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "McpClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    # --- JSON-RPC over one POST ------------------------------------------

    def _next_id(self) -> int:
        with self._id_lock:
            return next(self._ids)

    async def request(self, method: str, params: dict | None = None, *, timeout_s: float | None = None) -> dict:
        """POST one JSON-RPC request and return its result.

        Raises McpProtocolError for a JSON-RPC error and McpTransportError
        when the endpoint cannot be reached or does not answer.
        """
        timeout = httpx.Timeout(timeout_s if timeout_s is not None else self.timeout_s)
        return await self._post(method, params, {META_CLIENT_CAPABILITIES: CLIENT_CAPABILITIES}, timeout)

    async def _post(self, method: str, params: dict | None, meta: dict, timeout: httpx.Timeout, on_progress: ProgressCallback | None = None) -> dict:
        request_id = self._next_id()
        params = dict(params or {})
        params["_meta"] = {META_PROTOCOL_VERSION: PROTOCOL_VERSION, **meta, META_CLIENT_INFO: self.client_info}
        body = json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}, allow_nan=False)
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            HEADER_PROTOCOL_VERSION: PROTOCOL_VERSION,
            HEADER_METHOD: method,
        }
        name_field = NAME_FIELD_BY_METHOD.get(method)
        if name_field is not None:
            headers[HEADER_NAME] = header_value(str(params[name_field]))
        try:
            async with self._http.stream("POST", self.endpoint, content=body, headers=headers, timeout=timeout) as response:
                message = await self._answer(response, request_id, method, on_progress)
        except (httpx.ConnectError, httpx.ConnectTimeout) as error:
            raise McpTransportError(f"cannot reach {self.endpoint}: {error}", maybe_delivered=False) from error
        except httpx.HTTPError as error:
            raise McpTransportError(f"{method} to {self.endpoint} got no answer: {type(error).__name__}: {error}") from error
        if "error" in message:
            error = message["error"] or {}
            raise McpProtocolError(error.get("code"), str(error.get("message", "")), error.get("data"))
        result = message.get("result")
        return result if isinstance(result, dict) else {}

    async def call_with_progress(self, name: str, args: dict, on_progress: ProgressCallback, *, silence_s: float) -> CallResult:
        """One `tools/call` of an action that runs inside the call: the
        params of each `notifications/progress` of the call go to
        `on_progress` as they arrive, and the answer comes once the goal
        ended. `silence_s` bounds the wait for the next message of the
        stream; a longer silence breaks the call (McpTransportError), and
        a call that closes cancels its goal on the endpoint."""
        token = f"{name}-{self._next_id()}"
        meta = {META_CLIENT_CAPABILITIES: {}, META_PROGRESS_TOKEN: token}

        def progress(params: dict) -> None:
            if params.get("progressToken") == token:
                on_progress(params)

        timeout = httpx.Timeout(self.timeout_s, read=silence_s)
        return CallResult.of(await self._post("tools/call", {"name": name, "arguments": args}, meta, timeout, progress))

    async def _answer(self, response: httpx.Response, request_id: int, method: str, on_progress: ProgressCallback | None) -> dict:
        """The answer to the request, from a JSON body or the request's
        stream; on the stream, the params of each progress notification go
        to `on_progress` first."""
        content_type = response.headers.get("Content-Type", "")
        if response.status_code >= 300:
            body = (await response.aread()).decode("utf-8", "replace")
            if content_type.startswith("application/json"):
                try:
                    message = json.loads(body)
                except ValueError:
                    message = None
                if isinstance(message, dict) and "error" in message:
                    return message
            raise McpTransportError(f"{self.endpoint} answered HTTP {response.status_code} to {method}: {body.strip()[:300]}")
        if content_type.startswith("application/json"):
            try:
                return json.loads(await response.aread())
            except ValueError as error:
                raise McpTransportError(f"{self.endpoint} answered {method} with invalid JSON") from error
        if not content_type.startswith("text/event-stream"):
            raise McpTransportError(f"{self.endpoint} answered HTTP {response.status_code} with {content_type or 'no content type'}")
        data: list[str] = []
        async for line in response.aiter_lines():
            line = line.rstrip("\r\n")
            if line == "":
                if data:
                    message = self._event_message("\n".join(data))
                    data = []
                    if isinstance(message, dict) and message.get("id") == request_id:
                        return message
                    if on_progress is not None and isinstance(message, dict) and message.get("method") == PROGRESS_NOTIFICATION:
                        on_progress(message.get("params") or {})
                continue
            if line.startswith(":"):
                continue
            name, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if name == "data":
                data.append(value)
        if data:
            message = self._event_message("\n".join(data))
            if isinstance(message, dict) and message.get("id") == request_id:
                return message
        raise McpTransportError(f"{self.endpoint} closed the stream without answering {method}")

    @staticmethod
    def _event_message(data: str) -> Any:
        try:
            return json.loads(data)
        except ValueError:
            return None

    # --- Tools -----------------------------------------------------------

    async def call_tool(self, name: str, args: dict, *, timeout_s: float | None = None) -> CallResult:
        """One `tools/call`: the direct result, or the handle of the task it started."""
        return CallResult.of(await self.request("tools/call", {"name": name, "arguments": args}, timeout_s=timeout_s))

    async def get_task(self, task_id: str) -> dict:
        return await self.request("tasks/get", {"taskId": task_id})

    async def cancel_task(self, task_id: str, *, timeout_s: float | None = None) -> dict:
        return await self.request("tasks/cancel", {"taskId": task_id}, timeout_s=timeout_s)

    async def read_resource(self, name: str) -> tuple[dict, bytes | None]:
        """One resource: the JSON metadata of its text content and the bytes
        of its blob content, None when it has none."""
        uri = name if "://" in name else RESOURCE_URI_PREFIX + name
        result = await self.request("resources/read", {"uri": uri})
        metadata: dict = {}
        blob: bytes | None = None
        for item in result.get("contents") or []:
            if not isinstance(item, dict):
                continue
            if "blob" in item and blob is None:
                try:
                    blob = base64.b64decode(item["blob"])
                except (ValueError, TypeError) as error:
                    raise McpTransportError(f"{uri}: blob is not base64") from error
            elif isinstance(item.get("text"), str) and not metadata:
                try:
                    value = json.loads(item["text"])
                except ValueError:
                    value = {"text": item["text"]}
                metadata = value if isinstance(value, dict) else {"value": value}
        return metadata, blob

    # --- Following a task ------------------------------------------------

    async def follow_task(
        self,
        task_id: str,
        *,
        task: dict | None = None,
        cancel_event: CancelSignal | None = None,
        on_status: StatusCallback | None = None,
        deadline_s: float | None = None,
        operation: str = "",
    ) -> tuple[dict, str | None]:
        """Poll a task until it is terminal; returns (terminal task, why the
        client cancelled it or None).

        When `cancel_event` is set or `deadline_s` (seconds from now) passes,
        sends `tasks/cancel` once and keeps following the task until it is
        terminal, at most `cancel_grace_s` more. A task that turns
        `input_required` is cancelled the same way (why: "input_required"):
        the client answers no input request. Raises McpTaskLost when the
        terminal state cannot be established.

        When the follower itself is cancelled (asyncio.CancelledError) before
        it sent a cancel, it sends `tasks/cancel` once, shielded from a
        further cancellation and bounded by `abandon_cancel_timeout_s`, and
        re-raises.
        """
        operation = operation or task_id
        started = time.monotonic()
        deadline_at = None if deadline_s is None else started + max(0.0, deadline_s)
        current = dict(task or {"taskId": task_id, "status": "working"})
        seen = (current.get("status"), current.get("statusMessage"))
        cancelled_for: str | None = None
        cancel_sent_at: float | None = None
        failures = 0
        try:
            while current.get("status") not in TERMINAL_STATUSES:
                now = time.monotonic()
                if cancelled_for is None:
                    if is_set(cancel_event):
                        cancelled_for = "cancel"
                    elif deadline_at is not None and now >= deadline_at:
                        cancelled_for = "deadline"
                    elif current.get("status") == INPUT_REQUIRED:
                        cancelled_for = INPUT_REQUIRED
                    if cancelled_for is not None:
                        cancel_sent_at = now
                        try:
                            await self.cancel_task(task_id)
                        except McpProtocolError:
                            # A task that ended between the poll and the cancel is
                            # refused by the endpoint; the next poll tells.
                            pass
                        except McpTransportError:
                            pass
                if cancel_sent_at is not None and now - cancel_sent_at > self.cancel_grace_s:
                    raise McpTaskLost(operation, f"task {task_id} did not end within {self.cancel_grace_s} s of its cancel", task_id)
                interval_ms = current.get("pollIntervalMs")
                interval = self.max_poll_interval_s if not isinstance(interval_ms, (int, float)) else interval_ms / 1000.0
                interval = min(max(interval, self.min_poll_interval_s), self.max_poll_interval_s)
                await self._wait(interval, cancel_event if cancelled_for is None else None, deadline_at if cancelled_for is None else None)
                try:
                    polled = await self.get_task(task_id)
                    failures = 0
                except McpTransportError as error:
                    failures += 1
                    if failures > self.poll_retries:
                        raise McpTaskLost(operation, f"lost task {task_id}: {error}", task_id) from error
                    continue
                except McpProtocolError as error:
                    raise McpTaskLost(operation, f"the endpoint no longer answers task {task_id}: {error.message}", task_id) from error
                current = polled
                now_seen = (current.get("status"), current.get("statusMessage"))
                if now_seen != seen:
                    seen = now_seen
                    if on_status is not None:
                        try:
                            maybe = on_status(current)
                            if asyncio.iscoroutine(maybe):
                                await maybe
                        except Exception:
                            pass
        except asyncio.CancelledError:
            if cancel_sent_at is None:
                await self._cancel_abandoned(task_id)
            raise
        return current, cancelled_for

    async def _cancel_abandoned(self, task_id: str) -> None:
        """Send `tasks/cancel` for a task whose follower was cancelled. The
        request runs in its own task, so a further cancellation of the
        follower does not cut it short; its own timeout bounds it."""
        sending = asyncio.ensure_future(self.cancel_task(task_id, timeout_s=self.abandon_cancel_timeout_s))
        sending.add_done_callback(lambda done: done.cancelled() or done.exception())
        with contextlib.suppress(McpTransportError, McpProtocolError):
            await asyncio.shield(sending)

    async def _wait(self, interval: float, cancel_event: CancelSignal | None, deadline_at: float | None) -> None:
        """Sleep `interval`, waking early for a cancel or the deadline."""
        end = time.monotonic() + interval
        if deadline_at is not None:
            end = min(end, deadline_at)
        if cancel_event is None:
            await self._sleep(max(0.0, end - time.monotonic()))
            return
        while True:
            left = end - time.monotonic()
            if left <= 0 or cancel_event.is_set():
                return
            await self._sleep(min(left, 0.02))

    # --- One tool, either path -------------------------------------------

    async def run_tool(
        self,
        name: str,
        args: dict,
        *,
        cancel_event: CancelSignal | None = None,
        deadline_s: float | None = None,
        on_status: StatusCallback | None = None,
        on_task: Callable[[str], Any] | None = None,
    ) -> dict:
        """Call `name` and return its structured result, following a task to
        its end. Raises McpToolError for every failure."""
        if is_set(cancel_event):
            raise McpToolError(name, CANCELLED, "cancelled", "cancelled before it was sent")
        started = time.monotonic()
        try:
            call = await self.call_tool(name, args, timeout_s=deadline_s if deadline_s is not None and deadline_s < self.timeout_s else None)
        except McpProtocolError as error:
            raise protocol_failure(name, error) from error
        except McpTransportError as error:
            if error.maybe_delivered:
                raise McpTaskLost(name, f"the call may have reached the robot but got no answer: {error}") from error
            raise McpToolError(name, UNAVAILABLE, "transport", str(error)) from error
        if not call.is_task:
            return direct_result(name, call)
        task_id = call.task_id
        if not task_id:
            raise McpToolError(name, UNAVAILABLE, "protocol", "a task answer without a taskId")
        if on_task is not None:
            on_task(task_id)
        remaining = None if deadline_s is None else deadline_s - (time.monotonic() - started)
        terminal, cancelled_for = await self.follow_task(
            task_id, task=call.task, cancel_event=cancel_event, on_status=on_status, deadline_s=remaining, operation=name
        )
        return task_result(name, terminal, cancelled_for)


def protocol_failure(operation: str, error: McpProtocolError) -> McpToolError:
    """The outcome of a JSON-RPC error answering a tool call."""
    data = error.data if isinstance(error.data, dict) else {}
    if data.get("outcome") in (REFUSED, FAILED) and "failure_kind" in data:
        return McpToolError(operation, data["outcome"], str(data["failure_kind"]), str(data.get("message") or error.message))
    if error.code in INVALID_REQUEST_CODES:
        return McpToolError(operation, REFUSED, "rejected", error.message)
    return McpToolError(operation, FAILED, "endpoint_error", f"({error.code}) {error.message}")


def direct_result(operation: str, call: CallResult) -> dict:
    """The structured value of a direct answer, or its failure."""
    failure = failure_in(call.structured)
    if failure is not None:
        outcome, kind, message = failure
        raise McpToolError(operation, outcome, kind, message)
    if call.is_error:
        raise McpToolError(operation, FAILED, "tool_error", content_text(call.content) or "the tool answered an error")
    return structured_of(call.raw)


def task_result(operation: str, task: dict, cancelled_for: str | None) -> dict:
    """The structured value of a terminal task, or its failure. A task the
    client cancelled for its deadline fails `deadline`; one it cancelled
    because it asked for input is refused `confirmation_required`; one it
    cancelled for a stop ends `cancelled`; unless the robot completed it or
    failed it with a failure of its own first."""
    status = task.get("status")
    if status == "completed":
        result = task.get("result") or {}
        failure = failure_in(result.get("structuredContent"))
        if failure is not None:
            raise McpToolError(operation, *failure)
        if result.get("isError"):
            raise McpToolError(operation, FAILED, "tool_error", content_text(result.get("content") or []) or "the tool answered an error")
        return structured_of(result)
    if status == "cancelled":
        message = str(task.get("statusMessage") or "cancelled")
        _raise_client_cancel(operation, cancelled_for, message)
        raise McpToolError(operation, CANCELLED, "cancelled", message)
    error = task.get("error") or {}
    data = error.get("data") if isinstance(error.get("data"), dict) else {}
    message = str(data.get("message") or error.get("message") or task.get("statusMessage") or "the task failed")
    kind = str(data.get("failure_kind") or "")
    outcome = data.get("outcome") if data.get("outcome") in (REFUSED, FAILED) else FAILED
    if cancelled_for is not None and kind in ("", "cancelled", "canceled", "aborted"):
        _raise_client_cancel(operation, cancelled_for, message)
        raise McpToolError(operation, CANCELLED, "cancelled", message)
    raise McpToolError(operation, outcome, kind or "task_failed", message)


def _raise_client_cancel(operation: str, cancelled_for: str | None, message: str) -> None:
    """The failure of a task the client cancelled for its deadline or for an
    input request; returns for a cancel of a stop."""
    if cancelled_for == "deadline":
        raise McpToolError(operation, FAILED, "deadline", f"the operation's deadline passed; {message}")
    if cancelled_for == INPUT_REQUIRED:
        raise McpToolError(
            operation,
            REFUSED,
            CONFIRMATION_REQUIRED,
            f"the robot asked for a person's confirmation; the evaluator gives none on anyone's behalf and cancelled the action ({message})",
        )

