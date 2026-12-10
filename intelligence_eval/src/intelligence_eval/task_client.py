"""Client of the Brain's MCP endpoint `task_controls:v1` (the node
task_director, contract `task_director:v1`): the product's own entry point.

The evaluator runs a task with `task.run` inside the call, as Studio Chat
does: the endpoint relays each feedback message of the goal as a progress
notification ({task, event, message, details}, `details` as JSON text) and
answers once the task ended. The answer of a task with a verdict, or of a
cancelled one, holds the result message ({task, outcome, summary, result},
`result` the JSON text of the task's result.json). A goal that failed
(`task_refused`, `task_stopped`, `task_error`, or `rejected` at admission)
answers a tool error with its failure kind and message; the result.json of
such a task is in the details of its last event, `task_ends`. `task.stop`
stops a task as a cancel of its run does, and `task.status` reads the state
and the details of one. Nothing else of the Brain is reachable to it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import httpx

from .mcp import CallResult, McpClient, McpProtocolError, McpToolError, McpTransportError, content_text, protocol_failure, structured_of

TASK_ENDPOINT = "http://127.0.0.1:8905/task_controls/v1/mcp"
STARTED_BY = "evaluation"
TERMINAL_EVENT = "task_ends"
# The endpoint reports progress at least every 5 s; a longer silence than
# this breaks the call.
PROGRESS_SILENCE_S = 60.0
# `task.stop` answers once the task ended: the robot stopped and the lease
# was released.
STOP_DEADLINE_S = 120.0
READ_DEADLINE_S = 30.0


class TaskError(Exception):
    """A request the endpoint refused, or a call that broke.

    `failure_kind` is the endpoint's (such as `rejected`), or `transport`
    when no answer came; `delivered` is False only when the request
    certainly never reached the endpoint."""

    def __init__(self, message: str, *, failure_kind: str, delivered: bool = True):
        super().__init__(message)
        self.failure_kind = failure_kind
        self.delivered = delivered


@dataclass
class RunAnswer:
    """How one `task.run` call ended: the task's result.json, or the failure
    of its goal ({outcome, failure_kind, message})."""

    result: dict | None = None
    failure: dict | None = None


def json_object(text: object) -> dict | None:
    """The JSON object of a JSON text, or None."""
    if not isinstance(text, str):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def feedback_of(params: dict) -> dict:
    """The feedback message that one progress notification carries; a
    message that is not one is kept as its text under `unreadable`."""
    message = params.get("message")
    feedback = json_object(message)
    return feedback if feedback is not None else {"event": "unreadable", "message": str(message)}


def run_answer(call: CallResult) -> RunAnswer:
    """The result or the failure that the answer of `task.run` gives. A
    result message (a verdict, or a cancelled task as a tool error) holds
    the result.json as JSON text."""
    structured = call.structured if isinstance(call.structured, dict) else structured_of(call.raw)
    result = json_object(structured.get("result"))
    if result is not None:
        return RunAnswer(result=result)
    if call.is_error:
        message = str(structured.get("message") or content_text(call.content) or "the tool answered an error")
        return RunAnswer(failure={"outcome": str(structured.get("outcome") or "failed"), "failure_kind": str(structured.get("failure_kind") or "tool_error"), "message": message})
    return RunAnswer(failure={"outcome": "failed", "failure_kind": "protocol", "message": "the answer of task.run holds no result"})


class TaskClient:
    def __init__(self, endpoint: str = TASK_ENDPOINT, *, transport: httpx.AsyncBaseTransport | None = None, timeout_s: float = READ_DEADLINE_S):
        self.endpoint = endpoint
        self.mcp = McpClient(endpoint, timeout_s=timeout_s, transport=transport)

    async def aclose(self) -> None:
        await self.mcp.aclose()

    async def __aenter__(self) -> "TaskClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def _tool(self, name: str, args: dict, deadline_s: float) -> dict:
        try:
            return await self.mcp.run_tool(name, args, deadline_s=deadline_s)
        except McpToolError as error:
            raise TaskError(f"{name}: {error.outcome} ({error.failure_kind}): {error.message}", failure_kind=error.failure_kind) from error

    async def tasks(self) -> list[dict]:
        """The tasks the director keeps, newest first (`task.tasks`)."""
        return list((await self._tool("task.tasks", {}, READ_DEADLINE_S)).get("tasks") or [])

    async def status(self, task_id: str) -> dict:
        """The state of one task and its details, parsed (`task.status`):
        the session of a running task, the result.json of an ended one."""
        answer = await self._tool("task.status", {"task": task_id}, READ_DEADLINE_S)
        return {"state": answer.get("state"), "details": json_object(answer.get("details"))}

    async def stop(self, task_id: str, reason: str) -> dict:
        """Stop a task; answers {stopped, state} once it ended (`task.stop`)."""
        return await self._tool("task.stop", {"task": task_id, "reason": reason}, STOP_DEADLINE_S)

    async def run(self, task: str, *, robot: str, options: dict, on_event: Callable[[dict], None], context: list[str] | None = None) -> RunAnswer:
        """Run a task until it ends (`task.run`); each feedback message goes
        to `on_event` as it arrives. `options` travel as JSON text: the
        director refuses an unknown option or a value of the wrong kind.
        Raises TaskError when the endpoint refuses the request or the call
        breaks."""
        args: dict = {"task": task, "robot": robot, "started_by": STARTED_BY}
        if options:
            args["options"] = json.dumps(options)
        if context:
            args["context"] = list(context)
        try:
            call = await self.mcp.call_with_progress("task.run", args, lambda params: on_event(feedback_of(params)), silence_s=PROGRESS_SILENCE_S)
        except McpProtocolError as error:
            refusal = protocol_failure("task.run", error)
            raise TaskError(f"task.run: {refusal.outcome} ({refusal.failure_kind}): {refusal.message}", failure_kind=refusal.failure_kind) from error
        except McpTransportError as error:
            raise TaskError(f"task.run: {error}", failure_kind="transport", delivered=error.maybe_delivered) from error
        return run_answer(call)
