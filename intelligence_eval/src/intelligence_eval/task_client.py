"""Client of the robot's task director (node task_director, contract
`task_director:v1`) through the robots' MCP endpoint `robot_control:v1`:
the product's own entry point. Every tool takes `robot`, the robot's name.

The evaluator runs a task with `task_director.run` inside the call: the
endpoint relays each feedback message of the goal as a progress notification
({task, event, activity, details}, `details` as JSON text) and answers once
the task ended. The goal completes only for the outcome success, with the
result message ({task, outcome, summary, result}, `result` the JSON text of
the task's result record); a cancelled goal answers that message as a tool
error. Every other end fails the goal with a failure kind: a verdict
(`task_partial`, `task_failed`, `task_infeasible`, `task_uncertain`), or
`task_stopped`, `task_error`, `task_refused` (the task did not start), or
`rejected` at admission. The result record of every goal that started is in
the details of its last event, `task_ends`. `task_director.abort` stops the
task that runs on the robot, and `task_director.get_state` reads which task
runs. Nothing else of the director is reachable to it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import httpx

from .camera import ROBOT_ENDPOINT
from .mcp import CallResult, McpClient, McpProtocolError, McpToolError, McpTransportError, content_text, protocol_failure, structured_of

STARTED_BY = "evaluation"
TERMINAL_EVENT = "task_ends"
# The failure kinds of a goal whose task ran and ended: the verdicts, and a
# stop or an internal error. The task's result record is in its `task_ends`.
VERDICT_KINDS = frozenset({"task_partial", "task_failed", "task_infeasible", "task_uncertain"})
ENDED_KINDS = VERDICT_KINDS | {"task_stopped", "task_error"}
# The failure kinds of a goal whose task never started.
NOT_STARTED_KINDS = frozenset({"task_refused", "rejected"})
# The endpoint reports progress at least every 5 s; a longer silence than
# this breaks the call.
PROGRESS_SILENCE_S = 60.0
# `task_director.abort` answers once the robot came to rest and the task ended.
ABORT_DEADLINE_S = 120.0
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
    """How one `task_director.run` call ended: the task's result record, or
    the failure of its goal ({outcome, failure_kind, message})."""

    result: dict | None = None
    failure: dict | None = None

    @property
    def task_over(self) -> bool:
        """Whether the answer says the task no longer runs: a result, or a
        failure kind of the director. Any other error (such as a call that
        got no progress for too long) leaves the task's state unknown."""
        return self.result is not None or (self.failure or {}).get("failure_kind") in ENDED_KINDS | NOT_STARTED_KINDS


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
    """The result or the failure that the answer of `task_director.run`
    gives. A result message (success, or a cancelled task as a tool error)
    holds the result record as JSON text."""
    structured = call.structured if isinstance(call.structured, dict) else structured_of(call.raw)
    result = json_object(structured.get("result"))
    if result is not None:
        return RunAnswer(result=result)
    if call.is_error:
        message = str(structured.get("message") or content_text(call.content) or "the tool answered an error")
        return RunAnswer(failure={"outcome": str(structured.get("outcome") or "failed"), "failure_kind": str(structured.get("failure_kind") or "tool_error"), "message": message})
    return RunAnswer(failure={"outcome": "failed", "failure_kind": "protocol", "message": "the answer of task_director.run holds no result"})


class TaskClient:
    def __init__(self, endpoint: str = ROBOT_ENDPOINT, *, transport: httpx.AsyncBaseTransport | None = None, timeout_s: float = READ_DEADLINE_S):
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

    async def get_state(self, robot: str) -> dict:
        """What the robot's director does now (`task_director.get_state`):
        {current_task, instruction, elapsed_s, model_provider}."""
        return await self._tool("task_director.get_state", {"robot": robot}, READ_DEADLINE_S)

    async def abort(self, robot: str, reason: str) -> dict:
        """Stop the task that runs on the robot; answers {success, message,
        aborted_task} once it ended (`task_director.abort`)."""
        return await self._tool("task_director.abort", {"robot": robot, "reason": reason}, ABORT_DEADLINE_S)

    async def run(self, task: str, *, robot: str, options: dict, on_event: Callable[[dict], None], context: list[str] | None = None) -> RunAnswer:
        """Run a task until it ends (`task_director.run`); each feedback
        message goes to `on_event` as it arrives. `options` travel as JSON
        text: the director refuses an unknown option or a value of the wrong
        kind. Raises TaskError when the endpoint refuses the request or the
        call breaks."""
        args: dict = {"robot": robot, "task": task, "started_by": STARTED_BY}
        if options:
            args["options"] = json.dumps(options)
        if context:
            args["context"] = list(context)
        try:
            call = await self.mcp.call_with_progress("task_director.run", args, lambda params: on_event(feedback_of(params)), silence_s=PROGRESS_SILENCE_S)
        except McpProtocolError as error:
            refusal = protocol_failure("task_director.run", error)
            raise TaskError(f"task_director.run: {refusal.outcome} ({refusal.failure_kind}): {refusal.message}", failure_kind=refusal.failure_kind) from error
        except McpTransportError as error:
            raise TaskError(f"task_director.run: {error}", failure_kind="transport", delivered=error.maybe_delivered) from error
        return run_answer(call)
