"""The client of the Brain's task_controls endpoint, against the fake
director (tests/fakes.py) and scripted answers."""

import json

import httpx
import pytest
from fakes import FakeDirector, cell_ends

from intelligence_eval.mcp import CallResult
from intelligence_eval.task_client import TaskClient, TaskError, feedback_of, run_answer


async def test_a_run_sends_the_task_and_relays_each_event():
    brain = FakeDirector(events=[cell_ends({"op": "robot.move_arm", "outcome": "ok", "failure_kind": "", "elapsed_s": 1.0})])
    events = []
    async with brain.client() as client:
        answer = await client.run("Put the apple on the plate.", robot="alpha", options={"max_wall_s": 60, "mode": "direct_tools"}, on_event=events.append, context=["user: hi"])
    assert brain.started == [{"task": "Put the apple on the plate.", "robot": "alpha", "started_by": "evaluation", "options": '{"max_wall_s": 60, "mode": "direct_tools"}', "context": ["user: hi"]}]
    assert [event["event"] for event in events] == ["task_starts", "cell_ends", "task_ends"]
    assert all(event["task"] == FakeDirector.TASK for event in events)
    assert answer.failure is None and answer.result["outcome"] == "success" and answer.result["model"]["director_model"] == "fake-model"


async def test_a_run_without_options_or_context_sends_neither():
    brain = FakeDirector()
    async with brain.client() as client:
        await client.run("Wave.", robot="beta", options={}, on_event=lambda event: None)
    assert brain.started == [{"task": "Wave.", "robot": "beta", "started_by": "evaluation"}]


async def test_the_services_of_a_task():
    brain = FakeDirector(hold=True)
    async with brain.client() as client:
        assert await client.tasks() == [{"task": FakeDirector.TASK, "state": "ended"}]
        assert await client.stop(FakeDirector.TASK, "time is up") == {"stopped": True, "state": "ended"}
        status = await client.status(FakeDirector.TASK)
    assert brain.stops == [{"task": FakeDirector.TASK, "reason": "time is up"}]
    assert status["state"] == "ended" and status["details"]["outcome"] == "cancelled"


async def test_a_request_the_endpoint_refuses_is_a_task_error():
    def handler(request):
        body = json.loads(request.content)
        if body["params"]["name"] == "task.run":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32602, "message": "task: empty"}})
        failure = {"outcome": "failed", "failure_kind": "rejected", "message": "no task t-9"}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [], "structuredContent": failure, "isError": True}})

    async with TaskClient("http://director/task_controls/v1/mcp", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TaskError) as raised:
            await client.run("", robot="alpha", options={}, on_event=lambda event: None)
        assert raised.value.failure_kind == "rejected" and raised.value.delivered
        with pytest.raises(TaskError) as raised:
            await client.stop("t-9", "why")
        assert raised.value.failure_kind == "rejected" and "no task t-9" in str(raised.value)


def test_the_answer_of_a_run():
    result = {"outcome": "cancelled", "reason": "stopped: time"}
    message = {"task": "t-1", "outcome": "cancelled", "summary": "s", "result": json.dumps(result)}
    cancelled = CallResult.of({"content": [{"type": "text", "text": "the action was cancelled: time"}], "structuredContent": message, "isError": True})
    assert run_answer(cancelled).result == result and run_answer(cancelled).failure is None
    failure = {"outcome": "failed", "failure_kind": "task_stopped", "message": "the stack was halted"}
    stopped = CallResult.of({"content": [{"type": "text", "text": "task_stopped: the stack was halted"}], "structuredContent": failure, "isError": True})
    assert run_answer(stopped).failure == failure and run_answer(stopped).result is None
    plain = CallResult.of({"content": [{"type": "text", "text": "deadline exceeded"}], "isError": True})
    assert run_answer(plain).failure == {"outcome": "failed", "failure_kind": "tool_error", "message": "deadline exceeded"}
    empty = CallResult.of({"content": [], "structuredContent": {"task": "t-1"}, "isError": False})
    assert run_answer(empty).failure["failure_kind"] == "protocol"


def test_a_progress_message_that_is_not_feedback_is_kept_as_text():
    assert feedback_of({"message": '{"task": "t-1", "event": "report", "message": "lifting", "details": ""}'})["message"] == "lifting"
    assert feedback_of({"message": "half way"}) == {"event": "unreadable", "message": "half way"}
