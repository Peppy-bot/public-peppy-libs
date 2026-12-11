"""The client of the robot's task director on the robots' endpoint, against
the fake director (tests/fakes.py) and scripted answers."""

import json

import httpx
import pytest
from fakes import ENDPOINT, FakeDirector, cell_ends

from intelligence_eval.mcp import CallResult
from intelligence_eval.task_client import TaskClient, TaskError, feedback_of, run_answer


async def test_a_run_sends_the_task_and_relays_each_event():
    brain = FakeDirector(events=[cell_ends({"op": "robot.move_arm", "outcome": "ok", "failure_kind": "", "elapsed_s": 1.0})])
    events = []
    async with brain.client() as client:
        answer = await client.run("Put the apple on the plate.", robot="alpha", options={"max_wall_s": 60, "mode": "direct_tools"}, on_event=events.append, context=["user: hi"])
    assert brain.started == [{"robot": "alpha", "task": "Put the apple on the plate.", "started_by": "evaluation", "options": '{"max_wall_s": 60, "mode": "direct_tools"}', "context": ["user: hi"]}]
    assert [event["event"] for event in events] == ["task_starts", "cell_ends", "task_ends"]
    assert all(event["task"] == FakeDirector.TASK for event in events)
    assert answer.failure is None and answer.result["outcome"] == "success" and answer.result["model"]["director_model"] == "fake-model"
    assert answer.task_over


async def test_a_run_without_options_or_context_sends_neither():
    brain = FakeDirector()
    async with brain.client() as client:
        await client.run("Wave.", robot="beta", options={}, on_event=lambda event: None)
    assert brain.started == [{"robot": "beta", "task": "Wave.", "started_by": "evaluation"}]


async def test_a_verdict_other_than_success_fails_the_call_with_its_kind():
    brain = FakeDirector(outcome="infeasible")
    events = []
    async with brain.client() as client:
        answer = await client.run("Put the moon on the plate.", robot="alpha", options={}, on_event=events.append)
    assert answer.result is None and answer.failure["failure_kind"] == "task_infeasible" and answer.task_over
    assert json.loads(events[-1]["details"])["outcome"] == "infeasible"


async def test_abort_and_get_state_name_the_robot():
    brain = FakeDirector(hold=True)
    brain.running_reads = 1
    async with brain.client() as client:
        assert (await client.get_state("alpha"))["current_task"] == FakeDirector.TASK
        assert await client.abort("alpha", "time is up") == {"success": True, "message": "", "aborted_task": FakeDirector.TASK}
        assert (await client.get_state("alpha"))["current_task"] == ""
    assert brain.aborts == [{"robot": "alpha", "reason": "time is up"}]


async def test_a_request_the_endpoint_refuses_is_a_task_error():
    def handler(request):
        body = json.loads(request.content)
        if body["params"]["name"] == "task_director.run":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32602, "message": "task: empty"}})
        failure = {"outcome": "refused", "failure_kind": "rejected", "message": "no robot gamma"}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {"content": [], "structuredContent": failure, "isError": True}})

    async with TaskClient(ENDPOINT, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(TaskError) as raised:
            await client.run("", robot="alpha", options={}, on_event=lambda event: None)
        assert raised.value.failure_kind == "rejected" and raised.value.delivered
        with pytest.raises(TaskError) as raised:
            await client.abort("gamma", "why")
        assert raised.value.failure_kind == "rejected" and "no robot gamma" in str(raised.value)


def test_the_answer_of_a_run():
    result = {"outcome": "cancelled", "reason": "stopped: time"}
    message = {"task": "t-1", "outcome": "cancelled", "summary": "s", "result": json.dumps(result)}
    cancelled = CallResult.of({"content": [{"type": "text", "text": "the action was cancelled: time"}], "structuredContent": message, "isError": True})
    assert run_answer(cancelled).result == result and run_answer(cancelled).failure is None
    for kind in ("task_partial", "task_failed", "task_infeasible", "task_uncertain", "task_stopped", "task_error", "task_refused"):
        failure = {"outcome": "failed", "failure_kind": kind, "message": "s; why"}
        answer = run_answer(CallResult.of({"content": [{"type": "text", "text": "s; why"}], "structuredContent": failure, "isError": True}))
        assert answer.failure == failure and answer.result is None and answer.task_over
    plain = run_answer(CallResult.of({"content": [{"type": "text", "text": "no progress for 60 s"}], "isError": True}))
    assert plain.failure == {"outcome": "failed", "failure_kind": "tool_error", "message": "no progress for 60 s"} and not plain.task_over
    empty = CallResult.of({"content": [], "structuredContent": {"task": "t-1"}, "isError": False})
    assert run_answer(empty).failure["failure_kind"] == "protocol" and not run_answer(empty).task_over


def test_a_progress_message_that_is_not_feedback_is_kept_as_text():
    assert feedback_of({"message": '{"task": "t-1", "event": "report", "activity": "lifting", "details": ""}'})["activity"] == "lifting"
    assert feedback_of({"message": "half way"}) == {"event": "unreadable", "message": "half way"}
