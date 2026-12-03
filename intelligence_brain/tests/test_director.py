"""The Director loop against a scripted model: no provider, no robot."""

import asyncio

import numpy as np

from intelligence_brain.director import CellView, Director, DirectorConfig
from intelligence_brain.model import ModelTurn, ToolCall, Usage


class ScriptedModel:
    """Answers each round with the next scripted list of tool calls."""

    model = "scripted"

    def __init__(self, rounds, refusal_at=None):
        self.rounds = list(rounds)
        self.refusal_at = refusal_at
        self.seen = []

    async def complete(self, *, system, messages, tools, max_tokens):
        self.seen.append(messages[-1])
        index = len(self.seen)
        if self.refusal_at == index:
            return ModelTurn(content=[], text="", tool_calls=[], stop_reason="refusal", usage=Usage(calls=1), model="scripted", refusal="declined")
        calls = self.rounds.pop(0)
        content = [{"type": "tool_use", "id": f"t{index}_{n}", "name": name, "input": args} for n, (name, args) in enumerate(calls)]
        return ModelTurn(
            content=content,
            text="",
            tool_calls=[ToolCall(id=f"t{index}_{n}", name=name, input=args) for n, (name, args) in enumerate(calls)],
            stop_reason="tool_use",
            usage=Usage(calls=1, input_tokens=10, output_tokens=5),
            model="scripted",
        )


def finish(outcome="success"):
    return ("finish", {"outcome": outcome, "summary": "done", "evidence": "measured"})


def cell(code):
    return ("python", {"code": code})


async def run(model, views, *, budget=lambda: None, cancel=None, config=None):
    queue = list(views)

    async def run_cell(code):
        return queue.pop(0)

    director = Director(model, config or DirectorConfig(max_rounds=6))
    return await director.run(
        system="system",
        first_message=[{"type": "text", "text": "task"}],
        run_cell=run_cell,
        cancel=cancel or asyncio.Event(),
        budget_left=budget,
    )


async def test_success_after_observation_is_accepted():
    model = ScriptedModel([[cell("move")], [cell("look")], [finish()]])
    views = [CellView("moved", moved_robot=True), CellView("looked", observed_after_motion=True)]
    result = await run(model, views)
    assert result.outcome == "success"
    assert result.rounds == 3
    assert result.reason == "finish"
    assert result.usage.calls == 3


async def test_success_right_after_motion_is_rejected_once():
    model = ScriptedModel([[cell("move")], [finish()], [cell("look")], [finish()]])
    views = [CellView("moved", moved_robot=True), CellView("looked", observed_after_motion=True)]
    result = await run(model, views)
    assert result.outcome == "success"
    rejection = model.seen[2]["content"][0]
    assert rejection["is_error"] is True
    assert "fresh observation" in rejection["content"]


async def test_second_unverified_success_is_recorded_as_such():
    model = ScriptedModel([[cell("move")], [finish()], [finish()]])
    result = await run(model, [CellView("moved", moved_robot=True)])
    assert result.outcome == "success"
    assert result.reason == "finish without an observation after the last motion"


async def test_infeasible_needs_no_observation():
    model = ScriptedModel([[cell("move")], [finish("infeasible")]])
    result = await run(model, [CellView("moved", moved_robot=True)])
    assert result.outcome == "infeasible"


async def test_cell_images_reach_the_model_as_image_blocks():
    model = ScriptedModel([[cell("show")], [finish("uncertain")]])
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    await run(model, [CellView("shown", images=[(image, "chest")], observed_after_motion=True)])
    blocks = model.seen[1]["content"][0]["content"]
    kinds = [block["type"] for block in blocks]
    assert kinds == ["text", "text", "image"]
    assert blocks[2]["source"]["media_type"] == "image/jpeg"


async def test_spent_budget_stops_the_loop():
    model = ScriptedModel([[cell("a")], [cell("b")]])
    calls = {"n": 0}

    def budget():
        calls["n"] += 1
        return "robot actions" if calls["n"] > 1 else None

    result = await run(model, [CellView("a")], budget=budget)
    assert result.outcome == "failed"
    assert result.reason == "budget: robot actions"


async def test_cancel_before_a_round_ends_the_task_cancelled():
    cancel = asyncio.Event()
    cancel.set()
    result = await run(ScriptedModel([]), [], cancel=cancel)
    assert result.outcome == "cancelled"


async def test_refusal_ends_the_task_failed():
    result = await run(ScriptedModel([], refusal_at=1), [])
    assert result.outcome == "failed"
    assert result.reason.startswith("refusal")


async def test_round_limit():
    model = ScriptedModel([[cell("a")]] * 3)
    result = await run(model, [CellView("a")] * 3, config=DirectorConfig(max_rounds=3))
    assert result.outcome == "failed"
    assert result.reason == "round limit"
