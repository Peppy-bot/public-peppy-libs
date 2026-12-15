"""Tests of control_core_py_testing.clock: a reading that moves only when the test advances it,
the waits it ends, the awaits it bounds and the steps of a loop on it."""

from __future__ import annotations

import asyncio
import contextlib

import pytest
from control_core_py import runtime

from control_core_py_testing import clock as clock_module
from control_core_py_testing.clock import ManualClock, Step

START_NS = 1_700_000_000_000_000_000
PERIOD_S = 0.1


async def woken_at(clock: ManualClock, deadline_s: float, wakes: list[tuple[float, float]]) -> None:
    """Wait until `deadline_s` on `clock`, then keep the deadline and the reading it woke at."""
    await clock.sleep_until(deadline_s)
    wakes.append((deadline_s, clock.monotonic()))


async def step_loop(clock: ManualClock, steps: list[Step], count: int, between=None) -> None:
    """Take `count` steps of a loop every PERIOD_S on `clock`, keeping each, and await `between()`
    after each when given."""
    loop_steps = clock.steps(PERIOD_S)
    for _ in range(count):
        steps.append(await loop_steps.next_step())
        if between is not None:
            await between()


async def harness_reply() -> None:
    """A reply of a node's harness, which takes more turns of the event loop than an advance gives
    the tasks that can run."""
    for _ in range(100):
        await asyncio.sleep(0)


class Token:
    """A cancellation token the test cancels."""

    def __init__(self) -> None:
        self._cancelled = asyncio.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    async def cancelled(self) -> None:
        await self._cancelled.wait()


async def answer_of(answer: asyncio.Future[str]) -> str:
    return await answer


async def timed_out_at(clock: ManualClock, deadlines: tuple[float, ...], readings: list[float]):
    """Bound an await that never ends by each of `deadlines` on `clock` in turn, keeping the reading
    at each timeout."""
    for deadline_s in deadlines:
        with contextlib.suppress(TimeoutError):
            await clock.timeout_at(deadline_s, asyncio.get_running_loop().create_future())
        readings.append(clock.monotonic())


async def test_the_reading_stands_at_zero_and_the_epoch_time_moves_with_it():
    clock = ManualClock(start_ns=START_NS)
    assert (clock.monotonic(), clock.now_ns(), clock.now()) == (0.0, START_NS, START_NS / 1e9)

    assert await clock.advance(1.5) == 1.5
    assert (clock.monotonic(), clock.now_ns()) == (1.5, START_NS + 1_500_000_000)
    assert clock.now() == (START_NS + 1_500_000_000) / 1e9


async def test_a_clock_is_started_and_never_steps_back():
    clock = ManualClock()
    await clock.started()
    await clock.advance(2.0)
    assert clock.steps_back() == 0


async def test_a_reached_deadline_returns_at_once_and_a_later_one_waits_for_the_advance_to_reach_it():
    clock = ManualClock()
    await clock.sleep_until(0.0)
    wakes: list[tuple[float, float]] = []
    waiting = asyncio.create_task(woken_at(clock, 1.0, wakes))

    await clock.advance(0.5)
    assert not waiting.done(), "the reading is short of the deadline"

    await clock.advance(0.5)
    assert waiting.done()
    assert wakes == [(1.0, 1.0)]


async def test_an_advance_wakes_each_wait_it_reaches_at_its_deadline_soonest_first():
    clock = ManualClock()
    wakes: list[tuple[float, float]] = []
    for deadline_s in (0.3, 0.1, 2.0, 0.2):
        asyncio.create_task(woken_at(clock, deadline_s, wakes))

    assert await clock.advance(1.0) == 1.0
    assert wakes == [(0.1, 0.1), (0.2, 0.2), (0.3, 0.3)]
    await clock.advance(1.0)
    assert wakes[-1] == (2.0, 2.0)


async def test_a_deadline_within_a_microsecond_of_the_reading_is_reached():
    clock = ManualClock()
    wakes: list[tuple[float, float]] = []
    asyncio.create_task(woken_at(clock, 1.0 + 0.5e-6, wakes))
    await clock.advance(1.0)
    assert wakes == [(1.0 + 0.5e-6, 1.0)]

    asyncio.create_task(woken_at(clock, 2.0 + 2e-6, wakes))
    await clock.advance(1.0)
    assert len(wakes) == 1, "the deadline lies past a microsecond of the reading"


async def test_a_cancelled_wait_ends_without_a_wake():
    clock = ManualClock()
    wakes: list[tuple[float, float]] = []
    waiting = asyncio.create_task(woken_at(clock, 1.0, wakes))
    await asyncio.sleep(0)
    waiting.cancel()
    await clock.advance(2.0)
    assert waiting.cancelled()
    assert wakes == []


async def test_an_await_that_ends_before_its_deadline_gives_its_result():
    clock = ManualClock()
    answer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    bounded = asyncio.create_task(clock.timeout_at(1.0, answer))
    await clock.advance(0.5)
    answer.set_result("answered")
    assert await bounded == "answered"


async def test_an_await_still_running_at_its_deadline_is_cancelled_and_times_out():
    clock = ManualClock()
    answer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    bounded = asyncio.create_task(clock.timeout_at(1.0, answer_of(answer)))

    await clock.advance(0.9)
    assert not bounded.done(), "the reading is short of the deadline"

    await clock.advance(0.1)
    with pytest.raises(TimeoutError, match="deadline 1.0"):
        await bounded
    assert answer.cancelled()


async def test_a_result_already_there_at_the_deadline_wins():
    clock = ManualClock()
    answer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    answer.set_result("ready")
    await clock.advance(2.0)
    assert await clock.timeout_at(1.0, answer) == "ready"


async def test_an_advance_lets_a_woken_task_reach_its_next_wait_through_a_timed_out_await():
    clock = ManualClock()
    readings: list[float] = []
    asyncio.create_task(timed_out_at(clock, (0.1, 0.2), readings))
    await clock.advance(0.2)
    assert readings == [0.1, 0.2]


@pytest.mark.parametrize("deadline_s", [float("nan"), float("inf")])
async def test_a_deadline_that_is_not_finite_is_refused(deadline_s):
    clock = ManualClock()
    with pytest.raises(ValueError, match="deadline_s"):
        await clock.sleep_until(deadline_s)
    answer: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    with pytest.raises(ValueError, match="deadline_s"):
        await clock.timeout_at(deadline_s, answer)
    assert answer.cancelled()


@pytest.mark.parametrize("seconds", [-0.1, float("nan"), float("inf")])
async def test_an_advance_backwards_or_by_no_finite_span_is_refused(seconds):
    clock = ManualClock()
    with pytest.raises(ValueError, match="seconds"):
        await clock.advance(seconds)
    assert clock.monotonic() == 0.0


async def test_a_loop_on_time_takes_each_step_at_its_deadline_within_one_advance():
    clock = ManualClock()
    steps: list[Step] = []
    loop = asyncio.create_task(step_loop(clock, steps, 3))
    await clock.advance(3 * PERIOD_S)
    assert loop.done()
    assert steps == [Step(pytest.approx(n * PERIOD_S), 0.0) for n in (1, 2, 3)]
    assert clock.steps(PERIOD_S).period == PERIOD_S


async def test_a_step_asked_past_its_deadline_comes_at_once_with_its_lateness_and_the_deadlines_start_again():
    clock = ManualClock()
    loop_steps = clock.steps(PERIOD_S)
    await clock.advance(0.25)
    assert await loop_steps.next_step() == Step(0.25, pytest.approx(0.15))

    following = asyncio.create_task(loop_steps.next_step())
    await clock.advance(PERIOD_S)
    assert following.done()
    assert following.result() == Step(pytest.approx(0.25 + PERIOD_S), 0.0)


@pytest.mark.parametrize("period_s", [0.0, -0.1, float("nan"), float("inf")])
async def test_a_period_that_is_not_finite_and_above_zero_is_refused(period_s):
    with pytest.raises(ValueError, match="period_s"):
        ManualClock().steps(period_s)


async def test_a_late_step_lets_the_other_tasks_that_can_run_go_first():
    clock = ManualClock()
    loop_steps = clock.steps(PERIOD_S)
    await clock.advance(2 * PERIOD_S)
    ran: list[str] = []

    async def other() -> None:
        ran.append("other")

    asyncio.create_task(other())
    await loop_steps.next_step()
    assert ran == ["other"]


async def test_an_advance_waits_for_its_parked_tasks_to_come_back_to_the_clock_before_each_move():
    clock = ManualClock()
    steps: list[Step] = []
    loop = asyncio.create_task(step_loop(clock, steps, 2, between=harness_reply))
    await clock.advance(2 * PERIOD_S, parked=[loop])
    assert steps == [Step(PERIOD_S, 0.0), Step(2 * PERIOD_S, 0.0)]
    assert loop.done(), "the advance waits for its parked tasks to end"


async def test_a_parked_task_that_never_comes_back_to_the_clock_fails_the_advance(monkeypatch):
    monkeypatch.setattr(clock_module, "PARK_TIMEOUT_S", 0.01)
    clock = ManualClock()
    stuck = asyncio.create_task(answer_of(asyncio.get_running_loop().create_future()))
    with pytest.raises(AssertionError, match="never came back to the clock"):
        await clock.advance(PERIOD_S, parked=[stuck])
    assert clock.monotonic() == 0.0
    stuck.cancel()


async def test_a_parked_task_waits_on_the_clock_while_it_awaits_a_bound_on_it():
    clock = ManualClock()
    readings: list[float] = []

    async def bounded_then_reply() -> None:
        await timed_out_at(clock, (1.0,), readings)
        await harness_reply()

    task = asyncio.create_task(bounded_then_reply())
    await clock.advance(1.0, parked=[task])
    assert readings == [1.0]
    assert task.done(), "the advance waits for its parked task to end after the timeout"


async def test_a_late_step_cancelled_at_its_turn_moves_no_deadline():
    clock = ManualClock()
    loop_steps = clock.steps(PERIOD_S)
    await clock.advance(0.25)
    stepping = asyncio.create_task(loop_steps.next_step())
    await asyncio.sleep(0)
    stepping.cancel()
    await asyncio.wait([stepping])
    await clock.advance(0.05)
    following = asyncio.create_task(loop_steps.next_step())
    await clock.advance(0.0)
    assert following.done(), "the deadline stands where the cancelled step found it"
    assert following.result() == Step(0.3, pytest.approx(0.2))


async def test_a_parked_task_whose_wait_was_cancelled_is_waited_for_until_it_waits_again_or_ends():
    clock = ManualClock()
    replied_at: list[float] = []

    async def cancelled_out_of_its_wait() -> None:
        with contextlib.suppress(asyncio.CancelledError):
            await clock.sleep_until(5.0)
        await harness_reply()
        replied_at.append(clock.monotonic())

    task = asyncio.create_task(cancelled_out_of_its_wait())
    await asyncio.sleep(0)
    task.cancel()
    await clock.advance(1.0, parked=[task])
    assert replied_at == [0.0]


async def test_a_loop_on_runtime_steps_counts_as_parked_and_its_stopped_wait_loses_no_step():
    clock = ManualClock()
    token = Token()
    loop_steps = clock.steps(PERIOD_S)
    steps: list[Step] = []

    async def loop() -> None:
        async for step in runtime.steps(loop_steps, token):
            steps.append(step)
            await harness_reply()

    task = asyncio.create_task(loop())
    await clock.advance(2 * PERIOD_S, parked=[task])
    assert steps == [Step(PERIOD_S, 0.0), Step(2 * PERIOD_S, 0.0)]

    token.cancel()
    await clock.advance(0.0, parked=[task])
    assert task.done()
    following = asyncio.create_task(loop_steps.next_step())
    await clock.advance(PERIOD_S)
    assert following.result() == Step(pytest.approx(3 * PERIOD_S), 0.0)
