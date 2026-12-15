"""The instance's clock in a test (`ManualClock`): the methods of peppylib's `PeppyClock` that a node
reads, on a reading that moves only when the test advances it, with the steps of a loop on it
(`Steps`), each a `Step` with the fields of peppylib's `Step`."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import math
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass, field
from typing import TypeVar

_T = TypeVar("_T")

# A deadline within this of the reading counts as reached, as on a simulated domain's clock (s).
REACHED_WITHIN_S = 1e-6

# How long an advance waits on the machine's clock for its parked tasks to wait on the clock or
# end: a hang guard, after which the advance fails the test (s).
PARK_TIMEOUT_S = 10.0

# The turns of the event loop each task that can run gets to reach its next wait. A turn runs the
# callbacks ready at its start, and an ended wait reaches its task through a few of them.
_SETTLE_TURNS = 20

_NS_PER_S = 1_000_000_000


@dataclass(frozen=True)
class Step:
    """One step of a loop, with the fields of peppylib's `Step`: the time it stands for on the
    clock's `monotonic()`, and how far past its deadline the loop took it, `0.0` for a step on
    time."""

    at: float
    late: float


@dataclass(frozen=True, order=True)
class _Wait:
    """A wait on the clock, ordered by its deadline, then by its place among the waits of that
    deadline: the task that waits and the future that ends the wait."""

    deadline_s: float
    order: int
    task: asyncio.Task[object] | None = field(compare=False)
    wake: asyncio.Future[None] = field(compare=False)


async def _run_ready_tasks() -> None:
    """Let each task that can run reach its next wait."""
    for _ in range(_SETTLE_TURNS):
        await asyncio.sleep(0)


class Steps:
    """The steps of a loop every `period` seconds on a `ManualClock`, by the rule of
    `PeppyClock.wall()`'s steps: the deadlines lie one period apart from one period after the steps
    were made. A step on time comes at its deadline, with `at` the deadline and `late` zero; a
    deadline that has passed when the loop asks gives the step after one turn of the event loop,
    with `at` the time the loop asked and `late` how far past, and the deadlines start again from
    then. A cancelled `next_step` moves nothing."""

    def __init__(self, clock: ManualClock, period_s: float) -> None:
        self._clock = clock
        self._period_s = period_s
        self._last_s = clock.monotonic()

    @property
    def period(self) -> float:
        """The period the loop steps on, in seconds."""
        return self._period_s

    async def next_step(self) -> Step:
        """Wait for the loop's next step."""
        deadline_s = self._last_s + self._period_s
        now_s = self._clock.monotonic()
        if deadline_s < now_s:
            # The turn lets the other tasks run while the loop's body overruns its period.
            await asyncio.sleep(0)
            self._last_s = now_s
            return Step(now_s, now_s - deadline_s)
        await self._clock.sleep_until(deadline_s)
        self._last_s = deadline_s
        return Step(deadline_s, 0.0)


class ManualClock:
    """The instance's clock in a test, with the methods of peppylib's `PeppyClock` that a node
    reads: its `monotonic()` reading stands at 0.0 until the test moves it with `advance`, and
    `now_ns()` reads `start_ns` plus the reading. A wait ends once the reading comes within
    `REACHED_WITHIN_S` of its deadline. A task waits on this clock while it awaits `sleep_until`
    or `timeout_at`, as it does for a step on time of `steps`."""

    def __init__(self, start_ns: int = 0) -> None:
        self._start_ns = start_ns
        self._reading_s = 0.0
        # The waits that have not ended, soonest first.
        self._waits: list[_Wait] = []
        self._order = itertools.count()
        # Set at each wait that starts.
        self._arrival = asyncio.Event()

    def monotonic(self) -> float:
        """The reading in seconds."""
        return self._reading_s

    def now_ns(self) -> int:
        """The time in nanoseconds since the Unix epoch: `start_ns` plus the reading."""
        return self._start_ns + round(self._reading_s * _NS_PER_S)

    def now(self) -> float:
        """The time in seconds since the Unix epoch: `now_ns()` in seconds."""
        return self.now_ns() / _NS_PER_S

    async def sleep_until(self, deadline_s: float) -> None:
        """Wait until the reading reaches `deadline_s`. Raises `ValueError` on a deadline that is
        not finite."""
        await self._wait_until(deadline_s, asyncio.current_task())

    async def _wait_until(self, deadline_s: float, task: asyncio.Task[object] | None) -> None:
        """`sleep_until`, with `task` the task that waits on this clock."""
        if not math.isfinite(deadline_s):
            raise ValueError(f"deadline_s must be a finite number of seconds, got {deadline_s}")
        if self._reached(deadline_s):
            return
        wait = _Wait(
            deadline_s,
            next(self._order),
            task,
            asyncio.get_running_loop().create_future(),
        )
        heapq.heappush(self._waits, wait)
        self._arrival.set()
        await wait.wake

    async def timeout_at(self, deadline_s: float, awaitable: Awaitable[_T]) -> _T:
        """`PeppyClock.timeout_at` on this clock: the result of `awaitable` when it completes
        before the reading reaches `deadline_s`, a result already there when the deadline comes
        included; else it cancels the awaitable and raises `TimeoutError`. Raises `ValueError` on
        a deadline that is not finite."""
        work = asyncio.ensure_future(awaitable)
        deadline = asyncio.ensure_future(self._wait_until(deadline_s, asyncio.current_task()))
        try:
            await asyncio.wait((work, deadline), return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                # Raises the ValueError of a deadline that is not finite.
                deadline.result()
                work.cancel()
                await asyncio.wait((work,))
        finally:
            deadline.cancel()
            work.cancel()
        if work.cancelled():
            raise TimeoutError(f"monotonic() reached the deadline {deadline_s} first")
        return work.result()

    async def started(self) -> None:
        """Return at once: the clock has time to give from the start."""
        return None

    def steps_back(self) -> int:
        """How many ticks came before the tick before them: `0`, as the reading only moves on."""
        return 0

    def steps(self, period_s: float) -> Steps:
        """The steps of a loop that runs every `period_s` seconds on this clock. Raises
        `ValueError` on a period that is not a finite number of seconds longer than zero."""
        if not (math.isfinite(period_s) and period_s > 0.0):
            raise ValueError(
                f"period_s must be a finite number of seconds longer than zero, got {period_s}"
            )
        return Steps(self, period_s)

    async def advance(self, seconds: float, *, parked: Iterable[asyncio.Task] = ()) -> float:
        """Move the reading on by `seconds` through each deadline on the way, soonest first, and
        answer the new reading. Before each move every task that can run reaches its next wait
        and each task of `parked` waits on this clock or ends; at each deadline the waits it
        reaches end. A wait that a woken task starts ends in turn when the move reaches its
        deadline. Raises `ValueError` on `seconds` that are not a finite number at or above zero,
        and `AssertionError` once a task of `parked` has neither waited on this clock nor ended
        within `PARK_TIMEOUT_S` of the machine's clock."""
        if not (math.isfinite(seconds) and seconds >= 0.0):
            raise ValueError(f"seconds must be a finite number at or above zero, got {seconds}")
        parked_tasks = tuple(parked)
        target_s = self._reading_s + seconds
        await self._settle(parked_tasks)
        while self._waits and self._waits[0].deadline_s <= target_s + REACHED_WITHIN_S:
            self._reading_s = min(self._waits[0].deadline_s, target_s)
            self._end_reached_waits()
            await self._settle(parked_tasks)
        self._reading_s = target_s
        return target_s

    def _reached(self, deadline_s: float) -> bool:
        return deadline_s <= self._reading_s + REACHED_WITHIN_S

    def _end_reached_waits(self) -> None:
        """End each wait the reading reaches; a cancelled wait has ended already."""
        while self._waits and self._reached(self._waits[0].deadline_s):
            wake = heapq.heappop(self._waits).wake
            if not wake.done():
                wake.set_result(None)

    async def _settle(self, parked: tuple[asyncio.Task, ...]) -> None:
        """Let each task that can run reach its next wait, then wait until each task of `parked`
        waits on this clock or has ended."""
        await _run_ready_tasks()
        try:
            await asyncio.wait_for(self._until_parked(parked), PARK_TIMEOUT_S)
        except TimeoutError:
            raise AssertionError(
                f"these parked tasks never came back to the clock: {self._away(parked)}"
            ) from None

    async def _until_parked(self, parked: tuple[asyncio.Task, ...]) -> None:
        """Wait until each task of `parked` waits on this clock or has ended: look again at each
        wait that starts and at each end of a task."""
        while away := self._away(parked):
            self._arrival.clear()
            arrival = asyncio.ensure_future(self._arrival.wait())
            try:
                await asyncio.wait((arrival, *away), return_when=asyncio.FIRST_COMPLETED)
            finally:
                arrival.cancel()

    def _away(self, parked: tuple[asyncio.Task, ...]) -> list[asyncio.Task]:
        """The tasks of `parked` that run, and do not wait on this clock."""
        waiting = {wait.task for wait in self._waits if not wait.wake.done()}
        return [task for task in parked if not task.done() and task not in waiting]
