"""One sequence at a time per lane, and the way to stop the one running.

The lanes are the roles (`Role`), because the contracts allow a search
while a manipulation runs: `Role.PERCEPTION` for scan_items and
identify_item, `Role.MANIPULATION` for grab_item, drop_item and
place_item. get_state reports the manipulation lane only; a running search
never appears there, so a caller that reads "identify_item is running" is
never talked out of a grab.

A lane-less job runs beside both lanes and holds neither: switch_model,
which checks the lane of its role itself (`Models.switch`). It gets what a
lane's job gets: the refusal once the sequencer is closed, a token a
cancel sets, and the stop of a shutdown.

A stop is the same whether the goal's own cancel signal came, from its
caller or because its sender is gone, or anyone sent abort: the job's
token is set, the lane's stopper halts the backend and the move in flight,
and the job finishes on its own.

A job leaves its lane before its goal ends (`leave`), so a new goal of
the lane is admitted, and get_state reads no sequence, once the end goes
out, as item_manipulation defines current_action. It is done once its end
has gone out (`finish`): a stop that waits for it answers after the goal's
end, and `ended` waits for the jobs whose end is going out.

`close` is the first thing a shutdown does: from then on every sequence
is refused with "the node is shutting down", so a goal that arrives while
the lanes stop never finds a free lane.

Each refusal here is `precondition_failed`: the goal is valid, and the
state of the brain does not allow it now.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Optional

from .ports import CancelToken, FailureKind, Refusal, Role

Stopper = Callable[[Role], Awaitable[None]]

SHUTTING_DOWN = "the node is shutting down"


@dataclass(eq=False)
class Job:
    # The lane the job runs in, or none for a lane-less job.
    lane: Optional[Role]
    action: str
    started_ns: int
    cancel: CancelToken = field(default_factory=CancelToken)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    # What the sequence found out on its way, in a few words each, for the
    # line its goal leaves in the log (`Brain.run_guarded`).
    notes: list[str] = field(default_factory=list)

    def elapsed_s(self, now_ns: int) -> float:
        return max(0.0, (now_ns - self.started_ns) / 1e9)


class Sequencer:
    def __init__(self, stopper: Optional[Stopper] = None) -> None:
        self._running: dict[Role, Job] = {}
        self._laneless: set[Job] = set()
        # The jobs that left their lane and whose goal's end is going out.
        self._ending: set[Job] = set()
        self._stopper = stopper
        self._closed = False

    def running(self, lane: Role) -> Optional[Job]:
        return self._running.get(lane)

    def check(self, lane: Optional[Role]) -> None:
        """Raises the Refusal `start` would raise for `lane`, and admits
        nothing: a decision checks with it before the goal is accepted."""
        if self._closed:
            raise Refusal(FailureKind.PRECONDITION_FAILED, SHUTTING_DOWN)
        if lane is None:
            return
        running = self._running.get(lane)
        if running is not None:
            raise Refusal(FailureKind.PRECONDITION_FAILED, f"{running.action} is running")

    def start(self, lane: Optional[Role], action: str, now_ns: int) -> Job:
        """Admits a sequence into its lane, or refuses it naming the one
        that runs, as the contracts ask; a lane-less one when `lane` is
        none. Once closed, refuses every one."""
        self.check(lane)
        job = Job(lane=lane, action=action, started_ns=now_ns)
        if lane is None:
            self._laneless.add(job)
        else:
            self._running[lane] = job
        return job

    def close(self) -> None:
        """Refuses every sequence from now on. The ones that run go on
        until they are stopped or end."""
        self._closed = True

    def leave(self, job: Job) -> None:
        """`job` leaves its lane, or the lane-less jobs, as its goal ends: a
        new sequence of the lane is admitted, and the job is ending until
        `finish`."""
        self._drop(job)
        self._ending.add(job)

    def finish(self, job: Job) -> None:
        """`job`'s goal has ended: the job holds no lane and is no longer
        ending, and whoever waits for it goes on."""
        self._drop(job)
        self._ending.discard(job)
        job.done.set()

    def _drop(self, job: Job) -> None:
        if job.lane is None:
            self._laneless.discard(job)
        elif self._running.get(job.lane) is job:
            del self._running[job.lane]

    async def ended(self) -> None:
        """Waits until the end of every job that is ending when it is
        called has gone out."""
        for job in list(self._ending):
            await job.done.wait()

    async def cancel(self, job: Job, reason: str, *, signalled: bool) -> None:
        """Stops one job: sets its token and halts its lane's backend.
        `signalled` says that the goal's own cancel signal stops it."""
        if job.done.is_set():
            return
        job.cancel.cancel(reason, signalled=signalled)
        if job.lane is not None and self._stopper is not None:
            await self._stopper(job.lane)

    async def stop(self, lane: Role, reason: str) -> Optional[str]:
        """abort: stops whatever runs in the lane and waits until it has
        finished, which for manipulation means the robot has come to rest.
        Returns the stopped action's name, or none when the lane was idle."""
        job = self._running.get(lane)
        if job is None:
            return None
        await self.cancel(job, reason, signalled=False)
        await job.done.wait()
        return job.action

    async def stop_laneless(self, reason: str) -> None:
        """Stops every lane-less job and waits until each has finished."""
        jobs = list(self._laneless)
        for job in jobs:
            await self.cancel(job, reason, signalled=False)
        for job in jobs:
            await job.done.wait()
