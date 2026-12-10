"""The fleet of robot_leases:v1 that a node's harness tests script, as the node's follow of
`changes` and its `check_move` read it: one robot, the halt, and the lease of the robot by another
client, at a revision that each step moves on, as the daemon's fleet book moves it (peppy
`crates/core-node-internal/src/services/fleet/book.rs`). control_core::test_support::fleet in
Python. `serve_fleet_changes` and `serve_fleet_check_move` serve it on the fleet mock of the node's
harness.

Each follow of `changes` gives the listing of the fleet as it stands, then each later step in
order. A loss (`ScriptedFleet.lose_follow`) ends each follow that runs once it has given the steps
the feed lets through, and the node's next goal starts a follow at the listing of that moment. A
hold of the feed (`ScriptedFleet.hold_feed`) keeps the steps made under it from every follow that
runs until its release, and `check_move` answers from the newest step: a test holds the feed to
make a change the node has not heard. A silent fleet (`ScriptedFleet.silence`) gives each follow
it starts nothing, until it answers again (`ScriptedFleet.answer_again`) and ends each such follow
as lost. `check_move` keeps each request it answers (`ScriptedFleet.asked`).

Each server takes `peppygen`, the generated package of the node under test, and builds each
message from its modules at link id `fleet`.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import ModuleType
from typing import Any

from control_core_py.robot_leases import ChangeKind, MoveRefusalKind

# How long a mock waits for the next request or goal of the node: longer than any test.
IDLE_S = 3600.0

# The message a lost follow fails with, as `resource_unavailable`.
FOLLOW_LOST = "the scripted fleet lost the follow"

# The reason the fleet ends a follow that the node cancels with.
FOLLOW_CANCELLED = "the node cancelled the follow"

# The launcher of the listed stack, the option of its robot, and the machine of its daemon, of its
# robot and of each lease holder.
_LISTED = "tests"

# The exceptions a failed messaging call of peppylib raises, which a mock pump handles as its Rust
# twin handles an `Err` (peppylib `testing.py`, `_MESSAGING_ERRORS`): a server ends a goal it cannot
# answer at one of them, and any other error surfaces.
_MESSAGING_ERRORS = (ConnectionError, RuntimeError, TimeoutError, ValueError)


@dataclass(frozen=True)
class ScriptedLease:
    """The lease of the robot by another client: its holder and its name."""

    holder: str
    name: str


@dataclass(frozen=True)
class FleetState:
    """How the fleet stands: its revision, the client that halted the stack while it is halted,
    and the lease of the robot by another client."""

    revision: int
    halted_by: str | None
    lease: ScriptedLease | None


@dataclass(frozen=True)
class FleetStep:
    """A feedback of `changes`: the change, its robot (empty for the listing and for a change of
    the halt), and the fleet after it."""

    change: ChangeKind
    robot: str
    state: FleetState


@dataclass(frozen=True)
class FollowLost:
    """The loss of a follow."""


# What a follow gives next: a step, or its loss.
FollowStep = FleetStep | FollowLost


@dataclass(frozen=True)
class ScriptedRefusal:
    """A refusal of `check_move`: its failure kind and its message."""

    kind: MoveRefusalKind
    message: str


@dataclass(frozen=True)
class MoveAsk:
    """A request of `check_move`: the instance or the robot it names. peppy rejects a check_move
    that names both or neither (peppy
    `crates/core-node-internal/src/services/daemon_interfaces/robot_leases.rs:143-144`), so such a
    request fails the test."""

    instance: str | None
    robot: str | None

    def __post_init__(self) -> None:
        assert (self.instance is None) != (self.robot is None), (
            "peppy rejects a check_move that names both or neither of instance and robot: "
            f"instance {self.instance!r}, robot {self.robot!r}"
        )


@dataclass(frozen=True)
class MoveAnswer:
    """An answer of `check_move`: its refusal, None when it allows the move, and the revision it
    reads."""

    refusal: ScriptedRefusal | None
    revision: int


class ScriptedFleet:
    """The fleet of a test, of `robot` at its first revision, with no halt and no lease."""

    def __init__(self, robot: str) -> None:
        self.robot = robot
        # Every step since the fleet opened, its opening listing first.
        self._steps = [FleetStep(ChangeKind.LISTING, "", FleetState(1, None, None))]
        # The first step that a hold of the feed keeps from the follows, while one holds.
        self._held_from: int | None = None
        # The losses of the follow so far.
        self._losses = 0
        # The follows the node started so far.
        self._follows = 0
        # Whether the fleet gives the follows it starts nothing.
        self._silent = False
        # The times the fleet answered again after a silence.
        self._answers = 0
        # Each request of `check_move` so far, in order.
        self._asks: list[MoveAsk] = []
        # Set at the next change of the fleet, then replaced.
        self._changed = asyncio.Event()

    def _now(self) -> FleetState:
        """How the fleet stands now, the steps the feed holds included."""
        return self._steps[-1].state

    def halt(self, by: str) -> None:
        """Halts the stack for `by`, which ends the lease of the robot after it; a halted stack
        changes nothing."""
        if self._now().halted_by is not None:
            return
        self._step(ChangeKind.HALT_START, lambda state: replace(state, halted_by=by))
        if self._now().lease is not None:
            self._step(ChangeKind.LEASE_END, lambda state: replace(state, lease=None))

    def clear_halt(self) -> None:
        """Ends the halt; a stack that is not halted changes nothing."""
        if self._now().halted_by is None:
            return
        self._step(ChangeKind.HALT_END, lambda state: replace(state, halted_by=None))

    def start_lease(self, holder: str, name: str) -> None:
        """Another client, `holder`, takes the lease of the robot under `name`. The daemon refuses
        every lease during a halt, and a lease while another one holds changes holder, so a test
        that scripts either fails."""
        now = self._now()
        assert now.halted_by is None, "the daemon refuses every lease during a halt"
        assert now.lease is None, "the robot's lease is held already"
        lease = ScriptedLease(holder, name)
        self._step(ChangeKind.LEASE_START, lambda state: replace(state, lease=lease))

    def hold_feed(self) -> None:
        """Keeps each step made from now on from every follow that runs until `release_feed`."""
        if self._held_from is None:
            self._held_from = len(self._steps)
        self._notify()

    def release_feed(self) -> None:
        """Lets the steps the feed held through, in order, and each later one."""
        self._held_from = None
        self._notify()

    def lose_follow(self) -> None:
        """Ends each follow that runs, once it has given the steps the feed lets through."""
        self._losses += 1
        self._notify()

    def silence(self) -> None:
        """The fleet falls silent: each follow it starts from now on gives nothing until
        `answer_again`. The follows that run give on."""
        self._silent = True
        self._notify()

    def answer_again(self) -> None:
        """The fleet answers again: each follow it started while silent ends as lost, and each
        later follow gives its listing."""
        self._silent = False
        self._answers += 1
        self._notify()

    def _follow(self) -> _Follow:
        """Starts a follow of the node: its listing reads the fleet as it stands, the steps the
        feed holds included, and the steps after it follow. A silent fleet starts a follow that
        gives nothing."""
        self._follows += 1
        next_step = len(self._steps)
        listing = None if self._silent else FleetStep(ChangeKind.LISTING, "", self._now())
        silent_since = self._answers if self._silent else None
        self._notify()
        return _Follow(self, listing, next_step, self._losses, silent_since)

    async def followed(self, count: int) -> None:
        """Returns once the node has started `count` follows."""
        await self._wait_until(lambda: self._follows >= count)

    def _check_move(self, ask: MoveAsk) -> MoveAnswer:
        """Keeps `ask` and gives the answer of `check_move` now, for the robot of the fleet
        whatever `ask` names: refused with `halted` during a halt, with `leased` while another
        client holds the lease of the robot, in the daemon's words, and allowed otherwise, at the
        newest revision."""
        self._asks.append(ask)
        now = self._now()
        if now.halted_by is not None:
            refusal = ScriptedRefusal(
                MoveRefusalKind.HALTED,
                f"the stack is halted (by {now.halted_by}): no move until the halt is cleared",
            )
        elif now.lease is not None:
            refusal = ScriptedRefusal(
                MoveRefusalKind.LEASED,
                f"robot `{self.robot}` is leased by {now.lease.holder} under the name "
                f"`{now.lease.name}`",
            )
        else:
            refusal = None
        return MoveAnswer(refusal, now.revision)

    def asked(self) -> list[MoveAsk]:
        """Each request of `check_move` so far, in order."""
        return list(self._asks)

    def _let_through(self) -> int:
        """How many steps the feed lets through: every step made before a hold."""
        return len(self._steps) if self._held_from is None else self._held_from

    def _step(self, change: ChangeKind, after: Callable[[FleetState], FleetState]) -> None:
        """Makes the step of `change` that `after` gives from the newest state, at the next
        revision."""
        state = after(self._now())
        robot = "" if change in (ChangeKind.HALT_START, ChangeKind.HALT_END) else self.robot
        self._steps.append(FleetStep(change, robot, replace(state, revision=state.revision + 1)))
        self._notify()

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    async def _wait_until(self, condition: Callable[[], bool]) -> None:
        while not condition():
            await self._changed.wait()


class _Follow:
    """One follow of `changes`: its listing, then each later step the feed lets through, until a
    loss; or, started by a silent fleet, nothing until the fleet answers again or a loss."""

    def __init__(
        self,
        fleet: ScriptedFleet,
        listing: FleetStep | None,
        next_step: int,
        losses: int,
        silent_since: int | None,
    ):
        self._fleet = fleet
        # The listing the follow gives first; None once given, and None for a silent follow.
        self._listing = listing
        # The step this follow gives next.
        self._next_step = next_step
        # The losses before this follow started.
        self._losses = losses
        # For a follow a silent fleet started, the times it answered again before.
        self._silent_since = silent_since

    async def next(self) -> FollowStep:
        """The listing first, then the next step the feed lets through, once there is one; the
        loss once the fleet lost the follow and every step the feed lets through is given. A silent
        follow gives the loss once the fleet answers again or loses it, and nothing before."""
        if self._listing is not None:
            listing, self._listing = self._listing, None
            return listing
        fleet = self._fleet
        await fleet._wait_until(self._ends_its_wait)
        if self._silent_since is not None or fleet._let_through() <= self._next_step:
            return FollowLost()
        step = fleet._steps[self._next_step]
        self._next_step += 1
        return step

    def _ends_its_wait(self) -> bool:
        """Whether the follow has something to give: a loss, a step the feed lets through, or,
        for a silent follow, the fleet's answer."""
        fleet = self._fleet
        if fleet._losses > self._losses:
            return True
        if self._silent_since is not None:
            return fleet._answers > self._silent_since
        return fleet._let_through() > self._next_step


def _feedback(messages: ModuleType, robot: str, step: FleetStep) -> Any:
    """The `changes` feedback of `step`, in the generated `messages` of `changes`: the listing
    lists the robot, simulated, running on the wall clock and with no instance, and its lease, on
    the machine `tests` of the launcher `tests`."""
    state = step.state
    leases = [
        messages.FeedbackMessageListingLeasesItem(
            robot=robot,
            holder=lease.holder,
            holder_core_node=_LISTED,
            name=lease.name,
            open=False,
            giver="",
            giver_core_node="",
            receiver="",
            receiver_core_node="",
        )
        for lease in (state.lease,)
        if lease is not None
    ]
    return messages.FeedbackMessage(
        change=step.change.value,
        robot=step.robot,
        revision=state.revision,
        listing=messages.FeedbackMessageListing(
            version="unknown",
            core_node=_LISTED,
            launcher=_LISTED,
            halted=state.halted_by is not None,
            halted_by=state.halted_by or "",
            robots=[
                messages.FeedbackMessageListingRobotsItem(
                    name=robot,
                    option=_LISTED,
                    core_node=_LISTED,
                    kind="simulated",
                    clock="wall",
                    software="running",
                    robot_commander="",
                    instances=[],
                    contracts=[],
                )
            ],
            leases=leases,
            options=[],
            documents=[],
            nodes=[],
        ),
    )


def serve_fleet_changes(peppygen: ModuleType, changes: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `changes` of `fleet` on `changes`, the action of the fleet mock of the node's
    harness (`mocks.deps.fleet.changes`), until the mock stops. Each goal of the node starts a
    follow, whose feedback is each step it gives, its listing first. A
    silent fleet accepts the goal and gives it nothing. A loss fails the goal with
    `resource_unavailable` and FOLLOW_LOST; a cancel of the node ends it cancelled for
    FOLLOW_CANCELLED. Gives the task that serves."""
    return asyncio.get_running_loop().create_task(_serve_changes(peppygen, changes, fleet))


async def _serve_changes(peppygen: ModuleType, changes: Any, fleet: ScriptedFleet) -> None:
    messages = peppygen.consumed_actions.fleet.changes
    while True:
        try:
            pending = await changes.next_goal(IDLE_S)
        except _MESSAGING_ERRORS:
            return
        try:
            goal = await pending.accept()
        except _MESSAGING_ERRORS:
            continue
        follow = fleet._follow()
        try:
            await _give_steps(messages, fleet.robot, goal, follow)
        except _MESSAGING_ERRORS:
            continue


async def _give_steps(messages: ModuleType, robot: str, goal: Any, follow: _Follow) -> None:
    """Gives `goal` each step of `follow` until its loss or the node's cancel."""
    cancelled = asyncio.ensure_future(goal.cancel_signal())
    try:
        while True:
            given = asyncio.ensure_future(follow.next())
            await asyncio.wait({cancelled, given}, return_when=asyncio.FIRST_COMPLETED)
            if cancelled.done():
                given.cancel()
                await goal.complete_cancelled(FOLLOW_CANCELLED)
                return
            step = given.result()
            if isinstance(step, FollowLost):
                await goal.fail(messages.FailureKind.RESOURCE_UNAVAILABLE, FOLLOW_LOST)
                return
            await goal.publish_feedback(_feedback(messages, robot, step))
    finally:
        cancelled.cancel()


def serve_fleet_check_move(
    peppygen: ModuleType, check_move: Any, fleet: ScriptedFleet
) -> asyncio.Task:
    """Serves the `check_move` of `fleet` on `check_move`, the service of the fleet mock of the
    node's harness (`mocks.deps.fleet.check_move`), until the mock stops: each request gets the
    answer of `check_move` now, for the robot of the fleet whatever the instance or the robot it
    names, and `ScriptedFleet.asked` keeps it. Gives the task that serves."""
    return asyncio.get_running_loop().create_task(_serve_check_move(peppygen, check_move, fleet))


async def _serve_check_move(peppygen: ModuleType, check_move: Any, fleet: ScriptedFleet) -> None:
    messages = peppygen.consumed_services.fleet.check_move
    while True:
        try:
            request, responder = await check_move.next_request(IDLE_S)
        except _MESSAGING_ERRORS:
            return
        answer = fleet._check_move(MoveAsk(request.instance, request.robot))
        refusal = (
            None
            if answer.refusal is None
            else messages.ResponseDataRefusal(
                failure_kind=answer.refusal.kind.value, message=answer.refusal.message
            )
        )
        with contextlib.suppress(*_MESSAGING_ERRORS):
            await responder.respond(messages.ResponseData(refusal=refusal, revision=answer.revision))
