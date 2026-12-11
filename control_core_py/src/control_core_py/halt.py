"""The halt of the stack as a robot's backbone reads it: the gate that holds the robot while the
stack is halted and while the backbone has no fleet listing, fed by the backbone's follow of
robot_leases' `changes` and by its `check_move` answers, the reason and the refusal each hold
gives, and the follow of `changes` itself. control_core::halt in Python.

Each feedback of `changes` gives the listing after its change, and the listing says whether the
stack is halted and which client halted it. The gate keeps the newest reading of the halt: the
listing that starts each follow starts the order of revisions afresh, and a later change counts
when its revision is later than the newest reading's. A `check_move` answer reads the stack clear
at its revision unless it is refused with `halted`, and counts as a change at that revision, so a
halted feedback of that revision or earlier changes nothing: the daemon refuses every move with
`halted` during a halt, and a `leased` or `not_leased` refusal answers for the robot's lease. A
`halted` refusal names no client, and the feed gives the halt and the client that made it. A check
counts only under the follow it was asked under (`HaltGate.ticket`): the revisions of a daemon
start again at its boot (peppy `crates/core-node-internal/src/services/fleet/book.rs:173-174`),
and peppy's MCP server drops a clearance whose follow changed
(`crates/mcp-server-internal/src/moves.rs:140-143`).

The gate holds the robot while the newest reading says the stack is halted, and while it has no
reading: from its start until the first listing, and from each loss of the feed until the listing
of the next follow, as a lock of ROS twist_mux counts as locked before its first message and once
its topic is silent for its timeout (twist_mux a8225e2
`include/twist_mux/topic_handle.hpp:85, 109-113, 285-288`). Each write that starts or ends the
hold gives its `HoldEdge`, the start with the state it holds in, so the backbone acts once at
each, and `HaltGate.first_listing` returns at the first listing, for a backbone that serves
nothing before it.

`follow_fleet_changes` follows `changes` into the gate, again FOLLOW_RETRY_S after a start that
failed and after each follow that ended, and `confirm_fleet_halt` asks `check_move` by the node's
own instance and counts the answer under the ticket read before the ask, each through the node's
generated package.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from types import ModuleType
from typing import Any

from control_core_py.robot_leases import (
    ChangeKind,
    MoveRefusalKind,
    UnknownChangeKind,
    UnknownMoveRefusalKind,
)
from control_core_py.runtime import Latch, _unless_cancelled, log

# Why a backbone holds its robot while it has no fleet listing: the message of the
# `resource_unavailable` refusal that limb_motion, postures and base_motion state.
NO_LISTING_REASON = (
    "the backbone has no fleet listing: it holds the robot until the daemon answers; after a"
    " restart of the coordinator's daemon, launch the robot on its machine again from the"
    " coordinator (`peppy stack launch LAUNCHER --place NAME@CORE_NODE`, or `--join"
    " OPTION:NAME@CORE_NODE` for a robot that joined); `peppy fleet list` tells whether the stack"
    " is halted or the backbone has no fleet listing"
)

# How long a follow of `changes` waits for the daemon to answer its start and its cancel: the 2 s
# of waldo_commander's and xr_commander's calls of the fleet.
FOLLOW_CALL_TIMEOUT_S = 2.0

# How long a follow of `changes` waits after a start that failed, and after a follow that ended,
# before it starts again.
FOLLOW_RETRY_S = 1.0


def halt_reason(by: str) -> str:
    """How a halt of the stack by the client `by` is said:
    `the stack is halted by <by> until peppy fleet clear-halt`, and
    `the stack is halted until peppy fleet clear-halt` for an empty `by`."""
    if not by:
        return "the stack is halted until peppy fleet clear-halt"
    return f"the stack is halted by {by} until peppy fleet clear-halt"


@dataclass(frozen=True)
class HaltReading:
    """What one answer of the daemon reads of the halt: the revision of the fleet it reads, and
    the client that halted the stack, None while the stack is not halted."""

    revision: int
    halted_by: str | None


@dataclass(frozen=True)
class Listing:
    """The listing that starts a follow of `changes`."""

    reading: HaltReading


@dataclass(frozen=True)
class Change:
    """A later change of a follow of `changes`, with the listing after it."""

    reading: HaltReading


@dataclass(frozen=True)
class Lost:
    """The follow of `changes` ended or failed."""


# What a follow of `changes` gives the gate.
FeedEvent = Listing | Change | Lost


def parse_feed_event(change: str, revision: int, halted: bool, halted_by: str) -> FeedEvent:
    """The event of a `changes` feedback that names `change`, made at `revision` (for `listing`,
    the revision of the listing), with the `halted` and `halted_by` of the listing after it.
    Raises UnknownChangeKind for a change robot_leases does not name."""
    reading = HaltReading(revision, halted_by if halted else None)
    if ChangeKind.parse(change) == ChangeKind.LISTING:
        return Listing(reading)
    return Change(reading)


@dataclass(frozen=True)
class MoveCheck:
    """A `check_move` answer: the revision of the fleet it reads, and the kind of its refusal,
    None when it allows the move."""

    revision: int
    refusal: MoveRefusalKind | None

    @classmethod
    def parse(cls, revision: int, failure_kind: str | None) -> MoveCheck:
        """The answer at `revision` whose refusal names `failure_kind`, None when it allows the
        move. Raises UnknownMoveRefusalKind for a kind robot_leases does not name."""
        refusal = None if failure_kind is None else MoveRefusalKind.parse(failure_kind)
        return cls(revision, refusal)


def _reading_of(check: MoveCheck) -> HaltReading | None:
    """What `check` reads of the halt: the stack clear at its revision, unless it is refused with
    `halted`."""
    if check.refusal == MoveRefusalKind.HALTED:
        return None
    return HaltReading(check.revision, None)


@dataclass(frozen=True)
class FollowTicket:
    """The follow of `changes` a `check_move` is asked under, read from the gate before the ask
    (`HaltGate.ticket`): the gate's count of the listings of its feed, each the start of a follow.
    A loss needs no count of its own: the gate has no reading after it until the listing of the
    next follow."""

    generation: int


@dataclass(frozen=True)
class Clear:
    """The stack is not halted: the robot moves."""


@dataclass(frozen=True)
class Halted:
    """The client `by` halted the stack."""

    by: str


@dataclass(frozen=True)
class NoListing:
    """The gate has no fleet listing: from its start until the first listing, and from each loss
    of the feed until the listing of the next follow."""


# Whether the gate holds the robot, and why.
HaltState = Clear | Halted | NoListing


class HoldRefusalKind(StrEnum):
    """The failure kind a goal is refused with while the gate holds, by the value the contracts
    name it by."""

    # The stack is halted.
    HALTED = "halted"
    # The gate has no fleet listing.
    RESOURCE_UNAVAILABLE = "resource_unavailable"


@dataclass(frozen=True)
class HoldRefusal:
    """The refusal of a goal while the gate holds: its failure kind and its message."""

    kind: HoldRefusalKind
    message: str


def refusal(state: HaltState) -> HoldRefusal | None:
    """The refusal of a goal while the gate holds in `state`: `halted` while the stack is halted
    and `resource_unavailable` with NO_LISTING_REASON while the gate has no listing, as
    limb_motion, postures and base_motion state; None while the stack is clear."""
    match state:
        case Clear():
            return None
        case Halted(by=by):
            return HoldRefusal(HoldRefusalKind.HALTED, halt_reason(by))
        case NoListing():
            return HoldRefusal(HoldRefusalKind.RESOURCE_UNAVAILABLE, NO_LISTING_REASON)


def hold_reason(state: HaltState) -> str | None:
    """Why a gate in `state` holds the robot, as a refusal of a goal or a stop of a move says it;
    None while the stack is clear."""
    held = refusal(state)
    return None if held is None else held.message


@dataclass(frozen=True)
class Entered:
    """The hold starts, in the state it holds in, Halted or NoListing: the robot stops moving."""

    state: HaltState


@dataclass(frozen=True)
class Cleared:
    """The hold ends: the robot may move again."""


# A start or an end of the gate's hold of the robot.
HoldEdge = Entered | Cleared


@dataclass(frozen=True)
class _Feed:
    """What the gate keeps of its feed: the newest reading of the halt, None from the gate's start
    until the first listing and from each loss of the feed until the listing of the next follow;
    and the listings since the gate's start, the follow a check is asked under."""

    newest: HaltReading | None = None
    generation: int = 0

    def after(self, event: FeedEvent) -> _Feed:
        """The feed after `event`."""
        match event:
            case Listing(reading=listing):
                return _Feed(listing, self.generation + 1)
            case Change(reading=change):
                if self.newest is None or change.revision <= self.newest.revision:
                    return self
                return replace(self, newest=change)
            case Lost():
                return replace(self, newest=None)

    def confirmed(self, ticket: FollowTicket, check: MoveCheck) -> _Feed:
        """The feed after `check`, asked under `ticket`: a check asked under an earlier follow
        changes nothing."""
        reading = _reading_of(check)
        if reading is None or ticket.generation != self.generation:
            return self
        return self.after(Change(reading))

    def state(self) -> HaltState:
        if self.newest is None:
            return NoListing()
        if self.newest.halted_by is None:
            return Clear()
        return Halted(self.newest.halted_by)

    def holds(self) -> bool:
        return self.newest is None or self.newest.halted_by is not None


def _edge_between(held: bool, feed: _Feed) -> HoldEdge | None:
    """The edge from a gate that `held` to `feed`, None when the hold did not change."""
    match (held, feed.holds()):
        case (False, True):
            return Entered(feed.state())
        case (True, False):
            return Cleared()
        case _:
            return None


class HaltGate:
    """The halt gate that a node's tasks share: its follow of `changes` and its goal handlers
    write it, and its goal handlers and loops read it. A new gate has no listing, so it holds the
    robot."""

    def __init__(self) -> None:
        self._feed = _Feed()
        # Set at the first listing since the gate's start.
        self._listed = asyncio.Event()

    def follow(self, event: FeedEvent) -> HoldEdge | None:
        """Counts `event` of the follow of `changes`, and gives the edge of the hold it
        crosses."""
        if isinstance(event, Listing):
            self._listed.set()
        return self._step(self._feed.after(event))

    def ticket(self) -> FollowTicket:
        """The follow a `check_move` asked now is asked under, for `confirm`."""
        return FollowTicket(self._feed.generation)

    def confirm(self, ticket: FollowTicket, check: MoveCheck) -> HoldEdge | None:
        """Counts a `check_move` answer, asked under `ticket`, as a change at its revision when it
        reads the stack clear and the gate still follows as it did at the ticket, and gives the
        edge of the hold it crosses: a clear later than the newest reading ends the hold."""
        return self._step(self._feed.confirmed(ticket, check))

    def state(self) -> HaltState:
        """Whether the gate holds the robot now, and why."""
        return self._feed.state()

    def holds(self) -> bool:
        """Whether the gate holds the robot now."""
        return self._feed.holds()

    async def first_listing(self) -> None:
        """Returns once the feed has given the gate its first listing, at once for a gate that has
        had one, whatever came after it."""
        await self._listed.wait()

    def _step(self, feed: _Feed) -> HoldEdge | None:
        held = self._feed.holds()
        self._feed = feed
        return _edge_between(held, feed)


def _logged(edge: HoldEdge | None) -> HoldEdge | None:
    """`edge`, once logged: the start of the hold with its reason, and its end."""
    match edge:
        case Entered(state=state):
            log(f"the fleet hold starts: {hold_reason(state)}")
        case Cleared():
            log("the fleet hold ends")
    return edge


class _NotStarted(Exception):
    """The daemon refused a follow, for the reason the message gives."""


async def _follow_changes(
    start: Callable[[], Awaitable[Any]],
    gate: HaltGate,
    after_each: Callable[[HoldEdge | None], Awaitable[None]],
) -> None:
    """Follows the `changes` goals that `start` gives into `gate` until cancelled: each feedback
    of a follow, then the loss of the feed and the cancel of the goal when it ends, and a new
    follow FOLLOW_RETRY_S after a follow ended or a start failed. A feedback whose change
    robot_leases does not name is logged and skipped. `after_each` runs after each feedback and
    each loss the gate counts, with the edge of the hold it crossed, which is logged once; a start
    that fails and a follow that ends are logged once per run."""
    failing = Latch()
    while True:
        try:
            goal = await start()
        except Exception as e:
            failing.trip(f"the follow of the fleet's changes failing: the daemon did not start it: {e}")
        else:
            try:
                while True:
                    feedback = await goal.on_next_feedback_message()
                    failing.clear()
                    listing = feedback.listing
                    try:
                        event = parse_feed_event(
                            feedback.change, feedback.revision, listing.halted, listing.halted_by
                        )
                    except UnknownChangeKind as unknown:
                        log(f"the follow of the fleet's changes: {unknown}")
                        continue
                    await after_each(_logged(gate.follow(event)))
            except Exception as e:
                failing.trip(f"the follow of the fleet's changes failing: the follow ended: {e}")
            await after_each(_logged(gate.follow(Lost())))
            try:
                await goal.cancel_goal(FOLLOW_CALL_TIMEOUT_S)
            except Exception as e:
                log(f"the ended follow of the fleet's changes could not be cancelled: {e}")
        await asyncio.sleep(FOLLOW_RETRY_S)


async def follow_fleet_changes(
    peppygen: ModuleType,
    node_runner: Any,
    gate: HaltGate,
    after_each: Callable[[HoldEdge | None], Awaitable[None]],
) -> None:
    """Follows the daemon's `changes` into `gate` until the node stops, on the daemon target
    `fleet` of the node whose generated package is `peppygen`, again FOLLOW_RETRY_S after a start
    that failed and after each follow that ended. A feedback whose change robot_leases does not
    name is logged and skipped; `after_each` runs after each feedback and each loss the gate
    counts, with the edge of the hold it crossed, which is logged once.

    Run it once per node process and share its gate: the daemon keeps one follow of `changes` per
    process (peppy `FleetBook::follow`), so a second follow of the same process, this one's or any
    other, ends the first, and each restart FOLLOW_RETRY_S later ends the other, the gate falling
    to `NoListing` at each turn."""
    changes = peppygen.consumed_actions.fleet.changes
    daemon = changes.bound_producer(node_runner)

    async def start() -> Any:
        goal = await changes.ActionHandle.fire_goal(node_runner, daemon, FOLLOW_CALL_TIMEOUT_S)
        if not goal.accepted:
            raise _NotStarted(f"the daemon refused it: {goal.refusal}")
        return goal

    await _unless_cancelled(
        lambda: _follow_changes(start, gate, after_each),
        node_runner.cancellation_token(),
    )


async def _confirm(
    gate: HaltGate, ask: Callable[[], Awaitable[tuple[int, str | None]]]
) -> HoldEdge | None:
    """Counts in `gate` the `check_move` answer that `ask` gives, as the revision it reads and the
    failure kind of its refusal, under the ticket read before the ask, and gives the edge of the
    hold it crosses, which is logged once. An ask with no answer, or an answer whose failure kind
    robot_leases does not name, is logged and leaves the gate as it is."""
    ticket = gate.ticket()
    try:
        revision, failure_kind = await ask()
    except Exception as e:
        log(f"the fleet's check_move gave no answer: {e}")
        return None
    try:
        check = MoveCheck.parse(revision, failure_kind)
    except UnknownMoveRefusalKind as unknown:
        log(f"the fleet's check_move: {unknown}")
        return None
    return _logged(gate.confirm(ticket, check))


async def confirm_fleet_halt(peppygen: ModuleType, node_runner: Any, gate: HaltGate) -> HoldEdge | None:
    """Asks the daemon's `check_move` whether the robot of the node whose generated package is
    `peppygen` may move, by the node's own instance, within FOLLOW_CALL_TIMEOUT_S, and counts the
    answer in `gate` under the ticket read before the ask: the edge of the hold it crosses. A call
    with no answer leaves the gate as it is."""
    check_move = peppygen.consumed_services.fleet.check_move

    async def ask() -> tuple[int, str | None]:
        request = check_move.Request(instance=node_runner.bound_instance_id(), robot=None)
        answer = await check_move.poll(
            node_runner, check_move.bound_producer(node_runner), request, FOLLOW_CALL_TIMEOUT_S
        )
        refused = answer.data.refusal
        return answer.data.revision, None if refused is None else refused.failure_kind

    return await _confirm(gate, ask)
