"""The halt of the stack as a robot's backbone reads it: the gate that holds the robot while the
stack is halted and while the backbone has no fleet listing, fed by the backbone's follow of
robot_leases' `changes` and by its `check_move` answers, and the reason each hold gives.
control_core::halt in Python.

Each feedback of `changes` gives the listing after its change, and the listing says whether the
stack is halted and which client halted it. The gate keeps the newest reading of the halt: the
listing that starts each follow starts the order of revisions afresh, and a later change counts
when its revision is later than the newest reading's. A `check_move` answer reads the stack clear
at its revision unless it is refused with `halted`, and counts as a change at that revision, so a
halted feedback of that revision or earlier changes nothing: the daemon refuses every move with
`halted` during a halt, and a `leased` or `not_leased` refusal answers for the robot's lease. A
`halted` refusal names no client, and the feed gives the halt and the client that made it.

The gate holds the robot while the newest reading says the stack is halted, and while it has no
reading: from its start until the first listing, and from each loss of the feed until the listing
of the next follow, as a lock of ROS twist_mux counts as locked before its first message and once
its topic is silent for its timeout (twist_mux a8225e2
`include/twist_mux/topic_handle.hpp:85, 109-113, 285-288`). Each write that starts or ends the
hold gives its `HoldEdge`, so the backbone acts once at each, and `HaltGate.first_listing` returns
at the first listing, for a backbone that serves nothing before it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum, auto

from control_core_py.robot_leases import ChangeKind, MoveRefusalKind

# Why a backbone holds its robot while it has no fleet listing.
NO_LISTING_REASON = "the backbone has no fleet listing: it holds the robot until the daemon answers"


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


def holds(state: HaltState) -> bool:
    """Whether a gate in `state` holds the robot: in every state but Clear."""
    return state != Clear()


def hold_reason(state: HaltState) -> str | None:
    """Why a gate in `state` holds the robot, as a refusal of a goal or a stop of a move says it;
    None while the stack is clear."""
    match state:
        case Clear():
            return None
        case Halted(by=by):
            return halt_reason(by)
        case NoListing():
            return NO_LISTING_REASON


class HoldEdge(Enum):
    """A start or an end of the gate's hold of the robot."""

    # The hold starts: the robot stops moving.
    ENTERED = auto()
    # The hold ends: the robot may move again.
    CLEARED = auto()


def _edge_between(held: bool, holds_now: bool) -> HoldEdge | None:
    """The edge from a gate that `held` to one that holds when `holds_now`, None when the hold
    did not change."""
    match (held, holds_now):
        case (False, True):
            return HoldEdge.ENTERED
        case (True, False):
            return HoldEdge.CLEARED
        case _:
            return None


def _newest_after(newest: HaltReading | None, event: FeedEvent) -> HaltReading | None:
    """The newest reading after `event`, from the `newest` before it."""
    match event:
        case Listing(reading=listing):
            return listing
        case Change(reading=change):
            if newest is None or change.revision <= newest.revision:
                return newest
            return change
        case Lost():
            return None


def _state_of(newest: HaltReading | None) -> HaltState:
    if newest is None:
        return NoListing()
    if newest.halted_by is None:
        return Clear()
    return Halted(newest.halted_by)


class HaltGate:
    """The halt gate that a node's tasks share: its follow of `changes` and its goal handlers
    write it, and its goal handlers and loops read it. A new gate has no listing, so it holds the
    robot."""

    def __init__(self) -> None:
        # The newest reading of the halt; None from the gate's start until the first listing, and
        # from each loss of the feed until the listing of the next follow.
        self._newest: HaltReading | None = None
        # Set at the first listing since the gate's start.
        self._listed = asyncio.Event()

    def follow(self, event: FeedEvent) -> HoldEdge | None:
        """Counts `event` of the follow of `changes`, and gives the edge of the hold it
        crosses."""
        held = self.holds()
        self._newest = _newest_after(self._newest, event)
        if isinstance(event, Listing):
            self._listed.set()
        return _edge_between(held, self.holds())

    def confirm(self, check: MoveCheck) -> HoldEdge | None:
        """Counts a `check_move` answer as a change at its revision when it reads the stack
        clear, and gives the edge of the hold it crosses: a clear later than the newest reading
        ends the hold."""
        reading = _reading_of(check)
        if reading is None:
            return None
        return self.follow(Change(reading))

    def state(self) -> HaltState:
        """Whether the gate holds the robot now, and why."""
        return _state_of(self._newest)

    def holds(self) -> bool:
        """Whether the gate holds the robot now."""
        return holds(self.state())

    async def first_listing(self) -> None:
        """Returns once the feed has given the gate its first listing, at once for a gate that has
        had one, whatever came after it."""
        await self._listed.wait()
