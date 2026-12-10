"""Tests of control_core_py.halt, the cases of control_core::halt's. The property test of the
Rust suite runs here over seeded sequences of writes."""

from __future__ import annotations

import asyncio
import random

import pytest

from control_core_py.halt import (
    NO_LISTING_REASON,
    Change,
    Clear,
    FeedEvent,
    Halted,
    HaltGate,
    HaltReading,
    HaltState,
    HoldEdge,
    Listing,
    Lost,
    MoveCheck,
    NoListing,
    halt_reason,
    hold_reason,
    holds,
    parse_feed_event,
)
from control_core_py.robot_leases import MoveRefusalKind, UnknownChangeKind, UnknownMoveRefusalKind

BY = "mcp_inst"
HALTED = Halted(BY)


def listing(revision: int, halted_by: str | None) -> Listing:
    return Listing(HaltReading(revision, halted_by))


def change(revision: int, halted_by: str | None) -> Change:
    return Change(HaltReading(revision, halted_by))


def listed(revision: int, halted_by: str | None) -> HaltGate:
    """A gate that follows a listing of `halted_by` at `revision`."""
    gate = HaltGate()
    gate.follow(listing(revision, halted_by))
    return gate


async def has_first_listing(gate: HaltGate) -> bool:
    """Whether `gate` has had its first listing: its wait returns at its first step."""
    waiting = asyncio.ensure_future(gate.first_listing())
    await asyncio.sleep(0)
    done = waiting.done()
    waiting.cancel()
    return done


def test_the_halt_reason_names_the_client_and_the_clear():
    assert halt_reason(BY) == "the stack is halted by mcp_inst until peppy fleet clear-halt"
    assert halt_reason("") == "the stack is halted until peppy fleet clear-halt"


def test_a_new_gate_holds_for_want_of_a_listing():
    gate = HaltGate()
    assert gate.state() == NoListing()
    assert gate.holds()
    assert holds(gate.state())
    assert hold_reason(gate.state()) == (
        "the backbone has no fleet listing: it holds the robot until the daemon answers"
    )


def test_a_clear_listing_ends_the_hold_and_a_halt_starts_it():
    gate = HaltGate()
    assert gate.follow(listing(1, None)) == HoldEdge.CLEARED
    assert gate.state() == Clear()
    assert not gate.holds()
    assert hold_reason(gate.state()) is None
    assert gate.follow(change(2, BY)) == HoldEdge.ENTERED
    assert gate.state() == HALTED
    assert gate.holds()
    assert hold_reason(gate.state()) == halt_reason(BY)
    assert gate.follow(change(3, None)) == HoldEdge.CLEARED


def test_a_write_that_keeps_the_hold_gives_no_edge():
    gate = HaltGate()
    assert gate.follow(listing(1, BY)) is None, "a halted first listing keeps the hold"
    assert gate.state() == HALTED
    assert gate.follow(change(2, BY)) is None
    assert gate.follow(Lost()) is None, "a loss of a halted feed keeps the hold"
    assert gate.state() == NoListing()
    assert gate.follow(listing(3, None)) == HoldEdge.CLEARED
    assert gate.follow(change(4, None)) is None


def test_a_change_no_later_than_the_newest_reading_changes_nothing():
    gate = listed(5, None)
    assert gate.follow(change(5, BY)) is None
    assert gate.follow(change(4, BY)) is None
    assert gate.state() == Clear()
    assert gate.follow(change(6, BY)) == HoldEdge.ENTERED


def test_a_change_with_no_listing_changes_nothing():
    gate = HaltGate()
    assert gate.follow(change(3, None)) is None
    assert gate.state() == NoListing()
    gate.follow(listing(4, None))
    gate.follow(Lost())
    assert gate.follow(change(5, None)) is None
    assert gate.state() == NoListing()


def test_a_lost_feed_holds_until_the_listing_of_the_next_follow():
    gate = listed(1, None)
    assert gate.follow(Lost()) == HoldEdge.ENTERED
    assert gate.state() == NoListing()
    assert hold_reason(gate.state()) == NO_LISTING_REASON
    assert gate.follow(listing(2, None)) == HoldEdge.CLEARED
    assert gate.state() == Clear()


def test_each_listing_starts_the_order_of_revisions_afresh():
    gate = listed(9, BY)
    assert gate.follow(listing(2, None)) == HoldEdge.CLEARED, (
        "a listing counts whatever its revision"
    )
    assert gate.follow(change(3, BY)) == HoldEdge.ENTERED, (
        "a change after the listing of revision 2 counts"
    )


@pytest.mark.parametrize("refusal", [None, MoveRefusalKind.LEASED, MoveRefusalKind.NOT_LEASED])
def test_a_check_not_refused_halted_reads_the_stack_clear_at_its_revision(refusal):
    gate = listed(3, BY)
    assert gate.confirm(MoveCheck(5, refusal)) == HoldEdge.CLEARED
    assert gate.state() == Clear()
    assert gate.follow(change(4, BY)) is None, "a halt older than the check"
    assert gate.follow(change(5, BY)) is None, "a halt of the check's revision"
    assert gate.follow(change(6, BY)) == HoldEdge.ENTERED


def test_a_check_refused_halted_changes_nothing():
    clear = listed(3, None)
    assert clear.confirm(MoveCheck(5, MoveRefusalKind.HALTED)) is None
    assert clear.state() == Clear()
    assert clear.follow(change(4, BY)) == HoldEdge.ENTERED, "the newest reading stays at revision 3"
    halted_gate = listed(3, BY)
    assert halted_gate.confirm(MoveCheck(5, MoveRefusalKind.HALTED)) is None
    assert halted_gate.state() == HALTED
    assert halted_gate.follow(change(4, None)) == HoldEdge.CLEARED, (
        "the newest reading stays at revision 3"
    )


def test_a_check_no_later_than_the_newest_reading_changes_nothing():
    gate = listed(5, BY)
    assert gate.confirm(MoveCheck(5, None)) is None
    assert gate.confirm(MoveCheck(4, None)) is None
    assert gate.state() == HALTED


def test_a_check_with_no_listing_changes_nothing():
    gate = HaltGate()
    assert gate.confirm(MoveCheck(5, None)) is None
    assert gate.state() == NoListing()


def test_a_feedback_parses_into_the_event_of_its_change():
    assert parse_feed_event("listing", 3, True, BY) == listing(3, BY)
    assert parse_feed_event("halt_end", 4, False, "") == change(4, None)
    assert parse_feed_event("lease_start", 5, False, BY) == change(5, None), (
        "a client names no halt while the stack is not halted"
    )
    with pytest.raises(UnknownChangeKind):
        parse_feed_event("halt", 6, True, BY)


def test_a_check_parses_its_refusal_kind():
    assert MoveCheck.parse(5, None) == MoveCheck(5, None)
    assert MoveCheck.parse(5, "leased") == MoveCheck(5, MoveRefusalKind.LEASED)
    with pytest.raises(UnknownMoveRefusalKind):
        MoveCheck.parse(5, "rejected")


async def test_the_first_listing_ends_the_wait_and_a_later_loss_does_not_undo_it():
    gate = HaltGate()
    assert not await has_first_listing(gate)
    gate.follow(Lost())
    gate.follow(change(1, None))
    assert not await has_first_listing(gate), "a loss and a change are no listing"
    waiting = asyncio.ensure_future(gate.first_listing())
    await asyncio.sleep(0)
    assert not waiting.done()
    gate.follow(listing(2, BY))
    await waiting
    gate.follow(Lost())
    assert await has_first_listing(gate)


# One write of the property test: an event of the feed, or a check.
Write = FeedEvent | MoveCheck


def random_write(draw: random.Random) -> Write:
    revision = draw.randint(0, 8)
    kind = draw.randint(0, 3)
    if kind == 2:
        return Lost()
    if kind == 3:
        return MoveCheck(revision, draw.choice([None, *MoveRefusalKind]))
    reading = HaltReading(revision, draw.choice([None, BY, "peppy-cli"]))
    return Listing(reading) if kind == 0 else Change(reading)


def state_of_writes(writes: list[Write]) -> HaltState:
    """The state the writes give, read off them whole: no listing when the last listing or loss
    is a loss or there is none; else the reading of the latest revision among that listing, the
    changes after it and the checks after it not refused `halted`, each check a clear, and the
    first of them at that revision."""
    restarts = [at for at, write in enumerate(writes) if isinstance(write, (Listing, Lost))]
    if not restarts or isinstance(writes[restarts[-1]], Lost):
        return NoListing()
    first, *later = writes[restarts[-1] :]
    readings = [first.reading]
    for write in later:
        if isinstance(write, Change):
            readings.append(write.reading)
        if isinstance(write, MoveCheck) and write.refusal != MoveRefusalKind.HALTED:
            readings.append(HaltReading(write.revision, None))
    latest = max(reading.revision for reading in readings)
    newest = next(reading for reading in readings if reading.revision == latest)
    return Clear() if newest.halted_by is None else Halted(newest.halted_by)


# Over any writes, the gate's state is the newest reading since the last listing, each write
# gives the edge of the change of the hold it makes and no other, and the first listing's wait
# returns once a listing came.
@pytest.mark.parametrize("seed", range(200))
async def test_the_gate_keeps_the_newest_reading_and_marks_each_change_of_its_hold(seed):
    draw = random.Random(seed)
    writes = [random_write(draw) for _ in range(draw.randint(0, 40))]
    gate = HaltGate()
    for at, write in enumerate(writes):
        held = gate.holds()
        edge = gate.confirm(write) if isinstance(write, MoveCheck) else gate.follow(write)
        state = state_of_writes(writes[: at + 1])
        assert gate.state() == state
        assert gate.holds() == (state != Clear())
        assert holds(gate.state()) == gate.holds()
        expected_edge = {(False, True): HoldEdge.ENTERED, (True, False): HoldEdge.CLEARED}.get(
            (held, gate.holds())
        )
        assert edge == expected_edge
    any_listing = any(isinstance(write, Listing) for write in writes)
    assert await has_first_listing(gate) == any_listing
