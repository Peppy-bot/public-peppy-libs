"""Tests of control_core_py.halt, the cases of control_core::halt's."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from control_core_py import halt
from control_core_py.halt import (
    FOLLOW_RETRY_S,
    NO_LISTING_REASON,
    Change,
    Clear,
    Cleared,
    Entered,
    FeedEvent,
    Halted,
    HaltGate,
    HaltReading,
    HaltState,
    HoldEdge,
    HoldRefusal,
    HoldRefusalKind,
    Listing,
    Lost,
    MoveCheck,
    NoListing,
    SecondFollow,
    halt_reason,
    hold_reason,
    parse_feed_event,
    refusal,
)
from control_core_py.robot_leases import MoveRefusalKind, UnknownChangeKind, UnknownMoveRefusalKind

BY = "mcp_inst"
HALTED = Halted(BY)
ENTERED_HALTED = Entered(HALTED)


def listing(revision: int, halted_by: str | None) -> Listing:
    return Listing(HaltReading(revision, halted_by))


def change(revision: int, halted_by: str | None) -> Change:
    return Change(HaltReading(revision, halted_by))


def listed(revision: int, halted_by: str | None) -> HaltGate:
    """A gate that follows a listing of `halted_by` at `revision`."""
    gate = HaltGate()
    gate.follow(listing(revision, halted_by))
    return gate


def confirm_now(gate: HaltGate, check: MoveCheck) -> HoldEdge | None:
    """Counts `check` in `gate` as asked now."""
    return gate.confirm(gate.ticket(), check)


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


def test_each_holding_state_gives_the_refusal_the_contracts_state():
    assert refusal(Clear()) is None
    assert hold_reason(Clear()) is None
    assert refusal(HALTED) == HoldRefusal(HoldRefusalKind.HALTED, halt_reason(BY))
    assert hold_reason(HALTED) == halt_reason(BY)
    no_listing = (
        "the backbone has no fleet listing: it holds the robot until the daemon answers; after a"
        " restart of the coordinator's daemon, launch the robot on its machine again from the"
        " coordinator (`peppy stack launch LAUNCHER --place NAME@CORE_NODE`, or `--join"
        " OPTION:NAME@CORE_NODE` for a robot that joined); `peppy fleet list` tells whether the"
        " stack is halted or the backbone has no fleet listing"
    )
    assert refusal(NoListing()) == HoldRefusal(HoldRefusalKind.RESOURCE_UNAVAILABLE, no_listing)
    assert hold_reason(NoListing()) == no_listing == NO_LISTING_REASON
    assert [kind.value for kind in HoldRefusalKind] == ["halted", "resource_unavailable"]


def test_a_new_gate_holds_for_want_of_a_listing():
    gate = HaltGate()
    assert gate.state() == NoListing()
    assert gate.holds()


def test_a_clear_listing_ends_the_hold_and_a_halt_starts_it_in_its_state():
    gate = HaltGate()
    assert gate.follow(listing(1, None)) == Cleared()
    assert gate.state() == Clear()
    assert not gate.holds()
    assert gate.follow(change(2, BY)) == ENTERED_HALTED
    assert gate.state() == HALTED
    assert gate.holds()
    assert gate.follow(change(3, None)) == Cleared()


def test_a_write_that_keeps_the_hold_gives_no_edge():
    gate = HaltGate()
    assert gate.follow(listing(1, BY)) is None, "a halted first listing keeps the hold"
    assert gate.state() == HALTED
    assert gate.follow(change(2, BY)) is None
    assert gate.follow(Lost()) is None, "a loss of a halted feed keeps the hold"
    assert gate.state() == NoListing()
    assert gate.follow(listing(3, None)) == Cleared()
    assert gate.follow(change(4, None)) is None


def test_a_change_no_later_than_the_newest_reading_changes_nothing():
    gate = listed(5, None)
    assert gate.follow(change(5, BY)) is None
    assert gate.follow(change(4, BY)) is None
    assert gate.state() == Clear()
    assert gate.follow(change(6, BY)) == ENTERED_HALTED


def test_a_change_with_no_listing_changes_nothing():
    gate = HaltGate()
    assert gate.follow(change(3, None)) is None
    assert gate.state() == NoListing()
    gate.follow(listing(4, None))
    gate.follow(Lost())
    assert gate.follow(change(5, None)) is None
    assert gate.state() == NoListing()


def test_a_lost_feed_holds_in_no_listing_until_the_listing_of_the_next_follow():
    gate = listed(1, None)
    assert gate.follow(Lost()) == Entered(NoListing())
    assert gate.state() == NoListing()
    assert gate.follow(listing(2, None)) == Cleared()
    assert gate.state() == Clear()


def test_each_listing_starts_the_order_of_revisions_afresh():
    gate = listed(9, BY)
    assert gate.follow(listing(2, None)) == Cleared(), "a listing counts whatever its revision"
    assert gate.follow(change(3, BY)) == ENTERED_HALTED, (
        "a change after the listing of revision 2 counts"
    )


@pytest.mark.parametrize("refused", [None, MoveRefusalKind.LEASED, MoveRefusalKind.NOT_LEASED])
def test_a_check_not_refused_halted_reads_the_stack_clear_at_its_revision(refused):
    gate = listed(3, BY)
    assert confirm_now(gate, MoveCheck(5, refused)) == Cleared()
    assert gate.state() == Clear()
    assert gate.follow(change(4, BY)) is None, "a halt older than the check"
    assert gate.follow(change(5, BY)) is None, "a halt of the check's revision"
    assert gate.follow(change(6, BY)) == ENTERED_HALTED


def test_a_check_refused_halted_changes_nothing():
    clear = listed(3, None)
    assert confirm_now(clear, MoveCheck(5, MoveRefusalKind.HALTED)) is None
    assert clear.state() == Clear()
    assert clear.follow(change(4, BY)) == ENTERED_HALTED, "the newest reading stays at revision 3"
    halted_gate = listed(3, BY)
    assert confirm_now(halted_gate, MoveCheck(5, MoveRefusalKind.HALTED)) is None
    assert halted_gate.state() == HALTED
    assert halted_gate.follow(change(4, None)) == Cleared(), (
        "the newest reading stays at revision 3"
    )


def test_a_check_no_later_than_the_newest_reading_changes_nothing():
    gate = listed(5, BY)
    assert confirm_now(gate, MoveCheck(5, None)) is None
    assert confirm_now(gate, MoveCheck(4, None)) is None
    assert gate.state() == HALTED


def test_a_check_with_no_listing_changes_nothing():
    gate = HaltGate()
    assert confirm_now(gate, MoveCheck(5, None)) is None
    assert gate.state() == NoListing()


@pytest.mark.parametrize("restart", [listing(1, BY), Lost()])
def test_a_check_asked_under_an_earlier_follow_changes_nothing(restart: FeedEvent):
    gate = listed(7, BY)
    ticket = gate.ticket()
    gate.follow(restart)
    gate.follow(listing(1, BY))
    assert gate.confirm(ticket, MoveCheck(9, None)) is None, (
        "a check of the follow before the restart, which a restarted daemon's revisions pass"
    )
    assert gate.state() == HALTED
    assert confirm_now(gate, MoveCheck(9, None)) == Cleared()


def test_a_change_keeps_the_follow_a_check_is_asked_under():
    gate = listed(7, BY)
    ticket = gate.ticket()
    gate.follow(change(8, BY))
    assert gate.confirm(ticket, MoveCheck(9, None)) == Cleared()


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
    await asyncio.sleep(0)
    assert waiting.done(), "the wait ends at the first listing, halted or not"
    gate.follow(Lost())
    assert await has_first_listing(gate)


def feedback(change_kind: str, revision: int, halted_by: str | None) -> SimpleNamespace:
    """A feedback of `change_kind` at `revision`, halted by `halted_by`, as the generated package
    gives it."""
    listing_after = SimpleNamespace(halted=halted_by is not None, halted_by=halted_by or "")
    return SimpleNamespace(change=change_kind, revision=revision, listing=listing_after)


class ScriptedGoal:
    """An accepted `changes` goal that gives each of `feedback`, then fails with `end`, or waits on
    with no end."""

    accepted = True

    def __init__(self, feedback: list[SimpleNamespace], end: str | None, cancels: list[str]):
        self._feedback = list(feedback)
        self._end = end
        self._cancels = cancels

    async def on_next_feedback_message(self) -> SimpleNamespace:
        if self._feedback:
            return self._feedback.pop(0)
        if self._end is None:
            await asyncio.Event().wait()
        raise RuntimeError(self._end)

    async def cancel_goal(self, timeout: float) -> None:
        self._cancels.append("cancelled")


class Token:
    """A cancellation token that the test cancels, as the node's stop cancels the node's."""

    def __init__(self) -> None:
        self._cancelled = asyncio.Event()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    async def cancelled(self) -> None:
        await self._cancelled.wait()

    def cancel(self) -> None:
        self._cancelled.set()


def scripted_fleet(
    starts: list[ScriptedGoal | Exception], happened: list[str | float]
) -> SimpleNamespace:
    """A node's generated package whose `changes` starts take, in turn, each of `starts`: an
    accepted goal, or the error a start raises; a start past the last waits. Each start is noted
    in `happened`."""

    async def fire_goal(node_runner, daemon, timeout_s: float) -> ScriptedGoal:
        happened.append("start")
        if not starts:
            await asyncio.Event().wait()
        next_start = starts.pop(0)
        if isinstance(next_start, Exception):
            raise next_start
        return next_start

    changes = SimpleNamespace(
        bound_producer=lambda node_runner: "fleet",
        ActionHandle=SimpleNamespace(fire_goal=fire_goal),
    )
    return SimpleNamespace(consumed_actions=SimpleNamespace(fleet=SimpleNamespace(changes=changes)))


def node_runner_of(token: Token) -> SimpleNamespace:
    """A node runner whose stop cancels `token`."""
    return SimpleNamespace(cancellation_token=lambda: token)


# Enough turns of the event loop for every ready task to run up to its next wait.
SETTLE_YIELDS = 40


async def settle() -> None:
    for _ in range(SETTLE_YIELDS):
        await asyncio.sleep(0)


async def test_the_follow_counts_each_feedback_and_follows_again_a_second_after_an_end_or_a_failed_start(
    monkeypatch, capsys
):
    cancels: list[str] = []
    starts: list[ScriptedGoal | Exception] = [
        RuntimeError("the daemon is not up"),
        ScriptedGoal(
            [feedback("listing", 1, None), feedback("halt", 2, BY), feedback("halt_start", 3, BY)],
            "the daemon ended it",
            cancels,
        ),
        RuntimeError("the daemon is gone"),
        ScriptedGoal([feedback("listing", 4, None)], "the daemon ended it again", cancels),
    ]
    happened: list[str | float] = []
    real_sleep = asyncio.sleep

    async def wait(seconds: float) -> None:
        happened.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(halt.asyncio, "sleep", wait)
    token = Token()
    edges: list[HoldEdge | None] = []

    async def after_each(edge: HoldEdge | None) -> None:
        edges.append(edge)

    gate = HaltGate()
    following = asyncio.ensure_future(
        halt.follow_fleet_changes(
            scripted_fleet(starts, happened), node_runner_of(token), gate, after_each
        )
    )
    for _ in range(40):
        await real_sleep(0)
    token.cancel()
    await following
    assert happened == ["start", FOLLOW_RETRY_S] * 4 + ["start"], (
        "a wait after the failed first start, after the end of the first follow, after the failed"
        " start, and after the end of the second follow"
    )
    assert edges == [Cleared(), ENTERED_HALTED, None, Cleared(), Entered(NoListing())], (
        "the listing, the halt, the loss of the halted feed, the next listing and its loss; the"
        " unknown change is skipped"
    )
    assert gate.state() == NoListing()
    assert cancels == ["cancelled", "cancelled"]
    logged = capsys.readouterr().out.splitlines()
    assert sum("fleet change 'halt' is none of robot_leases'" in line for line in logged) == 1
    assert sum(f"the fleet hold starts: {halt_reason(BY)}" in line for line in logged) == 1
    assert sum(f"the fleet hold starts: {NO_LISTING_REASON}" in line for line in logged) == 1
    assert sum("the fleet hold ends" in line for line in logged) == 2
    assert sum("the follow of the fleet's changes failing" in line for line in logged) == 3, (
        "the failed first start, the end of the first follow, and the end of the second follow each"
        " start a run, and the failed start after the first end is in its run"
    )
    assert (
        sum(
            "the follow of the fleet's changes failing: the daemon did not start it: the daemon is"
            " not up" in line
            for line in logged
        )
        == 1
    )
    assert sum("the follow ended: the daemon ended it" in line for line in logged) == 2
    assert sum("the daemon is gone" in line for line in logged) == 0


async def answered(revision: int, failure_kind: str | None) -> tuple[int, str | None]:
    return revision, failure_kind


async def test_a_confirm_counts_the_answer_under_the_ticket_read_before_the_ask(capsys):
    gate = listed(3, BY)
    assert await halt._confirm(gate, lambda: answered(5, None)) == Cleared()
    assert gate.state() == Clear()
    assert sum("the fleet hold ends" in line for line in capsys.readouterr().out.splitlines()) == 1
    leased = listed(3, BY)
    assert await halt._confirm(leased, lambda: answered(5, "leased")) == Cleared(), (
        "a leased refusal answers for the lease"
    )
    refollowed = listed(3, BY)

    def ask_through_a_refollow():
        refollowed.follow(listing(1, BY))
        return answered(5, None)

    assert await halt._confirm(refollowed, ask_through_a_refollow) is None, (
        "a follow that starts during the ask makes its answer stale"
    )
    assert refollowed.state() == HALTED


async def test_a_confirm_with_no_answer_or_an_unknown_kind_leaves_the_gate_as_it_is(capsys):
    gate = listed(3, BY)

    async def unanswered() -> tuple[int, str | None]:
        raise TimeoutError("the daemon is gone")

    assert await halt._confirm(gate, unanswered) is None
    assert await halt._confirm(gate, lambda: answered(5, "rejected")) is None
    assert await halt._confirm(gate, lambda: answered(5, "halted")) is None
    assert gate.state() == HALTED
    logged = capsys.readouterr().out
    assert logged.count("the fleet's check_move gave no answer: the daemon is gone") == 1
    assert logged.count("check_move refusal kind 'rejected' is none of robot_leases'") == 1


@pytest.mark.parametrize("gate", [listed(3, None), HaltGate()], ids=["clear", "no listing"])
async def test_a_confirm_asks_nothing_while_the_gate_does_not_read_the_stack_halted(gate):
    state = gate.state()
    asked: list[str] = []

    def ask() -> Awaitable[tuple[int, str | None]]:
        asked.append("asked")
        return answered(5, None)

    assert await halt._confirm(gate, ask) is None
    assert asked == []
    assert gate.state() == state


def test_the_follow_waits_a_second_before_it_follows_again():
    assert FOLLOW_RETRY_S == 1.0


def test_a_gate_takes_one_follow_and_refuses_a_second():
    package = scripted_fleet([], [])
    node_runner = node_runner_of(Token())

    async def after_each(edge: HoldEdge | None) -> None:
        pass

    gate = HaltGate()
    first = halt.follow_fleet_changes(package, node_runner, gate, after_each)
    with pytest.raises(SecondFollow) as second:
        halt.follow_fleet_changes(package, node_runner, gate, after_each)
    assert str(second.value) == (
        "this halt gate follows the fleet's changes already: follow them once per node process,"
        " and share that one gate with every task that reads the halt"
    )
    another = halt.follow_fleet_changes(package, node_runner, HaltGate(), after_each)
    for follow in (first, another):
        follow.close()


async def test_an_error_of_after_each_ends_the_follow_with_it(capsys):
    happened: list[str | float] = []
    starts: list[ScriptedGoal | Exception] = [
        ScriptedGoal([feedback("listing", 1, None)], "the daemon ended it", [])
    ]

    async def after_each(edge: HoldEdge | None) -> None:
        raise RuntimeError("the node's callback fails")

    token = Token()
    following = asyncio.ensure_future(
        halt.follow_fleet_changes(
            scripted_fleet(starts, happened), node_runner_of(token), HaltGate(), after_each
        )
    )
    await settle()
    token.cancel()
    assert following.done(), "the error ends the follow"
    with pytest.raises(RuntimeError, match="the node's callback fails"):
        following.result()
    assert happened == ["start"], "no follow starts after the error"
    assert "the follow ended" not in capsys.readouterr().out


async def test_the_servers_run_from_the_first_fleet_listing_until_the_node_stops():
    gate = HaltGate()
    token = Token()
    running: list[str] = []
    ended: list[str] = []

    async def serve() -> None:
        running.append("servers")
        try:
            await asyncio.Event().wait()
        finally:
            ended.append("servers")

    serving = asyncio.ensure_future(halt.serve_once_listed(token, gate, serve))
    gate.follow(Lost())
    await settle()
    assert running == [], "a loss of the feed before the first listing starts nothing"

    gate.follow(listing(1, "peppy-cli"))
    await settle()
    assert running == ["servers"], (
        "a listing of a halted stack starts the servers too: they refuse the goals"
    )
    assert not serving.done()

    token.cancel()
    await settle()
    assert serving.done() and ended == ["servers"], "the stop ends the serving"


async def test_a_node_that_stops_before_its_first_listing_starts_no_server():
    token = Token()
    started: list[str] = []

    async def serve() -> None:
        started.append("servers")

    token.cancel()
    serving = asyncio.ensure_future(halt.serve_once_listed(token, HaltGate(), serve))
    await settle()
    assert serving.done() and started == []


@dataclass(frozen=True)
class CheckWrite:
    """A check of the property test, and the write before which its ticket was read."""

    check: MoveCheck
    asked_at: int


Write = FeedEvent | CheckWrite

halted_bys = st.sampled_from([None, BY, "peppy-cli"])


def last_listing(writes: list[Write]) -> int:
    """Where the last listing among `writes` stands, 0 when none is a listing."""
    return max((at for at, write in enumerate(writes) if isinstance(write, Listing)), default=0)


def latest_revision(writes: list[Write]) -> int:
    """The latest revision that `writes` name from their last listing on, 0 when they name none:
    the revision a change or a check is drawn around."""
    revisions = [
        write.check.revision if isinstance(write, CheckWrite) else write.reading.revision
        for write in writes[last_listing(writes) :]
        if not isinstance(write, Lost)
    ]
    return max(revisions, default=0)


@st.composite
def write_sequences(draw) -> list[Write]:
    """Up to 60 writes, each drawn after the ones before it: a listing at any revision, a loss, a
    change one before, at or one after the latest revision since the last listing, or a check at
    or one after that revision, a listing twice as often as a loss and a change or a check three
    times as often, so the gate mostly has a listing and its follows run long. A check allows the
    move or names each refusal kind as often as each other, and reads its ticket at any write
    since the last listing as often as at any write."""
    writes: list[Write] = []
    for at in range(draw(st.integers(0, 60))):
        latest = latest_revision(writes)
        kind = draw(st.integers(0, 8))
        if kind in (0, 1):
            writes.append(Listing(HaltReading(draw(st.integers(0, 8)), draw(halted_bys))))
        elif kind == 2:
            writes.append(Lost())
        elif kind in (3, 4, 5):
            revision = max(latest + draw(st.integers(-1, 1)), 0)
            writes.append(Change(HaltReading(revision, draw(halted_bys))))
        else:
            refused = draw(st.sampled_from([None, *MoveRefusalKind]))
            check = MoveCheck(latest + draw(st.integers(0, 1)), refused)
            since_the_listing = st.integers(min(last_listing(writes) + 1, at), at)
            asked_at = draw(st.one_of(since_the_listing, st.integers(0, at)))
            writes.append(CheckWrite(check, asked_at))
    return writes


def state_of_writes(writes: list[Write]) -> HaltState:
    """The state the writes give, read off them whole: no listing when the last listing or loss
    is a loss or there is none; else the reading of the latest revision among that listing, the
    changes after it and the checks after it not refused `halted` whose ticket was read after it,
    each check a clear, and the first of them at that revision."""
    restarts = [at for at, write in enumerate(writes) if isinstance(write, (Listing, Lost))]
    if not restarts or isinstance(writes[restarts[-1]], Lost):
        return NoListing()
    restart = restarts[-1]
    readings_after = [writes[restart].reading]
    for write in writes[restart + 1 :]:
        if isinstance(write, Change):
            readings_after.append(write.reading)
        if (
            isinstance(write, CheckWrite)
            and write.check.refusal != MoveRefusalKind.HALTED
            and write.asked_at > restart
        ):
            readings_after.append(HaltReading(write.check.revision, None))
    latest = max(reading.revision for reading in readings_after)
    newest = next(reading for reading in readings_after if reading.revision == latest)
    return Clear() if newest.halted_by is None else Halted(newest.halted_by)


# Over any writes, the gate's state is the newest reading since the last listing, a check counting
# only when its ticket was read since then, each write gives the edge of the change of the hold it
# makes, with the state it holds in, and no other, and the first listing's wait returns once a
# listing came.
@settings(max_examples=200)
@given(write_sequences())
def test_the_gate_keeps_the_newest_reading_and_marks_each_change_of_its_hold(writes: list[Write]):
    gate = HaltGate()
    tickets = []
    for at, write in enumerate(writes):
        tickets.append(gate.ticket())
        held = gate.holds()
        if isinstance(write, CheckWrite):
            edge = gate.confirm(tickets[write.asked_at], write.check)
        else:
            edge = gate.follow(write)
        state = state_of_writes(writes[: at + 1])
        assert gate.state() == state
        assert gate.holds() == (state != Clear())
        expected_edge = {(False, True): Entered(state), (True, False): Cleared()}.get(
            (held, gate.holds())
        )
        assert edge == expected_edge
    assert gate._listed.is_set() == any(isinstance(write, Listing) for write in writes)
