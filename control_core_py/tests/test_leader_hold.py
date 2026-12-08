"""Tests of control_core_py.leader_hold, the cases of control_core::leader_hold's.

Every time is a binary fraction of a second, so each sum and difference at
the window's edge is exact."""

from dataclasses import dataclass

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from control_core_py.leader_hold import LeaderHold

WINDOW_S = 0.25
# The smallest step past the window's edge the tests take.
PAST_S = 2.0**-20

ALPHA = "alpha"
BRAVO = "bravo"


def test_no_leader_holds_at_first_and_the_first_noted_takes_the_hold():
    hold = LeaderHold(WINDOW_S)
    assert hold.note(ALPHA, 1.0)
    assert not hold.note(BRAVO, 1.0)


def test_the_holder_is_kept_however_long_it_was_silent():
    hold = LeaderHold(WINDOW_S)
    assert hold.note(ALPHA, 1.0)
    assert hold.note(ALPHA, 100.0)


def test_another_leader_is_dropped_through_the_window_and_takes_the_hold_past_it():
    hold = LeaderHold(WINDOW_S)
    assert hold.note(ALPHA, 1.0)
    assert not hold.note(BRAVO, 1.0 + WINDOW_S)
    assert hold.note(BRAVO, 1.0 + WINDOW_S + PAST_S)
    # The window of the leader that took the hold starts at its take.
    assert not hold.note(ALPHA, 1.0 + WINDOW_S + PAST_S + WINDOW_S)


def test_a_dropped_setpoint_changes_nothing():
    hold = LeaderHold(WINDOW_S)
    assert hold.note(ALPHA, 1.0)
    assert not hold.note(BRAVO, 1.125)
    # The holder's newest time is still 1.0: past its window another leader
    # takes the hold.
    assert hold.note(BRAVO, 1.0 + WINDOW_S + PAST_S)


def test_a_setpoint_noted_late_never_moves_the_holders_newest_time_back():
    hold = LeaderHold(WINDOW_S)
    assert hold.note(ALPHA, 2.0)
    assert hold.note(ALPHA, 1.0)
    assert not hold.note(BRAVO, 2.0 + WINDOW_S)


def test_a_holders_newest_time_after_now_streams():
    hold = LeaderHold(WINDOW_S)
    assert hold.note(ALPHA, 2.0)
    assert not hold.note(BRAVO, 1.5)


def test_keeps_answers_what_note_would_and_changes_nothing():
    hold = LeaderHold(WINDOW_S)
    assert hold.keeps(BRAVO, 1.0)
    assert hold.note(ALPHA, 1.0)
    assert not hold.keeps(BRAVO, 1.0 + WINDOW_S)
    assert hold.keeps(BRAVO, 1.0 + WINDOW_S + PAST_S)
    assert hold.keeps(ALPHA, 1.0 + WINDOW_S + PAST_S)
    # The questions took no hold: alpha still holds, its newest time 1.0.
    assert hold.note(ALPHA, 1.375)
    assert not hold.note(BRAVO, 1.375 + WINDOW_S)


@pytest.mark.parametrize("window_s", [0.0, -0.25, float("nan"), float("inf")])
def test_a_window_that_is_not_positive_and_finite_is_refused(window_s):
    with pytest.raises(ValueError, match="window_s"):
        LeaderHold(window_s)


# The property: a hold's answers over arrival sequences of three leaders,
# with the notes out of arrival order, as a pose noted once its placement
# returns comes after a joint or gripper setpoint that arrived later. Times
# are whole multiples of TICK_S, so the window's edge is exact.
TICK_S = 2.0**-5
WINDOW_TICKS = int(WINDOW_S / TICK_S)
LEADERS = ["alpha", "bravo", "charlie"]


@dataclass(frozen=True)
class Arrival:
    leader: str
    time_s: float
    # How much later than its arrival the setpoint is noted.
    lag_s: float


@st.composite
def arrivals(draw) -> list[Arrival]:
    count = draw(st.integers(min_value=1, max_value=40))
    ticks = 0
    sequence = []
    for _ in range(count):
        ticks += draw(st.integers(min_value=0, max_value=3 * WINDOW_TICKS))
        sequence.append(
            Arrival(
                leader=draw(st.sampled_from(LEADERS)),
                time_s=ticks * TICK_S,
                lag_s=draw(st.integers(min_value=0, max_value=2 * WINDOW_TICKS)) * TICK_S,
            )
        )
    return sequence


def in_note_order(sequence: list[Arrival]) -> list[Arrival]:
    """The arrivals in the order they are noted: by arrival plus lag, ties in
    arrival order."""
    order = sorted(range(len(sequence)), key=lambda i: (sequence[i].time_s + sequence[i].lag_s, i))
    return [sequence[i] for i in order]


@settings(deadline=None, derandomize=True, database=None, max_examples=500)
@given(arrivals(), st.lists(st.tuples(st.sampled_from(LEADERS), st.integers(0, 400)), max_size=40))
def test_one_leader_holds_at_a_time_and_hands_over_only_after_its_window(sequence, questions):
    hold = LeaderHold(WINDOW_S)
    # The leader that holds and the newest time of its kept setpoints, as the
    # answers so far give them.
    holder: str | None = None
    newest_s = 0.0
    for index, arrival in enumerate(in_note_order(sequence)):
        # A question at any time, of any leader, takes no hold.
        if index < len(questions):
            asked, ticks = questions[index]
            hold.keeps(asked, ticks * TICK_S)
        expected = hold.keeps(arrival.leader, arrival.time_s)
        kept = hold.note(arrival.leader, arrival.time_s)
        assert kept == expected, "keeps answers what note does"
        if holder is None or holder == arrival.leader:
            assert kept, "the first setpoint and every setpoint of the holder are kept"
            newest_s = arrival.time_s if holder is None else max(newest_s, arrival.time_s)
            holder = arrival.leader
            continue
        holder_silent = arrival.time_s - newest_s > WINDOW_S
        assert kept == holder_silent, (
            "another leader is kept once the holder has been silent past the window, and only then"
        )
        if kept:
            holder, newest_s = arrival.leader, arrival.time_s
