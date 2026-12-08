"""Tests of control_core_py.leader_hold, the cases of control_core::leader_hold's.

Every time is a binary fraction of a second, so each sum and difference at
the window's edge is exact."""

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


# The property, drawn as control_core::leader_hold's: notes of three leaders
# at times on a grid of a tenth of the window over four windows, in any order.
# The clock counts whole units here, the window 250 of them, so the window's
# edge is exact.
GRID_WINDOW = 250
LEADERS = [0, 1, 2]
notes = st.lists(
    st.tuples(st.sampled_from(LEADERS), st.integers(0, 40).map(lambda step: step * GRID_WINDOW // 10))
)


@settings(deadline=None, derandomize=True, database=None, max_examples=500)
@given(notes, st.lists(st.tuples(st.sampled_from(LEADERS), st.integers(0, 4 * GRID_WINDOW))))
def test_a_note_is_kept_by_its_holder_or_after_the_holders_silence(drawn, questions):
    # Each note is kept exactly when no note was kept before it, when its
    # leader sent the last kept note, or when every kept note of the holder
    # since it took the hold is more than the window before it; asked first,
    # the hold answers what the note then does, and a question of any leader
    # at any time takes no hold.
    hold = LeaderHold(GRID_WINDOW)
    holder = None
    holders_kept: list[int] = []
    for index, (leader, at) in enumerate(drawn):
        if index < len(questions):
            hold.keeps(*questions[index])
        kept = holder is None or holder == leader or all(at - k > GRID_WINDOW for k in holders_kept)
        assert hold.keeps(leader, at) == kept, f"leader {leader} at {at}"
        assert hold.note(leader, at) == kept, f"leader {leader} at {at}"
        if not kept:
            continue
        if holder != leader:
            holder = leader
            holders_kept.clear()
        holders_kept.append(at)
