"""The steps of a lift as the bindings give control_core's: what each type
takes and refuses, the goals and the lines of the steps on a lift's views,
drive_link's window of the leader's own stream, and the warnings the steps
hand to Python. The rule itself is control_core's, and its tests are
there."""

import math

import pytest

from drive_controls_py import (
    WINDOW_NS,
    DescriptionRead,
    LiftDescription,
    LiftLimits,
    LiftOrder,
    LiftReport,
    LiftStep,
    LiftSteps,
    LiftView,
    StepEnd,
    StepGoal,
    window_ends_ns,
)

MS = 1_000_000
# A lift of 0.375 m stroke at 0.0625 m/s, of no named state, stepped 0.125 m at a time:
# each a sum of powers of 2, so every target below is exact.
LIMITS = LiftLimits.parse(0.0, 0.375, 0.0625)
BY_LENGTH = LiftDescription.parse(LIMITS, [], 0.125)
# The named states of the same lift: its two limits and a state between them.
BY_STATES = LiftDescription.parse(LIMITS, (0.0, 0.1875, 0.375), 0.1875)


def view_at(measured, *, description=BY_LENGTH, stream_ends_ns=None, now_ns=0):
    """The view at `now_ns` of the lift of `description`, measured at
    `measured` by a lift_states that arrived then, while the leader's own
    stream ends at `stream_ends_ns`."""
    return LiftView.of(
        DescriptionRead.read(description),
        LiftReport.parse(measured, now_ns),
        stream_ends_ns,
        now_ns,
    )


def steps(warnings=None):
    """Steps whose warnings go to `warnings`, a list."""
    return LiftSteps((warnings if warnings is not None else []).append)


def line_of(steps, view):
    """The line of `steps` on `view`: its name, target and why, None for none."""
    line = steps.line(view)
    return None if line is None else (line.name, line.target, line.why)


def test_drive_links_window_is_half_a_second():
    assert WINDOW_NS == 500 * MS
    assert window_ends_ns(0, 0) == WINDOW_NS


def test_the_leaders_own_window_ends_half_a_second_and_a_step_after_its_last_send():
    assert window_ends_ns(100 * MS, 10 * MS) == 610 * MS
    assert window_ends_ns(2**63 - 2, 10 * MS) == 2**63 - 1, "saturates"
    with pytest.raises(ValueError, match="0 ns or more, not -1"):
        window_ends_ns(0, -1)


def test_the_control_of_the_lift_asks_for_a_step_by_its_sign():
    assert LiftStep.of(0.3) == LiftStep.UP
    assert LiftStep.of(-1.0) == LiftStep.DOWN
    assert LiftStep.of(0.0) is None
    assert LiftStep.of(-0.0) is None
    for bad in (1.5, math.nan):
        with pytest.raises(ValueError, match="deflection lift of"):
            LiftStep.of(bad)


def test_limits_descriptions_and_positions_not_a_lifts_are_refused_naming_them():
    with pytest.raises(ValueError) as refused:
        LiftLimits.parse(0.375, 0.0, 0.0625)
    assert str(refused.value) == (
        "describe_lift gives a lower_limit of 0.375 and an upper_limit of 0: both are "
        "finite, the upper limit above the lower"
    )
    with pytest.raises(ValueError, match="max_velocity of 0"):
        LiftLimits.parse(0.0, 0.375, 0.0)
    with pytest.raises(ValueError, match="step_length of 0"):
        LiftDescription.parse(LIMITS, [], 0.0)
    with pytest.raises(ValueError, match=r"named states at \[0.2, 0.1\]"):
        LiftDescription.parse(LIMITS, iter([0.2, 0.1]), 0.125)
    with pytest.raises(ValueError, match="joint_position of inf"):
        LiftReport.parse(math.inf, 0)
    assert LiftLimits.parse(0.0, 0.375, 0.0625) == LIMITS
    assert LiftDescription.parse(LIMITS, (), 0.125) == BY_LENGTH
    assert BY_STATES != BY_LENGTH


def test_a_held_step_sends_a_goal_a_step_on_and_its_release_cancels_it():
    lift = steps()
    assert lift.step(None, view_at(0.125)) is None
    order = lift.step(LiftStep.UP, view_at(0.125))
    goal = StepGoal(
        joint_position=0.25,
        duration_s=0.0,
        settle_tolerance_m=0.0625,
        settle_timeout_s=2.0,
    )
    assert order == LiftOrder.send(goal)
    assert order.goal == goal
    assert lift.answered(None) is None
    assert line_of(lift, view_at(0.2)) == ("raising", 0.25, None)
    cancel = lift.step(None, view_at(0.2))
    assert cancel == LiftOrder.cancel()
    assert cancel.goal is None
    assert line_of(lift, view_at(0.2)) == ("stopping", None, None)
    lift.ended(StepEnd.completed())
    assert lift.line(view_at(0.2)) is None


def test_a_refusal_a_failure_and_an_end_by_another_caller_say_why():
    for end, line in (
        (None, ("refused", None, "the base moves")),
        (StepEnd.failed("timeout"), ("failed", None, "timeout")),
        (StepEnd.cancelled("robot_stop"), ("ended", None, "robot_stop")),
    ):
        lift = steps()
        lift.step(LiftStep.DOWN, view_at(0.25))
        if end is None:
            lift.answered("the base moves")
        else:
            lift.answered(None)
            lift.ended(end)
        assert lift.step(LiftStep.DOWN, view_at(0.25)) is None, line
        assert line_of(lift, view_at(0.25)) == line


def test_a_step_of_a_lift_of_named_states_goes_to_the_next_and_stops_at_the_last():
    lift = steps()
    order = lift.step(LiftStep.UP, view_at(0.0625, description=BY_STATES))
    assert (order.goal.joint_position, order.goal.settle_tolerance_m) == (0.1875, 0.002)
    lift.answered(None)
    lift.ended(StepEnd.completed())
    order = lift.step(LiftStep.UP, view_at(0.1875, description=BY_STATES))
    assert order.goal.joint_position == 0.375
    lift.answered(None)
    lift.ended(StepEnd.completed())
    assert line_of(lift, view_at(0.375, description=BY_STATES)) == (
        "at_top",
        None,
        None,
    )


def test_a_held_step_says_why_no_goal_goes_while_the_lift_is_not_ready():
    report = LiftReport.parse(0.125, 0)
    read = DescriptionRead.read(BY_LENGTH)
    for view, line in (
        (LiftView.no_lift(), "no_lift"),
        (LiftView.of(DescriptionRead.unread(), report, None, 0), "reading_description"),
        (LiftView.of(read, None, None, 0), "not_reporting"),
        (LiftView.of(read, report, None, 500 * MS + 1), "not_reporting"),
    ):
        lift = steps()
        assert lift.step(LiftStep.UP, view) is None, line
        assert line_of(lift, view) == (line, None, None)
    unreadable = LiftView.of(DescriptionRead.unreadable("no answer"), report, None, 0)
    lift = steps()
    lift.step(LiftStep.UP, unreadable)
    assert line_of(lift, unreadable) == ("description_unreadable", None, "no answer")
    assert lift.step(LiftStep.UP, LiftView.of(read, report, None, 500 * MS)) is not None


def test_a_step_held_within_the_leaders_own_window_waits_and_goes_once_it_passes():
    ends_ns = window_ends_ns(0, 30 * MS)
    lift = steps()
    waiting = view_at(0.125, stream_ends_ns=ends_ns, now_ns=ends_ns)
    assert lift.step(LiftStep.UP, waiting) is None
    assert line_of(lift, waiting) == ("waiting", None, None)
    passed = view_at(0.125, stream_ends_ns=ends_ns, now_ns=ends_ns + 1)
    assert lift.step(LiftStep.UP, passed).goal.joint_position == 0.25


def test_an_answer_and_an_end_that_come_to_no_goal_are_handed_to_warn():
    warnings = []
    lift = steps(warnings)
    assert lift.answered(None) is None
    lift.ended(StepEnd.completed())
    assert warnings == [
        "an answer of a lift step came to no sent goal (None)",
        "the end of a lift step came to no accepted goal (None)",
    ]
    lift.step(LiftStep.UP, view_at(0.125))
    lift.answered(None)
    assert len(warnings) == 2, "an answer to the goal sent warns of nothing"


def test_what_warn_raises_comes_out_of_the_call():
    def warn(message):
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="no sent goal"):
        LiftSteps(warn).answered("refused")
