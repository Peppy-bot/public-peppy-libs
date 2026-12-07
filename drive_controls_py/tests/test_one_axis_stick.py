"""The stick that turns the base or steps the lift, one axis at a time, as the
bindings give control_core's: what a reading takes and refuses, and the axis
that holds the stick from one reading to the next. The rule itself is
control_core's, and its tests are there."""

import math

import pytest

from drive_controls_py import LiftStep, OneAxisStick


def readings(*sticks):
    """Each reading of `sticks`, each a turn and a lift, in turn, as a stick
    at rest registers them."""
    stick = OneAxisStick()
    return [stick.register(turn, lift) for turn, lift in sticks]


def test_the_axis_that_leaves_the_rest_band_first_holds_the_stick_until_both_rest():
    assert readings((0.2, 0.0), (0.6, 0.7), (0.0, 0.9), (0.0, 0.0), (0.0, 0.3)) == [
        (0.2, None),
        (0.6, None),
        (0.0, None),
        (0.0, None),
        (0.0, LiftStep.UP),
    ], "the turn first"
    assert readings(
        (0.0, -0.1), (-0.9, -0.4), (-0.9, 0.0), (0.0, 0.0), (-0.9, 0.0)
    ) == [
        (0.0, LiftStep.DOWN),
        (0.0, LiftStep.DOWN),
        (0.0, None),
        (0.0, None),
        (-0.9, None),
    ], "the lift first"


def test_a_reading_outside_full_deflection_is_refused_and_the_stick_stays_as_it_was():
    stick = OneAxisStick()
    stick.register(0.0, 0.5)
    for turn, lift, axis in ((1.5, 0.0, "turn"), (0.0, math.nan, "lift")):
        with pytest.raises(ValueError, match=f"deflection {axis} of"):
            stick.register(turn, lift)
    assert stick.register(0.9, 0.0) == (0.0, None), "the lift holds the stick"
