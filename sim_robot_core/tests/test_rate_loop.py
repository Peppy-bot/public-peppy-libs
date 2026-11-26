"""The rule a MuJoCo model of a base's wheel is held to, read from its
actuators' numbers: one velocity servo and one integrated-velocity servo on
the wheel's joint, of gear 1, the integrated one's activation unclamped."""

from __future__ import annotations

import re

import pytest
from actuators import DRIVEN, OTHER_JOINT, Model, intvelocity, position, velocity

from sim_robot_core.rate_loop import RateLoopActuators, wheel_rate_loop

WHEEL = DRIVEN


def test_a_wheel_driven_by_its_two_servos_gives_its_loop():
    model = Model(velocity("arm", 9.0, joint=OTHER_JOINT), velocity("p", 64.0), intvelocity("i", 128.0))

    assert wheel_rate_loop(model, "left_wheel", WHEEL) == RateLoopActuators(
        proportional=1, integral=2, proportional_gain=64.0, integral_gain=128.0
    )


@pytest.mark.parametrize(
    ("actuators", "refusal"),
    [
        (
            (position("p", 64.0), intvelocity("i", 128.0)),
            "wheel 'left_wheel': 2 actuators drive it; drive the wheel with one <velocity> actuator",
        ),
        (
            (intvelocity("i", 128.0),),
            "wheel 'left_wheel': 1 actuators drive it; drive the wheel with one <velocity> actuator",
        ),
        (
            (velocity("p", 64.0, gear=2.0), intvelocity("i", 128.0)),
            "wheel 'left_wheel': its actuator 'p' has gear 2; a wheel's setpoints are its rates",
        ),
        (
            (velocity("p", 64.0), intvelocity("i", 128.0, activation_limited=True)),
            "wheel 'left_wheel': its actuator 'i' clamps its activation; a wheel turns without end",
        ),
    ],
    ids=["position_servo", "one_servo", "geared", "clamped_integral"],
)
def test_a_wheel_driven_otherwise_is_refused_saying_what_its_mjcf_needs(actuators, refusal):
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        wheel_rate_loop(Model(*actuators), "left_wheel", WHEEL)
