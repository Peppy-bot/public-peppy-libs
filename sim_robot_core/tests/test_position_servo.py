"""The rule a MuJoCo model's position servo on a joint is held to, read from
its actuators' numbers: one position servo of gear 1 on the joint, its force
capped at the joint's effort by its forcerange, and the joint's
actuatorfrcrange, where it has one, no narrower."""

from __future__ import annotations

import math
import re

import pytest
from actuators import DRIVEN, OTHER_JOINT, Actuator, Model, intvelocity, position, velocity

from sim_robot_core.position_servo import PositionServo, position_servo
from sim_robot_core.rate_loop import DYN_NONE

# The platform's lift as its URDF's limit gives it: up to 800 N either way.
LIFT_EFFORT_N = 800.0
# The platform's slide servo as its MJCF writes it: kp 26000 N/m, kv 1430
# N s/m, its force capped at the URDF's effort.
SLIDE_SERVO = position("lift_joint", 26000.0, kv=1430.0, force_range=(-LIFT_EFFORT_N, LIFT_EFFORT_N))


def test_a_joint_its_one_position_servo_drives_gives_the_servos_gains_and_cap():
    model = Model(velocity("wheel", 9.0, joint=OTHER_JOINT), SLIDE_SERVO)

    assert position_servo(model, "lift_joint", DRIVEN, LIFT_EFFORT_N) == PositionServo(
        actuator=1, kp=26000.0, kv=1430.0, cap=LIFT_EFFORT_N
    )


@pytest.mark.parametrize(
    "joint_range",
    [None, (-27.0, 27.0), (-30.0, 40.0)],
    ids=["none", "the_effort", "past_the_effort"],
)
def test_a_joint_range_at_or_past_the_effort_leaves_the_servo_capped_at_the_effort(joint_range):
    """OpenArm v2's third joint: 27 N m either way."""
    servo = position("j3", 190.0, kv=2.2, force_range=(-27.0, 27.0))
    ranges = {} if joint_range is None else {DRIVEN: joint_range}
    assert position_servo(Model(servo, joint_force_ranges=ranges), "j3", DRIVEN, 27.0).cap == 27.0


def test_a_joint_no_actuator_drives_has_no_servo():
    model = Model(velocity("wheel", 9.0, joint=OTHER_JOINT))
    assert position_servo(model, "finger_joint2", DRIVEN, 7.0) is None


@pytest.mark.parametrize(
    ("actuators", "joint_range", "refusal"),
    [
        (
            (SLIDE_SERVO, SLIDE_SERVO),
            None,
            "joint 'lift_joint': 2 actuators drive it; drive it with one <position> actuator, its kp "
            "and kv the servo's gains",
        ),
        (
            (velocity("lift_joint", 1430.0),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1; drive it "
            "with a <position> actuator of gear 1",
        ),
        (
            (intvelocity("lift_joint", 26000.0),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0, gear=2.0, force_range=(-800.0, 800.0)),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (position("lift_joint", 26000.0, kv=-1.0, force_range=(-800.0, 800.0)),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (
                Actuator(
                    "lift_joint", DRIVEN, DYN_NONE, 26000.0, (0.01, -26000.0, -1430.0), force_range=(-800.0, 800.0)
                ),
            ),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (position("lift_joint", math.inf, kv=1430.0, force_range=(-800.0, 800.0)),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' caps its force at nothing, and the joint's "
            'effort is 800; give it forcerange="-800 800"',
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0),),
            (-800.0, 800.0),
            "joint 'lift_joint': its actuator 'lift_joint' caps its force at nothing, and the joint's "
            'effort is 800; give it forcerange="-800 800"',
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0, force_range=(-400.0, 400.0)),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' caps its force at [-400, 400], and the "
            'joint\'s effort is 800; give it forcerange="-800 800"',
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0, force_range=(-800.0, 400.0)),),
            None,
            "joint 'lift_joint': its actuator 'lift_joint' caps its force at [-800, 400]",
        ),
        (
            (SLIDE_SERVO,),
            (-800.0, 400.0),
            "joint 'lift_joint': its actuatorfrcrange caps its actuator force at [-800, 400], and its "
            'effort is 800; give the joint actuatorfrcrange="-800 800", or none',
        ),
    ],
    ids=[
        "two_servos",
        "velocity_servo",
        "integrated",
        "geared",
        "negative_damping",
        "offset_bias",
        "infinite_kp",
        "uncapped",
        "the_joints_cap_alone",
        "below_the_effort",
        "uneven",
        "the_joints_cap_within_the_effort",
    ],
)
def test_a_joint_driven_otherwise_is_refused_saying_what_its_mjcf_needs(actuators, joint_range, refusal):
    ranges = {} if joint_range is None else {DRIVEN: joint_range}
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        position_servo(Model(*actuators, joint_force_ranges=ranges), "lift_joint", DRIVEN, LIFT_EFFORT_N)


@pytest.mark.parametrize("effort", [0.0, -800.0, math.nan, math.inf])
def test_an_effort_that_caps_no_force_is_refused(effort):
    with pytest.raises(ValueError, match="^joint 'lift_joint': its effort, .*, is no force cap; give the joint"):
        position_servo(Model(SLIDE_SERVO), "lift_joint", DRIVEN, effort)
