"""The rule a MuJoCo model's position servo on a joint is held to, read from
its actuators' numbers: one position servo of gear 1 on the joint, its force
capped evenly by its forcerange, the joint's actuatorfrcrange or both."""

from __future__ import annotations

import re

import pytest
from actuators import DRIVEN, OTHER_JOINT, Model, intvelocity, position, velocity

from sim_robot_core.position_servo import PositionServo, position_servo

# The platform's slide servo as its MJCF writes it: kp 26000 N/m, kv 1430
# N s/m, its force capped at the URDF's effort, 800 N.
SLIDE_SERVO = position("lift_joint", 26000.0, kv=1430.0, force_range=(-800.0, 800.0))


def test_a_joint_its_one_position_servo_drives_gives_the_servos_gains_and_cap():
    model = Model(velocity("wheel", 9.0, joint=OTHER_JOINT), SLIDE_SERVO)

    assert position_servo(model, "lift_joint", DRIVEN) == PositionServo(
        actuator=1, kp=26000.0, kv=1430.0, cap=800.0
    )


@pytest.mark.parametrize(
    ("servo", "joint_range", "cap"),
    [
        (position("j3", 190.0, kv=2.2, force_range=(-40.0, 40.0)), (-27.0, 27.0), 27.0),
        (position("j3", 190.0, kv=2.2), (-27.0, 27.0), 27.0),
        (position("j3", 190.0, kv=2.2, force_range=(-27.0, 27.0)), None, 27.0),
    ],
    ids=["both", "the_joints", "the_actuators"],
)
def test_the_servo_is_capped_at_the_smaller_of_its_caps(servo, joint_range, cap):
    ranges = {} if joint_range is None else {DRIVEN: joint_range}
    assert position_servo(Model(servo, joint_force_ranges=ranges), "j3", DRIVEN).cap == cap


def test_a_joint_no_actuator_drives_has_no_servo():
    assert position_servo(Model(velocity("wheel", 9.0, joint=OTHER_JOINT)), "finger_joint2", DRIVEN) is None


@pytest.mark.parametrize(
    ("actuators", "refusal"),
    [
        (
            (SLIDE_SERVO, SLIDE_SERVO),
            "joint 'lift_joint': 2 actuators drive it; drive it with one <position> actuator, its kp "
            "and kv the servo's gains",
        ),
        (
            (velocity("lift_joint", 1430.0),),
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1; drive it "
            "with a <position> actuator of gear 1",
        ),
        (
            (intvelocity("lift_joint", 26000.0),),
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0, gear=2.0, force_range=(-800.0, 800.0)),),
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (position("lift_joint", 26000.0, kv=-1.0, force_range=(-800.0, 800.0)),),
            "joint 'lift_joint': its actuator 'lift_joint' is no position servo of gear 1",
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0),),
            "joint 'lift_joint': its actuator force is capped at nothing; give its <position> "
            "actuator a forcerange of -cap cap",
        ),
        (
            (position("lift_joint", 26000.0, kv=1430.0, force_range=(-800.0, 400.0)),),
            "joint 'lift_joint': its actuator force is capped at [(-800.0, 400.0)]",
        ),
    ],
    ids=["two_servos", "velocity_servo", "integrated", "geared", "negative_damping", "uncapped", "uneven"],
)
def test_a_joint_driven_otherwise_is_refused_saying_what_its_mjcf_needs(actuators, refusal):
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        position_servo(Model(*actuators), "lift_joint", DRIVEN)
