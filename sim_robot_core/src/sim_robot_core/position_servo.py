"""The rule a MuJoCo model's position servo on a joint is held to, read from
the numbers of the model's actuators: one actuator drives the joint, through
a joint transmission of gear 1, with no dynamics, its force kp times its
control less kp times the joint's position and kv times its velocity, kp
above 0 and kv 0 or more, as MJCF's `<position>` writes it, and capped at a
force even about zero by its forcerange, the joint's actuatorfrcrange or
both. The MuJoCo engine that runs a lift's slide on its servo and the builder
that writes the Isaac stage of a robot's joints from its MJCF hold it to this
one rule.

`position_servo` reads a model by MuJoCo's arrays of its actuators and
joints (`MjModel.actuator_*`, `MjModel.jnt_actfrc*`, `nu`) and their names
(`model.actuator(index).name`), so it needs no MuJoCo here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sim_robot_core.rate_loop import BIAS_AFFINE, DYN_NONE, GAIN_FIXED, joint_actuators


@dataclass(frozen=True)
class PositionServo:
    """The position servo of a joint: its actuator's index in the model, its
    stiffness kp (N*m/rad or N/m), its damping kv (N*m*s/rad or N*s/m) and
    the force it is capped at (N*m or N), the smaller of its two caps where
    both hold."""

    actuator: int
    kp: float
    kv: float
    cap: float


def _servo_gains(model, actuator: int) -> tuple[float, float] | None:
    """The (kp, kv) of `actuator` when it is a position servo of gear 1: no
    dynamics, a fixed gain kp above 0, and the affine bias [0, -kp, -kv] of
    a kv of 0 or more; None for any other."""
    kp = float(model.actuator_gainprm[actuator][0])
    zero, stiffness, damping = (float(value) for value in model.actuator_biasprm[actuator][:3])
    servo = (
        int(model.actuator_dyntype[actuator]) == DYN_NONE
        and int(model.actuator_gaintype[actuator]) == GAIN_FIXED
        and int(model.actuator_biastype[actuator]) == BIAS_AFFINE
        and math.isfinite(kp)
        and kp > 0.0
        and zero == 0.0
        and stiffness == -kp
        and math.isfinite(damping)
        and damping <= 0.0
        and float(model.actuator_gear[actuator][0]) == 1.0
    )
    return (kp, -damping) if servo else None


def position_servo(model, joint: str, joint_id: int) -> PositionServo | None:
    """The position servo the rule holds `joint`, the joint of index
    `joint_id` of `model`, to; None for a joint no actuator drives. Several
    actuators on the joint, an actuator that is no position servo of gear 1,
    and a force capped at nothing or unevenly raise ValueError naming the
    joint and what its MJCF needs."""
    where = f"joint '{joint}'"
    drivers = joint_actuators(model, joint_id)
    if not drivers:
        return None
    if len(drivers) > 1:
        raise ValueError(
            f"{where}: {len(drivers)} actuators drive it; drive it with one <position> actuator, its "
            "kp and kv the servo's gains"
        )
    (actuator,) = drivers
    gains = _servo_gains(model, actuator)
    if gains is None:
        raise ValueError(
            f"{where}: its actuator '{model.actuator(actuator).name}' is no position servo of gear 1; "
            "drive it with a <position> actuator of gear 1"
        )
    caps = [
        (float(low), float(high))
        for limited, (low, high) in (
            (model.actuator_forcelimited[actuator], model.actuator_forcerange[actuator]),
            (model.jnt_actfrclimited[joint_id], model.jnt_actfrcrange[joint_id]),
        )
        if limited
    ]
    if not caps or any(low != -high for low, high in caps):
        raise ValueError(
            f"{where}: its actuator force is capped at {caps or 'nothing'}; give its <position> "
            "actuator a forcerange of -cap cap"
        )
    kp, kv = gains
    return PositionServo(actuator=actuator, kp=kp, kv=kv, cap=min(high for _, high in caps))
