"""The rule a MuJoCo model's position servo on a joint is held to, read from
the numbers of the model's actuators: one actuator drives the joint, through
a joint transmission of gear 1, with no dynamics, its force kp times its
control less kp times the joint's position and kv times its velocity, kp
above 0 and kv 0 or more, as MJCF's `<position>` writes it, and capped at the
joint's effort, the description's largest force either way: its forcerange
is -effort to effort, the cap Waldo holds a lift's servo to, and the joint's
actuatorfrcrange, where the MJCF gives one, caps no narrower. The MuJoCo
engine that runs a lift's slide on its servo and the builder of the Isaac
stage of botshare's OpenArm-ready platform, which writes each joint's drive
from its MJCF, hold it to this one rule.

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
    the force it is capped at (N*m or N), the joint's effort."""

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


def position_servo(model, joint: str, joint_id: int, effort: float) -> PositionServo | None:
    """The position servo the rule holds `joint`, the joint of index
    `joint_id` of `model`, to, capped at `effort`, the joint's largest force
    either way (N*m or N); None for a joint no actuator drives. An effort
    that is no finite force above 0, several actuators on the joint, an
    actuator that is no position servo of gear 1, an actuator force capped
    anywhere but at the effort, and a joint's actuatorfrcrange that caps it
    narrower raise ValueError naming the joint and what its MJCF needs."""
    where = f"joint '{joint}'"
    if not (math.isfinite(effort) and effort > 0.0):
        raise ValueError(
            f"{where}: its effort, {effort!r}, is no force cap; give the joint a finite effort above 0 in "
            "its description's limit"
        )
    drivers = joint_actuators(model, joint_id)
    if not drivers:
        return None
    if len(drivers) > 1:
        raise ValueError(
            f"{where}: {len(drivers)} actuators drive it; drive it with one <position> actuator, its "
            "kp and kv the servo's gains"
        )
    (actuator,) = drivers
    name = model.actuator(actuator).name
    gains = _servo_gains(model, actuator)
    if gains is None:
        raise ValueError(
            f"{where}: its actuator '{name}' is no position servo of gear 1; drive it with a <position> "
            "actuator of gear 1"
        )
    cap = (-effort, effort)
    forcerange = f'"{-effort:g} {effort:g}"'
    actuator_cap = _force_cap(model.actuator_forcelimited[actuator], model.actuator_forcerange[actuator])
    if actuator_cap != cap:
        raise ValueError(
            f"{where}: its actuator '{name}' caps its force at {_cap_text(actuator_cap)}, and the joint's "
            f"effort is {effort:g}; give it forcerange={forcerange}"
        )
    joint_cap = _force_cap(model.jnt_actfrclimited[joint_id], model.jnt_actfrcrange[joint_id])
    if joint_cap is not None and not (joint_cap[0] <= -effort and effort <= joint_cap[1]):
        raise ValueError(
            f"{where}: its actuatorfrcrange caps its actuator force at {_cap_text(joint_cap)}, and its "
            f"effort is {effort:g}; give the joint actuatorfrcrange={forcerange}, or none"
        )
    kp, kv = gains
    return PositionServo(actuator=actuator, kp=kp, kv=kv, cap=effort)


def _force_cap(limited, force_range) -> tuple[float, float] | None:
    """The (low, high) a force range caps a force at where `limited` says it
    caps it; None where it caps nothing."""
    if not limited:
        return None
    low, high = force_range
    return (float(low), float(high))


def _cap_text(cap: tuple[float, float] | None) -> str:
    """A cap as a refusal names it: its range, or nothing."""
    return "nothing" if cap is None else f"[{cap[0]:g}, {cap[1]:g}]"
