"""A MuJoCo model's actuators and joints by the arrays MjModel gives them,
for the rules that read a model's numbers (rate_loop, position_servo)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from sim_robot_core.rate_loop import BIAS_AFFINE, DYN_INTEGRATOR, DYN_NONE, GAIN_FIXED, TRN_JOINT

# The joint the actuators of a test drive, and one they leave alone.
DRIVEN = 3
OTHER_JOINT = 4
# How many joints a test's model holds: every joint index a test names.
JOINTS = 8


@dataclass(frozen=True)
class Actuator:
    name: str
    joint: int
    dynamics: int
    gain: float
    bias: tuple[float, float, float]
    gear: float = 1.0
    activation_limited: bool = False
    # The (low, high) its forcerange caps it at; None for an actuator whose
    # force no forcerange caps.
    force_range: tuple[float, float] | None = None


def velocity(name: str, kv: float, joint: int = DRIVEN, gear: float = 1.0) -> Actuator:
    return Actuator(name, joint, DYN_NONE, kv, (0.0, 0.0, -kv), gear)


def intvelocity(name: str, kp: float, joint: int = DRIVEN, activation_limited: bool = False) -> Actuator:
    return Actuator(name, joint, DYN_INTEGRATOR, kp, (0.0, -kp, 0.0), activation_limited=activation_limited)


def position(
    name: str,
    kp: float,
    kv: float = 0.0,
    joint: int = DRIVEN,
    gear: float = 1.0,
    force_range: tuple[float, float] | None = None,
) -> Actuator:
    return Actuator(name, joint, DYN_NONE, kp, (0.0, -kp, -kv), gear, force_range=force_range)


class Model:
    """A MuJoCo model's actuators, by the arrays MjModel gives them, and the
    actuator force range of each joint `joint_force_ranges` caps, by the
    joint's index."""

    def __init__(
        self, *actuators: Actuator, joint_force_ranges: dict[int, tuple[float, float]] | None = None
    ) -> None:
        self._actuators = actuators
        self.nu = len(actuators)
        self.actuator_trntype = [TRN_JOINT] * self.nu
        self.actuator_trnid = [[actuator.joint, -1] for actuator in actuators]
        self.actuator_gear = [[actuator.gear, 0.0, 0.0, 0.0, 0.0, 0.0] for actuator in actuators]
        self.actuator_dyntype = [actuator.dynamics for actuator in actuators]
        self.actuator_gaintype = [GAIN_FIXED] * self.nu
        self.actuator_biastype = [BIAS_AFFINE] * self.nu
        self.actuator_gainprm = [[actuator.gain] + [0.0] * 9 for actuator in actuators]
        self.actuator_biasprm = [list(actuator.bias) + [0.0] * 7 for actuator in actuators]
        self.actuator_actlimited = [actuator.activation_limited for actuator in actuators]
        self.actuator_forcelimited = [actuator.force_range is not None for actuator in actuators]
        self.actuator_forcerange = [actuator.force_range or (0.0, 0.0) for actuator in actuators]
        ranges = joint_force_ranges or {}
        self.jnt_actfrclimited = [joint in ranges for joint in range(JOINTS)]
        self.jnt_actfrcrange = [ranges.get(joint, (0.0, 0.0)) for joint in range(JOINTS)]

    def actuator(self, index: int):
        return SimpleNamespace(name=self._actuators[index].name)
