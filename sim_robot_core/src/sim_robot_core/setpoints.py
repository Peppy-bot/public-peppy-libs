"""The setpoints an engine takes on its three driven slots: an arm's, whose
joints follow their positions, a gripper's, whose fingers follow its
opening, and a base's, whose wheels follow their velocities, as a wheel's
driver runs them in velocity mode.

A joint setpoint carries one position per joint and either no velocities or
one per joint, each a number from -MAX_VALUE to MAX_VALUE, the largest a
simulation holds: one past it is dropped as one that is not a number is. A
base's carries one velocity per wheel, which joint_link's writer of a
device in velocity mode always sends. A gripper setpoint carries an opening
and a max effort of at least 0, each a number from -MAX_VALUE to MAX_VALUE.

`Setpoints` takes each setpoint that the writer of a driven part sends, keeps
the latest of each part, and drops one the parse refuses, the log saying why
once until one of that part's setpoints fits. Each setpoint comes with the turn
of its writer, and one whose turn ended before the engine took it changes
nothing.

At the end of a turn an arm and a gripper hold the last setpoint they took. A
base follows nonzero wheel rates while the turn of their writer runs and while
both the age of the command on the joint_states clock and the time since its
first read on the engine clock are at most WRITER_STREAMING_WINDOW_S. A missing
clock, a future stamp or a step back on either clock cancels motion. A valid
stop takes effect for as long as its turn runs. The engine holds the wheels at
rate 0 and clears each rate loop's integral when a setpoint expires or its turn
ends. Motion requires a fresh setpoint from the current writer.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from control_core_py.runtime import CancellationToken, messages

from sim_robot_core.slots import ARMS, BASES, GRIPPERS

logger = logging.getLogger(__name__)

# MuJoCo's mjMAXVAL: a value past it is one the simulation has lost.
MAX_VALUE = 1e10

# joint_link bounds both the age of motion and the writer's silence.
WRITER_STREAMING_WINDOW_S = 0.5
_NS_PER_S = 1_000_000_000
_WINDOW_NS = round(WRITER_STREAMING_WINDOW_S * _NS_PER_S)

_Setpoint = TypeVar("_Setpoint")


def _checked(values: Sequence[float], a_value: str) -> tuple[float, ...]:
    """`values`, each a number from -MAX_VALUE to MAX_VALUE; a refusal calls
    each one `a_value` (a position, an opening)."""
    for value in values:
        if math.isnan(value):
            raise ValueError(f"was commanded {a_value} that is not a number")
        if not abs(value) <= MAX_VALUE:
            raise ValueError(
                f"was commanded {a_value} of {value:g}, and {a_value} is a number from "
                f"{-MAX_VALUE:g} to {MAX_VALUE:g}"
            )
    return tuple(float(value) for value in values)


@dataclass(frozen=True)
class JointSetpoint:
    """The setpoint of a part's joints: one position per joint, and either
    no velocities or one per joint."""

    positions: tuple[float, ...]
    velocities: tuple[float, ...]

    @staticmethod
    def parse(
        positions: Sequence[float], velocities: Sequence[float], count: int, joints: str
    ) -> JointSetpoint:
        """The setpoint of a part of `count` joints, which a refusal calls
        `joints` (joints, wheels). A count that is not the part's, and a
        value that is not a number or lies past MAX_VALUE, raise ValueError
        saying what the command got wrong."""
        if len(positions) != count:
            raise ValueError(f"has {count} {joints}, and the command carries {len(positions)} positions")
        if velocities and len(velocities) != count:
            raise ValueError(f"has {count} {joints}, and the command carries {len(velocities)} velocities")
        return JointSetpoint(
            positions=_checked(positions, "a position"),
            velocities=_checked(velocities, "a velocity"),
        )

    @staticmethod
    def parse_wheels(
        positions: Sequence[float], velocities: Sequence[float], wheels: int
    ) -> JointSetpoint:
        """The setpoint of a base of `wheels` wheels, as `parse` takes an
        arm's, with one velocity per wheel: joint_link's writer of a device
        in velocity mode always sends the velocities, which the wheels follow.
        One that carries none raises ValueError saying to send them."""
        setpoint = JointSetpoint.parse(positions, velocities, wheels, "wheels")
        if not setpoint.velocities:
            raise ValueError(
                f"has {wheels} wheels run in velocity mode, and the command carries no "
                "velocities: send one velocity per wheel"
            )
        return setpoint


@dataclass(frozen=True)
class GripperSetpoint:
    """The setpoint of a gripper: the opening its fingers go to, 0 closed and
    1 open, and the effort they may apply, 0 leaving the engine's own
    ceiling as the only one."""

    opening: float
    max_effort: float

    @staticmethod
    def parse(opening: float, max_effort: float) -> GripperSetpoint:
        """A value that is not a number or lies past MAX_VALUE, and a max
        effort below 0, raise ValueError saying what the command got
        wrong."""
        (opening,) = _checked((opening,), "an opening")
        (max_effort,) = _checked((max_effort,), "a max effort")
        if max_effort < 0.0:
            raise ValueError(
                f"was commanded a max effort of {max_effort:g}, and a max effort is at least 0"
            )
        return GripperSetpoint(opening=opening, max_effort=max_effort)


_BaseClocks = Callable[[float], tuple[int, int | None]]


def _current(start_ns: int | None, now_ns: int | None) -> bool:
    return start_ns is not None and now_ns is not None and 0 <= now_ns - start_ns <= _WINDOW_NS


@dataclass
class _BaseCommand:
    # The turn of the writer that sent it, peppylib's Turn.
    turn: object
    setpoint: JointSetpoint
    stamp_ns: int | None
    first_step_ns: int | None = None


class _BaseSetpoints:
    """The latest setpoint of each robot's base. Intake replaces it under the
    same lock that a step holds to check and read it."""

    def __init__(self, clocks: _BaseClocks) -> None:
        self._clocks = clocks
        self._lock = threading.Lock()
        self._commands: dict[str, _BaseCommand] = {}
        # A replacement between steps can itself predate a rewind.
        self._last_step: dict[str, tuple[int, int | None]] = {}

    def put(self, robot: str, turn, setpoint: JointSetpoint, stamp_s: float) -> bool:
        """Keeps the latest setpoint, which came in `turn`. True for the
        first since the base last had none."""
        stamp_ns = None
        if math.isfinite(stamp_s) and stamp_s >= 0:
            # Split seconds as the wire encoder does to preserve epoch precision.
            seconds = int(stamp_s)
            stamp_ns = seconds * _NS_PER_S + round((stamp_s - seconds) * _NS_PER_S)
        with self._lock:
            first = robot not in self._commands
            self._commands[robot] = _BaseCommand(turn, setpoint, stamp_ns)
            return first

    def latest(self, robot: str, now_s: float) -> tuple[JointSetpoint | None, bool]:
        """Checks the turn and both clocks at this step. Discarding an expired
        setpoint keeps it from taking effect if its stamp comes back into
        range."""
        step_ns, state_ns = self._clocks(now_s)
        with self._lock:
            previous = self._last_step.get(robot)
            self._last_step[robot] = (step_ns, state_ns)
            command = self._commands.get(robot)
            if command is None:
                return None, False
            if command.first_step_ns is None:
                command.first_step_ns = step_ns
            rewound = previous is not None and (
                step_ns < previous[0]
                or (state_ns is not None and previous[1] is not None and state_ns < previous[1])
            )
            stopped = not any(command.setpoint.velocities)
            written = command.turn.is_active()
            if (
                written
                and _current(command.first_step_ns, step_ns)
                and (stopped or (not rewound and _current(command.stamp_ns, state_ns)))
            ):
                return command.setpoint, False
            del self._commands[robot]
        cause = "setpoint expired" if written else f"writer {command.turn.writer} is gone"
        logger.info(f"the base of '{robot}': its {cause}: its wheels hold where they stand")
        return None, True

    def set_down(self, robot: str) -> None:
        """Drops `robot`'s setpoint, as a move that sets the robot down does:
        its wheels hold at rate 0 and are not released."""
        with self._lock:
            self._commands.pop(robot, None)

    def forget(self, robot: str) -> None:
        """Drops what a robot that left the scene had commanded."""
        with self._lock:
            self._commands.pop(robot, None)
            self._last_step.pop(robot, None)


class Setpoints:
    """The latest setpoint of each arm, gripper and base of each robot, as an
    engine takes them at the endpoints of its three driven slots: the node's
    loop takes them (`follow`), and the thread that steps the scene reads them.
    Every method holds a lock while it reads or writes a store, so any thread
    may call any of them.

    `base_clocks` takes a step's engine time in seconds and gives the engine
    and joint_states times in nanoseconds. A missing state clock gives None."""

    def __init__(self, base_clocks: _BaseClocks) -> None:
        self._lock = threading.Lock()
        # The latest setpoint of each arm and gripper, by (robot, part).
        self._arms: dict[tuple[str, str], JointSetpoint] = {}
        self._grippers: dict[tuple[str, str], GripperSetpoint] = {}
        self._bases = _BaseSetpoints(base_clocks)
        # The parts whose setpoints the parse refuses since one of them last
        # fit, by (robot, part): each is logged once.
        self._refusing: set[tuple[str, str]] = set()

    async def follow(
        self,
        slot: str,
        robot: str,
        part: str,
        joints: int,
        subscription,
        token: CancellationToken,
    ) -> None:
        """Takes each setpoint that the writer of `robot`'s `part` on `slot`
        (ARMS, GRIPPERS or BASES), a part of `joints` joints, sends to its
        endpoint, through `subscription`, a node's generated
        `subscribe(node_runner, endpoint)`, until the endpoint is withdrawn or
        `token`, the node's cancellation token, cancels. A setpoint whose turn
        ended before it is taken changes nothing. A frame that does not read is
        dropped, and logged once a run of them
        (control_core_py.runtime.messages)."""
        take = {ARMS: self._take_arm, GRIPPERS: self._take_gripper, BASES: self._take_base}[slot]
        label = f"'{robot}' {part} setpoints"
        async for turn, msg in messages(subscription, token, label, logger.warning):
            take(robot, part, joints, turn, msg)

    def _take_arm(self, robot: str, arm: str, joints: int, turn, msg) -> None:
        setpoint = self._parsed(
            robot,
            arm,
            lambda: JointSetpoint.parse(msg.positions, msg.velocities, joints, "joints"),
        )
        if setpoint is not None:
            self._keep(self._arms, robot, arm, turn, setpoint)

    def _take_gripper(self, robot: str, gripper: str, _joints: int, turn, msg) -> None:
        setpoint = self._parsed(
            robot, gripper, lambda: GripperSetpoint.parse(msg.opening, msg.max_effort)
        )
        if setpoint is not None:
            self._keep(self._grippers, robot, gripper, turn, setpoint)

    def _take_base(self, robot: str, base: str, wheels: int, turn, msg) -> None:
        setpoint = self._parsed(
            robot,
            base,
            lambda: JointSetpoint.parse_wheels(msg.positions, msg.velocities, wheels),
        )
        permit = None if setpoint is None else turn.try_apply()
        if permit is None:
            return
        with permit:
            first = self._bases.put(robot, turn, setpoint, msg.timestamp)
        if first:
            logger.info(f"first setpoint for '{robot}' {base}")

    def _parsed(self, robot: str, part: str, parse: Callable[[], _Setpoint]) -> _Setpoint | None:
        """The setpoint `parse` gives for `robot`'s `part`, or None for one it
        refuses, which is dropped, the log saying why the first time since
        one of the part's setpoints last fit."""
        try:
            setpoint = parse()
        except ValueError as error:
            with self._lock:
                first = (robot, part) not in self._refusing
                self._refusing.add((robot, part))
            if first:
                logger.warning(
                    f"dropping the setpoints for '{robot}' {part} until one fits: it {error}"
                )
            return None
        with self._lock:
            self._refusing.discard((robot, part))
        return setpoint

    def _keep(self, store: dict, robot: str, part: str, turn, setpoint) -> None:
        permit = turn.try_apply()
        if permit is None:
            return
        with permit, self._lock:
            first = (robot, part) not in store
            store[(robot, part)] = setpoint
        if first:
            logger.info(f"first setpoint for '{robot}' {part}")

    # --- read on the thread that steps the scene ---

    def arm(self, robot: str, arm: str) -> JointSetpoint | None:
        """The latest setpoint of `robot`'s `arm`, or None before its first:
        an arm holds its last setpoint, whether or not its writer is gone."""
        with self._lock:
            return self._arms.get((robot, arm))

    def gripper(self, robot: str, gripper: str) -> GripperSetpoint | None:
        """The latest setpoint of `robot`'s `gripper`, or None before its
        first: a gripper holds its last setpoint, as an arm does."""
        with self._lock:
            return self._grippers.get((robot, gripper))

    def base(self, robot: str, now_s: float) -> tuple[JointSetpoint | None, bool]:
        """The setpoint at this step, or None for rate 0, and whether the
        engine must clear the wheels' integrals. Reading both together keeps
        a new arrival from erasing the hold this step must apply."""
        return self._bases.latest(robot, now_s)

    # --- called on either ---

    def drop_base(self, robot: str) -> None:
        """Drops the setpoint `robot`'s wheels follow, as a move that sets the
        robot down does: they hold at rate 0 until its writer sends again."""
        self._bases.set_down(robot)

    def forget(self, robot: str) -> None:
        """Drops what a robot that left the scene had commanded, so a robot
        that joins under the same name drives nothing until its own writers
        send."""
        with self._lock:
            for store in (self._arms, self._grippers):
                for key in [key for key in store if key[0] == robot]:
                    del store[key]
            self._refusing = {key for key in self._refusing if key[0] != robot}
        self._bases.forget(robot)
