"""The setpoints an engine takes on its three driven slots: an arm's, whose
joints follow their positions, a gripper's, whose fingers follow its
opening, and a base's, whose wheels follow their velocities, as a wheel's
driver runs them in velocity mode.

A joint setpoint carries one position per joint and either no velocities or
one per joint, each a number from -MAX_VALUE to MAX_VALUE, the largest a
simulation holds: one past it is dropped as one that is not a number is. A
base's carries one velocity per wheel, which joint_link's leader of a
velocity-mode follower always sends. A gripper setpoint carries an opening
and a max effort of at least 0, each a number from -MAX_VALUE to MAX_VALUE.

`Setpoints` takes each setpoint a pair carries for a part the robot's model
has, keeps the latest of each part, and drops one the parse refuses, the log
saying why once until one of that part's setpoints fits.

A base follows nonzero wheel rates while both the age of the command on
the joint_states clock and the time since its first read on the engine
clock are at most LEADER_STREAMING_WINDOW_S. A missing clock, a future
stamp or a step back on either clock cancels motion. A valid stop always
takes effect. The engine holds the wheels at rate 0 and clears each rate
loop's integral when a setpoint expires or its pair disappears
(`Setpoints.keep_paired_bases`). Motion requires a fresh setpoint from
the current leader.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from control_core_py.runtime import CancellationToken, messages

from sim_robot_core.pairs import ARMS, BASE_NAME, BASES, GRIPPERS, PairTable
from sim_robot_core.registry import Registry

logger = logging.getLogger(__name__)

# MuJoCo's mjMAXVAL: a value past it is one the simulation has lost.
MAX_VALUE = 1e10

# joint_link bounds both the age of motion and the leader's silence.
LEADER_STREAMING_WINDOW_S = 0.5
_NS_PER_S = 1_000_000_000
_WINDOW_NS = round(LEADER_STREAMING_WINDOW_S * _NS_PER_S)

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
        arm's, with one velocity per wheel: joint_link's leader of a
        velocity-mode follower always sends the velocities, which the wheels
        follow. One that carries none raises ValueError saying to send
        them."""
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
class _BaseLead:
    peer: object
    setpoint: JointSetpoint | None = None
    stamp_ns: int | None = None
    first_step_ns: int | None = None


class _BaseSetpoints:
    """The leader and latest setpoint of each robot's base. Intake replaces
    the lead under the same lock that a step holds to check and read it."""

    def __init__(self, clocks: _BaseClocks) -> None:
        self._clocks = clocks
        self._lock = threading.Lock()
        self._leads: dict[str, _BaseLead] = {}
        # A replacement between steps can itself predate a rewind.
        self._last_step: dict[str, tuple[int, int | None]] = {}
        self._released: set[str] = set()

    def put(self, robot: str, peer, setpoint: JointSetpoint, stamp_s: float) -> bool:
        """Keeps the latest setpoint from the pair whose other end is
        `peer`. True for the first since the base last had none."""
        stamp_ns = None
        if math.isfinite(stamp_s) and stamp_s >= 0:
            # Split seconds as the wire encoder does to preserve epoch precision.
            seconds = int(stamp_s)
            stamp_ns = seconds * _NS_PER_S + round((stamp_s - seconds) * _NS_PER_S)
        with self._lock:
            lead = self._leads.get(robot)
            self._leads[robot] = _BaseLead(peer, setpoint, stamp_ns)
            self._released.discard(robot)
            return lead is None or lead.setpoint is None

    def latest(self, robot: str, now_s: float) -> tuple[JointSetpoint | None, bool]:
        """Checks both clocks at this step. Discarding an expired setpoint
        keeps it from taking effect if its stamp comes back into range."""
        step_ns, state_ns = self._clocks(now_s)
        with self._lock:
            previous = self._last_step.get(robot)
            self._last_step[robot] = (step_ns, state_ns)
            lead = self._leads.get(robot)
            if lead is None or lead.setpoint is None:
                released = robot in self._released
                self._released.discard(robot)
                return None, released
            if lead.first_step_ns is None:
                lead.first_step_ns = step_ns
            rewound = previous is not None and (
                step_ns < previous[0]
                or (state_ns is not None and previous[1] is not None and state_ns < previous[1])
            )
            stopped = not any(lead.setpoint.velocities)
            if _current(lead.first_step_ns, step_ns) and (
                stopped or (not rewound and _current(lead.stamp_ns, state_ns))
            ):
                return lead.setpoint, False
            self._leads[robot] = _BaseLead(lead.peer)
        logger.info(f"the base setpoint of '{robot}' expired: its wheels hold where they stand")
        return None, True

    def keep_paired(self, pairs: PairTable) -> list[tuple[str, object]]:
        """Forgets each leader whose pair is not the one `pairs` holds for
        its robot's base now, with the setpoint it sent, which releases its
        robot's wheels, and names each (robot, leader) it forgets: once per
        pair, whether or not its setpoint was dropped before. A setpoint put
        or dropped while the pairs are read waits for the next reading: a
        setpoint put came on the pair the slot holds then."""
        with self._lock:
            seen = dict(self._leads)
        # The pairs are read outside the lock, which a thread stepping the
        # scene takes on every step.
        paired = {robot: pairs.peer_of(BASES, robot, BASE_NAME) for robot in seen}
        with self._lock:
            gone = [
                (robot, lead)
                for robot, lead in seen.items()
                if lead.peer != paired[robot] and self._leads.get(robot) is lead
            ]
            for robot, lead in gone:
                del self._leads[robot]
                if lead.setpoint is not None:
                    self._released.add(robot)
        return [(robot, lead.peer) for robot, lead in gone]

    def set_down(self, robot: str) -> None:
        """Drops `robot`'s setpoint, keeping its leader, as a move that sets
        the robot down does: its wheels hold at rate 0 and are not
        released."""
        with self._lock:
            lead = self._leads.get(robot)
            if lead is not None:
                self._leads[robot] = _BaseLead(lead.peer)
            self._released.discard(robot)

    def forget(self, robot: str) -> None:
        """Drops what a robot that left the scene had commanded, its leader
        with it."""
        with self._lock:
            self._leads.pop(robot, None)
            self._last_step.pop(robot, None)
            self._released.discard(robot)


class Setpoints:
    """The latest setpoint of each arm, gripper and base of each robot, as an
    engine takes them on its three driven slots: the node's loop takes them
    (`consume`), and the thread that steps the scene reads them. Every
    method holds a lock while it reads or writes a store, so any thread may
    call any of them.

    `pairs` reads each slot's pairs into robots and parts, and `robots` gives
    the model entry of each robot the scene holds, whose arms and base say
    how many joints each setpoint carries. `base_clocks` takes a
    step's engine time in seconds and gives the engine and joint_states
    times in nanoseconds. A missing state clock gives None."""

    def __init__(self, pairs: PairTable, robots: Registry, base_clocks: _BaseClocks) -> None:
        self._pairs = pairs
        self._robots = robots
        self._lock = threading.Lock()
        # The latest setpoint of each arm and gripper, by (robot, part).
        self._arms: dict[tuple[str, str], JointSetpoint] = {}
        self._grippers: dict[tuple[str, str], GripperSetpoint] = {}
        self._bases = _BaseSetpoints(base_clocks)
        # The parts whose setpoints the parse refuses since one of them last
        # fit, by (robot, part): each is logged once.
        self._refusing: set[tuple[str, str]] = set()

    async def consume(
        self, slot: str, subscribe: Callable[[], Awaitable], token: CancellationToken
    ) -> None:
        """Takes each setpoint that arrives on `slot` (ARMS, GRIPPERS or
        BASES) through the subscription `subscribe` opens, a node's generated
        `subscribe(node_runner)`, until the subscription ends or `token`, the
        node's cancellation token, cancels. A setpoint from a pair the slot
        does not hold, or that no robot answers for, goes nowhere. A frame
        that does not read is dropped, and logged once a run of them
        (control_core_py.runtime.messages)."""
        take = {ARMS: self._take_arm, GRIPPERS: self._take_gripper, BASES: self._take_base}[slot]
        subscription = await subscribe()
        async for peer, msg in messages(subscription, token, f"{slot} setpoints", logger.warning):
            named = self._pairs.pair_of(slot, peer)
            if named is not None:
                robot, part = named
                take(peer, robot, part, msg)

    def _take_arm(self, _peer, robot: str, arm: str, msg) -> None:
        joints = self._joints_of(robot, ARMS, arm)
        if joints is None:
            return
        setpoint = self._parsed(
            robot,
            arm,
            lambda: JointSetpoint.parse(msg.positions, msg.velocities, len(joints), "joints"),
        )
        if setpoint is not None:
            self._keep(self._arms, robot, arm, setpoint)

    def _take_gripper(self, _peer, robot: str, gripper: str, msg) -> None:
        if self._joints_of(robot, GRIPPERS, gripper) is None:
            return
        setpoint = self._parsed(
            robot, gripper, lambda: GripperSetpoint.parse(msg.opening, msg.max_effort)
        )
        if setpoint is not None:
            self._keep(self._grippers, robot, gripper, setpoint)

    def _take_base(self, peer, robot: str, base: str, msg) -> None:
        wheels = self._joints_of(robot, BASES, base)
        if wheels is None:
            return
        setpoint = self._parsed(
            robot,
            base,
            lambda: JointSetpoint.parse_wheels(msg.positions, msg.velocities, len(wheels)),
        )
        if setpoint is not None and self._bases.put(robot, peer, setpoint, msg.timestamp):
            logger.info(f"first setpoint for '{robot}' {base}")

    def _joints_of(self, robot: str, slot: str, part: str) -> tuple[str, ...] | None:
        """The joints the part `part` of `robot` on `slot` moves, or None for
        a robot the scene does not hold or a part its model lacks, whose
        setpoints drive nothing."""
        held = self._robots.of_name(robot)
        return None if held is None else held.entry.joints_of(slot, part)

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

    def _keep(self, store: dict, robot: str, part: str, setpoint) -> None:
        with self._lock:
            first = (robot, part) not in store
            store[(robot, part)] = setpoint
        if first:
            logger.info(f"first setpoint for '{robot}' {part}")

    # --- read on the thread that steps the scene ---

    def arm(self, robot: str, arm: str) -> JointSetpoint | None:
        """The latest setpoint of `robot`'s `arm`, or None before its first:
        an arm holds its last setpoint."""
        with self._lock:
            return self._arms.get((robot, arm))

    def gripper(self, robot: str, gripper: str) -> GripperSetpoint | None:
        """The latest setpoint of `robot`'s `gripper`, or None before its
        first."""
        with self._lock:
            return self._grippers.get((robot, gripper))

    def base(self, robot: str, now_s: float) -> tuple[JointSetpoint | None, bool]:
        """The setpoint at this step, or None for rate 0, and whether the
        engine must clear the wheels' integrals. Reading both together keeps
        a new arrival from erasing the hold this step must apply."""
        return self._bases.latest(robot, now_s)

    # --- read on either ---

    def keep_paired_bases(self) -> None:
        """Logs each base pair that is gone, naming its leader, and drops the
        setpoint it sent, which releases its wheels: they hold where they
        stand until a leader sends again."""
        for robot, leader in self._bases.keep_paired(self._pairs):
            logger.info(
                f"the base pair of robot '{robot}' with '{leader.producer.instance_id}' on core "
                f"node '{leader.producer.core_node}' is gone: its wheels hold where they stand"
            )

    def drop_base(self, robot: str) -> None:
        """Drops the setpoint `robot`'s wheels follow, as a move that sets the
        robot down does: they hold at rate 0 until its leader sends again."""
        self._bases.set_down(robot)

    def forget(self, robot: str) -> None:
        """Drops what a robot that left the scene had commanded, so a robot
        that joins under the same name drives nothing until its own leaders
        send."""
        with self._lock:
            for store in (self._arms, self._grippers):
                for key in [key for key in store if key[0] == robot]:
                    del store[key]
            self._refusing = {key for key in self._refusing if key[0] != robot}
        self._bases.forget(robot)
