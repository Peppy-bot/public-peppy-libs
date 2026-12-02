"""The setpoints an engine takes on its four driven slots: an arm's, whose
joints follow their positions, a gripper's, whose fingers follow its
opening, a base's, whose wheels follow their velocities, as a wheel's
driver runs them in velocity mode, and a lift's, whose slide follows its
position, as the lift's drive runs it in position mode.

A joint setpoint carries one position per joint and either no velocities or
one per joint, each a number from -MAX_VALUE to MAX_VALUE, the largest a
simulation holds: one past it is dropped as one that is not a number is. A
base's carries one velocity per wheel, which joint_link's leader of a
velocity-mode follower always sends, and a lift's the one position of its
slide. A gripper setpoint carries an opening and a max effort of at least 0,
each a number from -MAX_VALUE to MAX_VALUE.

An arm and a lift hold their last setpoint. A lift's slide runs a position
servo whose target moves toward the setpoint's position, held within the
lift's travel, by at most the lift's top speed times the length of each
physics step, as the lift's drive limits its speed, from where the step
before left it, or from the slide's measured position on the step an engine
starts the servo on (`lift_command`); the setpoint's velocity, held within
the lift's top speed, rides as the servo's velocity feedforward.

`Setpoints` takes each setpoint a pair carries for a part the robot's model
has, keeps the latest of each part, and drops one the parse refuses, the log
saying why once until one of that part's setpoints fits.

A base's wheels follow as joint_link's follower of a velocity-mode device
follows: from each setpoint that arrives until more than
LEADER_STREAMING_WINDOW_S pass with no setpoint, on the simulation clock, the
engine's own, and then they hold at rate 0. The engine's clock moves at its
steps, so the first step that reads a setpoint starts its window, within a
step of its arrival on that clock. A base's setpoint also belongs to the
pair it came on (`Setpoints.keep_paired_bases`): a reading of the pairs that finds that pair
gone drops it. Either drop releases the wheels, which an engine then holds
where they stand, the integral of each wheel's rate loop cleared, at rate 0
until a leader sends again; a pair that comes back drives nothing until its
own leader sends.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from control_core_py.runtime import CancellationToken, messages

from sim_robot_core.models import Lift
from sim_robot_core.pairs import ARMS, BASE_NAME, BASES, GRIPPERS, LIFTS, PairTable
from sim_robot_core.registry import Registry

logger = logging.getLogger(__name__)

# MuJoCo's mjMAXVAL: a value past it is one the simulation has lost.
MAX_VALUE = 1e10

# How long the leader's silence ends its stream (s): joint_link's 0.5 s for a
# follower of a velocity-mode device, drive_link's window. A base's wheels
# follow from each setpoint until more than this passes on the simulation
# clock with no setpoint, and then hold at rate 0.
LEADER_STREAMING_WINDOW_S = 0.5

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

    @staticmethod
    def parse_lift(positions: Sequence[float], velocities: Sequence[float]) -> JointSetpoint:
        """The setpoint of a lift, as `parse` takes an arm's, of the one
        prismatic joint a lift moves on."""
        return JointSetpoint.parse(positions, velocities, 1, "joint")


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


@dataclass(frozen=True)
class LiftCommand:
    """What the servo of a lift's slide runs on one physics step: its target
    (m) and the velocity it feeds forward, its setpoint's held within the
    lift's top speed (m/s)."""

    target: float
    velocity: float


def lift_command(
    lift: Lift,
    setpoint: JointSetpoint,
    step_s: float,
    last: LiftCommand | None,
    measured_m: float,
) -> LiftCommand:
    """The command of `lift`'s servo for a physics step `step_s` long: its
    target moved toward `setpoint`'s position, held within the lift's travel,
    by at most the distance the lift's top speed covers in the step, from
    `last`'s target, the command of the step before, or from `measured_m`,
    the slide's measured position, on the first step (`last` None); and the
    setpoint's velocity held within the lift's top speed either way, 0 for
    one that carries none. A step that is not a finite time of 0 s or more
    raises ValueError."""
    if not step_s >= 0.0 or math.isinf(step_s):
        raise ValueError(f"a physics step lasts a finite time of 0 s or more, not {step_s!r} s")
    aim = min(max(setpoint.positions[0], lift.lower), lift.upper)
    start = measured_m if last is None else last.target
    reach = lift.max_velocity * step_s
    velocity = setpoint.velocities[0] if setpoint.velocities else 0.0
    return LiftCommand(
        target=start + min(max(aim - start, -reach), reach),
        velocity=min(max(velocity, -lift.max_velocity), lift.max_velocity),
    )


class _BaseSetpoints:
    """Each robot's base leader, the peer of the pair its latest setpoint
    came on, from that setpoint until a reading finds that pair gone; the
    setpoint its wheels follow, until it is dropped; and the engine time of
    the first step that read that setpoint. Every method holds the store's
    lock while it reads or writes the store, so any thread may call any of
    them, the thread that steps the scene among them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Each robot's (leader, setpoint), the setpoint None once dropped: a
        # new tuple for each setpoint put and each drop.
        self._leads: dict[str, tuple[object, JointSetpoint | None]] = {}
        # The engine time of the first step that read each robot's setpoint.
        self._since: dict[str, float] = {}
        # The robots whose wheels a dropped setpoint released, until the
        # engine holds them.
        self._released: set[str] = set()

    def put(self, robot: str, peer, setpoint: JointSetpoint) -> bool:
        """Keeps `setpoint` as the latest of `robot`'s base, from the pair
        whose other end is `peer`, its leader from now on. True for the
        first setpoint since the robot's base last had none."""
        with self._lock:
            first = self._setpoint_of(robot) is None
            self._leads[robot] = (peer, setpoint)
            self._since.pop(robot, None)
            self._released.discard(robot)
        return first

    def latest(self, robot: str) -> JointSetpoint | None:
        """The setpoint `robot`'s wheels follow, or None while they hold at
        rate 0."""
        with self._lock:
            return self._setpoint_of(robot)

    def drop_stale(self, robot: str, now_s: float) -> bool:
        """Drops `robot`'s setpoint, and releases its wheels, once `now_s`,
        the engine time of this step, lies more than
        LEADER_STREAMING_WINDOW_S past the first step that read it; True when
        it does. The first step that reads a setpoint starts its window, and
        so does a step whose engine clock went back before that start."""
        with self._lock:
            if self._setpoint_of(robot) is None:
                return False
            since = self._since.get(robot)
            if since is None or now_s < since:
                self._since[robot] = now_s
                return False
            if now_s - since <= LEADER_STREAMING_WINDOW_S:
                return False
            self._drop(robot)
        return True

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
                if lead[0] != paired[robot] and self._leads.get(robot) is lead
            ]
            for robot, (_, setpoint) in gone:
                del self._leads[robot]
                self._since.pop(robot, None)
                if setpoint is not None:
                    self._released.add(robot)
        return [(robot, leader) for robot, (leader, _) in gone]

    def take_release(self, robot: str) -> bool:
        """Whether `robot`'s wheels were released since the engine last
        asked, which they are once: the engine then holds them where they
        stand."""
        with self._lock:
            released = robot in self._released
            self._released.discard(robot)
        return released

    def set_down(self, robot: str) -> None:
        """Drops `robot`'s setpoint, keeping its leader, as a move that sets
        the robot down does: its wheels hold at rate 0 and are not
        released."""
        with self._lock:
            lead = self._leads.get(robot)
            if lead is not None:
                self._leads[robot] = (lead[0], None)
            self._since.pop(robot, None)
            self._released.discard(robot)

    def forget(self, robot: str) -> None:
        """Drops what a robot that left the scene had commanded, its leader
        with it."""
        with self._lock:
            self._leads.pop(robot, None)
            self._since.pop(robot, None)
            self._released.discard(robot)

    def _setpoint_of(self, robot: str) -> JointSetpoint | None:
        """The setpoint `robot`'s wheels follow; the caller holds the lock."""
        lead = self._leads.get(robot)
        return None if lead is None else lead[1]

    def _drop(self, robot: str) -> None:
        """Drops `robot`'s setpoint, keeping its leader, and releases its
        wheels; the caller holds the lock."""
        self._leads[robot] = (self._leads[robot][0], None)
        self._since.pop(robot, None)
        self._released.add(robot)


class Setpoints:
    """The latest setpoint of each arm, gripper, base and lift of each robot,
    as an engine takes them on its four driven slots: the node's loop takes
    them (`consume`), and the thread that steps the scene reads them. Every
    method holds a lock while it reads or writes a store, so any thread may
    call any of them.

    `pairs` reads each slot's pairs into robots and parts, and `robots` gives
    the model entry of each robot the scene holds, whose arms and base say
    how many joints each setpoint carries."""

    def __init__(self, pairs: PairTable, robots: Registry) -> None:
        self._pairs = pairs
        self._robots = robots
        self._lock = threading.Lock()
        # The latest setpoint of each arm, gripper and lift, by (robot, part).
        self._arms: dict[tuple[str, str], JointSetpoint] = {}
        self._grippers: dict[tuple[str, str], GripperSetpoint] = {}
        self._lifts: dict[tuple[str, str], JointSetpoint] = {}
        self._bases = _BaseSetpoints()
        # The parts whose setpoints the parse refuses since one of them last
        # fit, by (robot, part): each is logged once.
        self._refusing: set[tuple[str, str]] = set()

    async def consume(
        self, slot: str, subscribe: Callable[[], Awaitable], token: CancellationToken
    ) -> None:
        """Takes each setpoint that arrives on `slot` (ARMS, GRIPPERS, BASES
        or LIFTS) through the subscription `subscribe` opens, a node's
        generated `subscribe(node_runner)`, until the subscription ends or
        `token`, the node's cancellation token, cancels. A setpoint from a pair the slot
        does not hold, or that no robot answers for, goes nowhere. A frame
        that does not read is dropped, and logged once a run of them
        (control_core_py.runtime.messages)."""
        take = {
            ARMS: self._take_arm,
            GRIPPERS: self._take_gripper,
            BASES: self._take_base,
            LIFTS: self._take_lift,
        }[slot]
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
        if setpoint is not None and self._bases.put(robot, peer, setpoint):
            logger.info(f"first setpoint for '{robot}' {base}")

    def _take_lift(self, _peer, robot: str, lift: str, msg) -> None:
        if self._joints_of(robot, LIFTS, lift) is None:
            return
        setpoint = self._parsed(
            robot, lift, lambda: JointSetpoint.parse_lift(msg.positions, msg.velocities)
        )
        if setpoint is not None:
            self._keep(self._lifts, robot, lift, setpoint)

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

    def lift(self, robot: str, lift: str) -> JointSetpoint | None:
        """The latest setpoint of `robot`'s `lift`, or None before its first:
        a lift holds its last setpoint, as an arm does."""
        with self._lock:
            return self._lifts.get((robot, lift))

    def base(self, robot: str, now_s: float) -> JointSetpoint | None:
        """The setpoint `robot`'s wheels follow at `now_s`, the engine time of
        this step, or None while they hold at rate 0: none arrived since they
        were last released, or more than LEADER_STREAMING_WINDOW_S passed with
        no newer one, which releases them (`take_base_release`)."""
        if self._bases.drop_stale(robot, now_s):
            logger.info(
                f"the base of '{robot}' had no setpoint for more than "
                f"{LEADER_STREAMING_WINDOW_S:g} s: its wheels hold where they stand"
            )
        return self._bases.latest(robot)

    def take_base_release(self, robot: str) -> bool:
        """Whether `robot`'s wheels were released since the engine last
        asked, once: their setpoint was dropped, and the engine holds them
        where they stand."""
        return self._bases.take_release(robot)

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
            for store in (self._arms, self._grippers, self._lifts):
                for key in [key for key in store if key[0] == robot]:
                    del store[key]
            self._refusing = {key for key in self._refusing if key[0] != robot}
        self._bases.forget(robot)
