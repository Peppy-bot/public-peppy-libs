"""The fleet of robot_leases:v1 that a node's harness tests script, by the rules of the daemon's
fleet book (peppy `crates/core-node-internal/src/services/fleet/book.rs`): the stack it lists
(`ScriptedStack`), its robots, the lease of each robot and the halt, at a revision that each step
moves on; and the stack's client, the node under test, whose calls of robot_leases:v1 it answers.
control_core::test_support::fleet in Python. One server per member serves it on the fleet mock of
the node's harness: `serve_fleet_changes`, `serve_fleet_check_move`, `serve_fleet_take`,
`serve_fleet_release`, `serve_fleet_open`, `serve_fleet_close`, `serve_fleet_lease` and
`serve_fleet_list`.

Each follow of `changes` gives the listing of the fleet as it stands, then each later step in
order. A loss (`ScriptedFleet.lose_follow`) ends each follow that runs once it has given the steps
the feed lets through, and the node's next goal starts a follow at the listing of that moment. A
later follow ends each follow that runs once it has given its listing, cancelled for
FOLLOW_REPLACED, as the daemon keeps one follow of `changes` per process of the client (peppy
`FleetBook::follow`). A hold of the feed (`ScriptedFleet.hold_feed`) keeps the steps made under it
from every follow that runs until its release, and every other member answers from the newest
step: a test holds the feed to make a change the node has not heard. A silent fleet
(`ScriptedFleet.silence`) gives each follow it starts nothing, until it answers again
(`ScriptedFleet.answer_again`) and ends each such follow as lost.

The client takes, releases, opens and closes leases by the daemon's rules, and each `lease` goal
of the client gives the end of each of its leases that the fleet ends: a halt ends every lease,
and `ScriptedFleet.end_lease` one, and a release of the client ends its lease with the event the
daemon sends the releaser. The fleet keeps each call of the client in order
(`ScriptedFleet.calls`), and each request of `check_move` (`ScriptedFleet.asked`).

Each server takes `peppygen`, the generated package of the node under test, and builds each
message from its modules at link id `fleet`, as do `changes_feedback` and `lease_feedback`, which
build a feedback of `changes` and of `lease` for a test that sends its own.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import ModuleType
from typing import Any

from control_core_py.robot_leases import ChangeKind, LeaseEventKind, MoveRefusalKind

# How long a mock waits for the next request or goal of the node: longer than any test.
IDLE_S = 3600.0

# The message a lost follow fails with, as `resource_unavailable`.
FOLLOW_LOST = "the scripted fleet lost the follow"

# The reason the fleet ends a follow that the node cancels with.
FOLLOW_CANCELLED = "the node cancelled the follow"

# The reason the fleet ends a follow that a later follow of the node replaced with: the daemon's
# own (peppy `crates/core-node-internal/src/services/daemon_interfaces/robot_leases.rs:339`).
FOLLOW_REPLACED = "a later `changes` goal of the same process of the client replaced it"

# The reason each `lease` goal of the client ends cancelled with at
# `ScriptedFleet.end_lease_goal`, as a daemon that starts again ends the goals of its clients.
LEASE_GOAL_ENDED = "the daemon ended the lease goal (by tests)"

# The reason the fleet ends a `lease` goal that the node cancels with.
LEASE_GOAL_CANCELLED = "the node cancelled the lease goal"

# The message of each close that the fleet refuses after `ScriptedFleet.refuse_closes`, as
# `attempt_failed`.
CLOSE_REFUSED = "the daemon did not close the lease"

# The launcher of the listed stack, and the option of each of its robots.
_LISTED = "tests"

# The exceptions a failed messaging call of peppylib raises, which a mock pump handles as its Rust
# twin handles an `Err` (peppylib `testing.py`, `_MESSAGING_ERRORS`): a server ends a goal it cannot
# answer at one of them, and any other error surfaces.
_MESSAGING_ERRORS = (ConnectionError, RuntimeError, TimeoutError, ValueError)


class RobotKind(StrEnum):
    """Whether a robot is a physical one or a simulation of one, as the listing names it."""

    SIMULATED = "simulated"
    PHYSICAL = "physical"


@dataclass(frozen=True)
class ScriptedInstance:
    """An instance a robot runs: its name in the copy of the robot, its id, and its node with the
    node's tag."""

    name: str
    id: str
    node: str
    node_tag: str


@dataclass(frozen=True)
class ScriptedContract:
    """A contract a robot implements: its name, tag and pin, and the names of the instances that
    implement it."""

    name: str
    tag: str
    sha256: str
    instances: tuple[str, ...]


@dataclass(frozen=True)
class ScriptedRobot:
    """A robot the fleet lists, on the wall clock and running."""

    name: str
    kind: RobotKind
    instances: tuple[ScriptedInstance, ...]
    contracts: tuple[ScriptedContract, ...]

    @classmethod
    def named(cls, name: str) -> ScriptedRobot:
        """The simulated robot `name`, with no instance and no contract."""
        return cls(name, RobotKind.SIMULATED, (), ())

    def _runs(self, instance_id: str) -> bool:
        """Whether the robot runs the instance `instance_id`."""
        return any(instance.id == instance_id for instance in self.instances)


@dataclass(frozen=True)
class ScriptedDocument:
    """The document of a contract the stack lists: its name, tag and pin, and its text."""

    name: str
    tag: str
    sha256: str
    document: str


@dataclass(frozen=True)
class ScriptedNode:
    """A node the stack runs on its one machine: its name and tag, and the manifest pin and the
    commit of its build there. The listing gives it each instance of its name and tag that a robot
    runs."""

    name: str
    tag: str
    manifest_sha256: str
    commit: str


@dataclass(frozen=True)
class ScriptedStack:
    """What the stack launched, which no step changes: the machine of its daemon, of its robots and
    of every client, the peppy version it runs, its client (the id of the node under test, which
    takes leases), and the documents and nodes it lists. By default the stack of the launcher
    `tests` on the machine `tests`, a peppy build that is no release (`unknown`), with no client,
    document or node."""

    core_node: str = "tests"
    version: str = "unknown"
    client: str | None = None
    documents: tuple[ScriptedDocument, ...] = ()
    nodes: tuple[ScriptedNode, ...] = ()


@dataclass(frozen=True)
class ScriptedLease:
    """The lease of `robot`, held by the client `holder` under `name`, which the holder opened for
    any client to move the robot when `open`."""

    robot: str
    holder: str
    name: str
    open: bool


@dataclass(frozen=True)
class FleetState:
    """How the fleet stands: its revision, the client that halted the stack while it is halted,
    the robots it lists, and their leases."""

    revision: int
    halted_by: str | None
    robots: tuple[ScriptedRobot, ...]
    leases: tuple[ScriptedLease, ...]

    def lease_of(self, robot: str) -> ScriptedLease | None:
        """The lease of `robot`, if one is held."""
        return next((lease for lease in self.leases if lease.robot == robot), None)

    def _robot_of(self, ask: MoveAsk) -> str | None:
        """The robot of a request of `check_move`: the robot it names, or the robot that runs the
        instance it names. A harness binds the node under test outside any copy, so a fleet of one
        robot answers every instance for that robot."""
        if ask.robot is not None:
            return ask.robot
        if len(self.robots) == 1:
            return self.robots[0].name
        return next((robot.name for robot in self.robots if robot._runs(ask.target)), None)


@dataclass(frozen=True)
class FleetStep:
    """A feedback of `changes`: the change, its robot (empty for the listing and for a change of
    the halt), and the fleet after it."""

    change: ChangeKind
    robot: str
    state: FleetState


@dataclass(frozen=True)
class FollowLost:
    """The loss of a follow."""


@dataclass(frozen=True)
class FollowReplaced:
    """The end of a follow by a later follow of the node."""


# What a follow gives next: a step, its loss, or its end by a later follow of the node.
FollowStep = FleetStep | FollowLost | FollowReplaced


@dataclass(frozen=True)
class ScriptedRefusal:
    """A refusal of `check_move`: its failure kind and its message."""

    kind: MoveRefusalKind
    message: str


class LeaseRefusalKind(StrEnum):
    """The failure kind of a refusal of a take, a release, an open or a close of the client, by
    robot_leases' failure kinds of those members."""

    HALTED = "halted"
    LEASED = "leased"
    NOT_LEASED = "not_leased"
    ATTEMPT_FAILED = "attempt_failed"


@dataclass(frozen=True)
class LeaseRefusal:
    """A refusal of a take, a release, an open or a close of the client: its failure kind and its
    message."""

    kind: LeaseRefusalKind
    message: str


@dataclass(frozen=True)
class MoveAsk:
    """A request of `check_move`: the instance or the robot it names. peppy rejects a check_move
    that names both or neither (peppy
    `crates/core-node-internal/src/services/daemon_interfaces/robot_leases.rs:143-144`), so such a
    request fails the test."""

    instance: str | None
    robot: str | None

    def __post_init__(self) -> None:
        assert (self.instance is None) != (self.robot is None), (
            "peppy rejects a check_move that names both or neither of instance and robot: "
            f"instance {self.instance!r}, robot {self.robot!r}"
        )

    @property
    def target(self) -> str:
        """The instance or the robot it names."""
        return self.robot if self.instance is None else self.instance


@dataclass(frozen=True)
class MoveAnswer:
    """An answer of `check_move`: its refusal, None when it allows the move, and the revision it
    reads."""

    refusal: ScriptedRefusal | None
    revision: int


@dataclass(frozen=True)
class LeaseEvent:
    """A feedback of the client's `lease` goal: its event, its robot, and its cause."""

    event: LeaseEventKind
    robot: str
    cause: str


@dataclass(frozen=True)
class LeaseGoalEnded:
    """The end of a `lease` goal of the client."""


# What a `lease` goal of the client gives next: an event, or the end of the goal.
LeaseGoalStep = LeaseEvent | LeaseGoalEnded


def _leased_by_another(robot: str, lease: ScriptedLease) -> str:
    """The refusal of a move of `robot` by a client other than the holder of `lease`, in the
    daemon's words."""
    return f"robot `{robot}` is leased by {lease.holder} under the name `{lease.name}`"


@dataclass
class _Client:
    """What the fleet keeps of its client: how its last lease of each robot ended, by robot, every
    event for its `lease` goals in order, the ends of those goals so far, and the goals that run."""

    endings: dict[str, str] = field(default_factory=dict)
    lease_events: list[LeaseEvent] = field(default_factory=list)
    lease_goal_ends: int = 0
    lease_goals: int = 0


class ScriptedFleet:
    """The fleet of a test: `ScriptedFleet(robot)` is the fleet of `robot` on the default
    `ScriptedStack`, at its first revision, with no halt and no lease."""

    def __init__(self, robot: str) -> None:
        self._open(ScriptedStack(), (ScriptedRobot.named(robot),))

    @classmethod
    def launch(cls, stack: ScriptedStack, robots: list[ScriptedRobot]) -> ScriptedFleet:
        """The fleet of `robots` on `stack`, at its first revision, with no halt and no lease."""
        fleet = cls.__new__(cls)
        fleet._open(stack, tuple(robots))
        return fleet

    def _open(self, stack: ScriptedStack, robots: tuple[ScriptedRobot, ...]) -> None:
        self._stack = stack
        # Every step since the fleet opened, its opening listing first.
        self._steps = [FleetStep(ChangeKind.LISTING, "", FleetState(1, None, robots, ()))]
        # The first step that a hold of the feed keeps from the follows, while one holds.
        self._held_from: int | None = None
        # The losses of the follow so far.
        self._losses = 0
        # The follows the node started so far.
        self._follows = 0
        # Whether the fleet gives the follows it starts nothing.
        self._silent = False
        # The times the fleet answered again after a silence.
        self._answers = 0
        # Each request of `check_move` so far, in order.
        self._asks: list[MoveAsk] = []
        # Each call of the client so far, in order.
        self._calls: list[str] = []
        self._client = _Client()
        # Whether the fleet refuses each close.
        self._closes_refused = False
        # Whether each lease the client takes ends right after its take.
        self._leases_end_at_take = False
        # Set at the next change of the fleet, then replaced.
        self._changed = asyncio.Event()

    @property
    def robot(self) -> str:
        """The first robot of the fleet."""
        robots = self.now().robots
        assert robots, "the fleet lists a robot"
        return robots[0].name

    def stack(self) -> ScriptedStack:
        """What the stack launched."""
        return self._stack

    def now(self) -> FleetState:
        """How the fleet stands now, the steps the feed holds included."""
        return self._steps[-1].state

    async def stands(self, condition: Callable[[FleetState], bool]) -> FleetState:
        """Returns once the fleet stands as `condition` holds, with how it stands then."""
        await self._wait_until(lambda: condition(self.now()))
        return self.now()

    def halt(self, by: str) -> None:
        """Halts the stack for `by`, which ends every lease after it, each lease of the client
        with an event of its `lease` goals; a halted stack changes nothing."""
        if self.now().halted_by is not None:
            return
        self._step(ChangeKind.HALT_START, "", lambda state: replace(state, halted_by=by))
        cause = f"the stack is halted (by {by})"
        for lease in self.now().leases:
            self._end_lease(lease.robot, cause, told=True)

    def clear_halt(self) -> None:
        """Ends the halt; a stack that is not halted changes nothing."""
        if self.now().halted_by is None:
            return
        self._step(ChangeKind.HALT_END, "", lambda state: replace(state, halted_by=None))

    def start_lease(self, holder: str, name: str) -> None:
        """Another client, `holder`, takes the lease of the first robot under `name`
        (`start_lease_of`)."""
        self.start_lease_of(self.robot, holder, name)

    def start_lease_of(self, robot: str, holder: str, name: str) -> None:
        """Another client, `holder`, takes the lease of `robot` under `name`. The daemon refuses
        every lease during a halt, and a lease while another one holds changes holder, so a test
        that scripts either fails."""
        now = self.now()
        assert now.halted_by is None, "the daemon refuses every lease during a halt"
        assert now.lease_of(robot) is None, "the robot's lease is held already"
        lease = ScriptedLease(robot, holder, name, open=False)
        self._step(
            ChangeKind.LEASE_START,
            robot,
            lambda state: replace(state, leases=(*state.leases, lease)),
        )

    def open_lease(self, robot: str) -> None:
        """The holder of the lease of `robot` opens it for any client to move the robot; an open
        lease changes nothing."""
        self._set_open(robot, True)

    def close_lease(self, robot: str) -> None:
        """The holder of the lease of `robot` closes it; a closed lease changes nothing."""
        self._set_open(robot, False)

    def _set_open(self, robot: str, is_open: bool) -> None:
        lease = self.now().lease_of(robot)
        assert lease is not None, f"robot `{robot}` has no lease to open or close"
        if lease.open == is_open:
            return
        change = ChangeKind.LEASE_OPEN if is_open else ChangeKind.LEASE_CLOSE
        self._step(
            change,
            robot,
            lambda state: replace(
                state,
                leases=tuple(
                    replace(held, open=is_open) if held.robot == robot else held
                    for held in state.leases
                ),
            ),
        )

    def end_lease(self, robot: str, cause: str) -> None:
        """Ends the lease of `robot` for `cause`, as a stack reset does: a lease of the client ends
        with an event of its `lease` goals. A test that ends a lease no client holds fails."""
        self._end_lease(robot, cause, told=True)

    def join(self, robot: ScriptedRobot) -> None:
        """`robot` joins the stack. A robot of the same name on the stack fails the test."""
        assert all(listed.name != robot.name for listed in self.now().robots), (
            f"robot `{robot.name}` is on the stack already"
        )
        self._step(
            ChangeKind.JOIN,
            robot.name,
            lambda state: replace(state, robots=(*state.robots, robot)),
        )

    def leave(self, name: str) -> None:
        """The robot `name` leaves the stack. A test that removes a robot it does not list, or one
        with a lease, fails."""
        now = self.now()
        assert any(robot.name == name for robot in now.robots), (
            f"robot `{name}` is not on the stack"
        )
        assert now.lease_of(name) is None, (
            f"robot `{name}` leaves with no lease: end its lease first"
        )
        self._step(
            ChangeKind.REMOVAL,
            name,
            lambda state: replace(
                state, robots=tuple(robot for robot in state.robots if robot.name != name)
            ),
        )

    def refuse_closes(self) -> None:
        """The fleet refuses each close of the client from now on, with CLOSE_REFUSED."""
        self._closes_refused = True

    def end_leases_at_take(self) -> None:
        """Each lease the client takes from now on ends right after its take with no event, as a
        removal of its robot ends it before the client hears of it."""
        self._leases_end_at_take = True

    def end_lease_goal(self) -> None:
        """Ends each `lease` goal of the client that runs, cancelled with LEASE_GOAL_ENDED, once
        it has given its events."""
        self._client.lease_goal_ends += 1
        self._notify()

    def hold_feed(self) -> None:
        """Keeps each step made from now on from every follow that runs until `release_feed`."""
        if self._held_from is None:
            self._held_from = len(self._steps)
        self._notify()

    def release_feed(self) -> None:
        """Lets the steps the feed held through, in order, and each later one."""
        self._held_from = None
        self._notify()

    def lose_follow(self) -> None:
        """Ends each follow that runs, once it has given the steps the feed lets through."""
        self._losses += 1
        self._notify()

    def silence(self) -> None:
        """The fleet falls silent: each follow it starts from now on gives nothing until
        `answer_again`. The follows that run give on."""
        self._silent = True
        self._notify()

    def answer_again(self) -> None:
        """The fleet answers again: each follow it started while silent ends as lost, and each
        later follow gives its listing."""
        self._silent = False
        self._answers += 1
        self._notify()

    def _follow(self) -> _Follow:
        """Starts a follow of the node: its listing reads the fleet as it stands, the steps the
        feed holds included, and the steps after it follow. A silent fleet starts a follow that
        gives nothing. It ends each follow that runs (FollowReplaced)."""
        self._follows += 1
        next_step = len(self._steps)
        listing = None if self._silent else FleetStep(ChangeKind.LISTING, "", self.now())
        silent_since = self._answers if self._silent else None
        self._notify()
        return _Follow(self, self._follows, listing, next_step, self._losses, silent_since)

    async def followed(self, count: int) -> None:
        """Returns once the node has started `count` follows."""
        await self._wait_until(lambda: self._follows >= count)

    def _lease_goal(self) -> _LeaseGoal:
        """Starts a `lease` goal of the client: it gives each event for the client from now on,
        until `end_lease_goal`. The client is a lease holder while one runs."""
        self._client.lease_goals += 1
        return _LeaseGoal(self, len(self._client.lease_events), self._client.lease_goal_ends)

    def _check_move(self, ask: MoveAsk) -> MoveAnswer:
        """Keeps `ask` and gives the answer of `check_move` now, at the newest revision, by the
        daemon's rules and in its words: refused with `halted` during a halt; for the robot that
        `ask` names, or that runs the instance it names (every instance, in a fleet of one robot),
        allowed under an open lease or one of the client, refused with `leased` under any other
        lease, and, with no lease, refused with `not_leased` while a `lease` goal of the client
        runs and allowed otherwise; allowed for an instance that no robot runs."""
        self._calls.append(f"check_move {ask.target}")
        self._asks.append(ask)
        now = self.now()
        return MoveAnswer(self._move_refusal(now, ask), now.revision)

    def _move_refusal(self, now: FleetState, ask: MoveAsk) -> ScriptedRefusal | None:
        """The refusal of a move that `ask` asks for in `now`, None for none."""
        if now.halted_by is not None:
            return ScriptedRefusal(
                MoveRefusalKind.HALTED,
                f"the stack is halted (by {now.halted_by}): no move until the halt is cleared",
            )
        robot = now._robot_of(ask)
        if robot is None:
            return None
        lease = now.lease_of(robot)
        if lease is not None:
            if lease.open or lease.holder == self._stack.client:
                return None
            return ScriptedRefusal(MoveRefusalKind.LEASED, _leased_by_another(robot, lease))
        if self._client.lease_goals > 0:
            return ScriptedRefusal(MoveRefusalKind.NOT_LEASED, self._not_leased(robot))
        return None

    def asked(self) -> list[MoveAsk]:
        """Each request of `check_move` so far, in order."""
        return list(self._asks)

    def calls(self) -> list[str]:
        """Each call of the client so far, in order: `take <robot> <name>`, `release <robot>`,
        `open <robot>`, `close <robot>`, and `check_move <instance or robot>`."""
        return list(self._calls)

    def _take(self, robot: str, name: str) -> LeaseRefusal | None:
        """Serves the client's take of `robot` under `name`, by the daemon's rules and in its
        words: refused with `halted` during a halt and with `leased` under another client's lease;
        a lease of the client changes nothing, and a free robot's lease starts. None for a yes."""
        self._calls.append(f"take {robot} {name}")
        halted = self._halted(f"a lease of robot `{robot}`")
        if halted is not None:
            return halted
        client = self._client_id()
        lease = self.now().lease_of(robot)
        if lease is not None and lease.holder == client:
            return None
        if lease is not None:
            return LeaseRefusal(LeaseRefusalKind.LEASED, _leased_by_another(robot, lease))
        self._client.endings.pop(robot, None)
        taken = ScriptedLease(robot, client, name, open=False)
        self._step(
            ChangeKind.LEASE_START,
            robot,
            lambda state: replace(state, leases=(*state.leases, taken)),
        )
        if self._leases_end_at_take:
            self._end_lease(robot, f"robot `{robot}` left the stack", told=False)
        return None

    def _release(self, robot: str) -> LeaseRefusal | None:
        """Serves the client's release of `robot`: its lease ends, and its `lease` goals give the
        end, as the daemon tells the releaser; refused with `not_leased` when the client holds no
        lease of it. None for a yes."""
        self._calls.append(f"release {robot}")
        refusal = self._held(robot)
        if refusal is None:
            self._end_lease(robot, f"{self._client_id()} released it", told=True)
        return refusal

    def _open_by_the_client(self, robot: str) -> LeaseRefusal | None:
        """Serves the client's open of its lease of `robot`, by the daemon's rules: refused with
        `halted` during a halt and with `not_leased` when the client holds no lease of it. None
        for a yes."""
        self._calls.append(f"open {robot}")
        refusal = self._halted(f"opening the lease of robot `{robot}`") or self._held(robot)
        if refusal is None:
            self.open_lease(robot)
        return refusal

    def _close_by_the_client(self, robot: str) -> LeaseRefusal | None:
        """Serves the client's close of its lease of `robot`: refused with `not_leased` when the
        client holds no lease of it, and with CLOSE_REFUSED after `refuse_closes`. None for a
        yes."""
        self._calls.append(f"close {robot}")
        if self._closes_refused:
            return LeaseRefusal(LeaseRefusalKind.ATTEMPT_FAILED, CLOSE_REFUSED)
        refusal = self._held(robot)
        if refusal is None:
            self.close_lease(robot)
        return refusal

    def _client_id(self) -> str:
        """The client: the node under test."""
        client = self._stack.client
        assert client is not None, (
            "the stack of a fleet that serves the client's calls names its client"
        )
        return client

    def _end_lease(self, robot: str, cause: str, *, told: bool) -> None:
        """Ends the lease of `robot` for `cause`; a lease of the client ends with an event of its
        `lease` goals when `told`."""
        lease = self.now().lease_of(robot)
        assert lease is not None, f"robot `{robot}` has no lease to end"
        if lease.holder == self._stack.client:
            self._client.endings[robot] = f"its lease ended: {cause}"
            if told:
                self._client.lease_events.append(LeaseEvent(LeaseEventKind.LEASE_END, robot, cause))
        self._step(
            ChangeKind.LEASE_END,
            robot,
            lambda state: replace(
                state, leases=tuple(held for held in state.leases if held.robot != robot)
            ),
        )

    def _not_leased(self, robot: str) -> str:
        """The refusal of the client, which holds no lease of `robot`, with how its last lease of
        the robot ended."""
        how = self._client.endings.get(robot, "it never held the lease")
        return f"{self._client_id()} holds no lease of robot `{robot}`: {how}"

    def _halted(self, what: str) -> LeaseRefusal | None:
        """The refusal of `what` during a halt, in the daemon's words."""
        by = self.now().halted_by
        if by is None:
            return None
        return LeaseRefusal(
            LeaseRefusalKind.HALTED,
            f"the stack is halted (by {by}), so {what} is refused until the halt is cleared",
        )

    def _held(self, robot: str) -> LeaseRefusal | None:
        """None when the client holds the lease of `robot`, else the refusal that it holds none."""
        lease = self.now().lease_of(robot)
        if lease is not None and lease.holder == self._client_id():
            return None
        return LeaseRefusal(LeaseRefusalKind.NOT_LEASED, self._not_leased(robot))

    def _let_through(self) -> int:
        """How many steps the feed lets through: every step made before a hold."""
        return len(self._steps) if self._held_from is None else self._held_from

    def _step(
        self, change: ChangeKind, robot: str, after: Callable[[FleetState], FleetState]
    ) -> None:
        """Makes the step of `change` to `robot` that `after` gives from the newest state, at the
        next revision."""
        state = after(self.now())
        self._steps.append(FleetStep(change, robot, replace(state, revision=state.revision + 1)))
        self._notify()

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    async def _wait_until(self, condition: Callable[[], bool]) -> None:
        while not condition():
            await self._changed.wait()


class _Follow:
    """One follow of `changes`: its listing, then each later step the feed lets through, until a
    loss or a later follow; or, started by a silent fleet, nothing until the fleet answers again, a
    loss or a later follow."""

    def __init__(
        self,
        fleet: ScriptedFleet,
        number: int,
        listing: FleetStep | None,
        next_step: int,
        losses: int,
        silent_since: int | None,
    ):
        self._fleet = fleet
        # The follows the node started up to this one, this one included: a follow with a higher
        # count replaces it.
        self._number = number
        # The listing the follow gives first; None once given, and None for a silent follow.
        self._listing = listing
        # The step this follow gives next.
        self._next_step = next_step
        # The losses before this follow started.
        self._losses = losses
        # For a follow a silent fleet started, the times it answered again before.
        self._silent_since = silent_since

    async def next(self) -> FollowStep:
        """The listing first, then the next step the feed lets through, once there is one; the
        loss once the fleet lost the follow and every step the feed lets through is given. A silent
        follow gives the loss once the fleet answers again or loses it, and nothing before. Once
        the node started a later follow, the end replaced, before any other step, as the daemon's
        follow reads its replacement before its next change."""
        if self._listing is not None:
            listing, self._listing = self._listing, None
            return listing
        fleet = self._fleet
        await fleet._wait_until(self._ends_its_wait)
        if fleet._follows > self._number:
            return FollowReplaced()
        if self._silent_since is not None or fleet._let_through() <= self._next_step:
            return FollowLost()
        step = fleet._steps[self._next_step]
        self._next_step += 1
        return step

    def _ends_its_wait(self) -> bool:
        """Whether the follow has something to give: its end by a later follow, a loss, a step
        the feed lets through, or, for a silent follow, the fleet's answer."""
        fleet = self._fleet
        if fleet._follows > self._number or fleet._losses > self._losses:
            return True
        if self._silent_since is not None:
            return fleet._answers > self._silent_since
        return fleet._let_through() > self._next_step


class _LeaseGoal:
    """One `lease` goal of the client: each event for the client after its start, until the fleet
    ends it. The client is no lease holder once every such goal is closed."""

    def __init__(self, fleet: ScriptedFleet, next_event: int, ends: int) -> None:
        self._fleet = fleet
        # The event this goal gives next.
        self._next_event = next_event
        # The ends of the client's goals before this one started.
        self._ends = ends
        # Whether the goal is closed: the client holds it no more.
        self._closed = False

    async def next(self) -> LeaseGoalStep:
        """The next event for the client, once there is one; the end once the fleet ended the
        goal and the goal has given every event."""
        client = self._fleet._client
        await self._fleet._wait_until(
            lambda: (
                len(client.lease_events) > self._next_event or client.lease_goal_ends > self._ends
            )
        )
        if len(client.lease_events) <= self._next_event:
            return LeaseGoalEnded()
        event = client.lease_events[self._next_event]
        self._next_event += 1
        return event

    def close(self) -> None:
        """Ends the goal: the client holds one goal fewer. A second close changes nothing."""
        if not self._closed:
            self._closed = True
            self._fleet._client.lease_goals -= 1


@dataclass(frozen=True)
class _ListingTypes:
    """The generated types of a listing and of its items, of one member: the listing of a
    `changes` feedback, or the answer of `list`."""

    listing: type
    robot: type
    instance: type
    contract: type
    lease: type
    document: type
    node: type
    machine: type
    node_instance: type

    @classmethod
    def of(cls, messages: ModuleType, prefix: str) -> _ListingTypes:
        """The types of the generated `messages` of a member, whose listing type is `prefix`."""
        suffixes = (
            "",
            "RobotsItem",
            "RobotsItemInstancesItem",
            "RobotsItemContractsItem",
            "LeasesItem",
            "DocumentsItem",
            "NodesItem",
            "NodesItemMachinesItem",
            "NodesItemInstancesItem",
        )
        return cls(*(getattr(messages, prefix + suffix) for suffix in suffixes))


def _listing(types: _ListingTypes, stack: ScriptedStack, state: FleetState) -> Any:
    """The listing of `state` on `stack`, as `types` give it: each robot on the wall clock and
    running, with its instances and contracts; every machine, the stack's; and each node with the
    instances of its name and tag that the robots run."""
    core_node = stack.core_node
    robots = [
        types.robot(
            name=robot.name,
            option=_LISTED,
            core_node=core_node,
            kind=robot.kind.value,
            clock="wall",
            software="running",
            robot_commander="",
            instances=[
                types.instance(
                    name=instance.name,
                    instance=instance.id,
                    core_node=core_node,
                    node=instance.node,
                    node_tag=instance.node_tag,
                )
                for instance in robot.instances
            ],
            contracts=[
                types.contract(
                    name=contract.name,
                    tag=contract.tag,
                    sha256=contract.sha256,
                    instances=list(contract.instances),
                )
                for contract in robot.contracts
            ],
        )
        for robot in state.robots
    ]
    leases = [
        types.lease(
            robot=lease.robot,
            holder=lease.holder,
            holder_core_node=core_node,
            name=lease.name,
            open=lease.open,
            giver="",
            giver_core_node="",
            receiver="",
            receiver_core_node="",
        )
        for lease in state.leases
    ]
    documents = [
        types.document(
            name=document.name, tag=document.tag, sha256=document.sha256, document=document.document
        )
        for document in stack.documents
    ]
    nodes = [
        types.node(
            name=node.name,
            tag=node.tag,
            machines=[
                types.machine(
                    core_node=core_node, manifest_sha256=node.manifest_sha256, commit=node.commit
                )
            ],
            instances=[
                types.node_instance(instance=instance.id, core_node=core_node, robot=robot.name)
                for robot in state.robots
                for instance in robot.instances
                if instance.node == node.name and instance.node_tag == node.tag
            ],
        )
        for node in stack.nodes
    ]
    return types.listing(
        version=stack.version,
        core_node=core_node,
        launcher=_LISTED,
        halted=state.halted_by is not None,
        halted_by=state.halted_by or "",
        robots=robots,
        leases=leases,
        options=[],
        documents=documents,
        nodes=nodes,
    )


def changes_feedback(peppygen: ModuleType, stack: ScriptedStack, step: FleetStep) -> Any:
    """The `changes` feedback of `step` on `stack`, in the generated messages of `changes` of
    `peppygen`: its change, its robot and its revision, with the listing of its state."""
    messages = peppygen.consumed_actions.fleet.changes
    return messages.FeedbackMessage(
        change=step.change.value,
        robot=step.robot,
        revision=step.state.revision,
        listing=_listing(_ListingTypes.of(messages, "FeedbackMessageListing"), stack, step.state),
    )


def lease_feedback(peppygen: ModuleType, event: LeaseEventKind, robot: str, cause: str = "") -> Any:
    """The `lease` feedback of `event` on `robot` for `cause`, in the generated messages of `lease`
    of `peppygen`, from no giver."""
    return peppygen.consumed_actions.fleet.lease.FeedbackMessage(
        event=event.value, robot=robot, giver="", giver_core_node="", cause=cause
    )


async def _give_until_an_end(
    goal: Any,
    next_step: Callable[[], Awaitable[Any]],
    give: Callable[[Any], Awaitable[bool]],
    cancelled_for: str,
) -> None:
    """Gives `goal` each step of `next_step` through `give`, until `give` ends the goal (it answers
    False) or the node cancels it, which ends it cancelled for `cancelled_for`."""
    cancelled = asyncio.ensure_future(goal.cancel_signal())
    try:
        while True:
            given = asyncio.ensure_future(next_step())
            await asyncio.wait({cancelled, given}, return_when=asyncio.FIRST_COMPLETED)
            if cancelled.done():
                given.cancel()
                await goal.complete_cancelled(cancelled_for)
                return
            if not await give(given.result()):
                return
    finally:
        cancelled.cancel()


def serve_fleet_changes(peppygen: ModuleType, changes: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `changes` of `fleet` on `changes`, the action of the fleet mock of the node's
    harness (`mocks.deps.fleet.changes`), until the mock stops. Each goal of the node starts a
    follow, whose feedback is each step it gives (`changes_feedback`), its listing first. A silent
    fleet accepts the goal and gives it nothing. A loss fails the goal with `resource_unavailable`
    and FOLLOW_LOST; a cancel of the node ends it cancelled for FOLLOW_CANCELLED, and a later goal
    of the node for FOLLOW_REPLACED: each goal runs while the next is taken, as the daemon takes
    them. Gives the task that serves."""
    return asyncio.get_running_loop().create_task(_serve_changes(peppygen, changes, fleet))


async def _serve_changes(peppygen: ModuleType, changes: Any, fleet: ScriptedFleet) -> None:
    stack = fleet.stack()
    async with asyncio.TaskGroup() as goals:
        while True:
            try:
                pending = await changes.next_goal(IDLE_S)
            except _MESSAGING_ERRORS:
                return
            try:
                goal = await pending.accept()
            except _MESSAGING_ERRORS:
                continue
            goals.create_task(_serve_follow(peppygen, stack, goal, fleet._follow()))


async def _serve_follow(
    peppygen: ModuleType, stack: ScriptedStack, goal: Any, follow: _Follow
) -> None:
    """Gives the `changes` goal `goal` each step of `follow`, listing `stack`, until the follow
    ends or the node cancels the goal."""
    messages = peppygen.consumed_actions.fleet.changes

    async def give(step: FollowStep) -> bool:
        if isinstance(step, FollowLost):
            await goal.fail(messages.FailureKind.RESOURCE_UNAVAILABLE, FOLLOW_LOST)
            return False
        if isinstance(step, FollowReplaced):
            await goal.complete_cancelled(FOLLOW_REPLACED)
            return False
        await goal.publish_feedback(changes_feedback(peppygen, stack, step))
        return True

    with contextlib.suppress(*_MESSAGING_ERRORS):
        await _give_until_an_end(goal, follow.next, give, FOLLOW_CANCELLED)


def serve_fleet_check_move(
    peppygen: ModuleType, check_move: Any, fleet: ScriptedFleet
) -> asyncio.Task:
    """Serves the `check_move` of `fleet` on `check_move`, the service of the fleet mock of the
    node's harness (`mocks.deps.fleet.check_move`), until the mock stops: each request gets the
    answer of `check_move` now, for the instance or the robot it names, and `ScriptedFleet.asked`
    keeps it. Gives the task that serves."""
    return asyncio.get_running_loop().create_task(_serve_check_move(peppygen, check_move, fleet))


async def _serve_check_move(peppygen: ModuleType, check_move: Any, fleet: ScriptedFleet) -> None:
    messages = peppygen.consumed_services.fleet.check_move
    while True:
        try:
            request, responder = await check_move.next_request(IDLE_S)
        except _MESSAGING_ERRORS:
            return
        answer = fleet._check_move(MoveAsk(request.instance, request.robot))
        refusal = (
            None
            if answer.refusal is None
            else messages.ResponseDataRefusal(
                failure_kind=answer.refusal.kind.value, message=answer.refusal.message
            )
        )
        with contextlib.suppress(*_MESSAGING_ERRORS):
            await responder.respond(messages.ResponseData(refusal=refusal, revision=answer.revision))


def _serve_lease_call(
    messages: ModuleType,
    service: Any,
    call: Callable[[Any], LeaseRefusal | None],
    kinds: tuple[LeaseRefusalKind, ...],
) -> asyncio.Task:
    """Serves each request of `service`, a service of the fleet mock whose generated `messages`
    name the failure kinds `kinds`, with `call` on the request: a yes, or the refusal it gives.
    Gives the task that serves."""

    async def serve() -> None:
        while True:
            try:
                request, responder = await service.next_request(IDLE_S)
            except _MESSAGING_ERRORS:
                return
            refusal = call(request)
            if refusal is None:
                with contextlib.suppress(*_MESSAGING_ERRORS):
                    await responder.respond()
                continue
            assert refusal.kind in kinds, (
                f"the fleet refuses a {messages.SERVICE_NAME} with {refusal.kind}, which it names "
                "no kind of"
            )
            kind = messages.FailureKind(refusal.kind.value)
            with contextlib.suppress(*_MESSAGING_ERRORS):
                await responder.respond_failure(kind, refusal.message)

    return asyncio.get_running_loop().create_task(serve())


def serve_fleet_take(peppygen: ModuleType, take: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `take` of `fleet` on `take`, the service of the fleet mock of the node's harness
    (`mocks.deps.fleet.take`), until the mock stops: each request gets the client's take of the
    robot and the name it gives. Gives the task that serves."""
    return _serve_lease_call(
        peppygen.consumed_services.fleet.take,
        take,
        lambda request: fleet._take(request.robot, request.name),
        (LeaseRefusalKind.HALTED, LeaseRefusalKind.LEASED),
    )


def serve_fleet_release(peppygen: ModuleType, release: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `release` of `fleet` on `release`, as `serve_fleet_take` serves `take`, with the
    client's release."""
    return _serve_lease_call(
        peppygen.consumed_services.fleet.release,
        release,
        lambda request: fleet._release(request.robot),
        (LeaseRefusalKind.NOT_LEASED,),
    )


def serve_fleet_open(peppygen: ModuleType, open_: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `open` of `fleet` on `open_`, as `serve_fleet_take` serves `take`, with the
    client's open."""
    return _serve_lease_call(
        peppygen.consumed_services.fleet.open,
        open_,
        lambda request: fleet._open_by_the_client(request.robot),
        (LeaseRefusalKind.HALTED, LeaseRefusalKind.NOT_LEASED),
    )


def serve_fleet_close(peppygen: ModuleType, close: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `close` of `fleet` on `close`, as `serve_fleet_take` serves `take`, with the
    client's close."""
    return _serve_lease_call(
        peppygen.consumed_services.fleet.close,
        close,
        lambda request: fleet._close_by_the_client(request.robot),
        (LeaseRefusalKind.NOT_LEASED, LeaseRefusalKind.ATTEMPT_FAILED),
    )


def serve_fleet_lease(peppygen: ModuleType, lease: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `lease` of `fleet` on `lease`, the action of the fleet mock of the node's harness
    (`mocks.deps.fleet.lease`), until the mock stops. Each goal of the node starts a `lease` goal
    of the client, whose feedback is each event it gives (`lease_feedback`); its end ends the goal
    cancelled for LEASE_GOAL_ENDED, and a cancel of the node ends it cancelled for
    LEASE_GOAL_CANCELLED. Gives the task that serves."""
    return asyncio.get_running_loop().create_task(_serve_lease(peppygen, lease, fleet))


async def _serve_lease(peppygen: ModuleType, lease: Any, fleet: ScriptedFleet) -> None:
    while True:
        try:
            pending = await lease.next_goal(IDLE_S)
        except _MESSAGING_ERRORS:
            return
        try:
            goal = await pending.accept()
        except _MESSAGING_ERRORS:
            continue

        async def give(step: LeaseGoalStep, goal: Any = goal) -> bool:
            if isinstance(step, LeaseGoalEnded):
                await goal.complete_cancelled(LEASE_GOAL_ENDED)
                return False
            await goal.publish_feedback(
                lease_feedback(peppygen, step.event, step.robot, step.cause)
            )
            return True

        events = fleet._lease_goal()
        try:
            with contextlib.suppress(*_MESSAGING_ERRORS):
                await _give_until_an_end(goal, events.next, give, LEASE_GOAL_CANCELLED)
        finally:
            events.close()


def serve_fleet_list(peppygen: ModuleType, list_: Any, fleet: ScriptedFleet) -> asyncio.Task:
    """Serves the `list` of `fleet` on `list_`, the service of the fleet mock of the node's harness
    (`mocks.deps.fleet.list`), until the mock stops: each request gets the listing of the fleet as
    it stands now, as `serve_fleet_changes` lists it. Gives the task that serves."""
    return asyncio.get_running_loop().create_task(_serve_list(peppygen, list_, fleet))


async def _serve_list(peppygen: ModuleType, list_: Any, fleet: ScriptedFleet) -> None:
    types = _ListingTypes.of(peppygen.consumed_services.fleet.list, "ResponseData")
    stack = fleet.stack()
    while True:
        try:
            responder = await list_.next_request(IDLE_S)
        except _MESSAGING_ERRORS:
            return
        with contextlib.suppress(*_MESSAGING_ERRORS):
            await responder.respond(_listing(types, stack, fleet.now()))
