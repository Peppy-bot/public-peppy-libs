"""The fleet of robot_leases:v1 that a node's harness tests script, by the rules of the daemon's
fleet book (peppy `crates/core-node-internal/src/services/fleet/book.rs`): the stack it lists
(`ScriptedStack`), its one robot, the lease of the robot and the halt, at a revision that each step
moves on. control_core::test_support::fleet in Python, as far as the suites of the Python nodes use
it. One server per member serves it on the fleet mock of the node's harness: `serve_fleet_changes`
and `serve_fleet_check_move`.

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

Another client takes the lease of the robot (`ScriptedFleet.start_lease`), and a halt ends it. The
fleet keeps each request of `check_move` in order (`ScriptedFleet.asked`).

Each server takes `peppygen`, the generated package of the node under test, and builds each
message from its modules at link id `fleet`, as do `changes_feedback` and `lease_feedback`, which
build a feedback of `changes` and of `lease` for a test that sends its own.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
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


@dataclass(frozen=True)
class ScriptedDocument:
    """The document of a contract the stack lists: its name, tag and pin, and its text."""

    name: str
    tag: str
    sha256: str
    document: str


@dataclass(frozen=True)
class ScriptedEndpoint:
    """An implementation slot at which each instance of a node serves a contract: its `link_id`, and
    the name and the tag of the contract."""

    slot: str
    contract: str
    contract_tag: str


@dataclass(frozen=True)
class ScriptedNode:
    """A node the stack runs on its one machine: its name and tag, its endpoints, and the manifest
    pin and the commit of its build there. The listing gives it each instance of its name and tag
    that a robot runs."""

    name: str
    tag: str
    endpoints: tuple[ScriptedEndpoint, ...]
    manifest_sha256: str
    commit: str


@dataclass(frozen=True)
class ScriptedStack:
    """What the stack launched, which no step changes: the machine of its daemon, of its robots and
    of every client, the peppy version it runs, and the documents and nodes it lists. By default the
    stack of the launcher `tests` on the machine `tests`, a peppy build that is no release
    (`unknown`), with no document or node."""

    core_node: str = "tests"
    version: str = "unknown"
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


@dataclass(frozen=True)
class MoveAsk:
    """A request of `check_move`: what the node calls, an instance alone or with its endpoint
    (`<instance>/<slot>`, `<instance>/<slot>/<endpoint>`), or the robot it names. peppy rejects a
    check_move that names both or neither (peppy
    `crates/core-node-internal/src/services/daemon_interfaces/robot_leases.rs:143-144`), so such a
    request fails the test."""

    instance: str | None
    robot: str | None

    def __post_init__(self) -> None:
        assert (self.instance is None) != (self.robot is None), (
            "peppy rejects a check_move that names both or neither of instance and robot: "
            f"instance {self.instance!r}, robot {self.robot!r}"
        )


    def _copy(self) -> str | None:
        """The robot whose copy the endpoint it calls belongs to, None for an endpoint of no copy."""
        _, _, endpoint = (self.instance or "").partition("/")
        _, _, member = endpoint.partition("/")
        copy, dot, _ = member.partition(".")
        return copy if dot else None


@dataclass(frozen=True)
class MoveAnswer:
    """An answer of `check_move`: its refusal, None when it allows the move, and the revision it
    reads."""

    refusal: ScriptedRefusal | None
    revision: int


def _leased_by_another(robot: str, lease: ScriptedLease) -> str:
    """The refusal of a move of `robot` by a client other than the holder of `lease`, in the
    daemon's words."""
    return f"robot `{robot}` is leased by {lease.holder} under the name `{lease.name}`"


class ScriptedFleet:
    """The fleet of a test: `ScriptedFleet(robot)` is the fleet of `robot` on the default
    `ScriptedStack`, at its first revision, with no halt and no lease."""

    def __init__(self, robot: str) -> None:
        self._robot = robot
        self._stack = ScriptedStack()
        # Every step since the fleet opened, its opening listing first.
        self._steps = [
            FleetStep(ChangeKind.LISTING, "", FleetState(1, None, (ScriptedRobot.named(robot),), ()))
        ]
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
        # Set at the next change of the fleet, then replaced.
        self._changed = asyncio.Event()

    @property
    def robot(self) -> str:
        """The robot of the fleet."""
        return self._robot

    def stack(self) -> ScriptedStack:
        """What the stack launched."""
        return self._stack

    def now(self) -> FleetState:
        """How the fleet stands now, the steps the feed holds included."""
        return self._steps[-1].state

    def halt(self, by: str) -> None:
        """Halts the stack for `by`, which ends the lease after it; a halted stack changes
        nothing."""
        if self.now().halted_by is not None:
            return
        self._step(ChangeKind.HALT_START, "", lambda state: replace(state, halted_by=by))
        if self.now().lease_of(self._robot) is not None:
            self._step(ChangeKind.LEASE_END, self._robot, lambda state: replace(state, leases=()))

    def clear_halt(self) -> None:
        """Ends the halt; a stack that is not halted changes nothing."""
        if self.now().halted_by is None:
            return
        self._step(ChangeKind.HALT_END, "", lambda state: replace(state, halted_by=None))

    def start_lease(self, holder: str, name: str) -> None:
        """Another client, `holder`, takes the lease of the robot under `name`. The daemon refuses
        every lease during a halt, and a lease while another one holds changes holder, so a test
        that scripts either fails."""
        now = self.now()
        assert now.halted_by is None, "the daemon refuses every lease during a halt"
        assert now.lease_of(self._robot) is None, "the robot's lease is held already"
        lease = ScriptedLease(self._robot, holder, name, open=False)
        self._step(ChangeKind.LEASE_START, self._robot, lambda state: replace(state, leases=(lease,)))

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

    def _check_move(self, ask: MoveAsk) -> MoveAnswer:
        """Keeps `ask` and gives the answer of `check_move` now, at the newest revision, by the
        daemon's rules and in its words: refused with `halted` during a halt; refused with `leased`
        under the lease of the robot that `ask` names, or whose copy is that of the endpoint it
        calls, and allowed otherwise. A harness binds the node under test outside any copy, so the
        fleet answers every other call for its robot."""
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
        robot = ask.robot or ask._copy() or self._robot
        lease = now.lease_of(robot)
        if lease is None:
            return None
        return ScriptedRefusal(MoveRefusalKind.LEASED, _leased_by_another(robot, lease))

    def asked(self) -> list[MoveAsk]:
        """Each request of `check_move` so far, in order."""
        return list(self._asks)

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


@dataclass(frozen=True)
class _ListingTypes:
    """The generated types of the listing of a `changes` feedback and of its items."""

    listing: type
    robot: type
    instance: type
    contract: type
    lease: type
    document: type
    node: type
    node_endpoint: type
    machine: type
    node_instance: type

    @classmethod
    def of(cls, messages: ModuleType) -> _ListingTypes:
        """The types of the generated `messages` of `changes`."""
        suffixes = (
            "",
            "RobotsItem",
            "RobotsItemInstancesItem",
            "RobotsItemContractsItem",
            "LeasesItem",
            "DocumentsItem",
            "NodesItem",
            "NodesItemEndpointsItem",
            "NodesItemMachinesItem",
            "NodesItemInstancesItem",
        )
        return cls(*(getattr(messages, "FeedbackMessageListing" + suffix) for suffix in suffixes))


def _listing(types: _ListingTypes, stack: ScriptedStack, state: FleetState) -> Any:
    """The listing of `state` on `stack`, as `types` give it: each robot on the wall clock and
    running, with its instances and contracts; every machine, the stack's; and each node with its
    endpoints and the instances of its name and tag that the robots run."""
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
            endpoints=[
                types.node_endpoint(
                    slot=endpoint.slot,
                    contract=endpoint.contract,
                    contract_tag=endpoint.contract_tag,
                )
                for endpoint in node.endpoints
            ],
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
        listing=_listing(_ListingTypes.of(messages), stack, step.state),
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
    answer of `check_move` now, for what it calls or the robot it names, and `ScriptedFleet.asked`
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
