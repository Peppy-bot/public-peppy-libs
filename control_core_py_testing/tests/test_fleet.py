"""Tests of control_core_py_testing.fleet, the cases of control_core::test_support::fleet's: the
scripted fleet alone, then served on a fleet mock and read by a node. A fake peppygen stands in for
the generated modules of a node, and its mock hands each goal and each request of the test's node
to the servers; the suites of the nodes serve the fleet on their own generated mocks."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace

import pytest
from control_core_py.halt import Clear, Halted, HaltGate, MoveCheck, NoListing, parse_feed_event
from control_core_py.halt import Lost as FeedLost
from control_core_py.robot_leases import ChangeKind, MoveRefusalKind

from control_core_py_testing.fleet import (
    FOLLOW_CANCELLED,
    FOLLOW_LOST,
    FleetState,
    FleetStep,
    Follow,
    FollowStep,
    Lost,
    MoveAnswer,
    MoveAsk,
    ScriptedFleet,
    ScriptedRefusal,
    serve_fleet_changes,
    serve_fleet_check_move,
)

ROBOT = "alpha"
BY = "mcp_inst"
# How long the node waits for what the servers give it before the test fails: a bound on a hang,
# far past any answer.
WAIT_S = 10.0


async def next_now(follow: Follow) -> FollowStep | None:
    """What `follow` gives at its first step, None when it waits: a test reads a follow with no
    wait, so a follow that gives nothing fails it."""
    waiting = asyncio.ensure_future(follow.next())
    await asyncio.sleep(0)
    if not waiting.done():
        waiting.cancel()
        return None
    return waiting.result()


async def given(follow: Follow) -> list[tuple[ChangeKind, int] | None]:
    """The change and the revision of each step `follow` gives now, its loss as None, until it
    has none to give now."""
    steps: list[tuple[ChangeKind, int] | None] = []
    while (step := await next_now(follow)) is not None:
        if isinstance(step, Lost):
            return [*steps, None]
        steps.append((step.change, step.state.revision))
    return steps


HALTED_REFUSAL = ScriptedRefusal(
    MoveRefusalKind.HALTED, "the stack is halted (by mcp_inst): no move until the halt is cleared"
)


def test_each_step_moves_the_revision_on_and_a_halt_ends_the_lease():
    fleet = ScriptedFleet(ROBOT)
    assert fleet.now() == FleetState(1, None, None)
    fleet.start_lease("director_inst", "run 7")
    assert fleet.now().revision == 2
    fleet.halt(BY)
    assert fleet.now() == FleetState(4, BY, None), "the halt, then the end of the lease"
    fleet.halt("peppy-cli")
    assert fleet.now().revision == 4, "a second halt changes nothing"
    assert fleet.now().halted_by == BY
    fleet.clear_halt()
    fleet.clear_halt()
    fleet.end_lease()
    assert fleet.now() == FleetState(5, None, None)


def test_a_lease_during_a_halt_fails_the_test():
    fleet = ScriptedFleet(ROBOT)
    fleet.halt(BY)
    with pytest.raises(AssertionError, match="the daemon refuses every lease during a halt"):
        fleet.start_lease("director_inst", "run 7")


def test_a_second_lease_fails_the_test():
    fleet = ScriptedFleet(ROBOT)
    fleet.start_lease("director_inst", "run 7")
    with pytest.raises(AssertionError, match="the robot's lease is held already"):
        fleet.start_lease("mcp_inst", "run 8")


def ask_of(instance: str) -> MoveAsk:
    """A request of `check_move` that names the instance `instance`."""
    return MoveAsk(instance=instance, robot=None)


def test_a_check_answers_from_the_newest_step_in_the_daemons_words():
    fleet = ScriptedFleet(ROBOT)
    assert fleet.check_move(ask_of("backbone_inst")) == MoveAnswer(None, 1)
    fleet.start_lease("director_inst", "run 7")
    assert fleet.check_move(ask_of("backbone_inst")) == MoveAnswer(
        ScriptedRefusal(
            MoveRefusalKind.LEASED, "robot `alpha` is leased by director_inst under the name `run 7`"
        ),
        2,
    )
    fleet.hold_feed()
    fleet.halt(BY)
    assert fleet.check_move(ask_of("backbone_inst")) == MoveAnswer(HALTED_REFUSAL, 4), (
        "a held feed holds nothing back from a check"
    )


def test_each_check_is_kept_with_what_it_names_in_order():
    fleet = ScriptedFleet(ROBOT)
    assert fleet.asked() == []
    by_robot = MoveAsk(instance=None, robot=ROBOT)
    fleet.check_move(ask_of("backbone_inst"))
    fleet.check_move(by_robot)
    assert fleet.asked() == [ask_of("backbone_inst"), by_robot]


async def test_a_follow_gives_its_listing_then_each_step_in_order():
    fleet = ScriptedFleet(ROBOT)
    fleet.halt(BY)
    follow = fleet.follow()
    assert await next_now(follow) == FleetStep(ChangeKind.LISTING, "", FleetState(2, BY, None))
    assert await given(follow) == []
    fleet.clear_halt()
    fleet.start_lease("director_inst", "run 7")
    steps = []
    for _ in range(2):
        step = await next_now(follow)
        assert isinstance(step, FleetStep), "the follow gives a step now"
        steps.append((step.change, step.robot))
    assert steps == [(ChangeKind.HALT_END, ""), (ChangeKind.LEASE_START, ROBOT)]


async def test_a_held_feed_keeps_its_steps_until_its_release():
    fleet = ScriptedFleet(ROBOT)
    follow = fleet.follow()
    fleet.hold_feed()
    fleet.halt(BY)
    fleet.hold_feed()
    fleet.clear_halt()
    assert await given(follow) == [(ChangeKind.LISTING, 1)]
    held = fleet.follow()
    assert await given(held) == [(ChangeKind.LISTING, 1)], (
        "a follow's listing reads the newest step the feed lets through"
    )
    fleet.release_feed()
    assert await given(follow) == [(ChangeKind.HALT_START, 2), (ChangeKind.HALT_END, 3)]


async def test_a_loss_ends_each_running_follow_after_the_steps_let_through():
    fleet = ScriptedFleet(ROBOT)
    follow = fleet.follow()
    fleet.halt(BY)
    fleet.hold_feed()
    fleet.clear_halt()
    fleet.lose_follow()
    assert await given(follow) == [(ChangeKind.LISTING, 1), (ChangeKind.HALT_START, 2), None], (
        "the held step is not given"
    )
    fleet.release_feed()
    later = fleet.follow()
    assert await given(later) == [(ChangeKind.LISTING, 3)], "a later follow runs on"


async def test_a_silent_fleet_gives_its_follows_nothing_until_it_answers_again():
    fleet = ScriptedFleet(ROBOT)
    running = fleet.follow()
    fleet.silence()
    fleet.halt(BY)
    silent = fleet.follow()
    assert await given(silent) == [], "no listing and no step"
    assert await given(running) == [(ChangeKind.LISTING, 1), (ChangeKind.HALT_START, 2)], (
        "a follow that runs gives on"
    )
    fleet.answer_again()
    assert await given(silent) == [None]
    assert await given(running) == [], "the running follow runs on"
    answered = fleet.follow()
    assert await given(answered) == [(ChangeKind.LISTING, 2)]
    fleet.answer_again()
    assert await given(answered) == [], "an answer of a fleet that is not silent ends no follow"


async def test_a_loss_ends_a_silent_follow():
    fleet = ScriptedFleet(ROBOT)
    fleet.silence()
    silent = fleet.follow()
    fleet.lose_follow()
    assert await given(silent) == [None]


async def test_the_wait_for_follows_ends_at_their_count():
    fleet = ScriptedFleet(ROBOT)
    waiting = asyncio.ensure_future(fleet.followed(2))
    fleet.follow()
    await asyncio.sleep(0)
    assert not waiting.done()
    fleet.follow()
    await asyncio.wait_for(waiting, WAIT_S)


# The generated modules of the link `fleet` as far as the servers read them, each message a
# namespace of its fields.
class FailureKind(Enum):
    RESOURCE_UNAVAILABLE = "resource_unavailable"


PEPPYGEN = SimpleNamespace(
    consumed_actions=SimpleNamespace(
        fleet=SimpleNamespace(
            changes=SimpleNamespace(
                FailureKind=FailureKind,
                FeedbackMessage=SimpleNamespace,
                FeedbackMessageListing=SimpleNamespace,
                FeedbackMessageListingRobotsItem=SimpleNamespace,
                FeedbackMessageListingLeasesItem=SimpleNamespace,
            )
        )
    ),
    consumed_services=SimpleNamespace(
        fleet=SimpleNamespace(
            check_move=SimpleNamespace(
                ResponseData=SimpleNamespace, ResponseDataRefusal=SimpleNamespace
            )
        )
    ),
)


@dataclass(frozen=True)
class Failed:
    kind: FailureKind
    message: str


@dataclass(frozen=True)
class Cancelled:
    reason: str


class ActiveGoal:
    """A goal of the node that the mock accepted: what the server gives it goes on `events`."""

    def __init__(self) -> None:
        self.events: asyncio.Queue = asyncio.Queue()
        self.cancel = asyncio.Event()

    async def accept(self) -> ActiveGoal:
        return self

    async def publish_feedback(self, feedback) -> None:
        self.events.put_nowait(feedback)

    async def cancel_signal(self) -> None:
        await self.cancel.wait()

    async def fail(self, kind: FailureKind, message: str) -> None:
        self.events.put_nowait(Failed(kind, message))

    async def complete_cancelled(self, reason: str) -> None:
        self.events.put_nowait(Cancelled(reason))


class Action:
    """The mock's `changes`: each goal of the node in turn."""

    def __init__(self) -> None:
        self.goals: asyncio.Queue = asyncio.Queue()

    async def next_goal(self, timeout: float) -> ActiveGoal:
        return await self.goals.get()


class Responder:
    def __init__(self) -> None:
        self.answer: asyncio.Future = asyncio.get_running_loop().create_future()

    async def respond(self, response) -> None:
        self.answer.set_result(response)


class Service:
    """The mock's `check_move`: each request of the node in turn."""

    def __init__(self) -> None:
        self.requests: asyncio.Queue = asyncio.Queue()

    async def next_request(self, timeout: float):
        return await self.requests.get()


class Node:
    """The node under test, as the fleet mock sees it, served with `fleet`."""

    def __init__(self, fleet: ScriptedFleet) -> None:
        self.changes = Action()
        self.check_moves = Service()
        self.servers = [
            serve_fleet_changes(PEPPYGEN, self.changes, fleet),
            serve_fleet_check_move(PEPPYGEN, self.check_moves, fleet),
        ]

    def follow(self) -> NodeFollow:
        goal = ActiveGoal()
        self.changes.goals.put_nowait(goal)
        return NodeFollow(goal)

    async def check_move(self) -> MoveCheck:
        responder = Responder()
        request = SimpleNamespace(instance="backbone_inst", robot=None)
        self.check_moves.requests.put_nowait((request, responder))
        answer = await asyncio.wait_for(responder.answer, WAIT_S)
        failure_kind = None if answer.refusal is None else answer.refusal.failure_kind
        return MoveCheck.parse(answer.revision, failure_kind)

    def stop(self) -> None:
        for server in self.servers:
            server.cancel()


class NodeFollow:
    """One goal of `changes` of the node."""

    def __init__(self, goal: ActiveGoal) -> None:
        self.goal = goal

    async def next(self):
        return await asyncio.wait_for(self.goal.events.get(), WAIT_S)

    async def heard(self, gate: HaltGate):
        """The next feedback, which `gate` reads."""
        feedback = await self.next()
        listing = feedback.listing
        event = parse_feed_event(feedback.change, feedback.revision, listing.halted, listing.halted_by)
        gate.follow(event)
        return feedback

    async def is_quiet(self) -> bool:
        """Whether the server gave the goal nothing more by now."""
        await asyncio.sleep(0)
        return self.goal.events.empty()


@pytest.fixture
async def served():
    """A fleet of ROBOT, and the node it is served to."""
    fleet = ScriptedFleet(ROBOT)
    node = Node(fleet)
    yield fleet, node
    node.stop()


async def test_a_node_follows_the_halt_and_its_clear(served):
    fleet, node = served
    gate = HaltGate()
    follow = node.follow()
    listing = await follow.heard(gate)
    assert (listing.change, listing.robot, listing.revision) == ("listing", "", 1)
    assert [robot.name for robot in listing.listing.robots] == [ROBOT]
    assert listing.listing.leases == []
    assert gate.state() == Clear()
    fleet.halt(BY)
    halt = await follow.heard(gate)
    assert (halt.change, halt.revision, halt.listing.halted, halt.listing.halted_by) == (
        "halt_start",
        2,
        True,
        BY,
    )
    assert gate.state() == Halted(BY)
    fleet.clear_halt()
    assert (await follow.heard(gate)).change == ChangeKind.HALT_END.value
    assert gate.state() == Clear()


async def test_a_lease_shows_in_the_listing_and_answers_the_check(served):
    fleet, node = served
    gate = HaltGate()
    follow = node.follow()
    await follow.heard(gate)
    assert await node.check_move() == MoveCheck.parse(1, None)
    fleet.start_lease("director_inst", "run 7")
    lease = await follow.heard(gate)
    assert (lease.change, lease.robot) == ("lease_start", ROBOT)
    assert [(item.robot, item.holder, item.name) for item in lease.listing.leases] == [
        (ROBOT, "director_inst", "run 7")
    ]
    assert await node.check_move() == MoveCheck.parse(2, "leased")
    fleet.halt(BY)
    assert (await follow.heard(gate)).change == "halt_start"
    ended = await follow.heard(gate)
    assert (ended.change, ended.revision, ended.listing.leases) == ("lease_end", 4, [])
    assert await node.check_move() == MoveCheck(4, MoveRefusalKind.HALTED)
    assert fleet.asked() == [MoveAsk(instance="backbone_inst", robot=None)] * 3


async def test_a_check_reads_a_clear_the_node_has_not_heard():
    fleet = ScriptedFleet(ROBOT)
    fleet.halt(BY)
    node = Node(fleet)
    gate = HaltGate()
    follow = node.follow()
    await follow.heard(gate)
    assert gate.state() == Halted(BY)
    fleet.hold_feed()
    fleet.clear_halt()
    fleet.halt("peppy-cli")
    fleet.clear_halt()
    assert await follow.is_quiet(), "the feed holds the steps"
    check = await node.check_move()
    assert check == MoveCheck.parse(5, None)
    gate.confirm(check)
    assert gate.state() == Clear()
    fleet.release_feed()
    for revision in range(3, 6):
        assert (await follow.heard(gate)).revision == revision
        assert gate.state() == Clear(), f"revision {revision}"
    node.stop()


async def test_a_lost_follow_fails_and_the_next_goal_starts_at_the_listing(served):
    fleet, node = served
    gate = HaltGate()
    first = node.follow()
    await first.heard(gate)
    fleet.lose_follow()
    assert await first.next() == Failed(FailureKind.RESOURCE_UNAVAILABLE, FOLLOW_LOST)
    gate.follow(FeedLost())
    assert gate.state() == NoListing()
    fleet.halt(BY)
    second = node.follow()
    await asyncio.wait_for(fleet.followed(2), WAIT_S)
    listing = await second.heard(gate)
    assert (listing.change, listing.revision) == ("listing", 2)
    assert gate.state() == Halted(BY)


async def test_a_cancelled_follow_ends_and_the_server_takes_the_next_goal(served):
    _fleet, node = served
    gate = HaltGate()
    first = node.follow()
    await first.heard(gate)
    first.goal.cancel.set()
    assert await first.next() == Cancelled(FOLLOW_CANCELLED)
    second = node.follow()
    assert (await second.heard(gate)).change == "listing"


async def test_a_silent_fleet_accepts_a_follow_and_ends_it_lost_when_it_answers_again():
    fleet = ScriptedFleet(ROBOT)
    fleet.silence()
    node = Node(fleet)
    gate = HaltGate()
    silent = node.follow()
    await asyncio.wait_for(fleet.followed(1), WAIT_S)
    assert await silent.is_quiet(), "the silent fleet gives nothing"
    fleet.halt(BY)
    assert await silent.is_quiet(), "nor a step"
    fleet.answer_again()
    assert await silent.next() == Failed(FailureKind.RESOURCE_UNAVAILABLE, FOLLOW_LOST)
    answered = node.follow()
    listing = await answered.heard(gate)
    assert (listing.change, listing.revision) == ("listing", 2)
    assert gate.state() == Halted(BY)
    node.stop()
