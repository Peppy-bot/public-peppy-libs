"""Tests of control_core_py_testing.fleet, the cases of control_core::test_support::fleet's: the
scripted fleet's own logic, and the messages its builders give from a stand-in of the generated
modules. The suites of the nodes serve the fleet on their own generated mocks."""

from __future__ import annotations

import asyncio
from enum import StrEnum
from types import SimpleNamespace

import pytest
from control_core_py.robot_leases import ChangeKind, LeaseEventKind, MoveRefusalKind

from control_core_py_testing.fleet import (
    CLOSE_REFUSED,
    FleetState,
    FleetStep,
    FollowLost,
    FollowReplaced,
    FollowStep,
    LeaseGoalEnded,
    LeaseRefusal,
    LeaseRefusalKind,
    MoveAnswer,
    MoveAsk,
    RobotKind,
    ScriptedContract,
    ScriptedDocument,
    ScriptedFleet,
    ScriptedInstance,
    ScriptedLease,
    ScriptedNode,
    ScriptedRefusal,
    ScriptedRobot,
    ScriptedStack,
    _Follow,
    _LeaseGoal,
    changes_feedback,
    lease_feedback,
    serve_fleet_take,
)

ROBOT = "alpha"
BY = "mcp_inst"
CLIENT = "commander_inst"
DIRECTOR = "director_inst"


async def next_now(follow: _Follow) -> FollowStep | None:
    """What `follow` gives at its first step, None when it waits: a test reads a follow with no
    wait, so a follow that gives nothing fails it."""
    waiting = asyncio.ensure_future(follow.next())
    await asyncio.sleep(0)
    if not waiting.done():
        waiting.cancel()
        return None
    return waiting.result()


async def given(follow: _Follow) -> list[tuple[ChangeKind, int] | None]:
    """The change and the revision of each step `follow` gives now, its loss as None, until it
    has none to give now. A follow that a later one replaced fails the test: a test reads that end
    with `next_now`."""
    steps: list[tuple[ChangeKind, int] | None] = []
    while (step := await next_now(follow)) is not None:
        assert not isinstance(step, FollowReplaced), (
            f"a later follow replaced the follow after {steps}"
        )
        if isinstance(step, FollowLost):
            return [*steps, None]
        steps.append((step.change, step.state.revision))
    return steps


HALTED_REFUSAL = ScriptedRefusal(
    MoveRefusalKind.HALTED, "the stack is halted (by mcp_inst): no move until the halt is cleared"
)


def test_each_step_moves_the_revision_on_and_a_halt_ends_the_lease():
    fleet = ScriptedFleet(ROBOT)
    assert fleet.now() == FleetState(1, None, (ScriptedRobot.named(ROBOT),), ())
    fleet.start_lease("director_inst", "run 7")
    assert fleet.now().revision == 2
    fleet.halt(BY)
    halted = fleet.now()
    assert (halted.revision, halted.halted_by, halted.leases) == (4, BY, ()), (
        "the halt, then the end of the lease"
    )
    fleet.halt("peppy-cli")
    assert fleet.now().revision == 4, "a second halt changes nothing"
    assert fleet.now().halted_by == BY
    fleet.clear_halt()
    fleet.clear_halt()
    cleared = fleet.now()
    assert (cleared.revision, cleared.halted_by) == (5, None)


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


@pytest.mark.parametrize(("instance", "robot"), [("backbone_inst", ROBOT), (None, None)])
def test_a_request_that_names_both_or_neither_fails_the_test(instance, robot):
    with pytest.raises(AssertionError, match="peppy rejects a check_move that names both or neither"):
        MoveAsk(instance=instance, robot=robot)


def test_a_check_answers_from_the_newest_step_in_the_daemons_words():
    fleet = ScriptedFleet(ROBOT)
    assert fleet._check_move(ask_of("backbone_inst")) == MoveAnswer(None, 1)
    fleet.start_lease("director_inst", "run 7")
    assert fleet._check_move(ask_of("backbone_inst")) == MoveAnswer(
        ScriptedRefusal(
            MoveRefusalKind.LEASED, "robot `alpha` is leased by director_inst under the name `run 7`"
        ),
        2,
    )
    fleet.hold_feed()
    fleet.halt(BY)
    assert fleet._check_move(ask_of("backbone_inst")) == MoveAnswer(HALTED_REFUSAL, 4), (
        "a held feed holds nothing back from a check"
    )


def test_each_check_is_kept_with_what_it_names_in_order():
    fleet = ScriptedFleet(ROBOT)
    assert fleet.asked() == []
    by_robot = MoveAsk(instance=None, robot=ROBOT)
    fleet._check_move(ask_of("backbone_inst"))
    fleet._check_move(by_robot)
    assert fleet.asked() == [ask_of("backbone_inst"), by_robot]
    assert fleet.calls() == ["check_move backbone_inst", "check_move alpha"]


async def test_a_follow_gives_its_listing_then_each_step_in_order():
    fleet = ScriptedFleet(ROBOT)
    fleet.halt(BY)
    follow = fleet._follow()
    assert await next_now(follow) == FleetStep(
        ChangeKind.LISTING, "", FleetState(2, BY, (ScriptedRobot.named(ROBOT),), ())
    )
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
    follow = fleet._follow()
    fleet.hold_feed()
    fleet.halt(BY)
    fleet.hold_feed()
    fleet.clear_halt()
    assert await given(follow) == [(ChangeKind.LISTING, 1)]
    fleet.start_lease("director_inst", "run 7")
    assert await given(follow) == [], "the hold keeps a later step"
    fleet.release_feed()
    assert await given(follow) == [
        (ChangeKind.HALT_START, 2),
        (ChangeKind.HALT_END, 3),
        (ChangeKind.LEASE_START, 4),
    ]


async def test_a_follows_listing_reads_the_steps_the_feed_holds():
    fleet = ScriptedFleet(ROBOT)
    fleet.hold_feed()
    fleet.halt(BY)
    follow = fleet._follow()
    assert await given(follow) == [(ChangeKind.LISTING, 2)], (
        "a follow's listing reads the fleet as it stands"
    )
    fleet.clear_halt()
    assert await given(follow) == [], "the hold keeps a later step"
    fleet.release_feed()
    assert await given(follow) == [(ChangeKind.HALT_END, 3)]


async def test_a_later_follow_ends_the_follow_that_runs_after_its_listing():
    fleet = ScriptedFleet(ROBOT)
    first = fleet._follow()
    assert await given(first) == [(ChangeKind.LISTING, 1)]
    unread = fleet._follow()
    later = fleet._follow()
    fleet.halt(BY)
    assert await next_now(first) == FollowReplaced(), (
        "a later follow ends the follow that runs before its next step"
    )
    assert isinstance(await next_now(unread), FleetStep), (
        "a replaced follow gives its listing first"
    )
    assert await next_now(unread) == FollowReplaced()
    assert await given(later) == [(ChangeKind.LISTING, 1), (ChangeKind.HALT_START, 2)], (
        "the latest follow runs on"
    )


async def test_a_loss_ends_each_running_follow_after_the_steps_let_through():
    fleet = ScriptedFleet(ROBOT)
    follow = fleet._follow()
    fleet.halt(BY)
    fleet.hold_feed()
    fleet.clear_halt()
    fleet.lose_follow()
    assert await given(follow) == [(ChangeKind.LISTING, 1), (ChangeKind.HALT_START, 2), None], (
        "the held step is not given"
    )
    fleet.release_feed()
    later = fleet._follow()
    assert await given(later) == [(ChangeKind.LISTING, 3)], "a later follow runs on"


async def test_a_silent_fleet_gives_its_follows_nothing_until_it_answers_again():
    fleet = ScriptedFleet(ROBOT)
    running = fleet._follow()
    fleet.silence()
    fleet.halt(BY)
    assert await given(running) == [(ChangeKind.LISTING, 1), (ChangeKind.HALT_START, 2)], (
        "a follow that runs gives on"
    )
    silent = fleet._follow()
    assert await given(silent) == [], "no listing and no step"
    fleet.answer_again()
    assert await given(silent) == [None]
    answered = fleet._follow()
    assert await given(answered) == [(ChangeKind.LISTING, 2)]
    fleet.answer_again()
    assert await given(answered) == [], "an answer of a fleet that is not silent ends no follow"


async def test_a_loss_ends_a_silent_follow():
    fleet = ScriptedFleet(ROBOT)
    fleet.silence()
    silent = fleet._follow()
    fleet.lose_follow()
    assert await given(silent) == [None]


async def test_the_wait_for_follows_ends_at_their_count():
    fleet = ScriptedFleet(ROBOT)
    waiting = asyncio.ensure_future(fleet.followed(2))
    fleet._follow()
    await asyncio.sleep(0)
    assert not waiting.done()
    fleet._follow()
    await asyncio.sleep(0)
    assert waiting.done(), "the wait ends at the second follow"


async def events_now(goal: _LeaseGoal) -> list[tuple[LeaseEventKind, str, str] | None]:
    """The event, the robot and the cause of each event `goal` gives now, its end as None, until
    it has none to give now."""
    events: list[tuple[LeaseEventKind, str, str] | None] = []
    while True:
        waiting = asyncio.ensure_future(goal.next())
        await asyncio.sleep(0)
        if not waiting.done():
            waiting.cancel()
            return events
        step = waiting.result()
        if isinstance(step, LeaseGoalEnded):
            return [*events, None]
        events.append((step.event, step.robot, step.cause))


def of_the_client() -> ScriptedFleet:
    """The fleet of alpha and bravo on a stack whose client is CLIENT, bravo running the instance
    `bravo_arm`."""
    bravo = ScriptedRobot(
        "bravo",
        RobotKind.SIMULATED,
        (ScriptedInstance("arm", "bravo_arm", "arm_node", "v1"),),
        (),
    )
    return ScriptedFleet.launch(ScriptedStack(client=CLIENT), [ScriptedRobot.named(ROBOT), bravo])


def refused(kind: LeaseRefusalKind, message: str) -> LeaseRefusal:
    return LeaseRefusal(kind, message)


def is_open(fleet: ScriptedFleet, robot: str) -> bool | None:
    """Whether the lease of `robot` is open, None with no lease."""
    lease = fleet.now().lease_of(robot)
    return None if lease is None else lease.open


def test_a_take_is_refused_during_a_halt_and_under_another_clients_lease_and_holds_otherwise():
    fleet = of_the_client()
    fleet.start_lease_of("bravo", DIRECTOR, "run 7")
    assert fleet._take(ROBOT, "the KER") is None
    assert fleet.now().revision == 3
    assert fleet.now().lease_of(ROBOT) == ScriptedLease(ROBOT, CLIENT, "the KER", open=False)
    assert fleet._take(ROBOT, "again") is None
    assert fleet.now().revision == 3, "a take of the client's own lease changes nothing"
    assert fleet._take("bravo", "the KER") == refused(
        LeaseRefusalKind.LEASED, "robot `bravo` is leased by director_inst under the name `run 7`"
    )
    fleet.halt("operator")
    assert fleet._take(ROBOT, "the KER") == refused(
        LeaseRefusalKind.HALTED,
        "the stack is halted (by operator), so a lease of robot `alpha` is refused until the "
        "halt is cleared",
    )
    assert fleet.calls() == [
        "take alpha the KER",
        "take alpha again",
        "take bravo the KER",
        "take alpha the KER",
    ]


def test_a_take_on_a_stack_with_no_client_fails_the_test():
    with pytest.raises(AssertionError, match="names its client"):
        ScriptedFleet(ROBOT)._take(ROBOT, "the KER")


async def test_a_release_ends_the_clients_lease_with_its_event_and_is_refused_without_one():
    fleet = of_the_client()
    goal = fleet._lease_goal()
    fleet._take(ROBOT, "the KER")
    assert fleet._release(ROBOT) is None
    assert fleet.now().leases == ()
    assert await events_now(goal) == [
        (LeaseEventKind.LEASE_END, ROBOT, "commander_inst released it")
    ]
    assert fleet._release(ROBOT) == refused(
        LeaseRefusalKind.NOT_LEASED,
        "commander_inst holds no lease of robot `alpha`: its lease ended: commander_inst "
        "released it",
    )
    fleet.start_lease_of("bravo", DIRECTOR, "run 7")
    assert fleet._release("bravo") == refused(
        LeaseRefusalKind.NOT_LEASED,
        "commander_inst holds no lease of robot `bravo`: it never held the lease",
    ), "another client's lease is no lease of the client"
    assert fleet.calls() == [
        "take alpha the KER",
        "release alpha",
        "release alpha",
        "release bravo",
    ]


def test_the_client_opens_and_closes_only_its_own_lease_and_no_lease_during_a_halt():
    fleet = of_the_client()
    assert fleet._open_by_the_client(ROBOT) == refused(
        LeaseRefusalKind.NOT_LEASED,
        "commander_inst holds no lease of robot `alpha`: it never held the lease",
    )
    fleet._take(ROBOT, "run 7")
    assert fleet._open_by_the_client(ROBOT) is None
    assert fleet._open_by_the_client(ROBOT) is None
    assert is_open(fleet, ROBOT) is True
    assert fleet.now().revision == 3, "a second open changes nothing"
    assert fleet._close_by_the_client(ROBOT) is None
    assert is_open(fleet, ROBOT) is False
    fleet.refuse_closes()
    fleet._open_by_the_client(ROBOT)
    assert fleet._close_by_the_client(ROBOT) == refused(
        LeaseRefusalKind.ATTEMPT_FAILED, CLOSE_REFUSED
    )
    assert is_open(fleet, ROBOT) is True, "a refused close leaves the lease open"
    fleet.halt("operator")
    assert fleet._open_by_the_client(ROBOT) == refused(
        LeaseRefusalKind.HALTED,
        "the stack is halted (by operator), so opening the lease of robot `alpha` is refused "
        "until the halt is cleared",
    )
    assert fleet.calls() == [
        "open alpha",
        "take alpha run 7",
        "open alpha",
        "open alpha",
        "close alpha",
        "open alpha",
        "close alpha",
        "open alpha",
    ]


def test_another_clients_lease_opens_and_closes_as_its_holder_says():
    fleet = ScriptedFleet(ROBOT)
    fleet.start_lease(DIRECTOR, "run 7")
    fleet.open_lease(ROBOT)
    fleet.open_lease(ROBOT)
    assert fleet.now().lease_of(ROBOT) == ScriptedLease(ROBOT, DIRECTOR, "run 7", open=True)
    assert fleet.now().revision == 3
    assert fleet._check_move(ask_of("backbone_inst")).refusal is None
    fleet.close_lease(ROBOT)
    assert fleet.now().revision == 4
    refusal = fleet._check_move(ask_of("backbone_inst")).refusal
    assert refusal is not None and refusal.kind == MoveRefusalKind.LEASED


async def test_a_check_of_the_client_reads_its_lease_goal_and_how_its_lease_ended():
    fleet = of_the_client()
    by_robot = MoveAsk(instance=None, robot=ROBOT)
    assert fleet._check_move(by_robot).refusal is None, (
        "a client with no lease goal is no lease holder"
    )
    goal = fleet._lease_goal()
    assert fleet._check_move(by_robot).refusal == ScriptedRefusal(
        MoveRefusalKind.NOT_LEASED,
        "commander_inst holds no lease of robot `alpha`: it never held the lease",
    )
    fleet._take(ROBOT, "the KER")
    assert fleet._check_move(by_robot).refusal is None, "its own lease"
    fleet.end_lease(ROBOT, "a stack reset")
    assert fleet._check_move(by_robot).refusal == ScriptedRefusal(
        MoveRefusalKind.NOT_LEASED,
        "commander_inst holds no lease of robot `alpha`: its lease ended: a stack reset",
    )
    other = fleet._lease_goal()
    goal.close()
    goal.close()
    assert fleet._check_move(by_robot).refusal == ScriptedRefusal(
        MoveRefusalKind.NOT_LEASED,
        "commander_inst holds no lease of robot `alpha`: its lease ended: a stack reset",
    ), "a second close of a goal changes nothing: the client's other goal runs"
    other.close()
    assert fleet._check_move(by_robot).refusal is None, (
        "the client is no lease holder once its goals end"
    )


def test_a_check_of_an_instance_reads_the_robot_that_runs_it():
    fleet = of_the_client()
    fleet.start_lease_of("bravo", DIRECTOR, "run 7")
    refusal = fleet._check_move(ask_of("bravo_arm")).refusal
    assert refusal is not None and refusal.kind == MoveRefusalKind.LEASED
    assert fleet._check_move(ask_of("elsewhere_inst")).refusal is None, (
        "an instance that no robot runs moves no robot"
    )


async def test_a_halt_ends_every_lease_and_the_clients_goal_gives_the_end_of_its_own():
    fleet = of_the_client()
    goal = fleet._lease_goal()
    fleet._take(ROBOT, "the KER")
    fleet.start_lease_of("bravo", DIRECTOR, "run 7")
    follow = fleet._follow()
    fleet.halt(BY)
    assert fleet.now().leases == ()
    assert await given(follow) == [
        (ChangeKind.LISTING, 3),
        (ChangeKind.HALT_START, 4),
        (ChangeKind.LEASE_END, 5),
        (ChangeKind.LEASE_END, 6),
    ]
    assert await events_now(goal) == [
        (LeaseEventKind.LEASE_END, ROBOT, "the stack is halted (by mcp_inst)")
    ], "the end of the client's lease alone"


async def test_an_end_of_a_lease_tells_its_holder_alone():
    fleet = of_the_client()
    goal = fleet._lease_goal()
    fleet.start_lease_of("bravo", DIRECTOR, "run 7")
    fleet.end_lease("bravo", "a stack reset")
    fleet._take(ROBOT, "the KER")
    fleet.end_lease(ROBOT, "a stack reset")
    assert fleet.now().leases == ()
    assert await events_now(goal) == [(LeaseEventKind.LEASE_END, ROBOT, "a stack reset")]


def test_an_end_of_no_lease_fails_the_test():
    with pytest.raises(AssertionError, match="robot `alpha` has no lease to end"):
        ScriptedFleet(ROBOT).end_lease(ROBOT, "a stack reset")


async def test_a_lease_goal_gives_the_events_after_its_start_until_the_fleet_ends_it():
    fleet = of_the_client()
    fleet._take(ROBOT, "the KER")
    fleet.end_lease(ROBOT, "before the goal")
    goal = fleet._lease_goal()
    fleet._take(ROBOT, "the KER")
    fleet.end_lease(ROBOT, "a stack reset")
    fleet.end_lease_goal()
    assert await events_now(goal) == [(LeaseEventKind.LEASE_END, ROBOT, "a stack reset"), None]
    later = fleet._lease_goal()
    assert await events_now(later) == [], "a later goal runs on"


async def test_a_lease_that_ends_at_its_take_gives_its_start_and_its_end_and_no_event():
    fleet = of_the_client()
    goal = fleet._lease_goal()
    follow = fleet._follow()
    fleet.end_leases_at_take()
    assert fleet._take(ROBOT, "run r1") is None
    assert await given(follow) == [
        (ChangeKind.LISTING, 1),
        (ChangeKind.LEASE_START, 2),
        (ChangeKind.LEASE_END, 3),
    ]
    assert await events_now(goal) == []


async def test_a_robot_joins_and_leaves_the_stack_in_steps():
    fleet = ScriptedFleet(ROBOT)
    follow = fleet._follow()
    fleet.leave(ROBOT)
    assert fleet.now().robots == ()
    physical = ScriptedRobot(ROBOT, RobotKind.PHYSICAL, (), ())
    fleet.join(physical)
    assert fleet.now().robots == (physical,)
    assert await given(follow) == [
        (ChangeKind.LISTING, 1),
        (ChangeKind.REMOVAL, 2),
        (ChangeKind.JOIN, 3),
    ]


def test_a_join_of_a_listed_robot_fails_the_test():
    with pytest.raises(AssertionError, match="robot `alpha` is on the stack already"):
        ScriptedFleet(ROBOT).join(ScriptedRobot.named(ROBOT))


def test_a_robot_that_leaves_with_a_lease_fails_the_test():
    fleet = ScriptedFleet(ROBOT)
    fleet.start_lease(DIRECTOR, "run 7")
    with pytest.raises(AssertionError, match="robot `alpha` leaves with no lease"):
        fleet.leave(ROBOT)


TEST_ARM = ScriptedDocument("test_arm", "v1", "1" * 64, "{ contract: 'test_arm' }")


async def test_the_wait_for_a_state_ends_once_the_fleet_stands_so():
    fleet = ScriptedFleet(ROBOT)
    waiting = asyncio.ensure_future(fleet.stands(lambda state: state.halted_by is not None))
    fleet.start_lease(DIRECTOR, "run 7")
    await asyncio.sleep(0)
    assert not waiting.done()
    fleet.halt(BY)
    halted = await waiting
    assert halted.revision == 4


# The generated modules of the link `fleet` that the builders read, each message a namespace of
# its fields.
PEPPYGEN = SimpleNamespace(
    consumed_actions=SimpleNamespace(
        fleet=SimpleNamespace(
            changes=SimpleNamespace(
                **{
                    name: SimpleNamespace
                    for name in (
                        "FeedbackMessage",
                        "FeedbackMessageListing",
                        "FeedbackMessageListingRobotsItem",
                        "FeedbackMessageListingRobotsItemInstancesItem",
                        "FeedbackMessageListingRobotsItemContractsItem",
                        "FeedbackMessageListingLeasesItem",
                        "FeedbackMessageListingDocumentsItem",
                        "FeedbackMessageListingNodesItem",
                        "FeedbackMessageListingNodesItemMachinesItem",
                        "FeedbackMessageListingNodesItemInstancesItem",
                    )
                }
            ),
            lease=SimpleNamespace(FeedbackMessage=SimpleNamespace),
        )
    )
)


def test_a_changes_feedback_lists_the_stack_and_the_state_of_its_step():
    arm = ScriptedInstance("arm", "alpha_arm", "test_arm_node", "v1")
    other = ScriptedInstance("camera", "alpha_camera", "camera_node", "v1")
    alpha = ScriptedRobot(
        ROBOT,
        RobotKind.PHYSICAL,
        (arm, other),
        (ScriptedContract("test_arm", "v1", "1" * 64, ("arm",)),),
    )
    stack = ScriptedStack(
        core_node="cn-1",
        version="0.36.0",
        client=CLIENT,
        documents=(TEST_ARM,),
        nodes=(ScriptedNode("test_arm_node", "v1", "a" * 64, "0123456"),),
    )
    state = FleetState(7, BY, (alpha,), (ScriptedLease(ROBOT, CLIENT, "run 7", open=True),))
    feedback = changes_feedback(PEPPYGEN, stack, FleetStep(ChangeKind.LEASE_OPEN, ROBOT, state))
    assert (feedback.change, feedback.robot, feedback.revision) == ("lease_open", ROBOT, 7)
    listing = feedback.listing
    assert (listing.version, listing.core_node, listing.halted, listing.halted_by) == (
        "0.36.0",
        "cn-1",
        True,
        BY,
    )
    [robot] = listing.robots
    assert (robot.name, robot.kind, robot.core_node) == (ROBOT, "physical", "cn-1")
    assert [(item.name, item.instance, item.node) for item in robot.instances] == [
        ("arm", "alpha_arm", "test_arm_node"),
        ("camera", "alpha_camera", "camera_node"),
    ]
    assert [(item.name, item.instances) for item in robot.contracts] == [("test_arm", ["arm"])]
    [lease] = listing.leases
    assert (lease.robot, lease.holder, lease.holder_core_node, lease.open) == (
        ROBOT,
        CLIENT,
        "cn-1",
        True,
    )
    assert [(item.name, item.document) for item in listing.documents] == [
        ("test_arm", TEST_ARM.document)
    ]
    [node] = listing.nodes
    assert [(machine.core_node, machine.commit) for machine in node.machines] == [
        ("cn-1", "0123456")
    ]
    assert [(item.instance, item.robot) for item in node.instances] == [("alpha_arm", ROBOT)], (
        "the instances of the node's name and tag alone"
    )


def test_a_lease_feedback_gives_its_event_on_its_robot_for_its_cause():
    feedback = lease_feedback(PEPPYGEN, LeaseEventKind.LEASE_BACK, ROBOT, "returned")
    assert (feedback.event, feedback.robot, feedback.cause, feedback.giver) == (
        "lease_back",
        ROBOT,
        "returned",
        "",
    )


class TakeFailureKind(StrEnum):
    """The failure kinds of a stand-in of the generated `take`."""

    HALTED = "halted"
    LEASED = "leased"


class Responder:
    """The answer to one request, kept on `answers`."""

    def __init__(self, answers: list) -> None:
        self._answers = answers

    async def respond(self) -> None:
        self._answers.append(None)

    async def respond_failure(self, kind, message: str) -> None:
        self._answers.append((kind, message))


class Service:
    """A service mock that gives the requests a test puts on `requests`, then ends as a stopped
    mock does."""

    def __init__(self, requests: list) -> None:
        self._requests = list(requests)
        self.answers: list = []

    async def next_request(self, timeout: float):
        if not self._requests:
            raise ConnectionError("the mock stopped")
        return self._requests.pop(0), Responder(self.answers)


async def test_a_served_take_answers_a_yes_or_the_refusal_of_its_members_kind():
    fleet = of_the_client()
    fleet.start_lease_of("bravo", DIRECTOR, "run 7")
    take = Service(
        [SimpleNamespace(robot=ROBOT, name="the KER"), SimpleNamespace(robot="bravo", name="x")]
    )
    peppygen = SimpleNamespace(
        consumed_services=SimpleNamespace(
            fleet=SimpleNamespace(
                take=SimpleNamespace(FailureKind=TakeFailureKind, SERVICE_NAME="take")
            )
        )
    )
    await serve_fleet_take(peppygen, take, fleet)
    assert take.answers == [
        None,
        (
            TakeFailureKind.LEASED,
            "robot `bravo` is leased by director_inst under the name `run 7`",
        ),
    ]
