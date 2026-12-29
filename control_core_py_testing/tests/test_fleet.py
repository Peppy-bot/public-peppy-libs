"""Tests of control_core_py_testing.fleet, the cases of control_core::test_support::fleet's: the
scripted fleet's own logic, and the messages its builders give from a stand-in of the generated
modules. The suites of the nodes serve the fleet on their own generated mocks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from control_core_py.robot_leases import ChangeKind, LeaseEventKind, MoveRefusalKind

from control_core_py_testing.fleet import (
    FleetState,
    FleetStep,
    FollowLost,
    FollowReplaced,
    FollowStep,
    MoveAnswer,
    MoveAsk,
    RobotKind,
    ScriptedContract,
    ScriptedDocument,
    ScriptedEndpoint,
    ScriptedFleet,
    ScriptedInstance,
    ScriptedLease,
    ScriptedNode,
    ScriptedRefusal,
    ScriptedRobot,
    ScriptedStack,
    _Follow,
    changes_feedback,
    lease_feedback,
)

ROBOT = "alpha"
BY = "mcp_inst"
CLIENT = "commander_inst"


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
    assert fleet._check_move(MoveAsk(instance=None, robot="bravo")) == MoveAnswer(None, 2), (
        "a check reads the lease of the robot it names"
    )
    fleet.hold_feed()
    fleet.halt(BY)
    assert fleet._check_move(ask_of("backbone_inst")) == MoveAnswer(HALTED_REFUSAL, 4), (
        "a held feed holds nothing back from a check"
    )


def test_a_check_of_a_call_reads_the_robot_of_its_endpoint():
    fleet = ScriptedFleet(ROBOT)
    fleet.start_lease("director_inst", "run 7")
    refused = {
        called: fleet._check_move(ask_of(called)).refusal is not None
        for called in (
            "backbone_inst/limb",
            "simulation_inst/arms/alpha.left",
            "simulation_inst/arms/bravo.left",
        )
    }
    assert refused == {
        "backbone_inst/limb": True,
        "simulation_inst/arms/alpha.left": True,
        "simulation_inst/arms/bravo.left": False,
    }


def test_each_check_is_kept_with_what_it_names_in_order():
    fleet = ScriptedFleet(ROBOT)
    assert fleet.asked() == []
    by_robot = MoveAsk(instance=None, robot=ROBOT)
    fleet._check_move(ask_of("backbone_inst"))
    fleet._check_move(by_robot)
    assert fleet.asked() == [ask_of("backbone_inst"), by_robot]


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


TEST_ARM = ScriptedDocument("test_arm", "v1", "1" * 64, "{ contract: 'test_arm' }")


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
                        "FeedbackMessageListingNodesItemEndpointsItem",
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
        documents=(TEST_ARM,),
        nodes=(
            ScriptedNode(
                "test_arm_node",
                "v1",
                (ScriptedEndpoint("arm", "test_arm", "v1"),),
                "a" * 64,
                "0123456",
            ),
        ),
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
    assert [(item.slot, item.contract, item.contract_tag) for item in node.endpoints] == [
        ("arm", "test_arm", "v1")
    ]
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
