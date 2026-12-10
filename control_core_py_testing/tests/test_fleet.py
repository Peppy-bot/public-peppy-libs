"""Tests of control_core_py_testing.fleet, the cases of control_core::test_support::fleet's: the
scripted fleet's own logic. The suites of the nodes serve the fleet on their own generated
mocks."""

from __future__ import annotations

import asyncio

import pytest
from control_core_py.robot_leases import ChangeKind, MoveRefusalKind

from control_core_py_testing.fleet import (
    FleetState,
    FleetStep,
    FollowLost,
    FollowStep,
    MoveAnswer,
    MoveAsk,
    ScriptedFleet,
    ScriptedRefusal,
    _Follow,
)

ROBOT = "alpha"
BY = "mcp_inst"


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
    has none to give now."""
    steps: list[tuple[ChangeKind, int] | None] = []
    while (step := await next_now(follow)) is not None:
        if isinstance(step, FollowLost):
            return [*steps, None]
        steps.append((step.change, step.state.revision))
    return steps


HALTED_REFUSAL = ScriptedRefusal(
    MoveRefusalKind.HALTED, "the stack is halted (by mcp_inst): no move until the halt is cleared"
)


def test_each_step_moves_the_revision_on_and_a_halt_ends_the_lease():
    fleet = ScriptedFleet(ROBOT)
    assert fleet._now() == FleetState(1, None, None)
    fleet.start_lease("director_inst", "run 7")
    assert fleet._now().revision == 2
    fleet.halt(BY)
    assert fleet._now() == FleetState(4, BY, None), "the halt, then the end of the lease"
    fleet.halt("peppy-cli")
    assert fleet._now().revision == 4, "a second halt changes nothing"
    assert fleet._now().halted_by == BY
    fleet.clear_halt()
    fleet.clear_halt()
    assert fleet._now() == FleetState(5, None, None)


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


async def test_a_follow_gives_its_listing_then_each_step_in_order():
    fleet = ScriptedFleet(ROBOT)
    fleet.halt(BY)
    follow = fleet._follow()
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
    follow = fleet._follow()
    fleet.hold_feed()
    fleet.halt(BY)
    fleet.hold_feed()
    fleet.clear_halt()
    assert await given(follow) == [(ChangeKind.LISTING, 1)]
    later = fleet._follow()
    assert await given(later) == [(ChangeKind.LISTING, 3)], (
        "a follow's listing reads the fleet as it stands"
    )
    fleet.start_lease("director_inst", "run 7")
    assert await given(later) == [], "the hold keeps a later step"
    fleet.release_feed()
    assert await given(follow) == [
        (ChangeKind.HALT_START, 2),
        (ChangeKind.HALT_END, 3),
        (ChangeKind.LEASE_START, 4),
    ]
    assert await given(later) == [(ChangeKind.LEASE_START, 4)]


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
    silent = fleet._follow()
    assert await given(silent) == [], "no listing and no step"
    assert await given(running) == [(ChangeKind.LISTING, 1), (ChangeKind.HALT_START, 2)], (
        "a follow that runs gives on"
    )
    fleet.answer_again()
    assert await given(silent) == [None]
    assert await given(running) == [], "the running follow runs on"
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
