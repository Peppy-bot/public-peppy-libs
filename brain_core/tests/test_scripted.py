"""The scripted manipulator against a fake robot, a limb store the test
fills and a clock that stands still: the grab sequence and every way it
ends, the bars each move names, the drop, the place, and two properties
over any pattern of backbone answers."""

import asyncio
from collections import deque
from typing import Callable, Optional

import pytest
from conftest import HALT, QUIET_CARRY, QUIET_GRAB, records_of
from fake_peppygen import LEFT_AT_REST, limb_states_message
from hypothesis import event, given, settings
from hypothesis import strategies as st

from brain_core.limb_state import NO_SNAPSHOT, LimbStateStore
from brain_core.manipulators.scripted.centre_proposer import GRASP_DEPTH_M, CentreProposer
from brain_core.manipulators.scripted.grasp import GraspDirection, candidates, lowered
from brain_core.manipulators.scripted.manipulator import (
    CLEARANCE_M,
    HELD_ITEM_DEPTH_M,
    GRIP_SETTLE_TIMEOUT_S,
    LIFT_M,
    LINE_DOWN_CONTACT_GAP_M,
    LINE_DOWN_SPEED_M_S,
    MOVE_DURATION_S,
    NO_CONTACT_CHECK_M,
    NOT_STARTED,
    SETTLE_ORIENTATION_RAD,
    SETTLE_POSITION_M,
    SETTLE_TIMEOUT_S,
    ScriptedManipulator,
    line_down_duration_s,
)
from brain_core.ports import Cancelled, CancelToken, Gripper, Item, Outcome, Pose, Senses
from brain_core.robot import GripResult, MoveCheck, MoveEnd, MoveResult

LEFT = Gripper("left_gripper", "left_arm")
DOWN = candidates(GraspDirection.DOWN)
SEEN = (0.5, 0.1, 0.72)
GRASP = lowered(SEEN, GRASP_DEPTH_M)
# The pre-grasp and the lifted points of a grab from above coincide when
# the clearance and the lift are equal, as their defaults are.
PRE = (GRASP[0], GRASP[1], GRASP[2] + CLEARANCE_M)
LIFT = (GRASP[0], GRASP[1], GRASP[2] + LIFT_M)
# A grab's third move is its lift.
LIFT_MOVE = 3
# A grab that held, the jaws closed with the left grasp point where the
# fake limb_states put it.
HELD = Outcome(True, closed_at=LEFT_AT_REST[0])
# What a check, an arm move and a gripper move name besides the pose.
CHECK_BARS = dict(duration_s=MOVE_DURATION_S)
MOVE_BARS = dict(
    CHECK_BARS,
    settle_position_tolerance_m=SETTLE_POSITION_M,
    settle_orientation_tolerance_rad=SETTLE_ORIENTATION_RAD,
    settle_timeout_s=SETTLE_TIMEOUT_S,
    contact_gap_m=NO_CONTACT_CHECK_M,
)
GRIP_BARS = dict(settle_timeout_s=GRIP_SETTLE_TIMEOUT_S)


def line_down_bars(duration_s: float, contact_gap_m: float = LINE_DOWN_CONTACT_GAP_M) -> dict:
    """What a line down names: the settle bars of every arm move, its own
    duration and a contact gap above 0."""
    return dict(MOVE_BARS, duration_s=pytest.approx(duration_s), contact_gap_m=contact_gap_m)


def arrived(position=None, orientation=None) -> MoveResult:
    """An arm move that completed, its grasp point at `position`."""
    return MoveResult(MoveEnd.COMPLETED, final_position=position, final_orientation=orientation)


def touched(position, orientation=None, timestamp=None) -> MoveResult:
    """An arm move that completed on contact, its grasp point stopped at
    `position`, measured at `timestamp`."""
    return MoveResult(
        MoveEnd.COMPLETED, final_position=position, final_orientation=orientation, final_timestamp=timestamp, ended_on_contact=True
    )


def move_failed(message: str, kind: str = "attempt_failed") -> MoveResult:
    """An arm move that started and failed: no result, so no position."""
    return MoveResult(MoveEnd.FAILED, message, kind)


def move_refused(message: str, kind: str = "precondition_failed") -> MoveResult:
    return MoveResult(MoveEnd.REFUSED, message, kind)


def move_stopped(reason: str) -> MoveResult:
    """An arm move that a stop ended: cancelled, with the stop's reason."""
    return MoveResult(MoveEnd.CANCELLED, reason)


def move_halted() -> MoveResult:
    """An arm move that the backbone refused while the stack is halted."""
    return move_refused(HALT, "halted")


def check_halted() -> MoveCheck:
    """A check that the backbone refused while the stack is halted."""
    return MoveCheck(False, f"check_arm_move failed with halted: {HALT}", failure_kind="halted")


def gripped(opening: float) -> GripResult:
    """A gripper move that completed, the jaws standing at `opening`."""
    return GripResult(MoveEnd.COMPLETED, settled=True, final_opening=opening)


def grip_failed(message: str, kind: str = "attempt_failed") -> GripResult:
    return GripResult(MoveEnd.FAILED, message, kind)


class FakeClock:
    """The brain's monotonic clock in a test: it stands still."""

    def __call__(self) -> float:
        return 0.0


class FakeRobot:
    """Stands in for the Robot. Records every call in order: ("check",
    position, orientation), ("move", position, orientation) or ("grip",
    gripper, opening, max_effort), and the bars each one named, beside it
    in `bars`. A check plans, a move lands on its target, a grip stops at
    its target, unless the test queued another answer for that kind.
    `on_call` runs once each call is recorded, before it answers: a test
    hooks the lift or a cancel there. Its planner slot is vacant. With
    `limb_states`, a grip that completes adds a snapshot to it, the jaws at
    their final opening, as the stream does once the jaws settle.

    Each call yields to the loop once before it is recorded, as a call to
    the backbone does, so what an earlier call scheduled has happened by
    then; it answers with no yield after `on_call`, so what `on_call`
    schedules happens after the caller has read the answer."""

    has_planner = False

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.bars: list[tuple[str, dict]] = []
        self.checks: deque = deque()
        self.moves: deque = deque()
        self.grips: deque = deque()
        self.on_call: Callable[[tuple], None] = lambda call: None
        self.limb_states: Optional[LimbStateStore] = None

    async def check_arm_move(self, arm, position, orientation, **bars) -> MoveCheck:
        assert arm == "left_arm"
        await asyncio.sleep(0)
        self.bars.append(("check", bars))
        self._record(("check", position, orientation))
        return self.checks.popleft() if self.checks else MoveCheck(True, "", 1.0)

    async def move_arm(self, arm, position, orientation, **bars) -> MoveResult:
        assert arm == "left_arm"
        await asyncio.sleep(0)
        self.bars.append(("move", bars))
        self._record(("move", position, orientation))
        return self.moves.popleft() if self.moves else arrived(position, orientation)

    async def set_gripper(self, gripper, opening, *, max_effort, **bars) -> GripResult:
        await asyncio.sleep(0)
        self.bars.append(("grip", bars))
        self._record(("grip", gripper, opening, max_effort))
        result = self.grips.popleft() if self.grips else gripped(opening)
        self._publish_jaws(gripper, result)
        return result

    def _publish_jaws(self, gripper: str, result: GripResult) -> None:
        """Adds to `limb_states` the snapshot after a grip that completed:
        the latest one a millisecond later, `gripper` at the final opening
        of `result`."""
        latest = self.limb_states.latest if self.limb_states is not None else None
        if latest is None or not result.completed or result.final_opening is None:
            return
        left = latest.arms["left_arm"]
        openings = {**latest.gripper_openings, gripper: result.final_opening}
        self.limb_states.add(limb_states_message(latest.timestamp + 0.001, left_arm=(left.position, left.orientation), **openings))

    def _record(self, call: tuple) -> None:
        self.calls.append(call)
        self.on_call(call)

    def kinds(self) -> list[str]:
        return [call[0] for call in self.calls]

    def is_lift(self, call: tuple) -> bool:
        """Whether `call`, the last one recorded, is a grab's lift."""
        return call[0] == "move" and self.kinds().count("move") == LIFT_MOVE


def snapshot_after_the_lift(robot: FakeRobot, store: LimbStateStore, message) -> None:
    """The backbone publishes `message` just after it answers the lift."""

    def on_call(call: tuple) -> None:
        if robot.is_lift(call):
            asyncio.get_running_loop().call_soon(store.add, message)

    robot.on_call = on_call


async def started(*, opening: Optional[float] = 1.0, wait_s: float = 0.0, **kwargs):
    """A started scripted manipulator on a fake robot and a still clock, the
    store holding a first snapshot with the left gripper open, unless
    `opening` is none."""
    robot, store = FakeRobot(), LimbStateStore()
    robot.limb_states = store
    if opening is not None:
        store.add(limb_states_message(1.0, left_gripper=opening))
    manipulator = ScriptedManipulator(CentreProposer(), snapshot_wait_s=wait_s, clock=FakeClock(), **kwargs)
    await manipulator.start(Senses(robot, store, None, None, None))
    return manipulator, robot, store


def cup(position=SEEN, orientation=None, *, grasp_point=False, width_m=None) -> Item:
    return Item("cup_1-t0", "cup", position, orientation, 0.9, 1, position_is_grasp_point=grasp_point, width_m=width_m)


def holding(robot: FakeRobot, store: LimbStateStore, closed: float = 0.3, after: float = 0.3) -> None:
    """The close stops at `closed`, and the snapshot after the lift reads
    `after`."""
    robot.grips.extend([gripped(1.0), gripped(closed)])
    snapshot_after_the_lift(robot, store, limb_states_message(2.0, left_gripper=after))


async def test_a_hold_opens_then_checks_the_three_moves_reaches_closes_and_lifts(caplog):
    manipulator, robot, store = await started()
    holding(robot, store)
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.grab(cup(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    # A hold reports where limb_states put the grasp point at the close.
    assert outcome == HELD and HELD.closed_at == (0.4, 0.2, 0.9)
    q = DOWN[0]
    assert robot.calls == [
        ("grip", "left_gripper", 1.0, 0.0),
        ("check", PRE, q), ("check", GRASP, q), ("check", LIFT, q),
        ("move", PRE, q), ("move", GRASP, q),
        ("grip", "left_gripper", 0.0, 12.0),
        ("move", LIFT, q),
    ]
    [line] = [record.getMessage() for record in log.records]
    # The fake descent lands on the grasp point; the fake limb_states put
    # the left grasp point at [0.4, 0.2, 0.9]; the clock stands still.
    assert line == (
        "grab of item 'cup_1-t0' with gripper 'left_gripper': orientation 1 of 8 planned, [0.000, 1.000, 0.000, 0.000] (3 checks, 0 ms); "
        "landed [+0.0, +0.0, +0.0] cm from the grasp point; limb_state at the close [-10.0, +10.0, +20.5] cm from it; "
        "closed at 0.300; 0.300 after the lift; held"
    )


async def test_every_check_arm_move_and_gripper_move_names_its_bars():
    manipulator, robot, store = await started()
    holding(robot, store)
    assert await manipulator.grab(cup(), LEFT, 12.0, CancelToken(), QUIET_GRAB) == HELD
    bars = {"check": CHECK_BARS, "move": MOVE_BARS, "grip": GRIP_BARS}
    expected = [(kind, bars[kind]) for kind in robot.kinds()]
    # The descent, the second move, is a line down: the 7.5 cm from the
    # pre-grasp point at 5 cm/s take 1.5 s, and it stops on contact.
    descent = [index for index, kind in enumerate(robot.kinds()) if kind == "move"][1]
    expected[descent] = ("move", line_down_bars(1.5))
    assert robot.bars == expected
    # Settle within 2 cm and 0.15 rad, 2 s after the planned end at most, with
    # no contact check; the jaws get 2 s to stand still.
    assert MOVE_BARS == dict(
        duration_s=0.0,
        settle_position_tolerance_m=0.02, settle_orientation_tolerance_rad=0.15, settle_timeout_s=2.0,
        contact_gap_m=0.0,
    )
    assert GRIP_BARS == dict(settle_timeout_s=2.0)


async def test_a_grab_opens_the_jaws_to_the_items_width_and_a_margin_each_side(caplog):
    manipulator, robot, store = await started()
    holding(robot, store)
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        assert await manipulator.grab(cup(width_m=0.06), LEFT, 0.0, CancelToken(), QUIET_GRAB) == HELD
    # 6 cm and 1.5 cm on each side, of the jaws' 14.8 cm span.
    [opened] = [call for call in robot.calls if call[0] == "grip"][:1]
    assert opened == ("grip", "left_gripper", pytest.approx(0.09 / 0.148), 0.0)
    assert "opened to 0.61 for its 6.0 cm width" in log.records[-1].getMessage()


async def test_an_item_wider_than_the_jaws_less_their_margins_gets_them_fully_open():
    manipulator, robot, store = await started()
    holding(robot, store)
    assert await manipulator.grab(cup(width_m=0.14), LEFT, 0.0, CancelToken(), QUIET_GRAB) == HELD
    assert [call for call in robot.calls if call[0] == "grip"][0] == ("grip", "left_gripper", 1.0, 0.0)


def landing_log(robot: FakeRobot) -> None:
    """The descent settles 4 mm off: 3 mm toward the robot, 2 mm left,
    1 mm below, within the 2 cm it names."""
    robot.moves.extend([arrived(), arrived((GRASP[0] - 0.003, GRASP[1] + 0.002, GRASP[2] - 0.001))])


async def test_the_log_line_gives_where_the_descent_settled_against_the_grasp_point(caplog):
    manipulator, robot, store = await started()
    holding(robot, store)
    landing_log(robot)
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        assert await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB) == HELD
    [line] = [record.getMessage() for record in log.records]
    assert "landed [-0.3, +0.2, -0.1] cm from the grasp point" in line


async def test_a_descent_that_ends_on_contact_closes_where_the_arm_stopped_and_the_log_says_so(caplog):
    manipulator, robot, store = await started()
    holding(robot, store)
    # The fingers meet the desk 1.2 cm above the grasp point.
    robot.moves.extend([arrived(), touched((GRASP[0], GRASP[1], GRASP[2] + 0.012), DOWN[0])])
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        assert await manipulator.grab(cup(), LEFT, 12.0, CancelToken(), QUIET_GRAB) == HELD
    # The jaws close right after the descent, and the lift goes on as ever.
    assert robot.calls[-3:] == [("move", GRASP, DOWN[0]), ("grip", "left_gripper", 0.0, 12.0), ("move", LIFT, DOWN[0])]
    [line] = [record.getMessage() for record in log.records]
    assert "landed [+0.0, +0.0, +1.2] cm from the grasp point, on contact; limb_state at the close" in line


async def test_the_contact_gap_and_the_speed_of_a_grabs_descent_are_the_line_down_settings():
    manipulator, robot, store = await started(line_down_contact_gap_m=0.01, line_down_speed_m_s=0.025)
    holding(robot, store)
    assert await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB) == HELD
    moves = [bars for kind, bars in robot.bars if kind == "move"]
    # The pre-grasp move and the lift name the bars of every arm move.
    assert moves == [MOVE_BARS, line_down_bars(3.0, 0.01), MOVE_BARS]


# A step that fails once the descent has begun retreats: the gripper opens
# and the arm climbs straight back to the pre-grasp point.

RETREAT = [("grip", "left_gripper", 1.0, 0.0), ("move", PRE, DOWN[0])]


async def test_a_descent_that_does_not_settle_retreats():
    manipulator, robot, store = await started()
    unsettled = "still 8.0 mm / 0.02 rad from the target, 2.0 s after the planned end"
    robot.moves.extend([arrived(), move_failed(unsettled, "timeout")])
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, unsettled)
    assert robot.calls[-3] == ("move", GRASP, DOWN[0]) and robot.calls[-2:] == RETREAT


async def test_a_failed_close_retreats():
    manipulator, robot, store = await started()
    robot.grips.extend([gripped(1.0), grip_failed("the follower stopped reporting")])
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "the follower stopped reporting")
    assert robot.calls[-3] == ("grip", "left_gripper", 0.0, 0.0) and robot.calls[-2:] == RETREAT


async def test_a_close_on_nothing_retreats_with_no_lift():
    manipulator, robot, store = await started()
    holding(robot, store, closed=0.01)
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "gripper 'left_gripper' closed on nothing")
    assert robot.calls[-3] == ("grip", "left_gripper", 0.0, 0.0) and robot.calls[-2:] == RETREAT
    # The only moves are the reach and the retreat: no lift.
    assert robot.kinds().count("move") == 3


async def test_a_descent_that_ended_on_contact_and_closed_on_nothing_retreats_as_any_other():
    manipulator, robot, store = await started()
    holding(robot, store, closed=0.01)
    robot.moves.extend([arrived(), touched(GRASP, DOWN[0])])
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "gripper 'left_gripper' closed on nothing")
    # The retreat is no line down: the bars of every arm move.
    assert robot.calls[-2:] == RETREAT and robot.bars[-1] == ("move", MOVE_BARS)


async def test_a_failed_lift_retreats():
    manipulator, robot, store = await started()
    holding(robot, store)
    robot.moves.extend([arrived(), arrived(), move_failed("the follower stopped reporting")])
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "the follower stopped reporting")
    assert robot.calls[-3] == ("move", LIFT, DOWN[0]) and robot.calls[-2:] == RETREAT


async def test_a_slip_retreats():
    manipulator, robot, store = await started()
    holding(robot, store, after=0.0)
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "item 'cup_1-t0' slipped while lifting")
    assert robot.calls[-3] == ("move", LIFT, DOWN[0]) and robot.calls[-2:] == RETREAT


async def test_jaws_that_close_further_during_the_lift_lost_the_item_above_the_hold_opening():
    manipulator, robot, store = await started()
    # The apple of the bowl run of 2026-10-24: the close stopped at 0.378 and
    # the jaws stood at 0.062 after the lift, above the 0.05 of an empty close.
    holding(robot, store, closed=0.378, after=0.062)
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "item 'cup_1-t0' slipped while lifting")
    assert robot.calls[-2:] == RETREAT


async def test_jaws_that_squeeze_a_little_further_during_the_lift_still_hold():
    manipulator, robot, store = await started()
    # The lemon of the same runs fell from 0.331 to 0.327 and stayed held.
    holding(robot, store, closed=0.331, after=0.327)
    assert await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB) == HELD


async def test_the_most_the_opening_may_fall_during_the_lift_is_a_setting():
    manipulator, robot, store = await started(hold_drop_max=0.01)
    holding(robot, store, closed=0.425, after=0.412)
    assert await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB) == Outcome(False, "item 'cup_1-t0' slipped while lifting")


async def test_no_snapshot_after_the_lift_fails_the_grab_and_retreats():
    manipulator, robot, store = await started()
    holding(robot, store)
    # The only snapshot after the lift is no newer than the one before it.
    snapshot_after_the_lift(robot, store, limb_states_message(1.0, left_gripper=0.3))
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "no limb_states snapshot after the lift")
    assert robot.calls[-2:] == RETREAT


async def test_a_retreat_that_cannot_open_adds_why_and_moves_no_further(caplog):
    manipulator, robot, store = await started()
    robot.grips.extend([gripped(1.0), gripped(0.01), grip_failed("the follower stopped reporting")])
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(
        False, "gripper 'left_gripper' closed on nothing; the retreat to the pre-grasp point failed: the follower stopped reporting"
    )
    assert robot.calls[-1] == ("grip", "left_gripper", 1.0, 0.0)
    assert "the retreat to the pre-grasp point stopped short: the follower stopped reporting" in log.records[-1].getMessage()


async def test_a_retreat_whose_climb_fails_adds_why():
    manipulator, robot, store = await started()
    holding(robot, store, closed=0.01)
    robot.moves.extend([arrived(), arrived(), move_refused("the side is busy")])
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "gripper 'left_gripper' closed on nothing; the retreat to the pre-grasp point failed: the side is busy")
    assert robot.calls[-2:] == RETREAT


@pytest.mark.parametrize("ended", [move_stopped("stopped: the operator asked"), move_halted()])
async def test_a_step_a_stop_or_a_halt_ended_retreats_from_nothing(ended):
    """The stop service ends a goal as cancelled whoever called it, and the
    backbone refuses a goal with `halted` while the stack is halted: the arm
    stays where the stop or the halt left it."""
    manipulator, robot, store = await started()
    robot.moves.extend([arrived(), ended])
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, ended.message)
    assert robot.calls[-1] == ("move", GRASP, DOWN[0])


async def test_a_cancel_during_the_retreat_raises_cancelled():
    manipulator, robot, store = await started()
    holding(robot, store, closed=0.01)
    cancel = CancelToken()
    robot.on_call = lambda call: cancel.cancel("aborted: operator", signalled=False) if call == RETREAT[0] else None
    with pytest.raises(Cancelled):
        await manipulator.grab(cup(), LEFT, 0.0, cancel, QUIET_GRAB)
    assert robot.calls[-1] == RETREAT[0]


async def test_a_step_that_fails_before_the_descent_retreats_from_nothing():
    manipulator, robot, store = await started()
    robot.grips.append(GripResult(MoveEnd.REFUSED, "a leader streams the gripper", "leader_streaming"))
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "a leader streams the gripper")
    # The jaws open first: nothing is checked after an open that failed.
    assert robot.kinds() == ["grip"]


async def test_a_snapshot_after_the_lift_is_waited_for():
    manipulator, robot, store = await started(wait_s=10.0)
    robot.grips.extend([gripped(1.0), gripped(0.3)])
    lifted = asyncio.Event()
    robot.on_call = lambda call: lifted.set() if robot.is_lift(call) else None
    grab = asyncio.create_task(manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB))
    await asyncio.wait_for(lifted.wait(), 10.0)
    # The grab is now waiting for a snapshot newer than the first one.
    store.add(limb_states_message(1.0, left_gripper=0.0))
    store.add(limb_states_message(2.0, left_gripper=0.3))
    assert await asyncio.wait_for(grab, 10.0) == HELD


async def test_the_first_orientation_whose_three_checks_plan_is_the_one_moved_in():
    manipulator, robot, store = await started()
    holding(robot, store)
    robot.checks.extend([MoveCheck(True, ""), MoveCheck(False, "goal pose not planned")])
    assert await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB) == HELD
    checks = [call for call in robot.calls if call[0] == "check"]
    assert [call[2] for call in checks] == [DOWN[0], DOWN[0], DOWN[1], DOWN[1], DOWN[1]]
    assert {call[2] for call in robot.calls if call[0] == "move"} == {DOWN[1]}


async def test_no_orientation_that_plans_fails_with_the_last_orientation_its_point_and_the_backbones_words():
    manipulator, robot, store = await started()
    robot.checks.extend([MoveCheck(False, f"refusal {i}") for i in range(len(DOWN))])
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(
        False,
        "no plan reaches item 'cup_1-t0' with gripper 'left_gripper': orientation 8 of 8, "
        "[-0.383, 0.924, 0.000, 0.000], has no plan to its pre-grasp point [0.500, 0.100, 0.770]: refusal 7",
    )
    # The jaws opened before the checks, and the grab puts them back as they
    # were.
    assert robot.kinds() == ["grip"] + ["check"] * len(DOWN) + ["grip"]


# A grab that fails after the jaws opened and before its descent puts them
# back to the opening of the latest snapshot before the grab.


async def test_a_grab_that_no_orientation_reaches_puts_the_jaws_back_as_they_were(caplog):
    manipulator, robot, store = await started(opening=0.4)
    robot.checks.extend([MoveCheck(False, "no plan")] * len(DOWN))
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome.message.endswith("has no plan to its pre-grasp point [0.500, 0.100, 0.770]: no plan")
    assert [call for call in robot.calls if call[0] == "grip"] == [("grip", "left_gripper", 1.0, 0.0), ("grip", "left_gripper", 0.4, 0.0)]
    assert robot.calls[-1] == ("grip", "left_gripper", 0.4, 0.0)
    assert log.records[-1].getMessage().endswith(f"put the jaws back to 0.40; failed: {outcome.message}")


async def test_jaws_that_do_not_go_back_add_why_to_the_failure(caplog):
    manipulator, robot, store = await started(opening=0.0)
    robot.checks.extend([MoveCheck(False, "no plan")] * len(DOWN))
    robot.grips.extend([gripped(1.0), grip_failed("the follower stopped reporting")])
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome.message.endswith(": no plan; putting the jaws back to 0.00 failed: the follower stopped reporting")
    assert "putting the jaws back to 0.00 stopped short: the follower stopped reporting" in log.records[-1].getMessage()


async def test_a_measured_opening_past_the_jaws_travel_goes_back_to_its_end():
    manipulator, robot, store = await started(opening=1.004)
    robot.checks.extend([MoveCheck(False, "no plan")] * len(DOWN))
    assert not (await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)).success
    assert robot.calls[-1] == ("grip", "left_gripper", 1.0, 0.0)


# Once the arm moved toward the item, the put back closes the jaws to their
# opening before the grab, and never opens them wider there.


async def test_a_grab_that_fails_after_the_arm_moved_closes_the_jaws_back(caplog):
    manipulator, robot, store = await started(opening=0.0)
    robot.moves.append(move_refused("the side is busy"))
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "the side is busy")
    assert robot.kinds() == ["grip", "check", "check", "check", "move", "grip"]
    assert robot.calls[-1] == ("grip", "left_gripper", 0.0, 0.0)
    assert log.records[-1].getMessage().endswith("put the jaws back to 0.00; failed: the side is busy")


async def test_a_grab_that_fails_after_the_arm_moved_leaves_jaws_narrower_than_before(caplog):
    manipulator, robot, store = await started(opening=1.0)
    robot.moves.append(move_refused("the side is busy"))
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.grab(cup(width_m=0.06), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "the side is busy")
    (opened,) = [call for call in robot.calls if call[0] == "grip"]
    assert opened[2] < 1.0 and robot.kinds()[-1] == "move"
    assert f"the jaws stay at {opened[2]:.2f}: the put back to 1.00 does not open them wider where the arm stopped" in (
        log.records[-1].getMessage()
    )


@pytest.mark.parametrize("put_back", [
    GripResult(MoveEnd.CANCELLED, "stopped: the operator asked"),
    GripResult(MoveEnd.REFUSED, HALT, "halted"),
])
async def test_a_put_back_that_a_stop_or_a_halt_ended_ends_the_grab_as_a_stop(caplog, put_back):
    manipulator, robot, store = await started(opening=0.4)
    robot.checks.extend([MoveCheck(False, "no plan")] * len(DOWN))
    robot.grips.extend([gripped(1.0), put_back])
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome.message.endswith(f": no plan; putting the jaws back to 0.40 was stopped: {put_back.message}")
    assert f"putting the jaws back to 0.40 was stopped: {put_back.message}" in log.records[-1].getMessage()


async def test_a_brain_without_a_planner_takes_no_second_path():
    """check_arm_move gives a reason and no kind: whatever its words, a
    refusal of each orientation puts the jaws back, and no close and no
    second search follow."""
    manipulator, robot, store = await started(opening=0.4)
    refusal = "start_in_collision: the start keeps openarm_left_ee_link1 0.0176 m from the map, inside the clearance 0.0400 m"
    robot.checks.extend([MoveCheck(False, refusal)] * len(DOWN))
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome.message.startswith("no plan reaches item 'cup_1-t0'") and outcome.message.endswith(refusal)
    assert robot.kinds() == ["grip"] + ["check"] * len(DOWN) + ["grip"]
    assert robot.calls[-1] == ("grip", "left_gripper", 0.4, 0.0)


async def test_a_grab_whose_grasp_point_has_no_plan_names_that_point():
    manipulator, robot, store = await started()
    robot.checks.extend([MoveCheck(True, ""), MoveCheck(False, "no line plan")] * len(DOWN))
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome.message.endswith("has no plan to its grasp point [0.500, 0.100, 0.695]: no line plan")


async def test_a_refused_pre_grasp_move_ends_the_grab_with_its_message():
    manipulator, robot, store = await started()
    robot.moves.append(move_refused("the side is busy"))
    outcome = await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "the side is busy")
    # The jaws stand open as wide as before the grab: nothing goes back.
    assert robot.kinds() == ["grip", "check", "check", "check", "move"]


async def test_a_cancel_between_two_moves_raises_cancelled_out_of_the_grab(caplog):
    manipulator, robot, store = await started()
    cancel = CancelToken()
    robot.on_call = lambda call: cancel.cancel("aborted: operator", signalled=False) if call == ("move", PRE, DOWN[0]) else None
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        with pytest.raises(Cancelled) as stopped:
            await manipulator.grab(cup(), LEFT, 0.0, cancel, QUIET_GRAB)
    assert (stopped.value.reason, stopped.value.signalled) == ("aborted: operator", False)
    assert robot.kinds()[-1] == "move" and len([k for k in robot.kinds() if k == "move"]) == 1
    assert log.records[-1].getMessage().endswith("; stopped: aborted: operator")


async def test_a_cancel_during_a_check_raises_cancelled_before_any_move():
    manipulator, robot, _ = await started()
    cancel = CancelToken()
    robot.on_call = lambda call: cancel.cancel("cancelled by the caller", signalled=True) if call[0] == "check" else None
    with pytest.raises(Cancelled):
        await manipulator.grab(cup(), LEFT, 0.0, cancel, QUIET_GRAB)
    assert robot.kinds() == ["grip", "check"]


async def test_a_grab_by_pose_is_not_lowered_and_its_orientation_is_the_only_one_tried():
    manipulator, robot, store = await started()
    point, q = (0.5, 0.1, 0.7), (0.0, 0.0, 0.0, 1.0)
    robot.checks.append(MoveCheck(False, "goal pose not planned"))
    outcome = await manipulator.grab(cup(point, q, grasp_point=True), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(
        False,
        "no plan reaches item 'cup_1-t0' with gripper 'left_gripper': orientation 1 of 1, "
        "[0.000, 0.000, 0.000, 1.000], has no plan to its pre-grasp point [0.500, 0.100, 0.625]: "
        "goal pose not planned",
    )
    # The approach of the identity orientation is +Z: the pre-grasp point
    # stands below the grasp point.
    assert robot.calls == [
        ("grip", "left_gripper", 1.0, 0.0), ("check", (0.5, 0.1, 0.7 - CLEARANCE_M), q), ("grip", "left_gripper", 1.0, 0.0),
    ]


async def test_a_grab_by_pose_without_an_orientation_tries_the_down_rolls_at_the_point_itself():
    manipulator, robot, store = await started()
    robot.checks.extend([MoveCheck(False, "no")] * len(DOWN))
    await manipulator.grab(cup((0.5, 0.1, 0.7), grasp_point=True), LEFT, 0.0, CancelToken(), QUIET_GRAB)
    checks = [call for call in robot.calls if call[0] == "check"]
    assert [call[2] for call in checks] == list(DOWN)
    for call in checks:
        assert call[1] == pytest.approx((0.5, 0.1, 0.7 + CLEARANCE_M))


async def test_a_grab_with_a_gripper_limb_states_does_not_name_fails_before_moving():
    manipulator, robot, store = await started()
    outcome = await manipulator.grab(cup(), Gripper("third_gripper", "left_arm"), 0.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "limb_states names no gripper 'third_gripper'")
    assert robot.calls == []


async def test_it_is_unavailable_until_started_and_until_a_snapshot_arrives():
    manipulator = ScriptedManipulator(CentreProposer())
    assert manipulator.why_unavailable() == NOT_STARTED
    assert await manipulator.grab(cup(), LEFT, 0.0, CancelToken(), QUIET_GRAB) == Outcome(False, NOT_STARTED)
    manipulator, robot, store = await started(opening=None)
    assert manipulator.why_unavailable() == NO_SNAPSHOT
    assert await manipulator.drop(LEFT, CancelToken(), QUIET_CARRY) == Outcome(False, NO_SNAPSHOT)
    store.add(limb_states_message(1.0, left_gripper=1.0))
    assert manipulator.why_unavailable() == ""
    assert robot.calls == []


async def test_a_drop_opens_the_gripper_where_it_is():
    manipulator, robot, _ = await started()
    assert await manipulator.drop(LEFT, CancelToken(), QUIET_CARRY) == Outcome(True)
    assert robot.calls == [("grip", "left_gripper", 1.0, 0.0)]
    robot.grips.append(grip_failed("the follower stopped reporting"))
    assert await manipulator.drop(LEFT, CancelToken(), QUIET_CARRY) == Outcome(False, "the follower stopped reporting")


async def test_a_place_with_the_jaws_closed_on_air_fails_before_any_move():
    manipulator, robot, _ = await started(opening=0.02)
    outcome = await manipulator.place(LEFT, Pose((0.6, 0.0, 0.75), (0.0, 1.0, 0.0, 0.0)), CancelToken(), QUIET_CARRY)
    assert outcome == Outcome(False, "gripper 'left_gripper' holds nothing now: its jaws stand at 0.02, closed on air; drop to let it go")
    assert robot.calls == []


async def test_a_place_checks_its_orientation_alone_lowers_to_the_pose_opens_there_climbs_back_and_reports_where_it_settled():
    manipulator, robot, _ = await started()
    q, point = (0.0, 1.0, 0.0, 0.0), (0.6, 0.0, 0.75)
    above = (0.6, 0.0, 0.75 + (CLEARANCE_M + HELD_ITEM_DEPTH_M))
    # The line down ends at the pose, and the jaws open where it settled.
    robot.moves.extend([arrived(), arrived((0.6, 0.0, 0.752), q)])
    outcome = await manipulator.place(LEFT, Pose(point, q), CancelToken(), QUIET_CARRY)
    assert outcome == Outcome(True, "", (0.6, 0.0, 0.752))
    assert robot.calls == [
        ("check", above, q), ("check", point, q),
        ("move", above, q), ("move", point, q),
        ("grip", "left_gripper", 1.0, 0.0),
        ("move", above, q),
    ]


# A place lowers the item from the pre-place point (0.90 m: the clearance
# and the held item's depth above the place point, 0.75 m) to the place
# point, and the line down stops on contact.

PLACE_Q = (0.0, 1.0, 0.0, 0.0)
PLACE_POINT = (0.6, 0.0, 0.75)
PLACE_ABOVE = (0.6, 0.0, 0.75 + (CLEARANCE_M + HELD_ITEM_DEPTH_M))
SHORT = "still 32.1 mm / 0.05 rad from the target, 2.0 s after the planned end"


async def test_the_line_down_of_a_place_stops_on_contact_and_runs_at_its_speed_and_no_other_move_does():
    manipulator, robot, _ = await started()
    assert (await manipulator.place(LEFT, Pose(PLACE_POINT, PLACE_Q), CancelToken(), QUIET_CARRY)).success
    # The transit and the climb name the bars of every arm move; the line
    # down, 15 cm at 5 cm/s, takes 3 s and stops on a contact of 2 cm.
    assert [bars for kind, bars in robot.bars if kind == "move"] == [MOVE_BARS, line_down_bars(3.0), MOVE_BARS]


async def test_the_contact_gap_and_the_speed_of_the_line_down_are_settings():
    manipulator, robot, _ = await started(line_down_contact_gap_m=0.01, line_down_speed_m_s=0.1)
    assert (await manipulator.place(LEFT, Pose(PLACE_POINT, PLACE_Q), CancelToken(), QUIET_CARRY)).success
    assert [bars for kind, bars in robot.bars if kind == "move"][1] == line_down_bars(1.5, 0.01)


@pytest.mark.parametrize("stopped_at", [
    # On the line down, 8.2 cm above the place point: the item rests on
    # what is under it.
    (0.6, 0.0, 0.832),
    # At the pre-place point itself: a tall item meets the floor of a bowl.
    PLACE_ABOVE,
    # 4 cm aside: the item slid off the round top of an item in the bowl.
    (0.6, 0.04, 0.82),
])
async def test_a_place_whose_line_down_ends_on_contact_releases_where_the_arm_stopped_and_climbs_back(caplog, stopped_at):
    manipulator, robot, _ = await started()
    robot.moves.extend([arrived(), touched(stopped_at, PLACE_Q)])
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.place(LEFT, Pose(PLACE_POINT, PLACE_Q), CancelToken(), QUIET_CARRY)
    assert outcome == Outcome(True, "", stopped_at)
    assert robot.calls[-3:] == [("move", PLACE_POINT, PLACE_Q), ("grip", "left_gripper", 1.0, 0.0), ("move", PLACE_ABOVE, PLACE_Q)]
    offset = "[" + ", ".join(f"{100 * (a - b):+.1f}" for a, b in zip(stopped_at, PLACE_POINT)) + "] cm"
    # The place logs the orientation that planned, then the contact.
    assert [record.getMessage() for record in log.records] == [
        "place with gripper 'left_gripper': orientation 1 of 1 planned, [0.000, 1.000, 0.000, 0.000] (2 checks, 0 ms)",
        f"place with gripper 'left_gripper' ended its line down on contact {offset} from the place point: it releases there",
    ]


@pytest.mark.parametrize("descent, message", [
    (move_failed(SHORT, "timeout"), SHORT),
    (move_stopped("stopped: the operator asked"), "stopped: the operator asked"),
    (move_failed("the follower stopped reporting"), "the follower stopped reporting"),
    (move_refused("the side is busy"), "the side is busy"),
])
async def test_a_place_whose_line_down_does_not_complete_fails_and_still_holds_the_item(descent, message):
    manipulator, robot, _ = await started()
    robot.moves.extend([arrived(), descent])
    outcome = await manipulator.place(LEFT, Pose(PLACE_POINT, PLACE_Q), CancelToken(), QUIET_CARRY)
    assert outcome == Outcome(False, message)
    assert robot.calls[-1] == ("move", PLACE_POINT, PLACE_Q) and "grip" not in robot.kinds()


async def test_a_place_whose_high_pre_place_point_has_no_plan_stands_at_the_clearance_alone(caplog):
    manipulator, robot, _ = await started()
    robot.checks.append(MoveCheck(False, "no line plan fits the limits", 0.0))
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.place(LEFT, Pose(PLACE_POINT, PLACE_Q), CancelToken(), QUIET_CARRY)
    low = (0.6, 0.0, 0.75 + CLEARANCE_M)
    assert outcome == Outcome(True, "", PLACE_POINT)
    assert robot.calls == [
        ("check", PLACE_ABOVE, PLACE_Q), ("check", low, PLACE_Q), ("check", PLACE_POINT, PLACE_Q),
        ("move", low, PLACE_Q), ("move", PLACE_POINT, PLACE_Q), ("grip", "left_gripper", 1.0, 0.0), ("move", low, PLACE_Q),
    ]
    assert [record.getMessage() for record in log.records] == [
        "place with gripper 'left_gripper': no plan 15.0 cm above the pose: the pre-place point stands 7.5 cm above it; "
        "orientation 1 of 1 planned, [0.000, 1.000, 0.000, 0.000] (3 checks, 0 ms)"
    ]


async def test_a_place_whose_climb_fails_still_places_and_says_so_in_the_log(caplog):
    manipulator, robot, _ = await started()
    q, point = (0.0, 1.0, 0.0, 0.0), (0.6, 0.0, 0.75)
    robot.moves.extend([arrived(), arrived(), move_refused("the side is busy")])
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        outcome = await manipulator.place(LEFT, Pose(point, q), CancelToken(), QUIET_CARRY)
    assert outcome == Outcome(True, "", None)
    assert [record.getMessage() for record in log.records] == [
        "place with gripper 'left_gripper': orientation 1 of 1 planned, [0.000, 1.000, 0.000, 0.000] (2 checks, 0 ms)",
        "place with gripper 'left_gripper' released the item, but the climb back to the pre-place point failed: the side is busy",
    ]


async def test_a_place_without_an_orientation_tries_the_down_rolls():
    # Each roll's high pre-place point, then each roll's low one.
    manipulator, robot, _ = await started()
    robot.checks.extend([MoveCheck(False, "no plan")] * (2 * len(DOWN)))
    outcome = await manipulator.place(LEFT, Pose((0.6, 0.0, 0.75)), CancelToken(), QUIET_CARRY)
    assert outcome == Outcome(
        False,
        "no plan reaches the pose [0.600, 0.000, 0.750] with gripper 'left_gripper': orientation 8 of 8, "
        "[-0.383, 0.924, 0.000, 0.000], has no plan to its pre-place point [0.600, 0.000, 0.825]: no plan",
    )
    assert [call[2] for call in robot.calls] == list(DOWN) + list(DOWN)
    assert {round(call[1][2], 6) for call in robot.calls} == {0.9, 0.825}
    zero = await manipulator.place(LEFT, Pose((0.6, 0.0, 0.75), (0.0, 0.0, 0.0, 0.0)), CancelToken(), QUIET_CARRY)
    assert zero == Outcome(
        False,
        "the orientation [0, 0, 0, 0] has a squared norm of 0, 0.01 or more from 1: send a unit quaternion "
        "[x, y, z, w], such as [0, 0, 0, 1]",
    )


# Properties over any pattern of backbone answers: every check, move and
# grip answer drawn, a move or grip that does not complete ended by a stop
# or failed with a kind, a snapshot published or not after each move, and a
# cancel at any call or none.

HOLD = 0.05
DROP = 0.05


def mostly(one_in: int):
    """True but one time in `one_in`, so a drawn sequence often runs to its
    end and every way it ends is drawn."""
    return st.integers(min_value=1, max_value=one_in).map(lambda n: n != 1)


checks = st.builds(MoveCheck, mostly(8), st.sampled_from(["", "no plan"]), st.just(1.0))
# How a failed move or grip fails: the kinds the backbone gives.
move_kinds = st.sampled_from(["timeout", "attempt_failed", "unreachable", "leader_streaming"])
# Openings at the hold opening and around it, and anywhere.
openings = st.one_of(st.sampled_from([0.0, HOLD - 1e-9, HOLD, 0.3, 1.0]), st.floats(min_value=0.0, max_value=1.0))
# A snapshot after a move, captured before the latest one, with it, or after.
snapshots = st.one_of(st.none(), st.tuples(st.sampled_from([0.5, 1.0, 2.0, 3.0]), openings))
# How a move or a grip that does not complete ends, each end as often as
# the others: a stop cancels it, a halt of the stack has the backbone refuse
# it with `halted`, or it fails with a kind.
unfinished_ends = st.sampled_from(["cancelled", "halted", "failed"])
cancels = mostly(25).map(lambda go_on: not go_on)


def drawn_move(data, call: tuple) -> MoveResult:
    """The answer of the arm move `call`: completed but one time in 12, and
    otherwise ended as `unfinished_ends` draws."""
    if data.draw(mostly(12), label="completed"):
        return arrived(call[1], call[2])
    end = data.draw(unfinished_ends, label="end")
    if end == "cancelled":
        return MoveResult(MoveEnd.CANCELLED, "stopped", "", call[1], call[2])
    if end == "halted":
        return move_halted()
    return move_failed("failed", data.draw(move_kinds))


def drawn_grip(data) -> GripResult:
    """The answer of a gripper move: completed but one time in 12, and
    otherwise ended as `unfinished_ends` draws."""
    if data.draw(mostly(12), label="completed"):
        # A completed move_gripper result always carries its opening.
        return gripped(data.draw(openings))
    end = data.draw(unfinished_ends, label="end")
    if end == "cancelled":
        return GripResult(MoveEnd.CANCELLED, "stopped", "", False, data.draw(openings))
    if end == "halted":
        return GripResult(MoveEnd.REFUSED, HALT, "halted")
    return grip_failed("failed", data.draw(move_kinds))


def answering_drawn(robot: FakeRobot, store: LimbStateStore, data, cancel: CancelToken, record: dict) -> None:
    """Every answer of `robot` drawn from `data`, a snapshot drawn after
    each move, and a cancel drawn at each call; `record` keeps what a
    property reads afterwards, `answers` each answer in call order."""
    record["answers"] = []

    def on_call(call: tuple) -> None:
        kind = call[0]
        if kind == "check":
            robot.checks.append(data.draw(checks))
        elif kind == "move":
            robot.moves.append(drawn_move(data, call))
            record["latest_before_last_move"] = store.latest.timestamp
            snapshot = data.draw(snapshots)
            if snapshot is not None:
                message = limb_states_message(snapshot[0], left_gripper=snapshot[1])
                asyncio.get_running_loop().call_soon(store.add, message)
            record["after_last_move"] = snapshot
        else:
            grip = drawn_grip(data)
            robot.grips.append(grip)
            record["last_grip"] = grip
        queued = {"check": robot.checks, "move": robot.moves, "grip": robot.grips}[kind]
        record["answers"].append(queued[-1])
        if not cancel.cancelled and data.draw(cancels, label="cancel here"):
            cancel.cancel("aborted: drawn", signalled=False)

    robot.on_call = on_call


@settings(max_examples=400)
@given(st.data())
def test_a_grab_returns_an_outcome_or_raises_cancelled_holds_only_when_both_openings_pass_and_retreats(data):
    async def scenario():
        manipulator, robot, store = await started(hold_opening_min=HOLD, hold_drop_max=DROP)
        cancel, record = CancelToken(), {}
        answering_drawn(robot, store, data, cancel, record)
        try:
            outcome = await manipulator.grab(cup(), LEFT, 5.0, cancel, QUIET_GRAB)
        except Cancelled:
            event("cancelled")
            assert cancel.cancelled
            return
        assert not cancel.cancelled
        assert isinstance(outcome, Outcome)
        if not outcome.success:
            assert outcome.message
            event(f"failed: {outcome.message}")
            assert_a_failed_grab_retreats_only_once_down_and_unstopped(robot, record["answers"], outcome)
            return
        event("held")
        # A hold: the whole sequence ran, the open before the checks, the
        # close stopped at or above the hold opening, and so did the opening
        # after the lift, no more than the drop below the close's.
        assert robot.kinds()[0] == "grip" and robot.kinds()[-4:] == ["move", "move", "grip", "move"]
        closed = record["last_grip"].final_opening
        assert robot.calls[-2][2] == 0.0 and closed >= HOLD
        stamp, after = record["after_last_move"]
        assert stamp > record["latest_before_last_move"] and after >= HOLD and closed - after <= DROP

    asyncio.run(scenario())


def ended_by_a_stop(answer) -> bool:
    """Whether a stop ended the arm or gripper move that gave `answer`: a
    cancel, or the backbone's refusal with `halted` while the stack is
    halted. No other end stops a move."""
    return answer.end is MoveEnd.CANCELLED or (answer.end is MoveEnd.REFUSED and answer.failure_kind == "halted")


def assert_a_failed_grab_retreats_only_once_down_and_unstopped(robot: FakeRobot, answers: list, outcome: Outcome) -> None:
    """A failed grab: an answer that a stop or a halt ended
    (`ended_by_a_stop`) is the last call, and the only such answer. Else, an
    open of the jaws that failed is the only call; one that failed after the
    open and before the descent was sent ends with the jaws put back to the
    opening of the first snapshot, 1, and the outcome says why a put back
    stopped short; one that failed once the descent was sent ends with the
    retreat, the gripper opened and the arm sent back to the pre-grasp
    point, and the outcome says why a retreat stopped short."""
    calls = robot.calls
    stopped_at = [index for index, answer in enumerate(answers) if not isinstance(answer, MoveCheck) and ended_by_a_stop(answer)]
    if stopped_at:
        event("a stop or a halt ended a step")
        assert stopped_at == [len(answers) - 1]
        return
    moves = [index for index, call in enumerate(calls) if call[0] == "move"]
    if len(moves) < 2:
        assert_a_failure_before_the_descent_puts_the_jaws_back(robot, answers, outcome)
        return
    opened = max(index for index, call in enumerate(calls) if call[0] == "grip" and call[2] == 1.0)
    assert opened > moves[1]
    retreat = calls[opened:]
    pre = calls[moves[0]]
    assert retreat in ([calls[opened]], [calls[opened], pre])
    stopped_short = len(retreat) == 1 or not answers[-1].completed
    event("the retreat stopped short" if stopped_short else "retreated")
    assert ("the retreat to the pre-grasp point failed" in outcome.message) == stopped_short


def assert_a_failure_before_the_descent_puts_the_jaws_back(robot: FakeRobot, answers: list, outcome: Outcome) -> None:
    """A failed grab whose descent was not sent and that no stop ended: the
    open, then, when it went through, the jaws put back as the last call
    when the arm did not move. Once the arm moved, the jaws stand at an
    opening of 1 or less, never wider than the 1 of the first snapshot, so
    they stay."""
    grips = [call for call in robot.calls if call[0] == "grip"]
    if not answers[0].completed:
        event("the open failed")
        assert robot.calls == grips == [("grip", "left_gripper", 1.0, 0.0)]
        return
    if "move" in robot.kinds():
        event("the jaws stay where the arm moved")
        assert grips == [("grip", "left_gripper", 1.0, 0.0)]
        assert "putting the jaws back" not in outcome.message
        return
    assert len(grips) == 2 and robot.calls[-1] == ("grip", "left_gripper", 1.0, 0.0)
    put_back_short = not answers[-1].completed
    event("putting the jaws back stopped short" if put_back_short else "put the jaws back")
    assert ("putting the jaws back to 1.00 failed" in outcome.message) == put_back_short


@given(st.data())
def test_a_drop_and_a_place_return_an_outcome_or_raise_cancelled(data):
    async def scenario():
        manipulator, robot, store = await started()
        cancel = CancelToken()
        answering_drawn(robot, store, data, cancel, {})
        orientation = data.draw(st.one_of(st.none(), st.sampled_from(DOWN)))
        try:
            dropped = await manipulator.drop(LEFT, cancel, QUIET_CARRY)
            placed = await manipulator.place(LEFT, Pose((0.6, 0.0, 0.75), orientation), cancel, QUIET_CARRY)
        except Cancelled:
            assert cancel.cancelled
            return
        assert isinstance(dropped, Outcome) and isinstance(placed, Outcome)

    asyncio.run(scenario())


@settings(max_examples=200)
@given(st.data())
def test_a_place_opens_the_jaws_once_its_line_down_completed_and_never_after_one_that_did_not(data):
    async def scenario():
        manipulator, robot, store = await started()
        cancel, record = CancelToken(), {}
        answering_drawn(robot, store, data, cancel, record)
        orientation = data.draw(st.one_of(st.none(), st.sampled_from(DOWN)))
        try:
            outcome = await manipulator.place(LEFT, Pose((0.6, 0.0, 0.75), orientation), cancel, QUIET_CARRY)
        except Cancelled:
            assert cancel.cancelled
            return
        line_downs = [index for index, (kind, bars) in enumerate(robot.bars) if kind == "move" and bars["contact_gap_m"] > 0]
        grips = [index for index, call in enumerate(robot.calls) if call[0] == "grip"]
        assert len(line_downs) <= 1 and len(grips) <= 1
        landed = bool(line_downs) and record["answers"][line_downs[0]].completed
        event("the line down completed" if landed else "no line down completed")
        # The jaws open right after a line down that completed, and only then.
        assert grips == ([line_downs[0] + 1] if landed else [])
        assert outcome.success == (landed and record["answers"][grips[0]].completed)

    asyncio.run(scenario())


def test_a_line_down_takes_its_length_divided_by_its_speed():
    # 2 cm of gap, so no arm stands between a settle and a contact; 5 cm/s.
    assert (LINE_DOWN_CONTACT_GAP_M, LINE_DOWN_SPEED_M_S) == (0.02, 0.05)
    assert line_down_duration_s((0.6, 0.0, 0.9), (0.6, 0.0, 0.75), LINE_DOWN_SPEED_M_S) == pytest.approx(3.0)
    assert line_down_duration_s((0.5, 0.1, 0.77), (0.5, 0.1, 0.695), 0.025) == pytest.approx(3.0)
    assert line_down_duration_s((0.6, 0.0, 0.75), (0.6, 0.0, 0.75), LINE_DOWN_SPEED_M_S) == 0.0


@pytest.mark.parametrize("setting", ["line_down_contact_gap_m", "line_down_speed_m_s"])
@pytest.mark.parametrize("value", [0.0, -0.01, float("nan")])
def test_the_contact_gap_and_the_speed_of_a_line_down_are_above_0(setting, value):
    with pytest.raises(ValueError, match=f"{setting} must be above 0"):
        ScriptedManipulator(CentreProposer(), **{setting: value})
