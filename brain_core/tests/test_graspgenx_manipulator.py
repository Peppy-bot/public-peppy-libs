"""The GraspGenX manipulator on the fake robot: the grab straight to the
first kept grasp the arm reaches, the close and the lift, the fall back to
the scripted grab before the arm moves, and each way it fails with its
cause."""

import asyncio
import threading
from dataclasses import replace

import numpy as np
import pytest
from conftest import QUIET_GRAB, Reports, records_of
from fake_peppygen import limb_states_message
from test_planned_transit import AT_PRE, GRIPPER_LINKS, LEFT, NOT_CLEAR_AT_PRE, STARTS_IN_COLLISION, FakePlannerRobot, no_plan, reached
from test_scripted import FakeClock, FakeRobot, arrived, gripped, holding, line_down_bars, move_failed
from control_core_py.geometry import quaternion_of, rotate

from brain_core.limb_state import LimbStateStore
from brain_core.manipulators.graspgenx import GraspGenXManipulator
from brain_core.manipulators.graspgenx.client import MIN_POINTS, GraspGenXError, GraspGenXNoReply, GraspReply
from brain_core.manipulators.graspgenx.manipulator import ENTRY_M, approach_up
from brain_core.manipulators.scripted.centre_proposer import CentreProposer
from brain_core.manipulators.scripted.manipulator import LIFT_M, ScriptedManipulator
from brain_core.ports import Cancelled, CancelToken, Item, ItemShape, Outcome, Senses
from brain_core.robot import ArmDescriptions, CartesianPath, JointPlan, MoveCheck, MoveEnd
from brain_core.stages import GrabReports, Stage

# Three points, each 34 times: the server takes no fewer than 100.
POINTS = np.repeat(np.array([[0.40, 0.10, 0.44], [0.41, 0.10, 0.45], [0.40, 0.11, 0.46]], dtype=np.float32), 34, axis=0)
DOWN_ROTATION = np.diag([-1.0, 1.0, -1.0])  # tcp +Z down, +Y along the robot's +Y
DOWN_Q = tuple(float(v) for v in quaternion_of(tuple(tuple(row) for row in DOWN_ROTATION)))
FIRST = (0.40, 0.10, 0.45)
SECOND = (0.41, 0.09, 0.46)
# A grasp from the side high enough on the item that the open gripper stays
# above the surface under it (the lowest of POINTS, 0.44).
HIGH_SIDE = (0.41, 0.09, 0.52)
SIDE_ROTATION = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]) @ DOWN_ROTATION  # approach along the robot's -x


def quaternion(rotation) -> tuple:
    return tuple(float(v) for v in quaternion_of(tuple(tuple(float(x) for x in row) for row in rotation)))


def graspgenx_grasp(tcp_point, rotation=DOWN_ROTATION) -> tuple:
    """The grasp of the service whose tcp stands at `tcp_point` in
    `rotation`: its position and its quaternion [x, y, z, w]."""
    return tuple(tcp_point), quaternion(rotation)


def lifted(point):
    return (point[0], point[1], point[2] + LIFT_M)


def entry(point):
    """The entry point of a grasp from straight above: 6 cm over it."""
    return (point[0], point[1], point[2] + 0.06)


def close(a, b) -> bool:
    return bool(np.allclose(a, b, atol=1e-9))


def same_rotation(q, other) -> bool:
    """Two unit quaternions of one rotation: equal or opposite."""
    return close(q, other) or close(q, tuple(-v for v in other))


class FakeServer:
    """Answers each call with `reply`, or raises `error`; keeps the points
    of each call."""

    def __init__(self, reply=None, error=None) -> None:
        self.reply, self.error = reply, error
        self.points = []

    def __call__(self, points):
        self.points.append(points)
        if self.error is not None:
            raise self.error
        return self.reply


class SilentServer(FakeServer):
    """Sets `called` at each call and holds it until `released` is set."""

    def __init__(self, reply) -> None:
        super().__init__(reply)
        self.called, self.released = threading.Event(), threading.Event()

    def __call__(self, points):
        self.called.set()
        self.released.wait()
        return super().__call__(points)


def a_reply(*grasps, scores=None) -> GraspReply:
    scores = scores if scores is not None else [0.9 - 0.05 * i for i in range(len(grasps))]
    positions = np.array([position for position, _ in grasps], dtype=np.float64).reshape(-1, 3)
    orientations = np.array([orientation for _, orientation in grasps], dtype=np.float64).reshape(-1, 4)
    return GraspReply(positions, orientations, np.asarray(scores, dtype=np.float64), 7.0)


def lime(points=POINTS) -> Item:
    return Item("lime_1-t0", "lime", (0.40, 0.10, 0.47), None, 0.9, 1, points=points)


async def started(server, robot=None):
    robot = robot if robot is not None else FakePlannerRobot()
    store = LimbStateStore()
    robot.limb_states = store
    store.add(limb_states_message(1.0, left_gripper=0.4))
    manipulator = GraspGenXManipulator(infer=server, clock=FakeClock())
    await manipulator.start(Senses(robot, store, None, None, None))
    return manipulator, robot, store


async def scripted_reference(robot):
    """The plain scripted grab of `lime()` on `robot`, a fresh fake robot set
    as the one of the test: its outcome and its calls."""
    store = LimbStateStore()
    robot.limb_states = store
    store.add(limb_states_message(1.0, left_gripper=0.4))
    scripted = ScriptedManipulator(CentreProposer(), clock=FakeClock())
    await scripted.start(Senses(robot, store, None, None, None))
    return await scripted.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB), robot.calls


FELL_BACK = "GraspGenX grab of item 'lime_1-t0' falls back to the scripted grab: GraspGenX failed before the arm moved: "


def grab_lines(log) -> list[str]:
    """The log lines of the grab."""
    return [record.getMessage() for record in log.records]


def holds_after_the_lift(robot, store, closed: float = 0.3, after: float = 0.3, lift_move: int = 2) -> None:
    """The close stops at `closed`; the snapshot after the arm move number
    `lift_move`, the lift of a GraspGenX grab (with the planner the move in
    is the first), reads `after`."""
    robot.grips.extend([gripped(1.0), gripped(closed)])

    def on_call(call):
        if call[0] == "move" and robot.kinds().count("move") == lift_move:
            asyncio.get_running_loop().call_soon(store.add, limb_states_message(2.0, left_gripper=after))

    robot.on_call = on_call


def test_a_base_address_it_cannot_take_refuses_the_manipulator_when_it_is_built(monkeypatch):
    monkeypatch.setenv("GRASP_SERVICE_API_BASE", "localhost:8600")
    with pytest.raises(ValueError, match="^GRASP_SERVICE_API_BASE must be an http:// or https:// address with a host"):
        GraspGenXManipulator()


async def test_a_grab_plans_to_the_entry_of_the_best_grasp_moves_in_closes_and_lifts(caplog):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    [points] = server.points
    np.testing.assert_array_equal(points, POINTS)
    kinds = [call[0] for call in robot.calls]
    assert kinds == ["grip", "describe", "add", "allow", "plan", "line", "run", "move", "grip", "move"]
    assert robot.calls[0] == ("grip", "left_gripper", 1.0, 0.0)
    assert robot.calls[3] == ("allow", "brain/lime_1-t0", GRIPPER_LINKS)
    _, plan_point, plan_q = robot.calls[4]
    # The plan ends 6 cm back along the approach, above the grasp.
    assert close(plan_point, entry(FIRST)) and same_rotation(plan_q, DOWN_Q)
    _, line_points, _, avoid, start = robot.calls[5]
    assert close(line_points, (FIRST, lifted(FIRST))) and avoid is False and start == AT_PRE
    assert close(robot.calls[7][1], FIRST)
    assert robot.calls[8] == ("grip", "left_gripper", 0.0, 12.0)
    assert close(robot.calls[9][1], lifted(FIRST))
    messages = grab_lines(log)
    assert messages[0].startswith("GraspGenX for item 'lime_1-t0': 102 points sent, 2 grasps back in 7 ms, 2 of score 0.70")
    assert messages[1].startswith("GraspGenX grasp 1 of 2 for item 'lime_1-t0' (robot frame, tcp): score 0.900, position [0.400, 0.100, 0.450]")


async def test_the_move_in_runs_as_slowly_as_a_line_down_and_stops_on_contact():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store)
    assert (await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)).success
    [move_in, lift] = [bars for kind, bars in robot.bars if kind == "move"]
    assert move_in == line_down_bars(ENTRY_M / manipulator.line_down_speed_m_s)
    assert lift["contact_gap_m"] == 0.0


async def test_a_cancel_while_the_server_works_ends_the_grab_at_once_before_any_move():
    server = SilentServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    cancel = CancelToken()
    grab = asyncio.ensure_future(manipulator.grab(lime(), LEFT, 12.0, cancel, QUIET_GRAB))
    await asyncio.get_running_loop().run_in_executor(None, server.called.wait)
    cancel.cancel("aborted: operator", signalled=False)
    try:
        with pytest.raises(Cancelled):
            await grab
    finally:
        server.released.set()
    assert robot.calls == []


async def test_a_grab_reports_that_the_hand_moves_near_the_item_and_in_not_above_and_down():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store)
    reports = Reports()
    await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), GrabReports(reports, "lime"))
    assert [(report.stage, report.activity) for report in reports.reports] == [
        (Stage.PLAN, "The robot opens its hand for the lime and finds a way to reach it"),
        (Stage.MOVE_ABOVE, "The robot moves its hand near the lime"),
        (Stage.GRASP, "The robot moves its hand in, closes it on the lime and lifts it"),
    ]


async def test_a_grasp_with_no_plan_gives_way_to_its_half_turn_then_to_the_next():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server)
    robot.plans.extend([no_plan("no_path", "no path joined the goal in 0.5 s")] * 2)
    holds_after_the_lift(robot, store)
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    plans = [call for call in robot.calls if call[0] == "plan"]
    assert [close(call[1], entry(point)) for call, point in zip(plans, (FIRST, FIRST, SECOND))] == [True, True, True]
    # The half turn about the approach: the jaws close along the robot's x.
    turned_q = tuple(float(v) for v in quaternion_of(tuple(tuple(row) for row in DOWN_ROTATION @ np.diag([-1.0, -1.0, 1.0]))))
    assert same_rotation(plans[0][2], DOWN_Q) and same_rotation(plans[1][2], turned_q) and not same_rotation(turned_q, DOWN_Q)
    assert close([call for call in robot.calls if call[0] == "move"][0][1], SECOND)


async def test_its_half_turn_is_tried_when_a_grasp_has_no_plan():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    robot.plans.append(no_plan("unreachable", "inverse kinematics found no configuration"))
    holds_after_the_lift(robot, store)
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    assert robot.kinds().count("plan") == 2


async def test_grasps_below_the_score_or_from_below_are_not_tried(caplog):
    from_below = graspgenx_grasp(SECOND, rotation=np.diag([1.0, -1.0, -1.0]) @ DOWN_ROTATION)
    server = FakeServer(a_reply(graspgenx_grasp((0.5, 0.0, 0.4)), from_below, graspgenx_grasp(FIRST), scores=[0.6, 0.99, 0.8]))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    [plan] = [call for call in robot.calls if call[0] == "plan"]
    assert close(plan[1], entry(FIRST))
    assert "1 of score 0.70 or more not from below, 1 kept" in grab_lines(log)[0]


async def test_the_highest_score_is_tried_first_whatever_the_direction_of_its_approach():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(HIGH_SIDE, rotation=SIDE_ROTATION), scores=[0.75, 0.95]))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store)
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    [plan] = [call for call in robot.calls if call[0] == "plan"]
    # The entry point stands 6 cm back along the horizontal approach.
    assert close(plan[1], (HIGH_SIDE[0] + 0.06, HIGH_SIDE[1], HIGH_SIDE[2]))
    assert close([call for call in robot.calls if call[0] == "move"][0][1], HIGH_SIDE)


async def test_a_grasp_whose_open_gripper_reaches_under_the_surface_is_refused_before_any_plan(caplog):
    server = FakeServer(a_reply(graspgenx_grasp(SECOND, rotation=SIDE_ROTATION), graspgenx_grasp(FIRST), scores=[0.95, 0.75]))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    [plan] = [call for call in robot.calls if call[0] == "plan"]
    assert close(plan[1], entry(FIRST))
    tests = [record.getMessage() for record in log.records if "reach test" in record.getMessage()]
    assert len(tests) == 3
    assert all("no plan: the open gripper stands -" in line and "cm from the surface under the item" in line for line in tests[:2])
    assert tests[2].startswith("GraspGenX reach test of grasp 2 of 2 for item 'lime_1-t0': reached")


async def test_the_surface_is_the_lowest_depth_point_even_when_the_shape_bottom_stands_lower():
    # The side grasp at SECOND reaches under the lowest point, 0.44; a shape
    # whose bottom the look put at 0.30 does not let it through.
    server = FakeServer(a_reply(graspgenx_grasp(SECOND, rotation=SIDE_ROTATION), graspgenx_grasp(FIRST), scores=[0.95, 0.75]))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store)
    item = replace(lime(), shape=ItemShape((0.40, 0.10, 0.38), (0.05, 0.05, 0.16), 0.0))
    outcome = await manipulator.grab(item, LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    [plan] = [call for call in robot.calls if call[0] == "plan"]
    assert close(plan[1], entry(FIRST))


async def test_a_start_refused_with_the_jaws_open_closes_them_plans_again_and_opens_them_at_the_entry():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server)
    robot.plans.append(no_plan("start_in_collision", STARTS_IN_COLLISION))
    robot.grips.extend([gripped(1.0), gripped(0.0), gripped(1.0), gripped(0.3)])

    def lift_is_second_move(call):
        if call[0] == "move" and robot.kinds().count("move") == 2:
            asyncio.get_running_loop().call_soon(store.add, limb_states_message(2.0, left_gripper=0.3))

    robot.on_call = lift_is_second_move
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    assert robot.kinds() == ["grip", "describe", "add", "allow", "plan", "grip", "plan", "line", "run", "grip", "line", "move", "grip", "move"]
    assert robot.calls[5] == ("grip", "left_gripper", 0.0, 0.0)
    # Both plans go to the entry of the best grasp: the start is the same for each pose.
    assert close(robot.calls[4][1], entry(FIRST)) and close(robot.calls[6][1], entry(FIRST))
    assert robot.calls[9] == ("grip", "left_gripper", 1.0, 0.0)
    _, clear_points, _, avoid, _ = robot.calls[10]
    assert close(clear_points, (entry(FIRST),)) and avoid is True


async def test_a_start_refused_with_the_jaws_open_and_closed_puts_the_jaws_back_and_falls_back(caplog):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server)
    robot.plans.extend([no_plan("start_in_collision", STARTS_IN_COLLISION)] * 2)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    reference, scripted_calls = await scripted_reference(FakePlannerRobot())
    assert not outcome.success
    cause = "with the jaws open and with the jaws closed, the planner refuses the start where the arm stands ("
    assert outcome.message.startswith(f"the scripted grab failed: {reference.message} (GraspGenX failed before the arm moved: {cause}")
    assert outcome.message.endswith(f"): start_in_collision: {STARTS_IN_COLLISION})")
    # The GraspGenX part puts the jaws back to 0.4, then the scripted grab runs.
    graspgenx = ["grip", "describe", "add", "allow", "plan", "grip", "plan", "remove", "grip"]
    assert robot.kinds() == graspgenx + [call[0] for call in scripted_calls]
    assert robot.calls[len(graspgenx) - 1] == ("grip", "left_gripper", 0.4, 0.0)
    assert any(line.startswith(FELL_BACK + cause) for line in grab_lines(log))


@pytest.mark.parametrize("answer, words", [
    (CartesianPath(MoveEnd.FAILED, NOT_CLEAR_AT_PRE, "start_in_collision"), "the planner does not find the arm clear"),
    (CartesianPath(MoveEnd.LOST, "plan_cartesian_path gave no result: TimeoutError()"), "the planner cannot tell whether the arm is clear"),
])
async def test_the_second_path_fails_at_the_entry_when_the_planner_does_not_find_the_open_jaws_clear(answer, words):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    robot.plans.append(no_plan("start_in_collision", STARTS_IN_COLLISION))
    robot.lines.extend([reached(), answer])
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert not outcome.success
    assert outcome.message.startswith(f"{words} at the entry point ")
    assert outcome.message.endswith(f"with the jaws of gripper 'left_gripper' open: {answer.words}")
    assert robot.kinds()[-5:] == ["run", "grip", "line", "remove", "grip"]
    # The jaws close back to 0.4 where the arm stopped, never wider.
    assert robot.calls[-1] == ("grip", "left_gripper", 0.4, 0.0)


async def test_a_move_in_that_fails_opens_the_jaws_goes_back_to_the_entry_point_and_does_not_fall_back():
    server = FakeServer(a_reply(graspgenx_grasp(HIGH_SIDE, rotation=SIDE_ROTATION)))
    manipulator, robot, store = await started(server)
    robot.moves.append(move_failed("the arm did not settle in 2.0 s", "settle_timeout"))
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "the arm did not settle in 2.0 s")
    assert robot.kinds()[-4:] == ["move", "remove", "grip", "move"]
    assert robot.calls[-2] == ("grip", "left_gripper", 1.0, 0.0)
    assert close(robot.calls[-1][1], (HIGH_SIDE[0] + 0.06, HIGH_SIDE[1], HIGH_SIDE[2]))


async def test_a_lift_move_that_fails_opens_the_jaws_and_goes_back_to_the_entry_point():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    robot.grips.extend([gripped(1.0), gripped(0.3)])
    robot.moves.extend([arrived(FIRST, DOWN_Q), move_failed("no plan reaches the lifted point", "unreachable")])
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "no plan reaches the lifted point")
    assert robot.kinds()[-4:] == ["move", "remove", "grip", "move"]
    assert close(robot.calls[-1][1], entry(FIRST))


async def test_a_close_on_nothing_opens_goes_back_to_the_entry_point_and_removes_the_object():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    robot.grips.extend([gripped(1.0), gripped(0.01)])
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert not outcome.success and "closed on nothing" in outcome.message
    assert [call[0] for call in robot.calls][-4:] == ["grip", "remove", "grip", "move"]
    assert robot.calls[-2] == ("grip", "left_gripper", 1.0, 0.0)
    assert close(robot.calls[-1][1], entry(FIRST))


async def test_a_close_on_nothing_at_a_side_grasp_goes_back_along_its_approach():
    server = FakeServer(a_reply(graspgenx_grasp(HIGH_SIDE, rotation=SIDE_ROTATION)))
    manipulator, robot, store = await started(server)
    robot.grips.extend([gripped(1.0), gripped(0.01)])
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert not outcome.success
    assert close(robot.calls[-1][1], (HIGH_SIDE[0] + 0.06, HIGH_SIDE[1], HIGH_SIDE[2]))


async def test_a_slip_while_lifting_opens_the_jaws_at_the_lifted_point():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    holds_after_the_lift(robot, store, closed=0.3, after=0.1)
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "item 'lime_1-t0' slipped while lifting")
    assert [call[0] for call in robot.calls][-4:] == ["move", "remove", "grip", "move"]
    assert robot.calls[-2] == ("grip", "left_gripper", 1.0, 0.0)
    assert close(robot.calls[-1][1], lifted(FIRST))


async def test_a_plan_that_a_stop_ends_removes_the_object_and_ends_the_grab_as_stopped():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    robot.plans.append(JointPlan(MoveEnd.CANCELLED, "stopped: the operator asked"))
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome == Outcome(False, "stopped: the operator asked")
    assert robot.kinds() == ["grip", "describe", "add", "allow", "plan", "remove"]


async def test_a_cancel_during_a_plan_removes_the_object_and_raises_cancelled():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    cancel = CancelToken()
    robot.on_call = lambda call: cancel.cancel("aborted: operator", signalled=False) if call[0] == "plan" else None
    robot.plans.append(JointPlan(MoveEnd.CANCELLED, "aborted: operator"))
    with pytest.raises(Cancelled):
        await manipulator.grab(lime(), LEFT, 12.0, cancel, QUIET_GRAB)
    assert robot.kinds() == ["grip", "describe", "add", "allow", "plan", "remove"]


async def test_a_planner_that_does_not_describe_the_arm_puts_the_jaws_back_and_falls_back():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server)
    robot.described = ArmDescriptions(reason="describe_arms gave no answer: TimeoutError('no reply')")
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    undescribed = FakePlannerRobot()
    undescribed.described = robot.described
    reference, scripted_calls = await scripted_reference(undescribed)
    cause = "the motion planner does not describe arm 'left_arm': describe_arms gave no answer: TimeoutError('no reply')"
    assert outcome == Outcome(False, f"the scripted grab failed: {reference.message} (GraspGenX failed before the arm moved: {cause})")
    assert robot.calls == [("grip", "left_gripper", 1.0, 0.0), ("describe",), ("grip", "left_gripper", 0.4, 0.0)] + scripted_calls


async def test_no_grasp_the_arm_reaches_falls_back_with_the_count_of_each_refusal_and_puts_the_jaws_back_first(caplog):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server)
    robot.plans.extend([no_plan("no_path", "no path")] * 3 + [no_plan("unreachable", "inverse kinematics found no configuration")])
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    reference, scripted_calls = await scripted_reference(FakePlannerRobot())
    assert not outcome.success
    cause = "the arm reaches none of the 2 GraspGenX grasps, each tried as it is and turned a half turn ("
    assert outcome.message.startswith(f"the scripted grab failed: {reference.message} (GraspGenX failed before the arm moved: {cause}")
    assert outcome.message.endswith("): 3 no plan to the entry point (no_path), 1 no plan to the entry point (unreachable))")
    graspgenx = ["grip", "describe", "add", "allow", "plan", "plan", "plan", "plan", "remove", "grip"]
    assert robot.kinds() == graspgenx + [call[0] for call in scripted_calls]
    assert robot.calls[len(graspgenx) - 1] == ("grip", "left_gripper", 0.4, 0.0)
    tests = [record.getMessage() for record in log.records if "reach test" in record.getMessage()]
    assert tests[0] == "GraspGenX reach test of grasp 1 of 2 for item 'lime_1-t0': no plan: no_path: no path (score 0.900, approach z -1.00, 2.3 cm above the surface)"
    assert tests[1].startswith("GraspGenX reach test of grasp 1, turned a half turn, of 2 for item 'lime_1-t0': no plan: no_path: no path")
    assert tests[3].startswith("GraspGenX reach test of grasp 2, turned a half turn, of 2 for item 'lime_1-t0': no plan: unreachable")


@pytest.mark.parametrize("item, server, message", [
    (lime(points=None), FakeServer(a_reply(graspgenx_grasp(FIRST))), "item 'lime_1-t0' has no depth points for GraspGenX: identify it first"),
    (
        lime(points=POINTS[: MIN_POINTS - 1]), FakeServer(a_reply(graspgenx_grasp(FIRST))),
        "item 'lime_1-t0' has 99 depth points, and GraspGenX takes 100 or more: the look saw too little of it",
    ),
    (
        lime(), FakeServer(error=GraspGenXNoReply("the grasp service did not answer within 30.0 s")),
        "GraspGenX gave no answer: the grasp service did not answer within 30.0 s",
    ),
    (
        lime(), FakeServer(error=GraspGenXError("the grasp service refused the call as unauthorized (401): GRASP_SERVICE_API_KEY is not set")),
        "GraspGenX gave no answer: the grasp service refused the call as unauthorized (401): GRASP_SERVICE_API_KEY is not set",
    ),
    (
        lime(), FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND), scores=[0.6, 0.5])),
        "GraspGenX gave no grasp of score 0.70 or more that does not come from below, of 2",
    ),
])
async def test_a_grab_with_no_graspgenx_grasp_runs_the_scripted_grab_and_gives_the_cause(caplog, item, server, message):
    manipulator, robot, store = await started(server)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        outcome = await manipulator.grab(item, LEFT, 12.0, CancelToken(), QUIET_GRAB)
    reference, scripted_calls = await scripted_reference(FakePlannerRobot())
    # The GraspGenX part moved nothing: each call is one of the scripted grab.
    assert robot.calls == scripted_calls
    assert outcome == Outcome(False, f"the scripted grab failed: {reference.message} (GraspGenX failed before the arm moved: {message})")
    assert FELL_BACK + message in grab_lines(log)
    assert len(server.points) == (0 if item.points is None or len(item.points) < MIN_POINTS else 1)


async def test_the_scripted_grab_that_holds_the_item_succeeds_and_its_message_gives_the_graspgenx_cause():
    server = FakeServer(error=GraspGenXNoReply("the grasp service refused the connection: it does not run at its address"))
    manipulator, robot, store = await started(server, robot=FakeRobot())
    holding(robot, store)
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    reference_robot = FakeRobot()
    reference_store = LimbStateStore()
    reference_robot.limb_states = reference_store
    reference_store.add(limb_states_message(1.0, left_gripper=0.4))
    holding(reference_robot, reference_store)
    scripted = ScriptedManipulator(CentreProposer(), clock=FakeClock())
    await scripted.start(Senses(reference_robot, reference_store, None, None, None))
    reference = await scripted.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert reference.success and outcome.success
    assert outcome.closed_at == reference.closed_at and robot.calls == reference_robot.calls
    assert outcome.message == (
        "the scripted grab took the item (GraspGenX failed before the arm moved: GraspGenX gave no answer: "
        "the grasp service refused the connection: it does not run at its address)"
    )


async def test_without_the_planner_a_grab_checks_then_moves_to_the_entry_and_into_the_grasp():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server, robot=FakeRobot())
    robot.grips.extend([gripped(1.0), gripped(0.3)])

    def lift_is_third_move(call):
        if call[0] == "move" and robot.kinds().count("move") == 3:
            asyncio.get_running_loop().call_soon(store.add, limb_states_message(2.0, left_gripper=0.3))

    robot.on_call = lift_is_third_move
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    assert [call[0] for call in robot.calls] == ["grip", "check", "check", "check", "move", "move", "grip", "move"]
    assert close(robot.calls[4][1], entry(FIRST)) and close(robot.calls[5][1], FIRST) and close(robot.calls[7][1], lifted(FIRST))


async def test_without_the_planner_the_refusals_are_counted_by_the_point_check_arm_move_has_no_plan_for():
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server, robot=FakeRobot())
    robot.checks.extend([MoveCheck(True, "", 1.0), MoveCheck(False, "no configuration", 0.0), MoveCheck(False, "no configuration", 0.0)])
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert not outcome.success
    assert "): 1 no move to the grasp point, 1 no move to the entry point)" in outcome.message


@pytest.mark.parametrize("plans, rank, turned", [([], 1, ""), ([no_plan("no_path", "no path")] * 3, 2, ", turned a half turn")])
async def test_the_grasp_that_the_arm_takes_is_logged_with_its_rank_and_its_pose(caplog, plans, rank, turned):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server)
    robot.plans.extend(plans)
    holds_after_the_lift(robot, store)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        assert (await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)).success
    [taken] = [line for line in grab_lines(log) if "grasp taken" in line]
    point = FIRST if rank == 1 else SECOND
    score = 0.9 if rank == 1 else 0.85
    assert taken.startswith(
        f"GraspGenX grasp taken for item 'lime_1-t0': grasp {rank} of 2: score {score:.3f}{turned}, "
        f"position [{point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f}], approach [0.00, 0.00, -1.00], quaternion [x, y, z, w] ["
    )
    moved_in = [call for call in robot.calls if call[0] == "move"][0]
    assert close(moved_in[1], point)


def test_the_approach_up_of_a_grasp_is_the_z_of_its_tcp_z_axis():
    tilted = np.array([[np.cos(0.4), 0.0, np.sin(0.4)], [0.0, 1.0, 0.0], [-np.sin(0.4), 0.0, np.cos(0.4)]])
    for rotation in (np.eye(3), DOWN_ROTATION, SIDE_ROTATION, tilted, tilted @ DOWN_ROTATION):
        q = quaternion(rotation)
        assert approach_up(q) == pytest.approx(rotation[2, 2], abs=1e-12)
        assert approach_up(q) == pytest.approx(rotate(q, (0.0, 0.0, 1.0))[2], abs=1e-12)
    assert approach_up(DOWN_Q) == pytest.approx(-1.0)
