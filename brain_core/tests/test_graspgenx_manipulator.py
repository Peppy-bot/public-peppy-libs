"""The GraspGenX manipulator on the fake robot: the grab straight to the
first kept grasp the arm reaches, the close and the lift, the record of the
call, and each way it falls back to the scripted grab."""

import asyncio

import numpy as np
from conftest import QUIET_GRAB, records_of
from fake_peppygen import limb_states_message
from test_planned_transit import AT_PRE, GRIPPER_LINKS, LEFT, FakePlannerRobot, no_plan
from test_scripted import FakeClock, FakeRobot, gripped
from control_core_py.geometry import quaternion_of

from brain_core.limb_state import LimbStateStore
from brain_core.manipulators.graspgenx import GraspGenXManipulator
from brain_core.manipulators.graspgenx.client import GraspGenXError, GraspReply
from brain_core.manipulators.graspgenx.frames import T_FIX
from brain_core.manipulators.scripted.manipulator import LIFT_M
from brain_core.ports import CancelToken, Item, Senses

POINTS = np.array([[0.40, 0.10, 0.44], [0.41, 0.10, 0.45], [0.40, 0.11, 0.46]], dtype=np.float32)
DOWN_ROTATION = np.diag([-1.0, 1.0, -1.0])  # tcp +Z down, +Y along the robot's +Y
DOWN_Q = tuple(float(v) for v in quaternion_of(tuple(tuple(row) for row in DOWN_ROTATION)))
FIRST = (0.40, 0.10, 0.45)
SECOND = (0.41, 0.09, 0.46)


def graspgenx_grasp(tcp_point, rotation=DOWN_ROTATION) -> np.ndarray:
    """The GraspGenX grasp whose tcp stands at `tcp_point` in `rotation`."""
    tcp = np.eye(4)
    tcp[:3, :3] = rotation
    tcp[:3, 3] = tcp_point
    return tcp @ np.linalg.inv(T_FIX)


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
    """Answers each call with `reply`, or raises `error`; keeps the points."""

    def __init__(self, reply=None, error=None) -> None:
        self.reply, self.error, self.points = reply, error, []

    def __call__(self, points):
        self.points.append(points)
        if self.error is not None:
            raise self.error
        return self.reply


def a_reply(*grasps, scores=None) -> GraspReply:
    scores = scores if scores is not None else [0.9 - 0.05 * i for i in range(len(grasps))]
    return GraspReply(np.asarray(grasps, dtype=np.float32), np.asarray(scores, dtype=np.float32), 7.0)


def lime(points=POINTS) -> Item:
    return Item("lime_1-t0", "lime", (0.40, 0.10, 0.47), None, 0.9, 1, points=points)


async def started(server, tmp_path, robot=None):
    robot = robot if robot is not None else FakePlannerRobot()
    store = LimbStateStore()
    robot.limb_states = store
    store.add(limb_states_message(1.0, left_gripper=0.4))
    manipulator = GraspGenXManipulator(infer=server, record_dir=tmp_path, now_ns=lambda: 7, clock=FakeClock())
    await manipulator.start(Senses(robot, store, None, None, None))
    return manipulator, robot, store


def holds_after_the_lift(robot, store, closed: float = 0.3, after: float = 0.3, lift_move: int = 2) -> None:
    """The close stops at `closed`; the snapshot after the arm move number
    `lift_move`, the lift of a GraspGenX grab (with the planner the move in
    is the first), reads `after`."""
    robot.grips.extend([gripped(1.0), gripped(closed)])

    def on_call(call):
        if call[0] == "move" and robot.kinds().count("move") == lift_move:
            asyncio.get_running_loop().call_soon(store.add, limb_states_message(2.0, left_gripper=after))

    robot.on_call = on_call


async def test_a_grab_plans_to_the_entry_of_the_best_grasp_moves_in_closes_lifts_and_records_the_call(tmp_path, caplog):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server, tmp_path)
    holds_after_the_lift(robot, store)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    np.testing.assert_array_equal(server.points[0], POINTS)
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
    messages = [record.getMessage() for record in log.records]
    assert messages[0].startswith("GraspGenX for item 'lime_1-t0': 3 points sent, 2 grasps back in 7 ms, 2 of score 0.70")
    assert messages[1].startswith("GraspGenX grasp 1 of 2 for item 'lime_1-t0' (robot frame, tcp): score 0.900, position [0.400, 0.100, 0.450]")
    [record] = list(tmp_path.iterdir())
    assert record.name == "7_lime_1-t0.npz"
    assert list(np.load(record)["top"]) == [0, 1]


async def test_a_grasp_with_no_plan_gives_way_to_the_next(tmp_path):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST), graspgenx_grasp(SECOND)))
    manipulator, robot, store = await started(server, tmp_path)
    robot.plans.append(no_plan("no_path", "no path joined the goal in 0.5 s"))
    holds_after_the_lift(robot, store)
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    plans = [call for call in robot.calls if call[0] == "plan"]
    assert [close(call[1], entry(point)) for call, point in zip(plans, (FIRST, SECOND))] == [True, True]
    assert close([call for call in robot.calls if call[0] == "move"][0][1], SECOND)


async def test_grasps_below_the_score_or_from_below_are_not_tried(tmp_path, caplog):
    from_below = graspgenx_grasp(SECOND, rotation=np.diag([1.0, -1.0, -1.0]) @ DOWN_ROTATION)
    server = FakeServer(a_reply(graspgenx_grasp((0.5, 0.0, 0.4)), from_below, graspgenx_grasp(FIRST), scores=[0.6, 0.99, 0.8]))
    manipulator, robot, store = await started(server, tmp_path)
    holds_after_the_lift(robot, store)
    with records_of(caplog, "brain_core.manipulators.graspgenx.manipulator") as log:
        await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    [plan] = [call for call in robot.calls if call[0] == "plan"]
    assert close(plan[1], entry(FIRST))
    assert "1 of score 0.70 or more not from below, 1 kept" in log.records[0].getMessage()


async def test_the_most_downward_grasps_are_tried_first_whatever_their_score(tmp_path):
    tilted = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]) @ DOWN_ROTATION  # approach along the robot's x
    server = FakeServer(a_reply(graspgenx_grasp(SECOND, rotation=tilted), graspgenx_grasp(FIRST), scores=[0.95, 0.75]))
    manipulator, robot, store = await started(server, tmp_path)
    holds_after_the_lift(robot, store)
    await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    [plan] = [call for call in robot.calls if call[0] == "plan"]
    assert close(plan[1], entry(FIRST))


async def test_a_close_on_nothing_opens_lifts_and_removes_the_object(tmp_path):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server, tmp_path)
    robot.grips.extend([gripped(1.0), gripped(0.01)])
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert not outcome.success and "closed on nothing" in outcome.message
    assert [call[0] for call in robot.calls][-4:] == ["grip", "remove", "grip", "move"]
    assert robot.calls[-2] == ("grip", "left_gripper", 1.0, 0.0)
    assert close(robot.calls[-1][1], lifted(FIRST))


async def test_no_grasp_the_arm_reaches_puts_the_jaws_back_and_gives_the_scripted_grab(tmp_path, caplog):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server, tmp_path)
    robot.plans.append(no_plan("no_path", "no path"))
    with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
        await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert robot.calls[:7] == [
        ("grip", "left_gripper", 1.0, 0.0), ("describe",), robot.calls[2], robot.calls[3], robot.calls[4],
        ("remove", "brain/lime_1-t0"), ("grip", "left_gripper", 0.4, 0.0),
    ]
    grab_line = log.records[-1].getMessage()
    assert "GraspGenX grasp 1 has no plan: no_path: no path" in grab_line and "the scripted grab instead" in grab_line


async def test_an_item_with_no_points_or_a_server_with_no_answer_gives_the_scripted_grab(tmp_path, caplog):
    for item, server, words in (
        (lime(points=None), FakeServer(a_reply(graspgenx_grasp(FIRST))), "the item has no depth points"),
        (lime(), FakeServer(error=GraspGenXError("the GraspGenX server at tcp://localhost:5556 did not answer within 30000 ms")), "did not answer"),
    ):
        manipulator, robot, store = await started(server, tmp_path)
        with records_of(caplog, "brain_core.manipulators.scripted.manipulator") as log:
            await manipulator.grab(item, LEFT, 12.0, CancelToken(), QUIET_GRAB)
        grab_line = log.records[-1].getMessage()
        assert words in grab_line and "the scripted grab instead" in grab_line
        assert robot.calls[0][0] == "grip" and "describe" in [call[0] for call in robot.calls]


async def test_without_the_planner_a_grab_checks_then_moves_to_the_entry_and_into_the_grasp(tmp_path):
    server = FakeServer(a_reply(graspgenx_grasp(FIRST)))
    manipulator, robot, store = await started(server, tmp_path, robot=FakeRobot())
    robot.grips.extend([gripped(1.0), gripped(0.3)])

    def lift_is_third_move(call):
        if call[0] == "move" and robot.kinds().count("move") == 3:
            asyncio.get_running_loop().call_soon(store.add, limb_states_message(2.0, left_gripper=0.3))

    robot.on_call = lift_is_third_move
    outcome = await manipulator.grab(lime(), LEFT, 12.0, CancelToken(), QUIET_GRAB)
    assert outcome.success
    assert [call[0] for call in robot.calls] == ["grip", "check", "check", "check", "move", "move", "grip", "move"]
    assert close(robot.calls[4][1], entry(FIRST)) and close(robot.calls[5][1], FIRST) and close(robot.calls[7][1], lifted(FIRST))
