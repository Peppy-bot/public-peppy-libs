"""The backbone proxy against a scripted limb_motion client: every way a
move ends, from the goal the brain fires to the outcome it reads."""

import asyncio
from dataclasses import fields
from types import SimpleNamespace

import pytest
from control_core_py.halt import NO_LISTING_REASON
from conftest import HALT
from fake_peppygen import CollisionShape as CollisionShapeRequest
from fake_peppygen import (
    ApplyAttachedCollisionObjectRequest,
    ApplyCollisionObjectsRequest,
    CheckArmMoveRequest,
    CollisionObject,
    ExecuteJointPathArm,
    ExecuteJointPathRequest,
    ExecuteJointPathWaypoint,
    FakeConsumedAction,
    FakeConsumedService,
    MoveArmRequest,
    MoveGripperRequest,
    PlanJointPathArm,
    PlanJointPathOrientationConstraint,
    PlanJointPathPositionConstraint,
    PlanCartesianPathRequest,
    PlanCartesianPathWaypoint,
    PlanJointPathRequest,
    ROBOT_FRAME,
    ResultStatus,
    SetAllowedCollisionRequest,
    Target,
    fake_bindings,
    fake_planner,
    planner_bindings,
)

from brain_core.bindings import PLANNER_MODULES
from brain_core.robot import (
    ArmDescription,
    ArmDescriptions,
    CartesianPath,
    CollisionShape,
    GripResult,
    JointPlan,
    MoveCheck,
    Moved,
    MoveEnd,
    MoveResult,
    ObjectOperation,
    PathResult,
    PlannerModules,
    PlanningScene,
    Robot,
    SceneObject,
    Waypoint,
)

WAIT = 10.0
POSITION = (0.5, 0.1, 0.7)
ORIENTATION = (0.0, 0.0, 0.0, 1.0)
# The tolerances, the settle timeout and the contact gap the moves below name.
BARS = {
    "settle_position_tolerance_m": 0.02,
    "settle_orientation_tolerance_rad": 0.15,
    "settle_timeout_s": 2.0,
    "contact_gap_m": 0.0,
}
# The field a check names besides the pose.
PLAN = {"duration_s": 0.0}


def backbone(**kwargs):
    """A Robot on scripted move_arm and move_gripper clients, and the two
    clients."""
    robot, move_arm, move_gripper, _ = backbone_with_check(**kwargs)
    return robot, move_arm, move_gripper


def backbone_with_check(**kwargs):
    """A Robot on scripted limb_motion clients, its commands with no frame,
    the robot frame, and the three clients."""
    move_arm = FakeConsumedAction("move_arm", MoveArmRequest, GoalRequestTarget=Target)
    move_gripper = FakeConsumedAction("move_gripper", MoveGripperRequest)
    check_arm_move = FakeConsumedService("check_arm_move", CheckArmMoveRequest, RequestTarget=Target)
    robot = Robot("runner", move_arm, move_gripper, check_arm_move, **kwargs)
    return robot, move_arm, move_gripper, check_arm_move


async def in_flight(robot: Robot) -> None:
    while robot.moves_in_flight == 0:
        await asyncio.sleep(0)


# The time of the measurement of each move's final pose.
MEASURED_AT = 3.5


def arm_result(ended_on_contact: bool = False):
    final_pose = SimpleNamespace(frame=ROBOT_FRAME, timestamp=MEASURED_AT, position=[0.51, 0.1, 0.69], orientation=[0.0, 0.0, 0.0, 1.0])
    return SimpleNamespace(final_pose=final_pose, ended_on_contact=ended_on_contact, action_time=0.4)


async def test_a_completed_move_returns_where_the_limb_stands():
    robot, move_arm, move_gripper = backbone()
    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=1.5, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    assert goal.request.arm_name == "left_arm"
    # The target gives no frame, the robot frame, and no timestamp, the latest time.
    assert goal.request.target == Target(None, None, [0.5, 0.1, 0.7], [0.0, 0.0, 0.0, 1.0]) and goal.request.duration_s == 1.5
    assert {name: getattr(goal.request, name) for name in BARS} == BARS
    # The client keeps every feedback message, up to peppylib's own bound.
    assert goal.feedback_bound is None
    goal.complete(arm_result())
    moved = await asyncio.wait_for(move, WAIT)
    assert moved == MoveResult(MoveEnd.COMPLETED, "", "", (0.51, 0.1, 0.69), (0.0, 0.0, 0.0, 1.0), MEASURED_AT)
    assert moved.completed

    grip = asyncio.create_task(robot.set_gripper("left_gripper", 0.2, max_effort=5.0, settle_timeout_s=0.8))
    goal = await asyncio.wait_for(move_gripper.next_goal(), WAIT)
    assert (goal.request.gripper_name, goal.request.opening, goal.request.max_effort) == ("left_gripper", 0.2, 5.0)
    assert goal.request.settle_timeout_s == 0.8
    goal.complete(SimpleNamespace(settled=False, final_opening=0.21, action_time=0.3))
    # A gripper that reached its settle timeout still completes: `settled`
    # says so.
    assert await asyncio.wait_for(grip, WAIT) == GripResult(MoveEnd.COMPLETED, "", "", False, 0.21)


async def test_a_move_that_ends_on_contact_says_so_and_where_the_limb_stopped():
    robot, move_arm, _ = backbone()
    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=3.0, **{**BARS, "contact_gap_m": 0.02}))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    assert goal.request.contact_gap_m == 0.02
    goal.complete(arm_result(ended_on_contact=True))
    moved = await asyncio.wait_for(move, WAIT)
    assert moved == MoveResult(MoveEnd.COMPLETED, "", "", (0.51, 0.1, 0.69), (0.0, 0.0, 0.0, 1.0), MEASURED_AT, True)
    assert moved.completed and moved.ended_on_contact


async def test_a_move_the_backbone_refuses_or_fails_says_why_with_its_kind():
    robot, move_arm, _ = backbone()
    move_arm.refuse_next("rejected", "unknown arm 'third_arm'")
    refused = await robot.move_arm("third_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS)
    assert refused == MoveResult(MoveEnd.REFUSED, "unknown arm 'third_arm'", "rejected")
    assert not refused.completed

    move_arm.refuse_next("leader_streaming", "a leader streams left_arm")
    refused = await robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS)
    assert (refused.end, refused.failure_kind) == (MoveEnd.REFUSED, "leader_streaming")

    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    goal.fail("unreachable", "no plan reaches the target")
    failed = await asyncio.wait_for(move, WAIT)
    # A failed goal gives no result: nothing says where the arm stands.
    assert failed == MoveResult(MoveEnd.FAILED, "no plan reaches the target", "unreachable")
    assert not failed.completed and not failed.cancelled
    assert robot.moves_in_flight == 0


async def test_a_move_that_cannot_be_sent_says_why():
    robot, move_arm, _ = backbone()
    move_arm.fail_next_send(ConnectionError("no route to the backbone"))
    result = await robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS)
    assert result == MoveResult(MoveEnd.LOST, "move_arm could not be sent: ConnectionError('no route to the backbone')")
    assert robot.moves_in_flight == 0


async def test_a_stop_cancels_the_move_in_flight_and_reports_it_cancelled_with_its_reason():
    robot, move_arm, _ = backbone()
    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    await asyncio.wait_for(in_flight(robot), WAIT)
    stop = asyncio.create_task(robot.stop())
    await asyncio.wait_for(goal.cancel_asked.wait(), WAIT)
    goal.complete_cancelled("cancelled by its caller", arm_result())
    await asyncio.wait_for(stop, WAIT)
    result = await asyncio.wait_for(move, WAIT)
    assert (result.end, result.message, result.final_position) == (MoveEnd.CANCELLED, "cancelled by its caller", (0.51, 0.1, 0.69))
    assert result.cancelled
    # Nothing is left in flight: a second stop has nothing to cancel.
    assert robot.moves_in_flight == 0
    await asyncio.wait_for(robot.stop(), WAIT)


async def test_a_stop_that_reaches_the_brain_before_a_goals_acceptance_cancels_the_goal_once_accepted():
    """The backbone accepted the goal, and the stop reaches the brain before
    the acceptance does: the goal is cancelled once its acceptance reaches
    the brain. A goal sent after the stop runs on."""
    robot, move_arm, _ = backbone()
    acceptance = asyncio.Event()
    move_arm.hold_next_acceptance(acceptance)
    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    await asyncio.wait_for(robot.stop(), WAIT)
    assert robot.moves_in_flight == 0 and not goal.cancel_asked.is_set()
    acceptance.set()
    await asyncio.wait_for(goal.cancel_asked.wait(), WAIT)
    goal.complete_cancelled("cancelled by its caller", arm_result())
    result = await asyncio.wait_for(move, WAIT)
    assert (result.end, result.message) == (MoveEnd.CANCELLED, "cancelled by its caller")

    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    await asyncio.wait_for(in_flight(robot), WAIT)
    goal.complete(arm_result())
    assert (await asyncio.wait_for(move, WAIT)).end == MoveEnd.COMPLETED
    assert not goal.cancel_asked.is_set()


async def test_a_goal_whose_acceptance_arrives_while_a_stop_waits_on_a_cancel_is_cancelled_once_accepted():
    """The stop waits for the backbone's reply to the cancel of the goal in
    flight, and the acceptance of a goal sent before the stop reaches the
    brain meanwhile: that goal is cancelled once accepted, and both moves
    end cancelled."""
    robot, move_arm, _ = backbone()
    left = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    left_goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    await asyncio.wait_for(in_flight(robot), WAIT)
    reply = asyncio.Event()
    left_goal.hold_next_cancel_reply(reply)
    acceptance = asyncio.Event()
    move_arm.hold_next_acceptance(acceptance)
    right = asyncio.create_task(robot.move_arm("right_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    right_goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    stop = asyncio.create_task(robot.stop())
    await asyncio.wait_for(left_goal.cancel_asked.wait(), WAIT)
    acceptance.set()
    await asyncio.wait_for(right_goal.cancel_asked.wait(), WAIT)
    assert not stop.done()
    reply.set()
    await asyncio.wait_for(stop, WAIT)
    for goal in (left_goal, right_goal):
        goal.complete_cancelled("cancelled by its caller", arm_result())
    ends = [(await asyncio.wait_for(move, WAIT)).end for move in (left, right)]
    assert ends == [MoveEnd.CANCELLED, MoveEnd.CANCELLED]


async def test_a_move_the_backbones_stop_ends_reports_the_stops_reason_without_a_cancel():
    """The backbone's stop service ends a move as cancelled with no cancel
    from the brain: the move ends cancelled with the stop's reason, so a
    backend sees it did not complete and does not go on."""
    robot, move_arm, move_gripper = backbone()
    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    await asyncio.wait_for(in_flight(robot), WAIT)
    goal.complete_cancelled("stopped: the operator asked", arm_result())
    result = await asyncio.wait_for(move, WAIT)
    assert (result.end, result.message) == (MoveEnd.CANCELLED, "stopped: the operator asked")
    assert result.cancelled and not result.completed and not goal.cancel_asked.is_set()
    assert robot.moves_in_flight == 0

    grip = asyncio.create_task(robot.set_gripper("left_gripper", 1.0, max_effort=0.0, settle_timeout_s=1.0))
    goal = await asyncio.wait_for(move_gripper.next_goal(), WAIT)
    goal.complete_cancelled("", SimpleNamespace(settled=False, final_opening=0.6, action_time=0.2))
    # A cancel with no reason is named by the move.
    assert await asyncio.wait_for(grip, WAIT) == GripResult(MoveEnd.CANCELLED, "move_gripper was cancelled", "", False, 0.6)


async def test_a_move_without_a_result_in_time_is_cancelled_and_reported_lost():
    robot, move_arm, _ = backbone(result_timeout_s=0.5)
    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    # The backbone never answers within the result timeout: the proxy gives
    # up on the result and cancels the goal so the arm does not keep going
    # unwatched.
    goal.lose_result(TimeoutError("no result"))
    result = await asyncio.wait_for(move, WAIT)
    assert result == MoveResult(MoveEnd.LOST, "move_arm gave no result: TimeoutError('no result')")
    assert goal.result_timeouts == [0.5]
    assert goal.cancel_asked.is_set()


@pytest.mark.parametrize("status", [ResultStatus.ABANDONED, ResultStatus.EXPIRED])
async def test_a_goal_that_ends_abandoned_or_expired_is_lost_and_names_how_it_ended(status):
    robot, move_arm, _ = backbone()
    move = asyncio.create_task(robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS))
    goal = await asyncio.wait_for(move_arm.next_goal(), WAIT)
    goal.end(status)
    assert await asyncio.wait_for(move, WAIT) == MoveResult(MoveEnd.LOST, f"move_arm ended as {status.name.lower()}")


def check_answer(reachable: bool, reason: str, duration_s: float):
    return SimpleNamespace(reachable=reachable, reason=reason, duration_s=duration_s)


async def test_a_check_asks_with_the_move_arm_fields_and_reads_the_plan():
    robot, _, _, check = backbone_with_check()
    check.enqueue(check_answer(True, "", 1.25))
    planned = await robot.check_arm_move("left_arm", POSITION, ORIENTATION, duration_s=1.5)
    assert planned == MoveCheck(True, "", 1.25)
    [request] = check.polled
    assert request == CheckArmMoveRequest(
        arm_name="left_arm", target=Target(None, None, [0.5, 0.1, 0.7], [0.0, 0.0, 0.0, 1.0]), duration_s=1.5,
    )
    # A check moves nothing: no goal is in flight for a stop to cancel.
    assert robot.moves_in_flight == 0


async def test_a_check_with_no_plan_carries_the_backbones_reason():
    robot, _, _, check = backbone_with_check()
    check.enqueue(check_answer(False, "goal pose not planned", 0.0))
    unreachable = await robot.check_arm_move("left_arm", POSITION, ORIENTATION, **PLAN)
    assert unreachable == MoveCheck(False, "goal pose not planned", 0.0)


async def test_a_check_that_fails_is_not_reachable_and_names_its_kind():
    robot, _, _, check = backbone_with_check()
    check.enqueue(check.Failure("leader_streaming", "a leader streams left_arm"))
    failed = await robot.check_arm_move("left_arm", POSITION, ORIENTATION, **PLAN)
    assert failed == MoveCheck(
        False, "check_arm_move failed with leader_streaming: a leader streams left_arm", failure_kind="leader_streaming"
    )
    assert not failed.stopped


async def test_a_check_the_backbone_refuses_halted_is_stopped():
    """While the stack is halted the backbone answers each check with an
    error of kind `halted`."""
    robot, _, _, check = backbone_with_check()
    check.enqueue(check.Failure("halted", HALT))
    halted = await robot.check_arm_move("left_arm", POSITION, ORIENTATION, **PLAN)
    assert halted == MoveCheck(False, f"check_arm_move failed with halted: {HALT}", failure_kind="halted")
    assert halted.stopped


async def test_a_check_with_no_answer_is_reported_as_having_none():
    robot, _, _, check = backbone_with_check()
    check.enqueue(TimeoutError("no reply"))
    lost = await robot.check_arm_move("left_arm", POSITION, ORIENTATION, **PLAN)
    assert lost == MoveCheck(False, "check_arm_move gave no answer: TimeoutError('no reply')", 0.0)


def test_the_planner_modules_are_the_planner_fields_of_the_bindings():
    assert {field.name for field in fields(PlannerModules)} == set(PLANNER_MODULES)
    planner = fake_planner()
    assert PlannerModules.from_bindings(fake_bindings(**planner_bindings(planner))) == planner


def test_bindings_that_lack_a_planner_module_give_no_planner_modules():
    assert PlannerModules.from_bindings(fake_bindings()) is None
    lacking = {**planner_bindings(fake_planner()), "set_allowed_collision": None}
    assert PlannerModules.from_bindings(fake_bindings(**lacking)) is None


def test_a_robot_has_the_planner_only_with_its_modules_and_its_slot_bound():
    robot, _, _ = backbone()
    assert not robot.has_planner
    robot, _, _ = backbone(planner=fake_planner(producer=None))
    assert not robot.has_planner
    robot, _, _ = backbone(planner=fake_planner())
    assert robot.has_planner


# The planner's members, on a robot whose planner slot is bound. A plan is a
# goal in flight like a move: every way it ends, and a stop during it.

JOINTS = [0.1, -0.2, 0.3, 1.4, 0.5, -0.6, 0.7]
PLANNED = [0.2, -0.1, 0.35, 1.3, 0.4, -0.5, 0.8]
LINK = "openarm_left_tcp"
# What a transit plan names besides the arm, the link and the pose.
PLAN_BARS = dict(position_tolerance_m=0.001, orientation_tolerance_rad=0.01, planner="rrt_connect", refiner="none", allowed_planning_time_s=0.5)


def planned():
    """A Robot whose planner slot is bound, and the planner's modules."""
    planner = fake_planner()
    robot, _, _ = backbone(planner=planner)
    return robot, planner


def path_waypoint(joints, position=POSITION, orientation=ORIENTATION):
    return SimpleNamespace(joint_positions=list(joints), position=list(position), orientation=list(orientation))


def joint_plan_result(arm="left_arm", start=JOINTS, waypoints=(PLANNED,)):
    return SimpleNamespace(
        arms=[SimpleNamespace(arm_name=arm, start_joint_positions=list(start), waypoints=[path_waypoint(w) for w in waypoints])],
        map_stamp=3.5,
    )


async def test_a_plan_asks_for_the_link_at_the_pose_and_reads_its_start_and_waypoints():
    robot, planner = planned()
    plan = asyncio.create_task(robot.plan_joint_path("left_arm", LINK, POSITION, ORIENTATION, **PLAN_BARS))
    goal = await asyncio.wait_for(planner.plan_joint_path.next_goal(), WAIT)
    assert goal.request == PlanJointPathRequest(
        arms=[PlanJointPathArm(arm_name="left_arm", start_joint_positions=[])],
        goal_joint_constraints=[],
        goal_position_constraints=[
            PlanJointPathPositionConstraint(link_name=LINK, frame=None, timestamp=None, position=[0.5, 0.1, 0.7], tolerance_m=0.001)
        ],
        goal_orientation_constraints=[
            PlanJointPathOrientationConstraint(
                link_name=LINK, frame=None, timestamp=None, orientation=[0.0, 0.0, 0.0, 1.0], tolerance_rad=0.01, free_axis="none",
            )
        ],
        path_orientation_constraints=[],
        planner="rrt_connect",
        refiner="none",
        allowed_planning_time_s=0.5,
    )
    goal.complete(joint_plan_result(waypoints=(JOINTS, PLANNED)))
    answer = await asyncio.wait_for(plan, WAIT)
    assert answer == JointPlan(
        MoveEnd.COMPLETED,
        start_joint_positions=tuple(JOINTS),
        waypoints=(Waypoint(tuple(JOINTS), POSITION, ORIENTATION), Waypoint(tuple(PLANNED), POSITION, ORIENTATION)),
    )
    assert answer.completed and robot.moves_in_flight == 0


async def test_a_plan_from_a_given_start_names_it():
    robot, planner = planned()
    plan = asyncio.create_task(robot.plan_joint_path("left_arm", LINK, POSITION, ORIENTATION, start_joint_positions=JOINTS, **PLAN_BARS))
    goal = await asyncio.wait_for(planner.plan_joint_path.next_goal(), WAIT)
    assert goal.request.arms == [PlanJointPathArm(arm_name="left_arm", start_joint_positions=JOINTS)]
    goal.complete(joint_plan_result())
    assert (await asyncio.wait_for(plan, WAIT)).completed


@pytest.mark.parametrize("kind, message", [
    ("start_in_collision", "openarm_left_ee_link1 stands 0.0388 m from the map, nearer than the clearance 0.0400 m"),
    ("no_path", "no path joined the goal in 0.5 s"),
    ("unreachable", "no joint positions meet the goal without a collision in 0.5 s"),
])
async def test_a_failed_plan_gives_the_planners_kind_and_words_and_no_path(kind, message):
    robot, planner = planned()
    plan = asyncio.create_task(robot.plan_joint_path("left_arm", LINK, POSITION, ORIENTATION, **PLAN_BARS))
    goal = await asyncio.wait_for(planner.plan_joint_path.next_goal(), WAIT)
    goal.fail(kind, message)
    answer = await asyncio.wait_for(plan, WAIT)
    assert answer == JointPlan(MoveEnd.FAILED, message, kind)
    assert answer.words == f"{kind}: {message}" and answer.waypoints == ()


async def test_a_refused_plan_says_why_with_its_kind():
    robot, planner = planned()
    planner.plan_joint_path.refuse_next("rejected", "no link 'tcp' on arm 'left_arm'")
    answer = await robot.plan_joint_path("left_arm", "tcp", POSITION, ORIENTATION, **PLAN_BARS)
    assert answer == JointPlan(MoveEnd.REFUSED, "no link 'tcp' on arm 'left_arm'", "rejected")
    assert answer.words == "rejected: no link 'tcp' on arm 'left_arm'"


async def test_a_stop_cancels_a_plan_in_flight():
    robot, planner = planned()
    plan = asyncio.create_task(robot.plan_joint_path("left_arm", LINK, POSITION, ORIENTATION, **PLAN_BARS))
    goal = await asyncio.wait_for(planner.plan_joint_path.next_goal(), WAIT)
    await asyncio.wait_for(in_flight(robot), WAIT)
    stop = asyncio.create_task(robot.stop())
    await asyncio.wait_for(goal.cancel_asked.wait(), WAIT)
    goal.complete_cancelled("aborted: operator", None)
    await asyncio.wait_for(stop, WAIT)
    answer = await asyncio.wait_for(plan, WAIT)
    assert answer == JointPlan(MoveEnd.CANCELLED, "aborted: operator")
    assert answer.cancelled and robot.moves_in_flight == 0


async def test_a_plan_with_no_result_or_no_waypoints_for_the_arm_is_lost():
    robot, planner = planned()
    plan = asyncio.create_task(robot.plan_joint_path("left_arm", LINK, POSITION, ORIENTATION, **PLAN_BARS))
    goal = await asyncio.wait_for(planner.plan_joint_path.next_goal(), WAIT)
    goal.lose_result(TimeoutError("no result"))
    assert await asyncio.wait_for(plan, WAIT) == JointPlan(MoveEnd.LOST, "plan_joint_path gave no result: TimeoutError('no result')")
    for result in (joint_plan_result(arm="right_arm"), joint_plan_result(waypoints=())):
        plan = asyncio.create_task(robot.plan_joint_path("left_arm", LINK, POSITION, ORIENTATION, **PLAN_BARS))
        goal = await asyncio.wait_for(planner.plan_joint_path.next_goal(), WAIT)
        goal.complete(result)
        assert await asyncio.wait_for(plan, WAIT) == JointPlan(MoveEnd.LOST, "plan_joint_path answered no waypoints for arm 'left_arm'")


async def test_a_planner_member_called_without_the_planner_is_a_fault():
    robot, _, _ = backbone()
    with pytest.raises(RuntimeError, match="does not consume the motion planner"):
        await robot.plan_joint_path("left_arm", LINK, POSITION, ORIENTATION, **PLAN_BARS)


GRASP = (0.5, 0.1, 0.625)
LIFTED = (0.5, 0.1, 0.775)


def cartesian_result(waypoints=(PLANNED,), fraction=1.0, start=JOINTS):
    return SimpleNamespace(
        start_joint_positions=list(start), waypoints=[path_waypoint(w) for w in waypoints], fraction=fraction, map_stamp=None,
    )


async def test_a_cartesian_path_asks_for_the_lines_through_the_poses_and_reads_how_far_it_goes():
    robot, planner = planned()
    path = asyncio.create_task(
        robot.plan_cartesian_path("left_arm", LINK, [(GRASP, ORIENTATION), (LIFTED, ORIENTATION)], avoid_collisions=False, start_joint_positions=PLANNED)
    )
    goal = await asyncio.wait_for(planner.plan_cartesian_path.next_goal(), WAIT)
    assert goal.request == PlanCartesianPathRequest(
        arm_name="left_arm",
        start_joint_positions=PLANNED,
        link_name=LINK,
        frame=None,
        timestamp=None,
        waypoints=[
            PlanCartesianPathWaypoint(position=[0.5, 0.1, 0.625], orientation=[0.0, 0.0, 0.0, 1.0]),
            PlanCartesianPathWaypoint(position=[0.5, 0.1, 0.775], orientation=[0.0, 0.0, 0.0, 1.0]),
        ],
        avoid_collisions=False,
    )
    goal.complete(cartesian_result(waypoints=(JOINTS, PLANNED), fraction=1.0, start=PLANNED))
    answer = await asyncio.wait_for(path, WAIT)
    assert answer == CartesianPath(
        MoveEnd.COMPLETED,
        start_joint_positions=tuple(PLANNED),
        waypoints=(Waypoint(tuple(JOINTS), POSITION, ORIENTATION), Waypoint(tuple(PLANNED), POSITION, ORIENTATION)),
        fraction=1.0,
    )
    assert robot.moves_in_flight == 0


async def test_a_checked_cartesian_path_from_where_the_arm_stands_that_stops_short_gives_its_fraction():
    robot, planner = planned()
    path = asyncio.create_task(robot.plan_cartesian_path("left_arm", LINK, [(GRASP, ORIENTATION)], avoid_collisions=True))
    goal = await asyncio.wait_for(planner.plan_cartesian_path.next_goal(), WAIT)
    assert goal.request.avoid_collisions and goal.request.start_joint_positions == []
    goal.complete(cartesian_result(fraction=0.38))
    answer = await asyncio.wait_for(path, WAIT)
    assert answer.completed and answer.fraction == 0.38
    # Not even the first step valid: a completed answer with no waypoints.
    path = asyncio.create_task(robot.plan_cartesian_path("left_arm", LINK, [(GRASP, ORIENTATION)], avoid_collisions=True))
    goal = await asyncio.wait_for(planner.plan_cartesian_path.next_goal(), WAIT)
    goal.complete(cartesian_result(waypoints=(), fraction=0.0))
    assert await asyncio.wait_for(path, WAIT) == CartesianPath(MoveEnd.COMPLETED, start_joint_positions=tuple(JOINTS))


async def test_a_cartesian_path_from_a_start_in_collision_fails_with_the_planners_words():
    robot, planner = planned()
    path = asyncio.create_task(robot.plan_cartesian_path("left_arm", LINK, [(GRASP, ORIENTATION)], avoid_collisions=True))
    goal = await asyncio.wait_for(planner.plan_cartesian_path.next_goal(), WAIT)
    goal.fail("start_in_collision", "openarm_left_ee_link2 stands 0.0239 m from the map")
    answer = await asyncio.wait_for(path, WAIT)
    assert answer == CartesianPath(MoveEnd.FAILED, "openarm_left_ee_link2 stands 0.0239 m from the map", "start_in_collision")
    planner.plan_cartesian_path.refuse_next("rejected", "no waypoints")
    refused = await robot.plan_cartesian_path("left_arm", LINK, [], avoid_collisions=False)
    assert refused == CartesianPath(MoveEnd.REFUSED, "no waypoints", "rejected")


async def test_a_stop_cancels_a_cartesian_path_in_flight():
    robot, planner = planned()
    path = asyncio.create_task(robot.plan_cartesian_path("left_arm", LINK, [(GRASP, ORIENTATION)], avoid_collisions=True))
    goal = await asyncio.wait_for(planner.plan_cartesian_path.next_goal(), WAIT)
    await asyncio.wait_for(in_flight(robot), WAIT)
    stop = asyncio.create_task(robot.stop())
    await asyncio.wait_for(goal.cancel_asked.wait(), WAIT)
    goal.complete_cancelled("cancelled by its caller", None)
    await asyncio.wait_for(stop, WAIT)
    assert await asyncio.wait_for(path, WAIT) == CartesianPath(MoveEnd.CANCELLED, "cancelled by its caller")


# The run of a plan through the backbone's execute_joint_path.

A_PLAN = JointPlan(
    MoveEnd.COMPLETED,
    start_joint_positions=tuple(JOINTS),
    waypoints=(Waypoint(tuple(PLANNED), POSITION, ORIENTATION), Waypoint(tuple(JOINTS), POSITION, ORIENTATION)),
)
RUN_BARS = dict(duration_s=0.0, settle_tolerance_rad=0.05, settle_timeout_s=2.0, contact_gap_m=0.0)


def path_ran(arm="left_arm", joints=JOINTS):
    return SimpleNamespace(arms=[SimpleNamespace(arm_name=arm, final_joint_positions=list(joints))], action_time=2.1)


async def test_a_run_sends_the_plans_waypoints_with_its_start_as_the_expected_start():
    robot, planner = planned()
    run = asyncio.create_task(robot.execute_joint_path("left_arm", A_PLAN, **RUN_BARS))
    goal = await asyncio.wait_for(planner.execute_joint_path.next_goal(), WAIT)
    assert goal.request == ExecuteJointPathRequest(
        arms=[
            ExecuteJointPathArm(
                arm_name="left_arm",
                waypoints=[ExecuteJointPathWaypoint(joint_positions=PLANNED), ExecuteJointPathWaypoint(joint_positions=JOINTS)],
                expected_start_joint_positions=JOINTS,
                settle_tolerances_rad=[0.05] * 7,
            )
        ],
        duration_s=0.0,
        settle_timeout_s=2.0,
        contact_gap_m=0.0,
    )
    goal.complete(path_ran())
    assert await asyncio.wait_for(run, WAIT) == PathResult(MoveEnd.COMPLETED, final_joint_positions=tuple(JOINTS))


@pytest.mark.parametrize("kind, message", [
    ("precondition_failed", "left_arm stands 0.08 rad from the expected start at joint 2"),
    ("unreachable", "the guard would hold the path short at waypoint 1"),
    ("timeout", "joint 4 still 0.07 rad from its target, 2.0 s after the planned end"),
])
async def test_a_run_that_fails_says_why_with_its_kind(kind, message):
    robot, planner = planned()
    run = asyncio.create_task(robot.execute_joint_path("left_arm", A_PLAN, **RUN_BARS))
    goal = await asyncio.wait_for(planner.execute_joint_path.next_goal(), WAIT)
    goal.fail(kind, message)
    assert await asyncio.wait_for(run, WAIT) == PathResult(MoveEnd.FAILED, message, kind)


async def test_a_stop_cancels_a_run_in_flight_and_gives_where_the_joints_stopped():
    robot, planner = planned()
    run = asyncio.create_task(robot.execute_joint_path("left_arm", A_PLAN, **RUN_BARS))
    goal = await asyncio.wait_for(planner.execute_joint_path.next_goal(), WAIT)
    await asyncio.wait_for(in_flight(robot), WAIT)
    stop = asyncio.create_task(robot.stop())
    await asyncio.wait_for(goal.cancel_asked.wait(), WAIT)
    goal.complete_cancelled("aborted: operator", path_ran(joints=PLANNED))
    await asyncio.wait_for(stop, WAIT)
    result = await asyncio.wait_for(run, WAIT)
    assert result == PathResult(MoveEnd.CANCELLED, "aborted: operator", "", tuple(PLANNED))
    assert result.cancelled


async def test_a_refused_run_says_why():
    robot, planner = planned()
    planner.execute_joint_path.refuse_next("leader_streaming", "a leader streams left_arm")
    assert await robot.execute_joint_path("left_arm", A_PLAN, **RUN_BARS) == PathResult(
        MoveEnd.REFUSED, "a leader streams left_arm", "leader_streaming"
    )


async def test_an_arm_move_a_gripper_move_and_a_run_the_backbone_refuses_halted_are_stopped():
    """While the stack is halted the backbone refuses each move with
    `halted`."""
    planner = fake_planner()
    robot, move_arm, move_gripper = backbone(planner=planner)
    for client in (move_arm, move_gripper, planner.execute_joint_path):
        client.refuse_next("halted", HALT)
    ends = [
        await robot.move_arm("left_arm", POSITION, ORIENTATION, duration_s=0.0, **BARS),
        await robot.set_gripper("left_gripper", 0.5, max_effort=0.0, settle_timeout_s=0.8),
        await robot.execute_joint_path("left_arm", A_PLAN, **RUN_BARS),
    ]
    assert [(end.end, end.message, end.failure_kind, end.stopped) for end in ends] == [
        (MoveEnd.REFUSED, HALT, "halted", True)
    ] * 3


@pytest.mark.parametrize("moved, stopped", [
    (Moved(MoveEnd.CANCELLED, "aborted: operator"), True),
    (Moved(MoveEnd.REFUSED, HALT, "halted"), True),
    (Moved(MoveEnd.COMPLETED), False),
    (Moved(MoveEnd.REFUSED, "a leader streams left_arm", "leader_streaming"), False),
    (Moved(MoveEnd.REFUSED, NO_LISTING_REASON, "resource_unavailable"), False),
    (Moved(MoveEnd.FAILED, "no plan reaches the target", "unreachable"), False),
    (Moved(MoveEnd.LOST, "move_arm gave no result"), False),
])
def test_a_cancel_and_a_refusal_halted_stop_a_move_and_no_other_end_does(moved, stopped):
    assert moved.stopped is stopped


@pytest.mark.parametrize("check, stopped", [
    (MoveCheck(False, f"check_arm_move failed with halted: {HALT}", failure_kind="halted"), True),
    (MoveCheck(True, "", 1.0), False),
    (MoveCheck(False, "goal pose not planned"), False),
    (MoveCheck(False, "check_arm_move failed with leader_streaming: a leader streams left_arm", failure_kind="leader_streaming"), False),
    (MoveCheck(False, f"check_arm_move failed with resource_unavailable: {NO_LISTING_REASON}", failure_kind="resource_unavailable"), False),
    (MoveCheck(False, "check_arm_move gave no answer: TimeoutError('no reply')"), False),
])
def test_a_refusal_halted_stops_a_check_and_no_other_answer_does(check, stopped):
    assert check.stopped is stopped


# The planner's two services that give an answer: the arms and the scene.

LEFT_GRIPPER_LINKS = ["openarm_left_ee_base_link", "openarm_left_ee_link1", "openarm_left_ee_link2"]


def described_arm(side="left"):
    return SimpleNamespace(
        name=f"{side}_arm", gripper_name=f"{side}_gripper", joint_names=[f"openarm_{side}_joint{i}" for i in range(1, 8)],
        joint_lower_limits=[-1.0] * 7, joint_upper_limits=[1.0] * 7, link_names=[f"openarm_{side}_link{i}" for i in range(8)],
        grasp_link=f"openarm_{side}_tcp", approach_axis="+z", closing_axis="+y",
        gripper_links=[f"openarm_{side}_ee_base_link", f"openarm_{side}_ee_link1", f"openarm_{side}_ee_link2"],
    )


async def test_the_arms_are_read_by_their_limb_names():
    robot, planner = planned()
    planner.describe_arms.enqueue(SimpleNamespace(arms=[described_arm("left"), described_arm("right")], body_link_names=["openarm_body"]))
    described = await robot.describe_arms()
    left = ArmDescription(
        name="left_arm", gripper_name="left_gripper", joint_names=tuple(f"openarm_left_joint{i}" for i in range(1, 8)),
        grasp_link="openarm_left_tcp", gripper_links=tuple(LEFT_GRIPPER_LINKS),
    )
    assert described.arm("left_arm") == left and described.arm("right_arm").grasp_link == "openarm_right_tcp"
    assert described.arm("third_arm") is None and described.reason == ""
    assert planner.describe_arms.polled == [None]


async def test_a_service_of_the_planner_that_fails_or_does_not_answer_says_why():
    robot, planner = planned()
    planner.describe_arms.enqueue(planner.describe_arms.Failure("resource_unavailable", "the robot model is not loaded"))
    planner.describe_arms.enqueue(TimeoutError("no reply"))
    assert await robot.describe_arms() == ArmDescriptions(reason="describe_arms failed with resource_unavailable: the robot model is not loaded")
    assert await robot.describe_arms() == ArmDescriptions(reason="describe_arms gave no answer: TimeoutError('no reply')")
    planner.get_planning_scene.enqueue(TimeoutError("no reply"))
    assert await robot.get_planning_scene() == PlanningScene(reason="get_planning_scene gave no answer: TimeoutError('no reply')")


def scene_object(object_id, position=(0.3, -0.2, 0.41), link_name=None):
    """An object of the planning scene, in the scene's frame, or attached to
    `link_name` in its frame, the link that carries it."""
    found = SimpleNamespace(
        id=object_id, position=list(position), orientation=[0.0, 0.0, 0.0, 1.0],
        shapes=[SimpleNamespace(kind="box", dimensions=[0.08, 0.08, 0.07], mesh_vertices=[], mesh_triangles=[],
                                position=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0, 1.0])],
    )
    if link_name is not None:
        found.frame, found.touch_links = link_name, LEFT_GRIPPER_LINKS
    return found


async def test_the_planning_scene_gives_its_free_and_attached_objects():
    robot, planner = planned()
    planner.get_planning_scene.enqueue(SimpleNamespace(
        frame=ROBOT_FRAME, timestamp=2.0,
        objects=[scene_object("brain/lime_1-t0"), scene_object("table")],
        attached_objects=[scene_object("brain/apple_1-t0", (0.0, 0.0, -0.01), "openarm_left_tcp")],
        allowed_pairs=[SimpleNamespace(name_a="brain/lime_1-t0", name_b="openarm_left_ee_link1")],
        clearance_m=0.04, voxel_size_m=0.02,
    ))
    assert await robot.get_planning_scene() == PlanningScene(
        objects=(
            SceneObject("brain/lime_1-t0", (0.3, -0.2, 0.41), (0.0, 0.0, 0.0, 1.0)),
            SceneObject("table", (0.3, -0.2, 0.41), (0.0, 0.0, 0.0, 1.0)),
        ),
        attached_objects=(SceneObject("brain/apple_1-t0", (0.0, 0.0, -0.01), (0.0, 0.0, 0.0, 1.0), "openarm_left_tcp"),),
    )


# The three writes of the planning scene.

LIME = "brain/lime_1-t0"


async def test_an_add_a_move_and_a_remove_are_sent_in_order_with_their_shapes():
    robot, planner = planned()
    reason = await robot.apply_collision_objects([
        ObjectOperation.add(LIME, (0.3, -0.2, 0.405), (0.0, 0.0, 0.38, 0.92), [CollisionShape("box", (0.086, 0.084, 0.071))]),
        ObjectOperation.move(LIME, (0.3, -0.2, 0.48), (0.0, 0.0, 0.38, 0.92)),
        ObjectOperation.remove("brain/apple_1-t0"),
        ObjectOperation.add("brain/item_1-t0", (0.5, 0.1, 0.7), (0.0, 0.0, 0.0, 1.0), [CollisionShape("sphere", (0.05,))]),
    ])
    assert reason == ""
    box = CollisionShapeRequest("box", [0.086, 0.084, 0.071], [], [], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    sphere = CollisionShapeRequest("sphere", [0.05], [], [], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    assert planner.apply_collision_objects.polled == [ApplyCollisionObjectsRequest(objects=[
        CollisionObject(LIME, "add", None, None, [0.3, -0.2, 0.405], [0.0, 0.0, 0.38, 0.92], [box]),
        # A move and a remove leave out what they do not read.
        CollisionObject(LIME, "move", None, None, [0.3, -0.2, 0.48], [0.0, 0.0, 0.38, 0.92], None),
        CollisionObject("brain/apple_1-t0", "remove", None, None, None, None, None),
        CollisionObject("brain/item_1-t0", "add", None, None, [0.5, 0.1, 0.7], [0.0, 0.0, 0.0, 1.0], [sphere]),
    ])]


async def test_an_attach_a_detach_and_an_allowed_pair_name_their_links():
    robot, planner = planned()
    assert await robot.apply_attached_collision_object(LIME, "openarm_left_tcp", LEFT_GRIPPER_LINKS, "attach") == ""
    assert await robot.apply_attached_collision_object(LIME, "openarm_left_tcp", (), "detach") == ""
    assert planner.apply_attached_collision_object.polled == [
        ApplyAttachedCollisionObjectRequest(LIME, "openarm_left_tcp", LEFT_GRIPPER_LINKS, "attach"),
        ApplyAttachedCollisionObjectRequest(LIME, "openarm_left_tcp", [], "detach"),
    ]
    assert await robot.set_allowed_collision(LIME, LEFT_GRIPPER_LINKS, True) == ""
    assert planner.set_allowed_collision.polled == [SetAllowedCollisionRequest(LIME, LEFT_GRIPPER_LINKS, True)]


async def test_a_scene_write_that_fails_says_why():
    robot, planner = planned()
    planner.apply_collision_objects.enqueue(planner.apply_collision_objects.Failure("rejected", "unknown object 'brain/x' for remove"))
    planner.apply_attached_collision_object.enqueue(planner.apply_attached_collision_object.Failure("precondition_failed", "no joints measured yet"))
    planner.set_allowed_collision.enqueue(TimeoutError("no reply"))
    assert await robot.apply_collision_objects([ObjectOperation.remove("brain/x")]) == (
        "apply_collision_objects failed with rejected: unknown object 'brain/x' for remove"
    )
    assert await robot.apply_attached_collision_object(LIME, "openarm_left_tcp", LEFT_GRIPPER_LINKS, "attach") == (
        "apply_attached_collision_object failed with precondition_failed: no joints measured yet"
    )
    assert await robot.set_allowed_collision(LIME, LEFT_GRIPPER_LINKS, True) == "set_allowed_collision gave no answer: TimeoutError('no reply')"
