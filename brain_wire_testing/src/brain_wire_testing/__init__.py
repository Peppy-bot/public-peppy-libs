"""Drives a brain node over the wire under peppy's generated harness, for
the tests of the brain nodes: the goals a test sends and how they end, the
robot's measured limbs and moves as the harness's mocks give them, a
capture of the chest camera, the answers to the brain's transform lookups,
and the waits for what the brain holds before a grab.

A helper that builds a message reads the generated peppygen of the node
under test, which it imports when it runs: the package imports none, and
every brain node generates the same modules for the contracts it shares
with the others. `h` is the harness a test started."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import numpy as np
from brain_core.perception.geometry import NOT_DESCRIBED

WAIT = 10.0
# The robot frame the harness's robot names.
ROBOT_FRAME = "base_link"
# The frame the harness's chest camera names.
CHEST_FRAME = "chest_color_optical_frame"
# A frame the harness's robot places nowhere: each lookup of it fails with
# unknown_frame.
UNPLACED_FRAME = "odom"
# The rounds a wait for what the brain holds takes at most, each a round
# trip over the wire.
ATTEMPTS = 1000
# How long the answerer of the lookups waits for the next one: longer than a
# test runs, so it stops when the harness stops its mocks.
LOOKUP_WAIT_S = 3600.0
# The answerer of each harness's lookups, kept as long as its harness lives.
_ANSWERERS: WeakKeyDictionary = WeakKeyDictionary()


async def ended(fixture, h, request):
    """How a goal the node accepted ended: its result response, whose
    status says how."""
    goal = await fixture.send_goal(h, request, 5.0)
    assert goal.accepted, goal.refusal
    return await goal.get_result(WAIT)


async def result_of(fixture, h, request):
    """The result of a goal that completed."""
    result = await ended(fixture, h, request)
    assert result.status == fixture.ResultStatus.COMPLETED, result.failure or result.cancel_reason
    return result.data


async def refusal_of(fixture, h, request):
    """The failure a goal the node refused carries."""
    goal = await fixture.send_goal(h, request, 5.0)
    assert not goal.accepted
    return goal.refusal


def answer_lookups(h, cameras) -> asyncio.Task:
    """Answers each lookup the brain makes under harness `h` until the
    harness stops its mocks: in the robot frame, a camera's frame with its
    place of `cameras`, which maps each camera's name to its frame, position
    and orientation, and the robot frame with its origin, a transform
    record stamped with the request's target time; any other with the
    failure `unknown_frame`. Returns the answerer, which the package keeps
    as long as `h` lives."""
    answerer = asyncio.get_running_loop().create_task(_answer_lookups(h.mocks.deps.transform_lookup.lookup_transform, cameras))
    _ANSWERERS[h] = answerer
    return answerer


async def _answer_lookups(service, cameras) -> None:
    from peppygen.consumed_services.transform_lookup import lookup_transform

    places = {frame: (position, orientation) for frame, position, orientation in cameras.values()}
    places[ROBOT_FRAME] = ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
    while True:
        try:
            request, responder = await service.next_request(LOOKUP_WAIT_S)
        except Exception:  # pylint: disable=broad-exception-caught
            # The harness stopped its mocks.
            return
        if request.target_frame != ROBOT_FRAME or request.source_frame not in places:
            await responder.respond_failure(
                lookup_transform.FailureKind.UNKNOWN_FRAME, f"no transform names {request.source_frame}"
            )
            continue
        position, orientation = places[request.source_frame]
        await responder.respond(
            lookup_transform.ResponseData(
                frame=request.target_frame, child_frame=request.source_frame, timestamp=request.target_timestamp,
                position=position, orientation=orientation,
            )
        )


async def publish_a_capture(h, capture_index: int = 1, frame: str = CHEST_FRAME) -> None:
    """One gray 16 x 12 color frame and the depth frame of its capture, one
    meter everywhere, each naming `frame`, the chest camera's by default."""
    from peppygen.consumed_topics.camera import depth_stream, video_stream

    camera = h.mocks.deps.camera
    assert await camera.video_stream.wait_for_subscriber(WAIT)
    assert await camera.depth_stream.wait_for_subscriber(WAIT)
    header = dict(timestamp=1.0, frame=frame, capture_index=capture_index, align_mode="depth_to_color")
    await camera.video_stream.publish(
        video_stream.Message(header=video_stream.MessageHeader(**header), encoding="rgb8", width=16, height=12, data=bytes([128]) * (16 * 12 * 3))
    )
    await camera.depth_stream.publish(
        depth_stream.Message(
            header=depth_stream.MessageHeader(**header), encoding="z16", width=16, height=12,
            data=np.full((12, 16), 1000, dtype="<u2").tobytes(),
        )
    )


@dataclass
class FakeLimbs:
    """The limbs the harness's backbone publishes on limb_states: the left
    grasp point where the last landed move put it, the left gripper's
    opening, and the stamp of the last snapshot. The right arm stays at
    rest with its gripper open."""

    left_position: list[float] = field(default_factory=lambda: [0.4, 0.2, 0.9])
    left_orientation: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0, 0.0])
    left_opening: float = 1.0
    stamp: float = 1.0


_LIMBS: WeakKeyDictionary = WeakKeyDictionary()


def limbs_of(h) -> FakeLimbs:
    """The fake backbone's limbs under harness `h`."""
    return _LIMBS.setdefault(h, FakeLimbs())


def limbs_at(limbs: FakeLimbs):
    """A limb_states snapshot of the OpenArm, two arms of seven joints, as
    `limbs` stand."""
    from peppygen.consumed_topics.limb_state import limb_states

    return limb_states.Message(
        timestamp=limbs.stamp, frame=ROBOT_FRAME, arm_names=["left_arm", "right_arm"], joints_per_arm=[7, 7], joint_positions=[0.0] * 14,
        grasp_points=[
            limb_states.MessageGraspPointsItem(position=limbs.left_position, orientation=limbs.left_orientation),
            limb_states.MessageGraspPointsItem(position=[0.4, -0.2, 0.9], orientation=[0.0, 1.0, 0.0, 0.0]),
        ],
        gripper_names=["left_gripper", "right_gripper"], gripper_openings=[limbs.left_opening, 1.0],
    )


async def publish_limbs(h) -> None:
    """One snapshot of the fake backbone's limbs as they stand."""
    topic = h.mocks.deps.limb_state.limb_states
    assert await topic.wait_for_subscriber(WAIT)
    await topic.publish(limbs_at(limbs_of(h)))


def target(position, orientation=None, frame=ROBOT_FRAME, timestamp=None, record=None):
    """A goal's target, a `record` of grab_item's when none: `position` in
    `frame`, the robot frame when none, at `timestamp`, the latest time when
    none, with `orientation`, or none."""
    if record is None:
        from peppygen.exposed_actions.item_manipulation import grab_item

        record = grab_item.GoalRequestDataTarget
    return record(
        frame=frame, timestamp=timestamp, position=list(position), orientation=None if orientation is None else list(orientation)
    )


def unread_target():
    """The target a goal that names its item by id sends, which is not read:
    a zero position with no frame, no timestamp and no orientation."""
    return target([0.0, 0.0, 0.0], frame=None)


def grab_by_pose(position, orientation=None, frame=ROBOT_FRAME, timestamp=None):
    """A grab of the left gripper at the target `position`, as `target`
    reads its arguments."""
    from peppygen.exposed_actions.item_manipulation import grab_item

    return grab_item.GoalRequestData(
        gripper_name="left_gripper", item_id="", target=target(position, orientation, frame, timestamp), max_effort=0.0
    )


def plan(h, *answers: bool) -> None:
    """Scripts the backbone's next check_arm_move answers: True plans."""
    from peppygen.consumed_services.limb_motion import check_arm_move

    for reachable in answers:
        h.mocks.deps.limb_motion.check_arm_move.enqueue_response(
            check_arm_move.ResponseData(reachable=reachable, reason="" if reachable else "goal pose not planned", duration_s=1.0)
        )


async def once_the_brain_has_limbs(h) -> None:
    """Publishes a snapshot stamped 1 s until get_state reports the openings
    of the grippers: the brain holds a limb_states snapshot, which a grab
    reads first. Nothing moves."""
    from peppygen.fixtures.exposed_services.item_manipulation import get_state as get_state_fx

    for _ in range(ATTEMPTS):
        await publish_limbs(h)
        if (await get_state_fx.poll(h, 5.0)).gripper_openings:
            return
    raise AssertionError("the brain never received the limb_states snapshot")


async def once_the_brain_knows_the_robot(h) -> None:
    """Sends a grab of a target in UNPLACED_FRAME until the brain refuses it
    with unknown_frame, which it can say only once it holds the robot's
    sensor description: a grab places its target from it, and a grab the
    brain takes before ends at once with NOT_DESCRIBED. Nothing moves."""
    from peppygen.fixtures.exposed_actions.item_manipulation import grab_item as grab_fx

    request = grab_by_pose([0.5, 0.1, 0.75], frame=UNPLACED_FRAME, timestamp=1.0)
    for _ in range(ATTEMPTS):
        goal = await grab_fx.send_goal(h, request, 5.0)
        if not goal.accepted:
            assert goal.refusal == grab_fx.Failure("unknown_frame", f"the target: no transform names {UNPLACED_FRAME}"), goal.refusal
            return
        early = (await goal.get_result(WAIT)).data
        assert (early.success, early.message) == (False, NOT_DESCRIBED), early
    raise AssertionError(
        f"the brain never refused a grab in '{UNPLACED_FRAME}' with unknown_frame: each of {ATTEMPTS} grabs ended with "
        f"'{NOT_DESCRIBED}'"
    )


async def accepted_move(h):
    """Accepts the next move_arm goal and returns its request and its
    handle."""
    pending = await h.mocks.deps.limb_motion.move_arm.next_goal(WAIT)
    return pending.request, await pending.accept()


async def land_move(h):
    """The target of the next move_arm goal, which leaves its frame out,
    for the robot frame, and its timestamp, for the latest time, landed on:
    limb_states shows the left grasp point there before the goal completes."""
    from peppygen.consumed_actions.limb_motion import move_arm

    request, active = await accepted_move(h)
    assert request.arm_name == "left_arm", request.arm_name
    goal = request.target
    assert (goal.frame, goal.timestamp) == (None, None), (goal.frame, goal.timestamp)
    limbs = limbs_of(h)
    limbs.left_position, limbs.left_orientation = list(goal.position), list(goal.orientation)
    limbs.stamp += 1.0
    await publish_limbs(h)
    final_pose = move_arm.ResultResponseDataFinalPose(
        frame=ROBOT_FRAME, timestamp=limbs.stamp, position=goal.position, orientation=goal.orientation
    )
    await active.complete(move_arm.ResultResponseData(final_pose=final_pose, ended_on_contact=False, action_time=1.0))
    return goal


async def accepted_grip(h):
    """Accepts the next move_gripper goal and returns its request and its
    handle."""
    pending = await h.mocks.deps.limb_motion.move_gripper.next_goal(WAIT)
    return pending.request, await pending.accept()


async def stop_grip_at(h, final_opening: float):
    """The next move_gripper goal, its gripper standing still at
    `final_opening`."""
    from peppygen.consumed_actions.limb_motion import move_gripper

    request, active = await accepted_grip(h)
    await active.complete(
        move_gripper.ResultResponseData(settled=True, final_opening=final_opening, action_time=0.5)
    )
    return request


async def publish_limbs_until(h, done: asyncio.Event, left_opening: float) -> None:
    """The backbone's stream from the lift on, the left gripper at
    `left_opening`: a snapshot with a later stamp after each one, the arm
    where the last landed move put it, until `done`, so whatever the order
    the lift's result and a snapshot reach the brain in, a later snapshot
    follows."""
    limbs = limbs_of(h)
    limbs.left_opening = left_opening
    while not done.is_set():
        limbs.stamp += 1.0
        await publish_limbs(h)
        await asyncio.sleep(0.01)
