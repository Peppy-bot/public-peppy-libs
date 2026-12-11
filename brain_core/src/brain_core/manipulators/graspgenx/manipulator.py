"""The GraspGenX manipulator: `manipulation_model: "graspgenx"`. No model
call of the brain's own: a grab asks the GraspGenX grasp service for grasps
on the item's depth points and moves the arm straight to one of them.

The service (`client.service_from`) comes from GRASP_SERVICE_API_BASE and
GRASP_SERVICE_API_KEY, read once when the manipulator is built: a value it
cannot take is a ValueError there. start() asks `GET /health` in the
background and logs the grippers the service serves, or the fault; a grab
does not wait for it. `check_service` asks the same and raises the fault:
a switch to the model runs it.

A grab:

1. sends the item's depth points (`Item.points`, robot frame, from the look
   that last saw it) to the grasp service, in a thread of its own so the
   event loop runs on. A call has `client.CALL_TIMEOUT_S` (30 s), its
   retries of a busy service included. A stop ends the wait at once;
2. keeps the grasps of score `min_score` or more whose approach does not
   point up (a grasp from below meets the table), the `count` of the
   highest score, the highest first: the direction of the approach gives no
   preference. Each grasp of the service is the tcp pose already. It logs
   each kept grasp;
3. opens the jaws fully: GraspGenX proposes grasps for the open gripper;
4. takes the first kept grasp the arm reaches, each tried as it is and then
   turned a half turn about its approach (a gripper with two fingers holds
   the same grasp after a half turn, and the arm can reach one of the two
   and not the other), and logs the grasp it takes, with its rank and its
   pose. A pose is refused first when the boxes around the
   open gripper (`frames.GRIPPER_BOXES`) would stand less than
   `SURFACE_MARGIN_M` above the item's lowest depth point, which stands
   above the surface under it: GraspGenX does not know the table, since
   the points sent have none. Then, with the motion planner, a plan_joint_path to the entry
   point, `entry_m` back along the grasp's own approach, and a reach test
   of the line from there into the grasp pose and up to the lifted point,
   the item's object in the planning scene with the gripper links let
   touch it; without it, check_arm_move of the entry, the grasp and the
   lifted point. The planner refuses a goal where the arm stands nearer
   than its clearance (4.1 cm) to the map, and at the grasp pose the
   fingertips stand nearer than that to the table under the item: so the
   plan ends at the entry point. Each reach test is logged. A planner
   that refuses the start of a plan with the jaws open ends the tests at
   once, since the start is the same for each pose: the jaws close, the
   tests run again, and the jaws open at the entry point, where the
   planner must find the arm clear, as in the second path of the
   scripted grab;
5. runs that plan (or one move_arm), moves straight into the grasp pose
   along its approach as slowly as the scripted line down, stopping on
   contact (`_move_in`), closes with the goal's `max_effort` where the move
   stopped, lifts straight up `lift_m`, and judges the hold as the
   scripted grab does.

There is no search of rolls beyond the half turn and no alignment. A step that fails from the entry point on (the move in, the
close, the lift) opens the jaws and goes back the way the arm came in, to
the entry point; a slip after the lift opens them at the lifted point. The
grab fails, and its message gives the cause, when the item has fewer depth
points than the service takes (`client.MIN_POINTS`), the service does not
answer or answers with an error, no grasp is kept, or the arm reaches no
kept grasp (the count of each kind of refusal, the jaws put back as they
were). It never becomes a grab of another kind. Its outcome has no step
records: the steps of the scripted grab (the carry, the align step, the
descent) are not its steps.

A place and a drop are the scripted ones, with no aligner, so no model is
called in a grab, a place or a drop. They go from above: an item that the
hand took from the side turns with the hand.

`client.GRIPPER_NAME` and `frames.GRIPPER_BOXES` are of the OpenArm v2
gripper alone.
"""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import numpy as np
from control_core_py.geometry import rotate

from ...perception.perceiver import in_daemon_thread
from ...ports import Cancelled, CancelToken, Gripper, Item, Outcome, Quat, Senses, Vec3
from ...robot import ArmDescription, JointPlan
from ...stages import GrabReports
from ...waiting import until
from ..scripted.centre_proposer import CentreProposer
from ..scripted.grasp import lifted, pre_grasp
from ..scripted.manipulator import (
    CLOSED,
    OPEN,
    START_IN_COLLISION,
    ScriptedManipulator,
    StepRecord,
    _after_undo,
    _Checks,
    _Failed,
    _NoReach,
    _numbers,
    _offset_cm,
    _opening_of,
    _Refused,
    line_down_duration_s,
)
from .client import (
    GRIPPER_NAME,
    MAX_POINTS,
    MIN_POINTS,
    GraspGenXError,
    GraspReply,
    Health,
    ask_health,
    infer_grasps,
    require_gripper,
    service_from,
)
from .frames import MIN_SCORE, TOP_COUNT, Candidate, best_candidates

logger = logging.getLogger(__name__)

# The highest share of the approach that may point up: it keeps grasps from
# above and from the side. It is not 0: the approach comes from the
# quaternion of the grasp, and a level approach gets a rounding error of
# about 1e-16 there.
MAX_APPROACH_UP = 1e-6
# How far back along its approach from the grasp pose the plan ends: more
# than the planner's clearance, 4.1 cm, from what is under the item.
ENTRY_M = 0.06
# How far above the surface under the item the box around the open gripper
# stays at the grasp pose. The boxes (`frames.GRIPPER_BOXES`) hold the
# gripper with a margin of their own.
SURFACE_MARGIN_M = 0.005
# The point index of a refusal by the surface check, which comes before
# the reach test of any point.
SURFACE_REFUSAL = -1


@dataclass(frozen=True)
class _GraspReach:
    """A kept grasp the arm reaches: the pose it reaches, its rank among
    the kept grasps (1 the best), the entry point `entry_m` back along its
    approach, the move that takes the arm to the entry point (the plan, or
    one move_arm without the planner), and what undoes the planning
    scene."""

    candidate: Candidate
    rank: int
    entry: Vec3
    go_to_entry: Callable[[CancelToken], Awaitable[None]]
    abandon: Callable[[], Awaitable[None]]


class GraspGenXManipulator(ScriptedManipulator):
    name = "graspgenx"

    def __init__(
        self,
        *,
        infer: Optional[Callable[[np.ndarray], GraspReply]] = None,
        health: Optional[Callable[[], Health]] = None,
        min_score: float = MIN_SCORE,
        count: int = TOP_COUNT,
        entry_m: float = ENTRY_M,
        **scripted,
    ) -> None:
        """`infer` gives the grasps of a cloud and `health` what the service
        serves, each a blocking call; the grasp service of the environment
        (`service_from`) gives the one not passed. A ValueError there
        refuses the model before any grab."""
        # The scripted base takes a proposer for its own grab, which this
        # class replaces (`_grab`): the CentreProposer is never asked.
        super().__init__(CentreProposer(), **scripted)
        if infer is None or health is None:
            service = service_from()
            infer = infer or partial(infer_grasps, service=service)
            health = health or partial(ask_health, service)
        self._infer = infer
        self._health = health
        # The check of the service that start() runs in the background.
        self._service_check: Optional[asyncio.Future] = None
        self._min_score = min_score
        self._count = count
        self._entry_m = entry_m

    async def start(self, senses: Senses) -> None:
        """Starts the scripted base, then checks the grasp service in the
        background (`check_service`) and logs the answer or the fault. A
        grab does not wait for it."""
        await super().start(senses)
        self._service_check = asyncio.ensure_future(self._log_service())

    async def check_service(self) -> Health:
        """What `GET /health` of the grasp service gives, asked in a thread
        of its own. A GraspGenXError when the service does not answer, or
        does not serve `client.GRIPPER_NAME`."""
        health = await in_daemon_thread(self._ask_health)
        require_gripper(health, GRIPPER_NAME)
        return health

    def _ask_health(self) -> Health:
        """The blocking `GET /health`, for a thread of its own."""
        return self._health()

    async def _log_service(self) -> None:
        """The check of start(). Its fault is logged and fails no grab."""
        try:
            health = await self.check_service()
        except GraspGenXError as error:
            logger.warning("GraspGenX grasp service check at the start failed: %s", error)
            return
        logger.info("GraspGenX grasp service answers and serves the grippers %s", ", ".join(health.grippers))

    async def _grab(
        self, item: Item, gripper: Gripper, max_effort: float, cancel: CancelToken, reports: GrabReports,
        notes: list[str], steps: list[StepRecord],
    ) -> Outcome:
        self._require_started()
        candidates = await self._ask_graspgenx(item, gripper, cancel)
        opening_before = _opening_of(self._limb_states.latest, gripper.name)
        await reports.plan()
        await self._grip(gripper.name, OPEN, 0.0, cancel)
        try:
            reach = await self._first_reachable(item, gripper, candidates, cancel, notes)
        except _Failed as failure:
            # The arm has not moved: the jaws go back as they were.
            raise await self._put_jaws_back(failure, gripper, opening_before, cancel, notes) from None
        logger.info(
            "GraspGenX grasp taken for item '%s': grasp %d of %d: %s", item.item_id, reach.rank, len(candidates), reach.candidate.describe(),
        )
        point, orientation = reach.candidate.position, reach.candidate.orientation
        lift = lifted(point, self.lift_m)
        try:
            await reports.move_near()
            await reach.go_to_entry(cancel)
        except _Failed as failure:
            await reach.abandon()
            raise await self._put_jaws_back_where_moved(failure, gripper, opening_before, cancel, notes) from None
        except Cancelled:
            await reach.abandon()
            raise
        # From the entry point on, a step that fails opens the jaws and goes
        # back the way the arm came in, to the entry point; once the lift
        # ended, the jaws open at the lifted point.
        back_to, back_words = reach.entry, "the entry point"
        try:
            await reports.grasp_along_approach()
            await self._move_in(gripper.arm, reach.entry, point, orientation, cancel, notes)
            closed, closed_at = await self._close_and_judge(gripper, max_effort, point, "the GraspGenX grasp point", cancel, notes)
            await self._move(gripper.arm, lift, orientation, cancel)
            back_to, back_words = lift, "the lifted point"
            return await self._judge_after_lift(item, gripper, closed, closed_at, cancel, notes, steps)
        except _Failed as failure:
            await reach.abandon()
            if failure.stopped:
                raise
            undone = await self._retreat(gripper, back_to, orientation, cancel)
            raise _after_undo(
                failure, undone, notes, undo=f"the retreat to {back_words}", done=f"opened and moved to {back_words}",
            ) from None
        except Cancelled:
            await reach.abandon()
            raise

    async def _ask_graspgenx(self, item: Item, gripper: Gripper, cancel: CancelToken) -> list[Candidate]:
        """The kept grasps of `item`, the highest score first, each logged.
        A `_Failed` with the cause when the item has too few points, the
        service does not answer or answers with an error, or no grasp is
        kept. A cancel ends the wait at once, the thread of the call left
        to end by itself, at the latest at the deadline of the call."""
        if item.points is None or len(item.points) == 0:
            raise _Failed(f"item '{item.item_id}' has no depth points for GraspGenX: identify it first")
        points = item.points
        if len(points) < MIN_POINTS:
            raise _Failed(
                f"item '{item.item_id}' has {len(points)} depth points, and GraspGenX takes {MIN_POINTS} or more: the look saw too little of it"
            )
        try:
            reply = await until(cancel.wait(), in_daemon_thread(self._ask_service, points))
        except (GraspGenXError, ValueError) as error:
            raise _Failed(f"GraspGenX gave no answer: {error}") from None
        cancel.check()
        upright = np.array([approach_up(orientation) <= MAX_APPROACH_UP for orientation in reply.orientations], dtype=bool)
        scores = np.where(upright, reply.scores, -1.0)
        candidates = best_candidates(reply.positions, reply.orientations, scores, min_score=self._min_score, count=self._count)
        logger.info(
            "GraspGenX for item '%s': %d points sent, %d grasps back in %.0f ms, %d of score %.2f or more not from below, %d kept",
            item.item_id, min(len(points), MAX_POINTS), len(reply.scores), reply.infer_ms,
            int(((reply.scores >= self._min_score) & upright).sum()), self._min_score, len(candidates),
        )
        for rank, candidate in enumerate(candidates, start=1):
            logger.info("GraspGenX grasp %d of %d for item '%s' (robot frame, tcp): %s", rank, len(candidates), item.item_id, candidate.describe())
        if not candidates:
            raise _Failed(
                f"GraspGenX gave no grasp of score {self._min_score:.2f} or more that does not come from below, of {len(reply.scores)}"
            )
        return candidates

    async def _move_in(self, arm: str, entry: Vec3, point: Vec3, orientation: Quat, cancel: CancelToken, notes: list[str]) -> None:
        """The move from the entry point into the grasp pose along the
        approach, as the line down of the scripted grab: at
        `line_down_speed_m_s`, and it stops on contact with
        `line_down_contact_gap_m`. The jaws then close where it stopped."""
        moved = await self._move(
            arm, point, orientation, cancel,
            duration_s=line_down_duration_s(entry, point, self.line_down_speed_m_s), contact_gap_m=self.line_down_contact_gap_m,
        )
        on_contact = ", on contact" if moved.ended_on_contact else ""
        notes.append(f"moved in {_offset_cm(moved.final_position, point)} from the grasp point{on_contact}")

    def _ask_service(self, points: np.ndarray) -> GraspReply:
        """The blocking call to the grasp service, for a thread of its own."""
        return self._infer(points)

    async def _first_reachable(
        self, item: Item, gripper: Gripper, candidates: list[Candidate], cancel: CancelToken, notes: list[str],
    ) -> _GraspReach:
        """The first of `candidates` the arm reaches, each tried as it is and
        then turned a half turn. A `_Failed` with the refusals when none
        reaches. The scene is put back on each failure, and on a stop or a
        cancel of a reach test."""
        planner = self._robot.has_planner
        arm = await self._planner_arm(gripper) if planner else None
        object_id = await self._add_item_object(item, arm) if planner else None
        try:
            candidate, rank, entry, plan, jaws_closed = await self._first_reached_with_jaws(item, gripper, arm, candidates, cancel, notes)
        except (_Failed, Cancelled):
            await self._remove_item_object(object_id)
            raise

        async def go_to_entry(cancel: CancelToken) -> None:
            if plan is None:
                await self._move(gripper.arm, entry, candidate.orientation, cancel)
                return
            await self._run_plan(gripper.arm, plan, cancel)
            if jaws_closed:
                await self._open_at_entry(arm, gripper, entry, candidate.orientation, cancel, notes)

        return _GraspReach(candidate, rank, entry, go_to_entry, lambda: self._remove_item_object(object_id))

    async def _first_reached_with_jaws(
        self, item: Item, gripper: Gripper, arm: Optional[ArmDescription], candidates: list[Candidate], cancel: CancelToken,
        notes: list[str],
    ) -> tuple[Candidate, int, Vec3, Optional[JointPlan], bool]:
        """`_first_reached` with the jaws open, and true when the jaws closed.
        When the planner refuses the start with the jaws open, the second
        path of the scripted grab: the jaws close, as a grab takes a
        gripper that holds nothing, and the tests run again. The jaws then
        open at the entry point (`_open_at_entry`)."""
        try:
            return (*await self._first_reached(item, gripper, arm, candidates, cancel, notes), False)
        except _NoReach as refused:
            if not refused.start_refused:
                raise
            notes.append(f"with the jaws open, {refused.message}")
        notes.append("the second path: the jaws close for the transit and open at the entry point")
        await self._grip(gripper.name, CLOSED, 0.0, cancel)
        try:
            return (*await self._first_reached(item, gripper, arm, candidates, cancel, notes), True)
        except _NoReach as closed:
            raise _Failed(f"with the jaws open and with the jaws closed, {closed.message}") from None

    async def _open_at_entry(
        self, arm: ArmDescription, gripper: Gripper, entry: Vec3, orientation: Quat, cancel: CancelToken, notes: list[str],
    ) -> None:
        """The end of the second path at the entry point: the jaws open
        fully, then the planner must find the arm clear where it stands, the
        open jaws included: a plan_cartesian_path with the collision check
        from where the arm stands to the entry point itself. Any answer but
        a full path fails the grab there with the planner's words: the plan
        of the transit examined the closed hand alone."""
        await self._grip(gripper.name, OPEN, 0.0, cancel)
        checked = await self._robot.plan_cartesian_path(arm.name, arm.grasp_link, [(entry, orientation)], avoid_collisions=True)
        cancel.check()
        if checked.cancelled:
            raise _Failed(checked.message or "plan_cartesian_path was cancelled", stopped=True)
        if checked.completed:
            notes.append("the jaws opened at the entry point, and the planner finds the arm clear there")
            return
        where = f"at the entry point {_numbers(entry)} with the jaws of gripper '{gripper.name}' open"
        words = checked.words or "plan_cartesian_path gave no answer"
        if checked.failure_kind == START_IN_COLLISION:
            raise _Failed(f"the planner does not find the arm clear {where}: {words}")
        raise _Failed(f"the planner cannot tell whether the arm is clear {where}: {words}")

    async def _first_reached(
        self, item: Item, gripper: Gripper, arm: Optional[ArmDescription], candidates: list[Candidate], cancel: CancelToken,
        notes: list[str],
    ) -> tuple[Candidate, int, Vec3, Optional[JointPlan]]:
        """The reach test of each of `candidates` in order, each as it is and
        then turned a half turn: the first pose that passes, its rank (1 the
        first of `candidates`), its entry point and its plan (none without
        the planner). A pose whose open gripper
        would stand less than `SURFACE_MARGIN_M` above the surface under the
        item is refused before any plan. Each test is logged. A `_Failed`
        with the count of each kind of refusal when none passes, and at once
        when the planner refuses the start: the start is where the arm
        stands, the same for each pose."""
        checks = _Checks()
        surface_z = surface_under(item)
        refusals: dict[str, int] = {}
        poses = [(rank, pose) for rank, candidate in enumerate(candidates, start=1) for pose in (candidate, candidate.half_turned())]
        for rank, pose in poses:
            entry = pre_grasp(pose.position, pose.orientation, self._entry_m)
            above = pose.lowest_z - surface_z
            refused, plan = await self._reach_test(pose, entry, above, gripper, arm, cancel, checks)
            name = f"grasp {rank}{', turned a half turn,' if pose.turned else ''}"
            logger.info(
                "GraspGenX reach test of %s of %d for item '%s': %s (score %.3f, approach z %.2f, %.1f cm above the surface)",
                name, len(candidates), item.item_id, "reached" if refused is None else f"no plan: {refused.words}",
                pose.score, pose.approach[2], 100 * above,
            )
            if refused is None:
                notes.append(f"GraspGenX {name} planned, {_numbers(pose.orientation)} ({checks})")
                return pose, rank, entry, plan
            if refused.start_refused:
                raise _NoReach(f"the planner refuses the start where the arm stands ({checks}): {refused.words}", start_refused=True)
            kind = refusal_kind(refused, planned=arm is not None)
            refusals[kind] = refusals.get(kind, 0) + 1
        counts = ", ".join(f"{count} {kind}" for kind, count in refusals.items())
        raise _Failed(
            f"the arm reaches none of the {len(candidates)} GraspGenX grasps, each tried as it is and turned a half turn ({checks}): {counts}"
        )

    async def _reach_test(
        self, pose: Candidate, entry: Vec3, above_surface_m: float, gripper: Gripper, arm: Optional[ArmDescription],
        cancel: CancelToken, checks: _Checks,
    ) -> tuple[Optional[_Refused], Optional[JointPlan]]:
        """The reach test of one pose whose open gripper stands
        `above_surface_m` above the surface under the item: a refusal when
        that is less than `SURFACE_MARGIN_M`, else the reach of the entry
        point, the grasp and the lifted point. The refusal, none when it
        passes, and the plan (none without the planner)."""
        if above_surface_m < SURFACE_MARGIN_M:
            return _Refused(SURFACE_REFUSAL, f"the open gripper stands {100 * above_surface_m:.1f} cm from the surface under the item"), None
        points = (entry, pose.position, lifted(pose.position, self.lift_m))
        if arm is not None:
            return await self._planned_reach(arm, points, pose.orientation, cancel, checks)
        return await self._checked_reach(gripper.arm, points, pose.orientation, cancel, checks)


def surface_under(item: Item) -> float:
    """The height the open gripper keeps above: the lowest depth point of
    `item`. The surface under the item is lower, so the check is on the
    safe side. The bottom of the item's shape is not used: the surface
    that the look finds under an item can be lower than the table."""
    return float(np.min(np.asarray(item.points)[:, 2]))


POINT_NAMES = ("the entry point", "the grasp point", "the lifted point")


def refusal_kind(refused: _Refused, *, planned: bool) -> str:
    """The kind of a reach refusal, for the count in the failure: the
    surface check; with the planner, the plan to the entry point with the
    planner's failure kind, or the line in and up; without it, the point
    that check_arm_move has no plan for."""
    if refused.point == SURFACE_REFUSAL:
        return "too near the surface"
    if not planned:
        return f"no move to {POINT_NAMES[refused.point]}"
    if refused.point > 0:
        return "no straight line in and up"
    return f"no plan to the entry point ({refused.kind})" if refused.kind else "no plan to the entry point"


def approach_up(orientation) -> float:
    """How much the approach of a grasp, the tcp +Z, points up: the z of the
    unit approach that the quaternion [x, y, z, w] `orientation` gives, in
    the frame of the grasp."""
    return float(rotate(tuple(float(value) for value in orientation), (0.0, 0.0, 1.0))[2])
