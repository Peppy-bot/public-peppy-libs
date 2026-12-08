"""The GraspGenX manipulator: `manipulation_model: "graspgenx"`. No model
call of the brain's own: a grab asks a GraspGenX server for grasps on the
item's depth points and moves the arm straight to one of them.

A grab:

1. sends the item's depth points (`Item.points`, robot frame, from the look
   that last saw it) to the GraspGenX server, in a thread of its own so
   the event loop runs on. start() sends a warm-up call in the background,
   since the first call after the server starts warms CUDA up; a grab
   waits for it. A call gets
   `client.TIMEOUT_MS` (30 s) until the server has answered one, then
   `client.WARM_TIMEOUT_MS` (5 s). A stop ends the wait at once;
2. keeps the grasps of confidence `min_score` or more whose approach does
   not point up (a grasp from below meets the table), the `count` of the
   highest score, the highest first: the direction of the approach gives no
   preference. Each becomes the tcp pose (`frames.T_FIX`). It logs each
   kept grasp and, when GRASPGENX_RECORD_DIR names a folder, writes the
   record of the call (`record.py`);
3. opens the jaws fully: GraspGenX proposes grasps for the open gripper;
4. takes the first kept grasp the arm reaches, each tried as it is and then
   turned a half turn about its approach (a gripper with two fingers holds
   the same grasp after a half turn, and the arm can reach one of the two
   and not the other). A pose is refused first when the boxes around the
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
points than the server takes (`client.MIN_POINTS`), the server does not answer, no grasp is kept, or the arm reaches no
kept grasp (the count of each kind of refusal, the jaws put back as they
were). It never becomes a grab of another kind. Its outcome has no step
records: the steps of the scripted grab (the carry, the align step, the
descent) are not its steps.

A place and a drop are the scripted ones, with no aligner, so no model is
called in a grab, a place or a drop. They go from above: an item that the
hand took from the side turns with the hand.

`client.GRIPPER_NAME` and `frames.T_FIX` are of the OpenArm v2 gripper
alone.
"""

from __future__ import annotations

import asyncio
import logging
import time
from functools import partial
from dataclasses import dataclass
from typing import Awaitable, Callable, Optional

import numpy as np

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
    MIN_POINTS,
    TIMEOUT_MS,
    WARM_TIMEOUT_MS,
    GraspGenXError,
    GraspGenXNoReply,
    GraspReply,
    address_from,
    infer_grasps,
)
from .frames import MIN_SCORE, TOP_COUNT, Candidate, best_candidates
from .record import record_dir_from, write_record

logger = logging.getLogger(__name__)

# The highest share of the approach that may point up: 0 keeps grasps from
# above and from the side.
MAX_APPROACH_UP = 0.0
# How far back along its approach from the grasp pose the plan ends: more
# than the planner's clearance, 4.1 cm, from what is under the item.
ENTRY_M = 0.06
# The cloud of the warm-up call: 256 points on a 3 cm ball, more than the
# server's `client.MIN_POINTS`.
WARM_UP_POINTS = (
    0.4 + 0.03 * np.array([[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in np.linspace(0.2, 2.9, 16) for p in np.linspace(0.0, 5.9, 16)])
).astype(np.float32)
# How far above the surface under the item the box around the open gripper
# stays at the grasp pose. The boxes (`frames.GRIPPER_BOXES`) hold the
# gripper with a margin of their own.
SURFACE_MARGIN_M = 0.005
# The point index of a refusal by the surface check, which comes before
# the reach test of any point.
SURFACE_REFUSAL = -1


@dataclass(frozen=True)
class _GraspReach:
    """A kept grasp the arm reaches: the pose it reaches, the entry point
    `entry_m` back along its approach, the move that takes the arm to the
    entry point (the plan, or one move_arm without the planner), and what
    undoes the planning scene."""

    candidate: Candidate
    entry: Vec3
    go_to_entry: Callable[[CancelToken], Awaitable[None]]
    abandon: Callable[[], Awaitable[None]]


class GraspGenXManipulator(ScriptedManipulator):
    name = "graspgenx"

    def __init__(
        self,
        *,
        infer: Optional[Callable[..., GraspReply]] = None,
        record_dir=None,
        min_score: float = MIN_SCORE,
        count: int = TOP_COUNT,
        entry_m: float = ENTRY_M,
        now_ns: Callable[[], int] = time.time_ns,
        **scripted,
    ) -> None:
        # The scripted base takes a proposer for its own grab, which this
        # class replaces (`_grab`): the CentreProposer is never asked.
        super().__init__(CentreProposer(), **scripted)
        if infer is None:
            # A ValueError here, for a GRASPGENX_ADDRESS ZMQ cannot take,
            # refuses the model before any grab.
            infer = partial(infer_grasps, address=address_from())
        self._infer = infer
        self._record_dir = record_dir if record_dir is not None else record_dir_from()
        # The warm-up call that start() sends, and whether the server has
        # answered a call yet.
        self._warming: Optional[asyncio.Future] = None
        self._answered = False
        self._min_score = min_score
        self._count = count
        self._entry_m = entry_m
        self._now_ns = now_ns

    async def start(self, senses: Senses) -> None:
        """Starts the scripted base, then sends the server a warm-up call in
        the background, so that the first grab does not wait for CUDA to
        warm up."""
        await super().start(senses)
        self._warming = asyncio.ensure_future(self._warm_up())

    async def _warm_up(self) -> None:
        """The warm-up call. Its fault is logged and fails no grab: the
        next call gets the long timeout, since the server has not
        answered."""
        started = time.monotonic()
        try:
            await self._call_server(WARM_UP_POINTS, TIMEOUT_MS)
        except Exception as error:  # noqa: BLE001 - the warm-up never fails a grab: each fault is logged
            logger.warning("GraspGenX warm-up call failed: %r", error)
            return
        logger.info("GraspGenX warm-up call: answered in %.1f s", time.monotonic() - started)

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
        """The kept grasps of `item`, the highest score first, each logged,
        and the record of the call written. A `_Failed` with the cause when
        the item has no points, the server does not answer, or no grasp is
        kept. A grab while the warm-up call runs waits for it. The call of
        a grab gets
        `WARM_TIMEOUT_MS` once the server has answered a call, and
        `TIMEOUT_MS` before: that call warms the server up. A cancel ends
        either wait at once, the thread of the call left to end by itself."""
        if item.points is None or len(item.points) == 0:
            raise _Failed(f"item '{item.item_id}' has no depth points for GraspGenX: identify it first")
        points = item.points
        if len(points) < MIN_POINTS:
            raise _Failed(
                f"item '{item.item_id}' has {len(points)} depth points, and GraspGenX takes {MIN_POINTS} or more: the look saw too little of it"
            )
        if self._warming is not None and not self._warming.done():
            await until(cancel.wait(), asyncio.shield(self._warming))
            cancel.check()
        timeout_ms = WARM_TIMEOUT_MS if self._answered else TIMEOUT_MS
        try:
            reply = await until(cancel.wait(), self._call_server(points, timeout_ms))
        except (GraspGenXError, ValueError) as error:
            raise _Failed(f"GraspGenX gave no answer: {error}") from None
        cancel.check()
        upright = np.array([approach_up(grasp) <= MAX_APPROACH_UP for grasp in reply.grasps], dtype=bool)
        scores = np.where(upright, reply.confidences, -1.0)
        candidates = best_candidates(reply.grasps, scores, min_score=self._min_score, count=self._count)
        logger.info(
            "GraspGenX for item '%s': %d points sent, %d grasps back in %.0f ms, %d of score %.2f or more not from below, %d kept",
            item.item_id, len(points), len(reply.grasps), reply.infer_ms,
            int(((reply.confidences >= self._min_score) & upright).sum()), self._min_score, len(candidates),
        )
        for rank, candidate in enumerate(candidates, start=1):
            logger.info("GraspGenX grasp %d of %d for item '%s' (robot frame, tcp): %s", rank, len(candidates), item.item_id, candidate.describe())
        self._write_record(item, gripper, points, reply, candidates)
        if not candidates:
            raise _Failed(
                f"GraspGenX gave no grasp of score {self._min_score:.2f} or more that does not come from below, of {len(reply.grasps)}"
            )
        return candidates

    async def _call_server(self, points: np.ndarray, timeout_ms: int) -> GraspReply:
        """The call to the server in a thread of its own. Any reply, an
        error reply too, tells that the server has answered a call."""
        try:
            reply = await in_daemon_thread(self._ask_server, points, timeout_ms)
        except GraspGenXNoReply:
            raise
        except Exception:
            self._answered = True
            raise
        self._answered = True
        return reply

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

    def _ask_server(self, points: np.ndarray, timeout_ms: int) -> GraspReply:
        """The blocking call to the server, for a thread of its own."""
        return self._infer(points, timeout_ms=timeout_ms)

    def _write_record(self, item: Item, gripper: Gripper, points, reply: GraspReply, candidates: list[Candidate]) -> None:
        """Writes the record of the call when GRASPGENX_RECORD_DIR names a
        folder."""
        if self._record_dir is None:
            return
        try:
            path = write_record(self._record_dir, self._now_ns(), item.item_id, gripper.name, points, reply, candidates)
            logger.info("GraspGenX record of item '%s': %s", item.item_id, path)
        except OSError as error:
            logger.warning("GraspGenX record of item '%s' not written: %s", item.item_id, error)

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
            candidate, entry, plan, jaws_closed = await self._first_reached_with_jaws(item, gripper, arm, candidates, cancel, notes)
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

        return _GraspReach(candidate, entry, go_to_entry, lambda: self._remove_item_object(object_id))

    async def _first_reached_with_jaws(
        self, item: Item, gripper: Gripper, arm: Optional[ArmDescription], candidates: list[Candidate], cancel: CancelToken,
        notes: list[str],
    ) -> tuple[Candidate, Vec3, Optional[JointPlan], bool]:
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
    ) -> tuple[Candidate, Vec3, Optional[JointPlan]]:
        """The reach test of each of `candidates` in order, each as it is and
        then turned a half turn: the first pose that passes, its entry point
        and its plan (none without the planner). A pose whose open gripper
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
                return pose, entry, plan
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


def approach_up(grasp: np.ndarray) -> float:
    """How much the approach of a GraspGenX grasp, its +Z, points up: the z
    of the unit approach in the frame of the grasp."""
    return float(np.asarray(grasp)[2, 2])
