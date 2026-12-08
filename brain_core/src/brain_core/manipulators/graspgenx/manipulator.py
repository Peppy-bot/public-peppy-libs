"""The GraspGenX manipulator: `manipulation_model: "graspgenx"`. No model
call of the brain's own: a grab asks a GraspGenX server for grasps on the
item's depth points and moves the arm straight to one of them.

A grab:

1. sends the item's depth points (`Item.points`, robot frame, from the look
   that last saw it) to the GraspGenX server, in a thread of its own so
   the event loop runs on;
2. keeps the grasps of confidence `min_score` or more whose approach does
   not point up (a grasp from below meets the table), and of those the
   `count` whose approach points down the most, the higher score first
   between two alike (the arm reaches a grasp from above far more often
   than one from the side), each turned into the tcp pose
   (`frames.T_FIX`); logs each kept grasp and writes the record of the
   call (`record.py`);
3. opens the jaws fully: GraspGenX proposes grasps for the open gripper;
4. takes the first kept grasp the arm reaches: with the motion planner, a
   plan_joint_path to the entry point, `entry_m` back along the grasp's own
   approach, and a reach test of the line from there into the grasp pose
   and up to the lifted point, the item's object in the planning scene with
   the gripper links let touch it; without it, check_arm_move of the entry,
   the grasp and the lifted point. The planner refuses a goal where the arm
   stands nearer than its clearance (4.1 cm) to the map, and at the grasp
   pose the fingertips stand nearer than that to the table under the item:
   so the plan ends at the entry point;
5. runs that plan (or one move_arm), moves straight into the grasp pose
   along its approach, closes with the goal's `max_effort`, lifts straight
   up `lift_m`, and judges the hold as the scripted grab does.

There is no search of rolls, no alignment and no slow line down. A step that
fails after the arm reached the grasp opens the jaws and lifts. An item with
no depth points, a server that does not answer, no kept grasp, or no kept
grasp the arm reaches, gives the scripted grab instead, and the log says
why. A place and a drop are the scripted ones, with no aligner, so no model
is called in a grab, a place or a drop.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import numpy as np

from ...perception.perceiver import in_daemon_thread
from ...ports import Cancelled, CancelToken, Gripper, Item, Outcome, Vec3
from ...stages import GrabReports
from ..scripted.centre_proposer import CentreProposer
from ..scripted.grasp import lifted, pre_grasp
from ..scripted.manipulator import (
    CLOSED,
    OPEN,
    ScriptedManipulator,
    StepRecord,
    _Checks,
    _Failed,
    _numbers,
    _offset_cm,
    _opening_of,
)
from .client import GraspGenXError, GraspReply, address_from, infer_grasps
from .frames import MIN_SCORE, TOP_COUNT, Candidate, best_candidates
from .record import record_dir_from, write_record

logger = logging.getLogger(__name__)

# The highest share of the approach that may point up: 0 keeps grasps from
# above and from the side.
MAX_APPROACH_UP = 0.0
# How far back along its approach from the grasp pose the plan ends: more
# than the planner's clearance, 4.1 cm, from what is under the item.
ENTRY_M = 0.06


class GraspGenXManipulator(ScriptedManipulator):
    name = "graspgenx"

    def __init__(
        self,
        *,
        infer: Optional[Callable[[np.ndarray], GraspReply]] = None,
        record_dir=None,
        min_score: float = MIN_SCORE,
        count: int = TOP_COUNT,
        entry_m: float = ENTRY_M,
        now_ns: Callable[[], int] = time.time_ns,
        **scripted,
    ) -> None:
        super().__init__(CentreProposer(), **scripted)
        address = address_from()
        self._infer = infer if infer is not None else (lambda points: infer_grasps(points, address=address))
        self._record_dir = record_dir if record_dir is not None else record_dir_from()
        self._min_score = min_score
        self._count = count
        self._entry_m = entry_m
        self._now_ns = now_ns

    async def _grab(
        self, item: Item, gripper: Gripper, max_effort: float, cancel: CancelToken, reports: GrabReports,
        notes: list[str], steps: list[StepRecord],
    ) -> Outcome:
        self._require_started()
        candidates = await self._ask_graspgenx(item, gripper, notes)
        cancel.check()
        if not candidates:
            return await self._scripted_grab(item, gripper, max_effort, cancel, reports, notes, steps)
        opening_before = _opening_of(self._limb_states.latest, gripper.name)
        await reports.plan()
        await self._grip(gripper.name, OPEN, 0.0, cancel)
        reach = await self._first_reachable(item, gripper, candidates, cancel, notes)
        if reach is None:
            await self._grip(gripper.name, min(OPEN, max(CLOSED, opening_before)), 0.0, cancel)
            return await self._scripted_grab(item, gripper, max_effort, cancel, reports, notes, steps)
        candidate, go, abandon = reach
        point, orientation = candidate.position, candidate.orientation
        lift = lifted(point, self.lift_m)
        try:
            await reports.move_above()
            await go(cancel)
        except _Failed as failure:
            await abandon()
            raise await self._put_jaws_back_where_moved(failure, gripper, opening_before, cancel, notes) from None
        except Cancelled:
            await abandon()
            raise
        try:
            await reports.grasp()
            return await self._close_and_lift(item, gripper, max_effort, point, orientation, lift, cancel, notes)
        except _Failed as failure:
            await abandon()
            if failure.stopped:
                raise
            undone = await self._retreat(gripper, lift, orientation, cancel)
            if undone is not None:
                notes.append(f"the lift after the failure stopped short: {undone.message}")
                raise _Failed(f"{failure.message}; the lift after it failed: {undone.message}") from None
            notes.append("opened and lifted")
            raise
        except Cancelled:
            await abandon()
            raise

    async def _scripted_grab(self, item, gripper, max_effort, cancel, reports, notes, steps) -> Outcome:
        notes.append("the scripted grab instead")
        return await super()._grab(item, gripper, max_effort, cancel, reports, notes, steps)

    async def _ask_graspgenx(self, item: Item, gripper: Gripper, notes: list[str]) -> list[Candidate]:
        """The kept grasps of `item`, best first, each logged, and the record
        of the call written; none when the item has no points, the server
        does not answer, or no grasp passes, which `notes` says."""
        if item.points is None or len(item.points) == 0:
            notes.append("GraspGenX: the item has no depth points, identify it first")
            return []
        points = np.asarray(item.points, dtype=np.float32)
        try:
            reply = await in_daemon_thread(self._ask_server, points)
        except (GraspGenXError, ValueError) as error:
            logger.warning("GraspGenX for item '%s': no answer: %s", item.item_id, error)
            notes.append(f"GraspGenX gave no answer: {error}")
            return []
        up = np.array([approach_up(grasp) for grasp in reply.grasps], dtype=np.float64)
        upright = up <= MAX_APPROACH_UP
        scores = np.where(upright, reply.confidences, -1.0)
        # The arm reaches a grasp from above far more often than one from
        # the side: the most downward approaches first.
        candidates = best_candidates(reply.grasps, scores, min_score=self._min_score, count=self._count, preference=np.round(-up, 2))
        logger.info(
            "GraspGenX for item '%s': %d points sent, %d grasps back in %.0f ms, %d of score %.2f or more not from below, %d kept",
            item.item_id, len(points), len(reply.grasps), reply.infer_ms,
            int(((reply.confidences >= self._min_score) & upright).sum()), self._min_score, len(candidates),
        )
        for rank, candidate in enumerate(candidates, start=1):
            logger.info("GraspGenX grasp %d of %d for item '%s' (robot frame, tcp): %s", rank, len(candidates), item.item_id, candidate.describe())
        try:
            path = write_record(self._record_dir, self._now_ns(), item.item_id, gripper.name, points, reply, candidates)
            logger.info("GraspGenX record of item '%s': %s", item.item_id, path)
        except OSError as error:
            logger.warning("GraspGenX record of item '%s' not written: %s", item.item_id, error)
        if not candidates:
            notes.append(f"GraspGenX gave no grasp of score {self._min_score:.2f} or more")
        return candidates

    def _ask_server(self, points: np.ndarray) -> GraspReply:
        """The blocking call to the server, for a thread of its own."""
        return self._infer(points)

    async def _first_reachable(self, item: Item, gripper: Gripper, candidates: list[Candidate], cancel: CancelToken, notes: list[str]):
        """The first of `candidates` the arm reaches, with the moves that take
        the arm into it (to the entry point, then straight in) and what
        undoes the planning scene; none when no candidate reaches, which
        `notes` says, the scene put back."""
        checks = _Checks()
        planner = self._robot.has_planner
        arm = await self._planner_arm(gripper) if planner else None
        object_id = await self._add_item_object(item, arm) if planner else None
        for rank, candidate in enumerate(candidates, start=1):
            point, orientation = candidate.position, candidate.orientation
            entry = pre_grasp(point, orientation, self._entry_m)
            points = (entry, point, lifted(point, self.lift_m))
            if planner:
                refused, plan = await self._planned_reach(arm, points, orientation, cancel, checks)
            else:
                refused, plan = await self._checked_reach(gripper.arm, points, orientation, cancel, checks)
            if refused is not None:
                notes.append(f"GraspGenX grasp {rank} has no plan: {refused.words}")
                continue
            notes.append(f"GraspGenX grasp {rank} planned, {_numbers(orientation)} ({checks})")

            async def go(cancel: CancelToken, plan=plan, entry=entry, point=point, orientation=orientation) -> None:
                if plan is not None:
                    await self._run_plan(gripper.arm, plan, cancel)
                else:
                    await self._move(gripper.arm, entry, orientation, cancel)
                await self._move(gripper.arm, point, orientation, cancel)

            return candidate, go, lambda: self._remove_item_object(object_id)
        await self._remove_item_object(object_id)
        return None

    async def _close_and_lift(
        self, item: Item, gripper: Gripper, max_effort: float, point: Vec3, orientation, lift: Vec3, cancel: CancelToken, notes: list[str],
    ) -> Outcome:
        """Closes at the grasp, judges, lifts to `lift`, judges again, as the
        scripted grab does after its line down."""
        closed = await self._grip(gripper.name, CLOSED, max_effort, cancel)
        closed_at = self._arm_position(gripper.arm)
        notes.append(f"limb_state at the close {_offset_cm(closed_at, point)} from the GraspGenX grasp point")
        notes.append(f"closed at {closed:.3f}")
        if closed < self.hold_opening_min:
            raise _Failed(f"gripper '{gripper.name}' closed on nothing")
        await self._move(gripper.arm, lift, orientation, cancel)
        after = await self._snapshot_after(self._limb_states.latest, cancel)
        opening = _opening_of(after, gripper.name)
        notes.append(f"{opening:.3f} after the lift")
        if self._slipped(closed, opening):
            raise _Failed(f"item '{item.item_id}' slipped while lifting")
        notes.append("held")
        return Outcome(True, closed_at=closed_at)


def approach_up(grasp: np.ndarray) -> float:
    """How much the approach of a GraspGenX grasp, its +Z, points up: the z
    of the unit approach in the frame of the grasp."""
    return float(np.asarray(grasp)[2, 2])


