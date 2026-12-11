"""The only part of the brain that talks to the backbone and to the motion
planner. One call per limb_motion move, each returning how the move ended,
and the goals in flight remembered so a stop can cancel them whatever
backend asked for them. A stop also cancels each goal sent before it once
that goal's acceptance reaches the brain. `check_arm_move` asks whether a
move has a plan and moves nothing, so a stop has nothing of it to cancel.

The motion planner is optional: `has_planner` says whether the brain
consumes it and the launcher bound its slot. Without it the brain moves by
move_arm lines alone.

Every command leaves its frame out, for the robot frame, and its timestamp,
for the latest time: the brain holds every place in the robot frame, so its
backbone and its planner place each one where the robot frame stands when
they take the command. Each pose of a result, in the robot
frame as its contract gives it, is parsed through control_core_py's
geometry.

The backbone plans and governs every move, so nothing here checks
collisions or limits: a target the backbone cannot reach comes back as a
failed or refused goal with its failure kind, `unreachable`, which the
caller reports in its own result. A move that gives no result within
`result_timeout_s` is cancelled and reported as lost, so the arm does not
keep going unwatched.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any, Optional, Sequence

from control_core_py.geometry import Pose, quaternion_of_yaw

from .ports import ItemShape, Quat, Vec3

GOAL_TIMEOUT_S = 5.0
# The longest a move may take, the longest duration and settle timeout the
# limb_motion contract admits together, and 5 s for its result to arrive.
RESULT_TIMEOUT_S = 125.0
CANCEL_TIMEOUT_S = 3.0
CHECK_TIMEOUT_S = 5.0
# The time each service of the planner gets to answer.
PLANNER_SERVICE_TIMEOUT_S = 5.0
# The kind limb_motion refuses a move and a check with while the stack is
# halted.
HALTED = "halted"


def _refused_halted(failure_kind: str) -> bool:
    """Whether the limb_motion `failure_kind` of a refusal says that a halt
    of the stack refused it: a move or a check it ends is stopped."""
    return failure_kind == HALTED


class MoveEnd(StrEnum):
    """How one limb_motion goal ended, as the robot proxy reads it."""

    # The move ran to its end: the result says where the limb stands.
    COMPLETED = "completed"
    # A cancel ended it, the brain's own or one of the stop service or the
    # fleet hold of the backbone: the message is the reason of the cancel,
    # and the result says where the limb stopped.
    CANCELLED = "cancelled"
    # The backbone refused the goal: the failure kind and the message say
    # why.
    REFUSED = "refused"
    # The move started and gave no result: the failure kind and the
    # message say why.
    FAILED = "failed"
    # The goal could not be sent, gave no result in time, or ended
    # abandoned or expired: the message says which.
    LOST = "lost"


@dataclass(frozen=True)
class Moved:
    """How one limb_motion goal ended. `failure_kind` is the limb_motion
    kind of a refused or failed move, such as "unreachable" or
    "leader_streaming", and empty otherwise; `message` says why a move did
    not complete, and is empty for one that did."""

    end: MoveEnd
    message: str = ""
    failure_kind: str = ""

    @property
    def completed(self) -> bool:
        return self.end is MoveEnd.COMPLETED

    @property
    def cancelled(self) -> bool:
        """A cancel ended the move: the brain's stop, or the backbone's stop
        service or fleet hold."""
        return self.end is MoveEnd.CANCELLED

    @property
    def stopped(self) -> bool:
        """A stop or a halt of the stack ended the move: a cancel ended it,
        or the backbone refused it with `halted` while the stack is
        halted (`_refused_halted`)."""
        return self.cancelled or _refused_halted(self.failure_kind)

    @property
    def words(self) -> str:
        """Why the goal did not complete, with its failure kind first when
        it has one: "start_in_collision: <the producer's message>"."""
        return f"{self.failure_kind}: {self.message}" if self.failure_kind else self.message


@dataclass(frozen=True)
class MoveResult(Moved):
    """An arm move's end, and where the grasp point stood when it ended:
    for a completed or a cancelled move, with `final_timestamp`, the time of
    that measurement on the clock of transforms. `ended_on_contact` is true
    when a move with a contact gap above 0 completed on contact, the grasp
    point short of its goal, and false for every other end."""

    final_position: Optional[Vec3] = None
    final_orientation: Optional[Quat] = None
    final_timestamp: Optional[float] = None
    ended_on_contact: bool = False


@dataclass(frozen=True)
class GripResult(Moved):
    """A gripper move's end, and how the jaws stood when it ended: for a
    completed or a cancelled move. `settled` is true when the jaws stood
    still before the settle timeout, false when the move completed at it."""

    settled: Optional[bool] = None
    final_opening: Optional[float] = None


@dataclass(frozen=True)
class PathResult(Moved):
    """A run of a planned path's end, and where the arm's joints stood when
    it ended: for a completed or a cancelled run."""

    final_joint_positions: Optional[tuple[float, ...]] = None


@dataclass(frozen=True)
class Waypoint:
    """One state of a planned path: the arm's joint positions in its joint
    order of limb_state, and where its grasp point stands there."""

    joint_positions: tuple[float, ...]
    position: Vec3
    orientation: Quat


@dataclass(frozen=True)
class JointPlan(Moved):
    """plan_joint_path's answer for one arm: how the plan ended, and for a
    completed plan the start it used and its waypoints after the start, at
    least one, the last one at the goal. Nothing moved, whatever the end. A
    failed plan's kind is one of motion_planning's, such as
    `start_in_collision`, and its message the planner's words."""

    start_joint_positions: tuple[float, ...] = ()
    waypoints: tuple[Waypoint, ...] = ()


@dataclass(frozen=True)
class CartesianPath(Moved):
    """plan_cartesian_path's answer: how it ended, and for a completed one
    the start it used, the waypoints of the part of the requested lines
    that is valid (none when not even the first step is), and `fraction`,
    the share of the lines that part covers, 0 to 1, each line counting
    equally. Nothing moved, whatever the end."""

    start_joint_positions: tuple[float, ...] = ()
    waypoints: tuple[Waypoint, ...] = ()
    fraction: float = 0.0


@dataclass(frozen=True)
class MoveCheck:
    """check_arm_move's answer: whether a move_arm goal with the same
    fields has a plan from where the arm is commanded now, why it has none,
    and the time the move would take. A check that failed or got no answer
    is not reachable, and `reason` says why. `failure_kind` is the
    limb_motion kind of a check that failed, such as "halted", and empty
    otherwise."""

    reachable: bool
    reason: str = ""
    duration_s: float = 0.0
    failure_kind: str = ""

    @property
    def stopped(self) -> bool:
        """A halt of the stack ended the check: the backbone refused it with
        `halted` (`_refused_halted`)."""
        return _refused_halted(self.failure_kind)


@dataclass(frozen=True)
class PlannerModules:
    """The node's generated modules of the motion planner, motion_planning:v1
    on its `motion_planning` slot, with limb_motion's execute_joint_path,
    which runs a plan. Each field is named as its field of `Bindings`."""

    execute_joint_path: Any
    plan_joint_path: Any
    plan_cartesian_path: Any
    describe_arms: Any
    get_planning_scene: Any
    apply_collision_objects: Any
    apply_attached_collision_object: Any
    set_allowed_collision: Any

    @classmethod
    def from_bindings(cls, bindings) -> Optional["PlannerModules"]:
        """The planner modules of `bindings`, or None for a brain whose
        manifest lacks any of them."""
        modules = {field.name: getattr(bindings, field.name) for field in fields(cls)}
        if any(module is None for module in modules.values()):
            return None
        return cls(**modules)


@dataclass(frozen=True)
class ArmDescription:
    """One arm as the planner names it: its limb name, its gripper's limb
    name, its joints in limb_state's order, the link at its grasp point,
    and the links of its gripper, which a held object may touch."""

    name: str
    gripper_name: str
    joint_names: tuple[str, ...]
    grasp_link: str
    gripper_links: tuple[str, ...]


@dataclass(frozen=True)
class ArmDescriptions:
    """describe_arms's answer: each arm, or, when it gave none, why."""

    arms: tuple[ArmDescription, ...] = ()
    reason: str = ""

    def arm(self, name: str) -> Optional[ArmDescription]:
        return next((arm for arm in self.arms if arm.name == name), None)


@dataclass(frozen=True)
class SceneObject:
    """An object of the planning scene: its id, and its pose, in the robot
    frame for an object no link carries and in the frame of `link_name`
    for an attached one."""

    id: str
    position: Vec3
    orientation: Quat
    link_name: str = ""


@dataclass(frozen=True)
class PlanningScene:
    """get_planning_scene's answer: the objects no link carries, the
    attached ones, each sorted by id; or, when it gave none, why."""

    objects: tuple[SceneObject, ...] = ()
    attached_objects: tuple[SceneObject, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class CollisionShape:
    """A shape the brain gives a scene object, centred on the object's pose:
    "box" with its full sides along the object's x, y and z, or "sphere"
    with its radius (m)."""

    kind: str
    dimensions: tuple[float, ...]


IDENTITY: Quat = (0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class ObjectOperation:
    """One operation of apply_collision_objects: an add places the object
    with its shapes at its pose, in the robot frame, replacing one of the
    same id; a move reads the id and the pose alone; a remove reads the id
    alone. A field an operation does not read is none, and the request
    leaves it out."""

    id: str
    operation: str
    position: Optional[Vec3] = None
    orientation: Optional[Quat] = None
    shapes: Optional[tuple[CollisionShape, ...]] = None

    @classmethod
    def add(cls, object_id: str, position: Vec3, orientation: Quat, shapes: Sequence[CollisionShape]) -> "ObjectOperation":
        return cls(object_id, "add", position, orientation, tuple(shapes))

    @classmethod
    def move(cls, object_id: str, position: Vec3, orientation: Quat) -> "ObjectOperation":
        return cls(object_id, "move", position, orientation)

    @classmethod
    def remove(cls, object_id: str) -> "ObjectOperation":
        return cls(object_id, "remove")


# The objects the brain puts in the planning scene are named after the items
# they stand for: "brain/<item_id>".
BRAIN_OBJECT_PREFIX = "brain/"
# The shape of an item no look measured, such as one a grab names by its
# position alone: a sphere of this radius at its position.
UNMEASURED_ITEM_RADIUS_M = 0.05


def brain_object_id(item_id: str) -> str:
    """The id of the planning scene's object of the item `item_id`."""
    return f"{BRAIN_OBJECT_PREFIX}{item_id}"


def item_of_object(object_id: str) -> Optional[str]:
    """The item a planning scene object stands for, or none for an object
    the brain did not name."""
    return object_id[len(BRAIN_OBJECT_PREFIX):] if object_id.startswith(BRAIN_OBJECT_PREFIX) else None


def item_object(item_id: str, shape: Optional[ItemShape], centre: Vec3) -> ObjectOperation:
    """The add of the planning scene's object of an item, centred on
    `centre`: the box of its `shape`, turned as the shape is, or a sphere of
    UNMEASURED_ITEM_RADIUS_M for an item with no shape."""
    if shape is None:
        return ObjectOperation.add(brain_object_id(item_id), centre, IDENTITY, [CollisionShape("sphere", (UNMEASURED_ITEM_RADIUS_M,))])
    turn = quaternion_of_yaw(shape.yaw_rad)
    return ObjectOperation.add(brain_object_id(item_id), centre, turn, [CollisionShape("box", tuple(shape.sides))])


class Robot:
    """`move_arm`, `move_gripper` and `check_arm_move` are the node's
    generated limb_motion modules, and `planner` its modules of the motion
    planner, none for a brain that does not consume it."""

    def __init__(
        self,
        node_runner,
        move_arm,
        move_gripper,
        check_arm_move,
        *,
        planner: Optional[PlannerModules] = None,
        result_timeout_s: float = RESULT_TIMEOUT_S,
    ) -> None:
        self._node_runner = node_runner
        self._move_arm = move_arm
        self._move_gripper = move_gripper
        self._check_arm_move = check_arm_move
        self._planner = planner
        self._result_timeout_s = result_timeout_s
        self._live: set = set()
        # How many stops have begun; `_run` compares it across a goal's send.
        self._stops = 0

    @property
    def has_planner(self) -> bool:
        """Whether the planner slot is bound: the brain consumes the motion
        planner, and the launcher bound its slot to a producer. The binding
        is fixed when the node starts."""
        if self._planner is None:
            return False
        return self._planner.plan_joint_path.bound_producer(self._node_runner) is not None

    async def move_arm(
        self,
        arm: str,
        position: Vec3,
        orientation: Quat,
        *,
        duration_s: float,
        settle_position_tolerance_m: float,
        settle_orientation_tolerance_rad: float,
        settle_timeout_s: float,
        contact_gap_m: float,
    ) -> MoveResult:
        """Plans and runs one grasp-point move of `arm`, robot frame, and
        waits for it to settle within the settle tolerances or to fail its
        settle timeout. The caller names every tolerance and time, as the
        limb_motion contract has them: the plan ends within 1 mm and 0.01 rad of
        the pose, the move completes once the measured grasp point stands within
        the settle tolerances at or after the planned end, and fails with
        `timeout` `settle_timeout_s` after it otherwise. `contact_gap_m` is the
        contract's contact gap of the move, 0 for no contact check; with a gap
        above 0 the move also completes on contact, and the result's
        `ended_on_contact` says so. A duration of 0 is the fastest the joint
        limits allow."""
        request = self._move_arm.GoalRequest(
            **self._arm_move_fields(self._move_arm.GoalRequestTarget, arm, position, orientation, duration_s),
            settle_position_tolerance_m=settle_position_tolerance_m,
            settle_orientation_tolerance_rad=settle_orientation_tolerance_rad,
            settle_timeout_s=settle_timeout_s,
            contact_gap_m=contact_gap_m,
        )
        moved, data = await self._run(self._move_arm, request)
        if data is None:
            return MoveResult(moved.end, moved.message, moved.failure_kind)
        final_position, final_orientation = _pose(data.final_pose)
        return MoveResult(
            moved.end, moved.message, moved.failure_kind, final_position, final_orientation,
            float(data.final_pose.timestamp), bool(data.ended_on_contact),
        )

    async def set_gripper(
        self,
        gripper: str,
        opening: float,
        *,
        max_effort: float,
        settle_timeout_s: float,
    ) -> GripResult:
        """Drives one gripper to an opening fraction, 0 closed to 1 open,
        and waits for the jaws to stand still, at most `settle_timeout_s`
        after the commanded travel. The result's final_opening says where
        they stand then: on the opening, where an item stopped them, or
        wherever they were at the timeout, which `settled` false tells. A
        `max_effort` of 0 leaves the gripper's own effort ceiling in
        charge."""
        request = self._move_gripper.GoalRequest(
            gripper_name=gripper,
            opening=opening,
            max_effort=max_effort,
            settle_timeout_s=settle_timeout_s,
        )
        moved, data = await self._run(self._move_gripper, request)
        if data is None:
            return GripResult(moved.end, moved.message, moved.failure_kind)
        return GripResult(moved.end, moved.message, moved.failure_kind, bool(data.settled), float(data.final_opening))

    async def check_arm_move(
        self,
        arm: str,
        position: Vec3,
        orientation: Quat,
        *,
        duration_s: float,
    ) -> MoveCheck:
        """Whether `move_arm` with the same pose and duration has a plan from
        where the arm is commanded now. A check that fails, or that
        gets no answer within `CHECK_TIMEOUT_S`, is reported as not
        reachable, with the reason; one that fails keeps its kind, and the
        backbone's refusal with `halted` while the stack is halted is
        `stopped`."""
        request = self._check_arm_move.Request(
            **self._arm_move_fields(self._check_arm_move.RequestTarget, arm, position, orientation, duration_s)
        )
        try:
            answer = await self._check_arm_move.poll(
                self._node_runner, self._check_arm_move.bound_producer(self._node_runner), request, CHECK_TIMEOUT_S
            )
        except self._check_arm_move.Failure as failure:
            kind = failure.kind.value
            return MoveCheck(False, f"check_arm_move failed with {kind}: {failure.message}", failure_kind=kind)
        except Exception as error:
            return MoveCheck(False, f"check_arm_move gave no answer: {error!r}")
        data = answer.data
        return MoveCheck(bool(data.reachable), data.reason, float(data.duration_s))

    async def execute_joint_path(
        self,
        arm: str,
        plan: JointPlan,
        *,
        duration_s: float,
        settle_tolerance_rad: float,
        settle_timeout_s: float,
        contact_gap_m: float,
    ) -> PathResult:
        """Runs the completed `plan` of `arm` through limb_motion's
        execute_joint_path, its start as the expected start, so the backbone
        refuses it with `precondition_failed` unless the arm still stands
        within its start tolerance of where the plan began. Waits for each
        joint to settle within `settle_tolerance_rad` of the last waypoint,
        or for the move to fail `settle_timeout_s` after its planned end. A
        duration of 0 is the fastest the joint limits allow. `contact_gap_m`
        is the contract's contact gap of the run, 0 for no contact check. A
        stop cancels it as it cancels any move."""
        module = self._modules().execute_joint_path
        joints = len(plan.start_joint_positions)
        request = module.GoalRequest(
            arms=[
                module.GoalRequestArmsItem(
                    arm_name=arm,
                    waypoints=[module.GoalRequestArmsItemWaypointsItem(joint_positions=list(w.joint_positions)) for w in plan.waypoints],
                    expected_start_joint_positions=list(plan.start_joint_positions),
                    settle_tolerances_rad=[settle_tolerance_rad] * joints,
                )
            ],
            duration_s=duration_s,
            settle_timeout_s=settle_timeout_s,
            contact_gap_m=contact_gap_m,
        )
        moved, data = await self._run(module, request)
        ran = next((found for found in data.arms if found.arm_name == arm), None) if data is not None else None
        if ran is None:
            return PathResult(moved.end, moved.message, moved.failure_kind)
        return PathResult(moved.end, moved.message, moved.failure_kind, _joints(ran.final_joint_positions))

    async def plan_joint_path(
        self,
        arm: str,
        link: str,
        position: Vec3,
        orientation: Quat,
        *,
        position_tolerance_m: float,
        orientation_tolerance_rad: float,
        planner: str,
        refiner: str,
        allowed_planning_time_s: float,
        start_joint_positions: Sequence[float] = (),
    ) -> JointPlan:
        """Plans a joint path of `arm` around what the planning scene and
        the planner's map hold, from where the arm stands, or from
        `start_joint_positions`, to a state where the origin of `link`
        stands within `position_tolerance_m` of `position` and its
        orientation within `orientation_tolerance_rad` of `orientation`.
        The caller names the planner, the refiner and the time the plan may
        take, as motion_planning has them. Nothing moves. The plan is a goal
        in flight like a move, so a stop cancels it."""
        module = self._modules().plan_joint_path
        request = module.GoalRequest(
            arms=[module.GoalRequestArmsItem(arm_name=arm, start_joint_positions=[float(v) for v in start_joint_positions])],
            goal_joint_constraints=[],
            goal_position_constraints=[
                module.GoalRequestGoalPositionConstraintsItem(
                    link_name=link, frame=None, timestamp=None, position=list(position), tolerance_m=position_tolerance_m,
                )
            ],
            goal_orientation_constraints=[
                module.GoalRequestGoalOrientationConstraintsItem(
                    link_name=link, frame=None, timestamp=None, orientation=list(orientation),
                    tolerance_rad=orientation_tolerance_rad, free_axis="none",
                )
            ],
            path_orientation_constraints=[],
            planner=planner,
            refiner=refiner,
            allowed_planning_time_s=allowed_planning_time_s,
        )
        moved, data = await self._run(module, request)
        if not moved.completed:
            return JointPlan(moved.end, moved.message, moved.failure_kind)
        planned = next((found for found in data.arms if found.arm_name == arm), None)
        if planned is None or not planned.waypoints:
            return JointPlan(MoveEnd.LOST, f"plan_joint_path answered no waypoints for arm '{arm}'")
        return JointPlan(
            MoveEnd.COMPLETED,
            start_joint_positions=_joints(planned.start_joint_positions),
            waypoints=tuple(_waypoint(waypoint) for waypoint in planned.waypoints),
        )

    async def plan_cartesian_path(
        self,
        arm: str,
        link: str,
        poses: Sequence[tuple[Vec3, Quat]],
        *,
        avoid_collisions: bool,
        start_joint_positions: Sequence[float] = (),
    ) -> CartesianPath:
        """Asks the planner for the joint path along which `link` of `arm`
        follows straight lines through `poses`, each a (position,
        orientation), from where the arm stands, or from
        `start_joint_positions`. With `avoid_collisions` false nothing is
        checked but the reach and the precision, as a reach test; with it
        true the path ends before the first collision. Nothing moves. The
        call is a goal in flight like a move, so a stop cancels it."""
        module = self._modules().plan_cartesian_path
        request = module.GoalRequest(
            arm_name=arm,
            start_joint_positions=[float(v) for v in start_joint_positions],
            link_name=link,
            frame=None,
            timestamp=None,
            waypoints=[module.GoalRequestWaypointsItem(position=list(position), orientation=list(orientation)) for position, orientation in poses],
            avoid_collisions=avoid_collisions,
        )
        moved, data = await self._run(module, request)
        if not moved.completed:
            return CartesianPath(moved.end, moved.message, moved.failure_kind)
        return CartesianPath(
            MoveEnd.COMPLETED,
            start_joint_positions=_joints(data.start_joint_positions),
            waypoints=tuple(_waypoint(waypoint) for waypoint in data.waypoints),
            fraction=float(data.fraction),
        )

    async def describe_arms(self) -> ArmDescriptions:
        """Each arm's joints and links, by the names the planner's
        constraints and its scene use; a call that fails or gets no answer
        within `PLANNER_SERVICE_TIMEOUT_S` gives no arm and says why."""
        data, reason = await self._poll(self._modules().describe_arms)
        if reason:
            return ArmDescriptions(reason=reason)
        return ArmDescriptions(tuple(
            ArmDescription(
                name=arm.name,
                gripper_name=arm.gripper_name,
                joint_names=tuple(arm.joint_names),
                grasp_link=arm.grasp_link,
                gripper_links=tuple(arm.gripper_links),
            )
            for arm in data.arms
        ))

    async def get_planning_scene(self) -> PlanningScene:
        """The objects the planning scene holds, free and attached; a call
        that fails or gets no answer gives none and says why."""
        data, reason = await self._poll(self._modules().get_planning_scene)
        if reason:
            return PlanningScene(reason=reason)
        return PlanningScene(
            objects=tuple(SceneObject(found.id, *_pose(found)) for found in data.objects),
            attached_objects=tuple(SceneObject(found.id, *_pose(found), found.frame) for found in data.attached_objects),
        )

    async def apply_collision_objects(self, operations: Sequence[ObjectOperation]) -> str:
        """Adds, moves or removes objects of the planning scene, in order,
        all or none. Returns "" once done, or why not: an error reply with
        its kind, or no answer."""
        module = self._modules().apply_collision_objects
        request = module.Request(objects=[
            module.RequestObjectsItem(
                id=operation.id,
                operation=operation.operation,
                frame=None,
                timestamp=None,
                position=list(operation.position) if operation.position is not None else None,
                orientation=list(operation.orientation) if operation.orientation is not None else None,
                shapes=None if operation.shapes is None else [
                    module.RequestObjectsItemShapesItem(
                        kind=shape.kind, dimensions=list(shape.dimensions), mesh_vertices=[], mesh_triangles=[],
                        position=[0.0, 0.0, 0.0], orientation=list(IDENTITY),
                    )
                    for shape in operation.shapes
                ],
            )
            for operation in operations
        ])
        _, reason = await self._poll(module, request)
        return reason

    async def apply_attached_collision_object(self, object_id: str, link: str, touch_links: Sequence[str], operation: str) -> str:
        """Attaches the scene object `object_id` to `link` where it stands,
        `touch_links` the links that may touch it, for the operation
        "attach", or detaches it where it stands, for "detach". Returns ""
        once done, or why not."""
        module = self._modules().apply_attached_collision_object
        request = module.Request(object_id=object_id, link_name=link, touch_links=list(touch_links), operation=operation)
        _, reason = await self._poll(module, request)
        return reason

    async def set_allowed_collision(self, name: str, other_names: Sequence[str], allowed: bool) -> str:
        """Lets the scene object `name` touch each of `other_names`, or
        stops it. Returns "" once done, or why not."""
        module = self._modules().set_allowed_collision
        _, reason = await self._poll(module, module.Request(name=name, other_names=list(other_names), allowed=allowed))
        return reason

    @property
    def moves_in_flight(self) -> int:
        """How many goals whose acceptance has reached the brain have not
        yet ended."""
        return len(self._live)

    async def stop(self) -> None:
        """Cancels every move in flight, and each goal sent before the stop
        once its acceptance reaches the brain. The waiting calls return with
        the cancelled outcome once the backbone has brought the limb to rest."""
        self._stops += 1
        for handle in list(self._live):
            await _cancel(handle)

    def _arm_move_fields(self, target_type, arm: str, position: Vec3, orientation: Quat, duration_s: float) -> dict:
        """The fields a move_arm goal and a check_arm_move request share, the
        target of the generated `target_type` with no frame, the robot frame,
        and no timestamp, the latest time."""
        target = target_type(frame=None, timestamp=None, position=list(position), orientation=list(orientation))
        return dict(arm_name=arm, target=target, duration_s=duration_s)

    def _modules(self) -> PlannerModules:
        """The planner's modules; a call of a planner member by a brain that
        does not consume the planner is a fault of its caller."""
        if self._planner is None:
            raise RuntimeError("this brain does not consume the motion planner")
        return self._planner

    async def _poll(self, module, request=None) -> tuple[object, str]:
        """One call of a service of the planner: its response's data and an
        empty reason, or none and why it gave none, an error reply with its
        kind or no answer within `PLANNER_SERVICE_TIMEOUT_S`. A service
        whose request has no fields takes no `request`, and one whose
        response has none gives no data."""
        producer = module.bound_producer(self._node_runner)
        try:
            if request is None:
                answer = await module.poll(self._node_runner, producer, PLANNER_SERVICE_TIMEOUT_S)
            else:
                answer = await module.poll(self._node_runner, producer, request, PLANNER_SERVICE_TIMEOUT_S)
        except module.Failure as failure:
            return None, f"{module.SERVICE_NAME} failed with {failure.kind.value}: {failure.message}"
        except Exception as error:
            return None, f"{module.SERVICE_NAME} gave no answer: {error!r}"
        return (answer.data if answer is not None else None), ""

    async def _run(self, module, request) -> tuple[Moved, object]:
        """Fires one goal of `module` at the bound producer, keeps its
        handle while it runs, cancels it at once when a stop began while it
        was sent, and reads how it ended: the end, and the result's data of
        a completed or a cancelled move, none otherwise."""
        name = module.TARGET_ACTION_NAME
        stops_before = self._stops
        try:
            handle = await module.ActionHandle.fire_goal(
                self._node_runner, module.bound_producer(self._node_runner), request, GOAL_TIMEOUT_S
            )
        except Exception as error:
            return Moved(MoveEnd.LOST, f"{name} could not be sent: {error!r}"), None
        if not handle.accepted:
            refusal = handle.refusal
            return Moved(MoveEnd.REFUSED, refusal.message, refusal.kind.value), None
        self._live.add(handle)
        try:
            if self._stops != stops_before:
                await _cancel(handle)
            result = await handle.get_result(self._result_timeout_s)
        except Exception as error:
            await _cancel(handle)
            return Moved(MoveEnd.LOST, f"{name} gave no result: {error!r}"), None
        finally:
            self._live.discard(handle)
        if result.status == module.ResultStatus.COMPLETED:
            return Moved(MoveEnd.COMPLETED), result.data
        if result.status == module.ResultStatus.CANCELLED:
            return Moved(MoveEnd.CANCELLED, result.cancel_reason or f"{name} was cancelled"), result.data
        if result.status == module.ResultStatus.FAILED:
            failure = result.failure
            return Moved(MoveEnd.FAILED, failure.message, failure.kind.value), None
        return Moved(MoveEnd.LOST, f"{name} ended as {result.status.name.lower()}"), None


def _joints(values) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def _waypoint(waypoint) -> Waypoint:
    """A waypoint of a plan or a path, as motion_planning gives it."""
    return Waypoint(_joints(waypoint.joint_positions), *_pose(waypoint))


async def _cancel(handle) -> None:
    try:
        await handle.cancel_goal(CANCEL_TIMEOUT_S)
    except Exception:
        pass


def _pose(record) -> tuple[Vec3, Quat]:
    """The position and the orientation of a pose a result reports, parsed
    through control_core_py's geometry; a ValueError names one that is no
    pose."""
    pose = Pose.parse(record.position, record.orientation)
    return pose.position.position, pose.orientation.xyzw
