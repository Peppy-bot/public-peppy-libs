"""The generated modules a brain node passes in, faked with the fields and
the failure kinds the contracts give them, so the core runs in plain tests
with no peppygen, no router and no robot.

Each exposed action is a `FakeAction` named as the generated module is:
its result's fields, which the fake goal context checks every end against,
the fields of its feedback and the stages its contract lists, which the
fake goal context checks every report against, its `FailureKind` and
`Failure`, which refuse an undeclared kind as the generated ones do, and
its `GoalDecision`. `ActionHandle.expose` gives an
action that never receives a goal, and `handle_requests` a service
that never receives a request, for a node that boots and stops. The
limb_motion, motion_planning and transform_lookup clients are scripted by
the test (`FakeConsumedAction` for a move or a plan, `FakeConsumedService`
and `FakeServiceWithoutRequest` for check_arm_move, lookup_transform and
the planner's services, `fake_planner` for the planner's modules together),
and so is the limb_states topic (`FakeTopic`). Any other consumed service answers what
the test's `poll` gives (`consumed_service`).
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field, fields
from enum import Enum, IntEnum
from types import SimpleNamespace
from typing import Callable, Optional

from brain_core.bindings import Bindings
from brain_core.ports import LOOKUP_KINDS
from brain_core.robot import PlannerModules

# The robot frame the fakes name.
ROBOT_FRAME = "base_link"

# The kinds of peppy, which every member declares first.
PEPPY_KINDS = ("attempt_failed", "timeout", "precondition_failed", "resource_unavailable", "rejected")


def failure_types(member: str, *contract_kinds: str):
    """The `FailureKind` and the `Failure` of a member, as its generated
    module has them: the kinds of peppy, then `contract_kinds`, each member
    the kind in upper case; a Failure of any other kind raises
    ValueError."""
    failure_kind = Enum("FailureKind", {kind.upper(): kind for kind in (*PEPPY_KINDS, *contract_kinds)}, type=str)

    class Failure(Exception):
        def __init__(self, kind, message: str) -> None:
            try:
                parsed = failure_kind(kind)
            except ValueError:
                raise ValueError(f"{kind!r} is not a failure kind of {member}") from None
            super().__init__(parsed.value, message)
            self.kind = parsed
            self.message = message

        def __eq__(self, other: object) -> bool:
            if not isinstance(other, Failure):
                return NotImplemented
            return self.kind is other.kind and self.message == other.message

        def __hash__(self) -> int:
            return hash((self.kind, self.message))

        def __repr__(self) -> str:
            return f"Failure({self.kind.value!r}, {self.message!r})"

    return failure_kind, Failure


class _NoGoals:
    async def handle_goal_next_request(self, decide):
        await asyncio.Event().wait()


async def _expose_no_goals(node_runner) -> _NoGoals:
    return _NoGoals()


# The fields of the feedback of each action of the brain that has a
# feedback topic.
FEEDBACK_FIELDS = ("stage", "activity", "number", "maximum")
# The stages the feedback of each such action lists, as its contract's enum
# of `stage` gives them.
SEARCH_STAGES = ("look",)
GRAB_STAGES = ("plan", "move_above", "align_look", "align_move", "grasp")
DROP_STAGES = ("plan", "move_above", "align_look", "align_move", "release")
PLACE_STAGES = ("plan", "move_above", "align_look", "align_move", "set_down")


class FakeAction:
    """A generated exposed action module: `ACTION_NAME`, the fields of its
    result, the fields of its feedback and the stages of its contract, none
    for an action with no feedback topic, `FailureKind` and `Failure`,
    `GoalDecision`, an `ActionHandle` that exposes an action receiving no
    goal, and the record types of its result, `records`, each by its
    generated name."""

    def __init__(
        self, name: str, result_fields: tuple[str, ...], *contract_kinds: str, records: Optional[dict] = None,
        stages: tuple[str, ...] = (),
    ) -> None:
        self.ACTION_NAME = name
        self.RESULT_FIELDS = frozenset(result_fields)
        self.FEEDBACK_FIELDS = frozenset(FEEDBACK_FIELDS) if stages else frozenset()
        self.FEEDBACK_STAGES = frozenset(stages)
        self.FailureKind, self.Failure = failure_types(name, *contract_kinds)
        for record_name, record_type in (records or {}).items():
            setattr(self, record_name, record_type)
        failure = self.Failure

        class GoalDecision:
            def __init__(self, refusal) -> None:
                self.response = None
                self.refusal = refusal

            @staticmethod
            def accept() -> "GoalDecision":
                return GoalDecision(None)

            @staticmethod
            def refuse(kind, message: str) -> "GoalDecision":
                return GoalDecision(failure(kind, message))

        self.GoalDecision = GoalDecision
        self.ActionHandle = SimpleNamespace(expose=_expose_no_goals)


@dataclass(frozen=True)
class PointRecord:
    """A point_stamped record of a result: frame, timestamp, position."""

    frame: str
    timestamp: float
    position: list


@dataclass(frozen=True)
class PoseRecord:
    """A pose_stamped record of a result: frame, timestamp, position,
    orientation."""

    frame: str
    timestamp: float
    position: list
    orientation: list


@dataclass(frozen=True)
class PositionRecord:
    """An item of an array of plain points: position alone."""

    position: list


IMAGE_FIELDS = ("camera", "image_width", "image_height", "action_time")


# item_perception:v1: no success field, and the kind `not_found`, which
# identify_item lists.
scan_items = FakeAction(
    "scan_items", ("item_ids", "labels", "frame", "timestamp", "points", "confidences", "regions", *IMAGE_FIELDS),
    records={"ResultPointsItem": PositionRecord}, stages=SEARCH_STAGES,
)
identify_item = FakeAction(
    "identify_item", ("item_id", "label", "item_point", "item_pose", "confidence", "region", *IMAGE_FIELDS), "not_found",
    records={"ResultItemPoint": PointRecord, "ResultItemPose": PoseRecord}, stages=SEARCH_STAGES,
)

# item_manipulation:v1: success and message in each result.
grab_item = FakeAction("grab_item", ("success", "message", "gripper_name", "item_id", "action_time"), *LOOKUP_KINDS, stages=GRAB_STAGES)
drop_item = FakeAction("drop_item", ("success", "message", "gripper_name", "item_id", "action_time"), stages=DROP_STAGES)
place_item = FakeAction(
    "place_item", ("success", "message", "gripper_name", "item_id", "final_point", "action_time"), *LOOKUP_KINDS,
    records={"ResultFinalPoint": PointRecord}, stages=PLACE_STAGES,
)
abort = FakeAction("abort", ("success", "message", "aborted_action", "action_time"))

# brain_model:v1: no success field, the kinds of peppy alone.
switch_model = FakeAction("switch_model", ("role", "model", "action_time"))


class get_state:
    SERVICE_NAME = "get_state"

    @dataclass
    class Response:
        current_action: str
        current_action_elapsed_s: float
        gripper_names: list[str]
        holding: list[bool]
        held_item_ids: list[str]
        gripper_openings: list[float]

    @staticmethod
    async def handle_requests(node_runner, handler):
        await asyncio.Event().wait()


class get_model:
    SERVICE_NAME = "get_model"

    @dataclass
    class Response:
        roles: list[str]
        models: list[str]
        starting: list[str]

    @staticmethod
    async def handle_requests(node_runner, handler):
        await asyncio.Event().wait()


class list_models:
    SERVICE_NAME = "list_models"

    @dataclass
    class Response:
        roles: list[str]
        models: list[str]

    @staticmethod
    async def handle_requests(node_runner, handler):
        await asyncio.Event().wait()


class forget:
    SERVICE_NAME = "forget"

    @dataclass
    class Response:
        item_ids: list[str]

    @staticmethod
    async def handle_requests(node_runner, handler):
        await asyncio.Event().wait()


class ResultStatus(IntEnum):
    COMPLETED = 0
    CANCELLED = 1
    ABANDONED = 2
    EXPIRED = 3
    FAILED = 4


@dataclass
class Target:
    """The target of a move_arm goal or a check_arm_move request."""

    frame: Optional[str]
    timestamp: Optional[float]
    position: list[float]
    orientation: Optional[list[float]]


@dataclass
class MoveArmRequest:
    arm_name: str
    target: Target
    duration_s: float
    settle_position_tolerance_m: float
    settle_orientation_tolerance_rad: float
    settle_timeout_s: float
    contact_gap_m: float


@dataclass
class MoveGripperRequest:
    gripper_name: str
    opening: float
    max_effort: float
    settle_timeout_s: float


# The kinds of limb_motion:v1 and motion_planning:v1 that each consumed
# member lists beside the kinds of peppy.
CONSUMED_KINDS = {
    "move_arm": ("unreachable", "halted", "leader_streaming", *LOOKUP_KINDS),
    "move_gripper": ("halted", "leader_streaming"),
    "check_arm_move": ("halted", "leader_streaming", *LOOKUP_KINDS),
    "execute_joint_path": ("unreachable", "halted", "leader_streaming"),
    "plan_joint_path": ("unreachable", "no_path", "start_in_collision", *LOOKUP_KINDS),
    "plan_cartesian_path": ("start_in_collision", *LOOKUP_KINDS),
    "describe_arms": (),
    "get_planning_scene": (),
    "apply_collision_objects": LOOKUP_KINDS,
    "apply_attached_collision_object": (),
    "set_allowed_collision": (),
    "lookup_transform": LOOKUP_KINDS,
}


class FiredGoal:
    """One goal the brain fired at the backbone, as its handle: accepted,
    or refused with `refusal`; the test completes it, cancels it, fails it,
    ends it another way, or makes its result fail. `hold_next_cancel_reply`
    keeps the producer's reply to the next cancel of the goal from the brain
    until the test sets `arrives`."""

    def __init__(self, failure, request, feedback_bound, *, refusal=None) -> None:
        self._failure = failure
        self.request = request
        self.feedback_bound = feedback_bound
        self.accepted = refusal is None
        self.refusal = refusal
        self.result_timeouts: list[float] = []
        self.cancel_asked = asyncio.Event()
        self._cancel_reply_arrives: Optional[asyncio.Event] = None
        self._result: asyncio.Future = asyncio.get_running_loop().create_future()

    async def get_result(self, timeout: float):
        self.result_timeouts.append(timeout)
        return await self._result

    def hold_next_cancel_reply(self, arrives: asyncio.Event) -> None:
        self._cancel_reply_arrives = arrives

    async def cancel_goal(self, timeout: float):
        self.cancel_asked.set()
        if self._cancel_reply_arrives is not None:
            arrives, self._cancel_reply_arrives = self._cancel_reply_arrives, None
            await arrives.wait()

    def complete(self, data) -> None:
        self._end(ResultStatus.COMPLETED, data=data)

    def complete_cancelled(self, reason: str, data) -> None:
        self._end(ResultStatus.CANCELLED, data=data, cancel_reason=reason)

    def fail(self, kind: str, message: str) -> None:
        self._end(ResultStatus.FAILED, failure=self._failure(kind, message))

    def end(self, status: ResultStatus) -> None:
        self._end(status)

    def lose_result(self, error: Exception) -> None:
        self._result.set_exception(error)

    def _end(self, status: ResultStatus, *, data=None, failure=None, cancel_reason: Optional[str] = None) -> None:
        self._result.set_result(SimpleNamespace(status=status, data=data, failure=failure, cancel_reason=cancel_reason))


class FakeConsumedAction:
    """A generated consumed action client, of limb_motion or of
    motion_planning: every goal the brain fires is a `FiredGoal` the test
    takes with `next_goal`. `refuse_next` makes the producer refuse the next
    goal with a kind and a message, `fail_next_send` makes the next send
    fail before it reaches the producer, `hold_next_acceptance` keeps the
    producer's acceptance of the next goal it accepts from the brain until
    the test sets `arrives`, and `next_goal` gives that goal at once.
    `producer` is what its slot is bound to, none for a vacant slot, and
    `item_types` the dataclasses of the objects inside its request, by their
    generated names."""

    def __init__(self, name: str, request_type, *, producer: Optional[str] = "backbone", **item_types) -> None:
        self.TARGET_ACTION_NAME = name
        self.GoalRequest = request_type
        for type_name, item_type in item_types.items():
            setattr(self, type_name, item_type)
        self.ResultStatus = ResultStatus
        self.FailureKind, self.Failure = failure_types(name, *CONSUMED_KINDS[name])
        self.ActionHandle = SimpleNamespace(fire_goal=self._fire_goal)
        self._producer = producer
        self._fired: asyncio.Queue = asyncio.Queue()
        self._refusal = None
        self._send_error: Optional[Exception] = None
        self._acceptance_arrives: Optional[asyncio.Event] = None

    def bound_producer(self, node_runner) -> Optional[str]:
        return self._producer

    def refuse_next(self, kind: str, message: str) -> None:
        self._refusal = self.Failure(kind, message)

    def fail_next_send(self, error: Exception) -> None:
        self._send_error = error

    def hold_next_acceptance(self, arrives: asyncio.Event) -> None:
        self._acceptance_arrives = arrives

    async def next_goal(self) -> FiredGoal:
        return await self._fired.get()

    async def _fire_goal(self, node_runner, producer, request, timeout, feedback_bound=None) -> FiredGoal:
        if self._send_error is not None:
            error, self._send_error = self._send_error, None
            raise error
        if self._refusal is not None:
            refusal, self._refusal = self._refusal, None
            return FiredGoal(self.Failure, request, feedback_bound, refusal=refusal)
        goal = FiredGoal(self.Failure, request, feedback_bound)
        await self._fired.put(goal)
        if self._acceptance_arrives is not None:
            arrives, self._acceptance_arrives = self._acceptance_arrives, None
            await arrives.wait()
        return goal


def consumed_service(name: str, poll: Callable, *, producer: str = "producer") -> SimpleNamespace:
    """A generated consumed service module whose slot is bound to
    `producer`: `poll(node_runner, producer, timeout)` answers each poll,
    and `Failure`, the kinds of peppy, is the error reply it raises."""
    _, failure = failure_types(name)
    return SimpleNamespace(SERVICE_NAME=name, bound_producer=lambda node_runner: producer, poll=poll, Failure=failure)


def answering(name: str, *answers) -> SimpleNamespace:
    """A consumed service bound to one producer that answers each poll with
    the next of `answers`, the last one again once they run out: a
    response's data, or an exception to raise. A callable answer is called
    with the service's `Failure` and gives the error reply to raise."""
    pending = list(answers)
    service = consumed_service(name, None)

    async def poll(node_runner, producer, timeout):
        answer = pending.pop(0) if len(pending) > 1 else pending[0]
        if callable(answer):
            answer = answer(service.Failure)
        if isinstance(answer, BaseException):
            raise answer
        return SimpleNamespace(data=answer)

    service.poll = poll
    return service


def error_reply(kind: str, message: str) -> Callable:
    """An answer of `answering`: the service's error reply of `kind`."""
    return lambda failure: failure(kind, message)


@dataclass
class LookupTransformRequest:
    target_frame: str
    source_frame: str
    source_timestamp: Optional[float]
    target_timestamp: Optional[float]
    timeout_s: float


@dataclass
class CheckArmMoveRequest:
    arm_name: str
    target: Target
    duration_s: float


_NO_DEFAULT = object()


class FakeConsumedService:
    """A generated consumed service of limb_motion, of motion_planning or
    of transform_lookup, with its `FailureKind` and `Failure`: each poll
    records its request and takes the next answer the test enqueued,
    raising it when it is an exception, such as an error reply of its
    `Failure`. With the queue
    empty it answers `default` when one is given. An answer of none is the
    reply of a service with no response fields. `producer` is what its slot
    is bound to, none for a vacant slot, and `item_types` the dataclasses
    of the objects inside its request, by their generated names. Services
    that share a `journal` list each add (their name, the request) to it,
    so a test reads their calls in one order."""

    def __init__(
        self, name: str, request_type, *, producer: Optional[str] = "backbone", default=_NO_DEFAULT, journal: Optional[list] = None, **item_types
    ) -> None:
        self.SERVICE_NAME = name
        self.Request = request_type
        for type_name, item_type in item_types.items():
            setattr(self, type_name, item_type)
        self.FailureKind, self.Failure = failure_types(name, *CONSUMED_KINDS[name])
        self.polled: list = []
        self.journal = journal if journal is not None else []
        self._producer = producer
        self._default = default
        self._answers: deque = deque()

    def bound_producer(self, node_runner) -> Optional[str]:
        return self._producer

    def enqueue(self, answer) -> None:
        self._answers.append(answer)

    async def poll(self, node_runner, producer, request, timeout):
        self.polled.append(request)
        self.journal.append((self.SERVICE_NAME, request))
        return self._answer()

    def _answer(self):
        if self._answers:
            answer = self._answers.popleft()
        elif self._default is not _NO_DEFAULT:
            answer = self._default
        else:
            raise AssertionError(f"{self.SERVICE_NAME} was polled with no answer enqueued")
        if isinstance(answer, Exception):
            raise answer
        return None if answer is None else SimpleNamespace(data=answer)


class FakeServiceWithoutRequest(FakeConsumedService):
    """A generated consumed service whose request has no fields, such as
    describe_arms: its poll takes no request, and each poll is recorded as
    none."""

    def __init__(self, name: str, *, producer: Optional[str] = "backbone", default=_NO_DEFAULT) -> None:
        super().__init__(name, None, producer=producer, default=default)

    async def poll(self, node_runner, producer, timeout):
        self.polled.append(None)
        return self._answer()


# The requests of limb_motion's execute_joint_path and of the members of
# motion_planning the brain consumes, with the objects inside them, as a
# brain's generated modules on its `motion_planning` slot name them.


@dataclass
class ExecuteJointPathWaypoint:
    joint_positions: list[float]


@dataclass
class ExecuteJointPathArm:
    arm_name: str
    waypoints: list[ExecuteJointPathWaypoint]
    expected_start_joint_positions: list[float]
    settle_tolerances_rad: list[float]


@dataclass
class ExecuteJointPathRequest:
    arms: list[ExecuteJointPathArm]
    duration_s: float
    settle_timeout_s: float
    contact_gap_m: float


@dataclass
class PlanJointPathArm:
    arm_name: str
    start_joint_positions: list[float]


@dataclass
class PlanJointPathJointConstraint:
    joint_name: str
    joint_position: float
    tolerance_above: float
    tolerance_below: float


@dataclass
class PlanJointPathPositionConstraint:
    link_name: str
    frame: Optional[str]
    timestamp: Optional[float]
    position: list[float]
    tolerance_m: float


@dataclass
class PlanJointPathOrientationConstraint:
    link_name: str
    frame: Optional[str]
    timestamp: Optional[float]
    orientation: list[float]
    tolerance_rad: float
    free_axis: str


@dataclass
class PlanJointPathRequest:
    arms: list[PlanJointPathArm]
    goal_joint_constraints: list[PlanJointPathJointConstraint]
    goal_position_constraints: list[PlanJointPathPositionConstraint]
    goal_orientation_constraints: list[PlanJointPathOrientationConstraint]
    path_orientation_constraints: list[PlanJointPathOrientationConstraint]
    planner: str
    refiner: str
    allowed_planning_time_s: float


@dataclass
class PlanCartesianPathWaypoint:
    position: list[float]
    orientation: list[float]


@dataclass
class PlanCartesianPathRequest:
    arm_name: str
    start_joint_positions: list[float]
    link_name: str
    frame: Optional[str]
    timestamp: Optional[float]
    waypoints: list[PlanCartesianPathWaypoint]
    avoid_collisions: bool


@dataclass
class CollisionShape:
    kind: str
    dimensions: list[float]
    mesh_vertices: list[PositionRecord]
    mesh_triangles: list[int]
    position: list[float]
    orientation: list[float]


@dataclass
class CollisionObject:
    id: str
    operation: str
    frame: Optional[str]
    timestamp: Optional[float]
    position: Optional[list[float]]
    orientation: Optional[list[float]]
    shapes: Optional[list[CollisionShape]]


@dataclass
class ApplyCollisionObjectsRequest:
    objects: list[CollisionObject]


@dataclass
class ApplyAttachedCollisionObjectRequest:
    object_id: str
    link_name: str
    touch_links: list[str]
    operation: str


@dataclass
class SetAllowedCollisionRequest:
    name: str
    other_names: list[str]
    allowed: bool


def fake_planner(producer: Optional[str] = "planner") -> PlannerModules:
    """The motion planner's generated modules, its slot bound to `producer`,
    or vacant when that is none, and execute_joint_path on the backbone.
    The three scene writes succeed unless the test enqueues a failure, and
    share one `journal`; describe_arms and get_planning_scene answer what
    the test enqueues."""
    writes: list = []
    return PlannerModules(
        execute_joint_path=FakeConsumedAction(
            "execute_joint_path", ExecuteJointPathRequest,
            GoalRequestArmsItem=ExecuteJointPathArm, GoalRequestArmsItemWaypointsItem=ExecuteJointPathWaypoint,
        ),
        plan_joint_path=FakeConsumedAction(
            "plan_joint_path", PlanJointPathRequest, producer=producer,
            GoalRequestArmsItem=PlanJointPathArm,
            GoalRequestGoalJointConstraintsItem=PlanJointPathJointConstraint,
            GoalRequestGoalPositionConstraintsItem=PlanJointPathPositionConstraint,
            GoalRequestGoalOrientationConstraintsItem=PlanJointPathOrientationConstraint,
            GoalRequestPathOrientationConstraintsItem=PlanJointPathOrientationConstraint,
        ),
        plan_cartesian_path=FakeConsumedAction(
            "plan_cartesian_path", PlanCartesianPathRequest, producer=producer,
            GoalRequestWaypointsItem=PlanCartesianPathWaypoint,
        ),
        describe_arms=FakeServiceWithoutRequest("describe_arms", producer=producer),
        get_planning_scene=FakeServiceWithoutRequest("get_planning_scene", producer=producer),
        apply_collision_objects=FakeConsumedService(
            "apply_collision_objects", ApplyCollisionObjectsRequest, producer=producer, default=None, journal=writes,
            RequestObjectsItem=CollisionObject, RequestObjectsItemShapesItem=CollisionShape,
        ),
        apply_attached_collision_object=FakeConsumedService(
            "apply_attached_collision_object", ApplyAttachedCollisionObjectRequest, producer=producer, default=None, journal=writes,
        ),
        set_allowed_collision=FakeConsumedService(
            "set_allowed_collision", SetAllowedCollisionRequest, producer=producer, default=None, journal=writes,
        ),
    )


def planner_bindings(planner: PlannerModules) -> dict:
    """The fields of `Bindings` that hold the planner's modules, for
    `fake_bindings(**planner_bindings(planner))`."""
    return {field.name: getattr(planner, field.name) for field in fields(planner)}


@dataclass
class GraspPoint:
    """A grasp-point pose of a limb_states message."""

    position: list[float]
    orientation: list[float]


@dataclass
class LimbStatesMessage:
    """A limb_states message, as the generated module gives it."""

    timestamp: float
    frame: str = ROBOT_FRAME
    arm_names: list[str] = field(default_factory=list)
    joints_per_arm: list[int] = field(default_factory=list)
    joint_positions: list[float] = field(default_factory=list)
    grasp_points: list[GraspPoint] = field(default_factory=list)
    gripper_names: list[str] = field(default_factory=list)
    gripper_openings: list[float] = field(default_factory=list)


# Where each grasp point stands at rest in a snapshot.
LEFT_AT_REST = ((0.4, 0.2, 0.9), (0.0, 1.0, 0.0, 0.0))
RIGHT_AT_REST = ((0.4, -0.2, 0.9), (0.0, 1.0, 0.0, 0.0))


def limb_states_message(timestamp: float, *, left_arm=LEFT_AT_REST, **openings: float) -> LimbStatesMessage:
    """A snapshot of the two-armed robot of seven joints per arm, every
    joint at 0, the left grasp point at `left_arm`, a position and an
    orientation, and the right one at rest, with the grippers `openings`
    names, by name."""
    (left_position, left_orientation), (right_position, right_orientation) = left_arm, RIGHT_AT_REST
    return LimbStatesMessage(
        timestamp=timestamp,
        arm_names=["left_arm", "right_arm"],
        joints_per_arm=[7, 7],
        joint_positions=[0.0] * 14,
        grasp_points=[GraspPoint(list(left_position), list(left_orientation)), GraspPoint(list(right_position), list(right_orientation))],
        gripper_names=list(openings),
        gripper_openings=list(openings.values()),
    )


class FakeTopic:
    """A generated consumed topic bound to the backbone: a subscription
    gives the messages the test pushes, in order."""

    def __init__(self, members=()) -> None:
        self._messages: asyncio.Queue = asyncio.Queue()
        self.subscribed = asyncio.Event()
        # The slot's bound members, each with a producer and the copy it
        # belongs to, as a multi-cardinality slot's module gives them.
        self.members = list(members)

    def bound_producer(self, node_runner) -> str:
        return "backbone"

    def bound_members(self, node_runner) -> list:
        return list(self.members)

    def push(self, message, producer="backbone") -> None:
        """Publishes `message` as `producer`: the backbone, or a camera
        given as an object with an `instance_id`."""
        self._messages.put_nowait((producer, message))

    async def subscribe(self, node_runner):
        self.subscribed.set()
        return self._follow()

    async def _follow(self):
        while True:
            yield await self._messages.get()


class VacantSlot:
    """A consumed module whose slot the launcher left vacant."""

    @staticmethod
    def bound_producer(node_runner) -> None:
        return None


class FakeClock:
    """The node's clock: `now_ns` as the test sets it, and the init the
    node's setup awaits."""

    def __init__(self, now_ns: int = 0) -> None:
        self.now_ns_value = now_ns
        self.initialised_with = None

    def now_ns(self) -> int:
        return self.now_ns_value

    async def init(self, node_runner) -> None:
        self.initialised_with = node_runner


def fake_bindings(**overrides) -> Bindings:
    """Bindings to the fakes above: the camera, geometry, sensor_mounts,
    transform_lookup and limb_state slots vacant, limb_motion scripted, no planner modules, as
    for a brain that does not consume the motion planner. `overrides`
    replace any of them."""
    modules = dict(
        clock=FakeClock(),
        move_arm=FakeConsumedAction("move_arm", MoveArmRequest, GoalRequestTarget=Target),
        move_gripper=FakeConsumedAction("move_gripper", MoveGripperRequest),
        check_arm_move=FakeConsumedService("check_arm_move", CheckArmMoveRequest, RequestTarget=Target),
        limb_states=VacantSlot,
        video_stream=VacantSlot,
        depth_stream=VacantSlot,
        depth_stream_info=VacantSlot,
        get_color_intrinsics=VacantSlot,
        get_depth_intrinsics=VacantSlot,
        describe_sensors=VacantSlot,
        lookup_transform=VacantSlot,
        scan_items=scan_items,
        identify_item=identify_item,
        grab_item=grab_item,
        drop_item=drop_item,
        place_item=place_item,
        abort=abort,
        get_state=get_state,
        switch_model=switch_model,
        get_model=get_model,
        list_models=list_models,
        forget=forget,
    )
    modules.update(overrides)
    return Bindings(**modules)
