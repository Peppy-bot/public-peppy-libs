"""What a cell sees: the robot, the Peppy brain backend, a vision model, and the session.

Every call below is one request to the trusted host, which validates it,
records it and runs it for the task's robot; the call blocks until the host
answers. A call returns the operation's value or raises `RobotError` with the
operation's own outcome:

- `refused`: the robot or the stack would not start it (leased by another
  client, halted, a value the robot rejects);
- `failed`: it started and did not succeed (unreachable, timeout, a brain
  answer with `success: false`, a gripper that closed on nothing);
- `cancelled`: a stop or a cancel ended it;
- `unavailable`: the endpoint could not answer;
- `blocked`: the host did not send it (a budget is spent, the task is
  stopping, motion is locked until the robot's state is reconciled, or the
  operation is not allowed).

Units and frames: positions are meters and orientations unit quaternions
`[x, y, z, w]`, both in the robot frame (`robot.info()["robot_frame"]`,
`base_link` for openarm_v2). Durations are seconds. A position may be any
sequence of 3 numbers (a list, a tuple, a numpy array), an orientation any
sequence of 4.

The robot is fixed by the host: no call takes a robot name.
"""

from __future__ import annotations

import math as _math
import threading
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

from brainlib import protocol
from brainlib.errors import BLOCKED, FAILED, RobotError
from brainlib.frame import Frame, Intrinsics

__all__ = [
    "ApiTransport",
    "PipeTransport",
    "Frame",
    "Intrinsics",
    "RobotError",
    "robot",
    "brain",
    "vlm",
    "show",
    "progress",
    "set_transport",
    "get_transport",
    "cell_namespace",
]


# Transport


class ApiTransport(Protocol):
    """Carries one operation to whoever executes it and returns its value.

    `call` returns the operation's value or raises `RobotError`.
    """

    def call(self, op: str, args: dict) -> Any: ...


class PipeTransport:
    """The worker's transport: a request on `out_stream`, then a blocking wait
    for the reply with the same id on `in_stream`.

    Calls from several threads of a cell are serialized: one request is in
    flight at a time. Calls are refused while no cell runs: between cells
    the worker reads the pipe itself, so a thread that outlives its cell
    would lose its reply or take the next cell message.
    """

    def __init__(self, in_stream, out_stream):
        self._in = in_stream
        self._out = out_stream
        self._lock = threading.Lock()
        self._next_id = 1
        self._cell_runs = False

    def set_cell_runs(self, runs: bool) -> None:
        """Record that a cell starts (True) or ended (False). Taken under the
        call lock, so a call in flight gets its reply before the cell's end
        is recorded."""
        with self._lock:
            self._cell_runs = runs

    def call(self, op: str, args: dict) -> Any:
        with self._lock:
            if not self._cell_runs:
                raise RobotError(op, BLOCKED, "not_allowed", f"no cell runs: a thread of an earlier cell called {op} after its cell ended")
            request_id = self._next_id
            self._next_id += 1
            protocol.write_message(self._out, protocol.request(request_id, op, args))
            while True:
                message = protocol.read_message(self._in)
                if message is None:
                    raise RobotError(op, FAILED, "host_gone", "the host closed the worker pipe")
                if message["type"] != protocol.REPLY:
                    raise protocol.ProtocolError(
                        f"a {message['type']} message arrived while {op} waited for its reply"
                    )
                if message["id"] != request_id:
                    # The reply of an earlier request that was given up on.
                    continue
                if "error" in message:
                    raise RobotError.from_wire(message["error"])
                return message["result"]


_transport: ApiTransport | None = None


def set_transport(transport: ApiTransport | None) -> None:
    """Route every call of this module through `transport` (None disconnects)."""
    global _transport
    _transport = transport


def get_transport() -> ApiTransport | None:
    return _transport


def _call(op: str, args: dict | None = None) -> Any:
    if _transport is None:
        raise RobotError(op, "unavailable", "no_transport", "brainlib.api has no transport to the host")
    return _transport.call(op, dict(args or {}))


# Argument checks


def _vector(value: Any, size: int, name: str) -> list[float]:
    try:
        items = [float(item) for item in np.asarray(value, dtype=np.float64).reshape(-1)]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be {size} numbers, not {value!r}") from error
    if len(items) != size:
        raise ValueError(f"{name} must be {size} numbers, not {len(items)}")
    if not all(_math.isfinite(item) for item in items):
        raise ValueError(f"{name} must be finite numbers, not {items}")
    return items


def _orientation(value: Any) -> list[float] | None:
    if value is None:
        return None
    quaternion = _vector(value, 4, "orientation")
    norm = _math.sqrt(sum(item * item for item in quaternion))
    if norm < 1e-6:
        raise ValueError("orientation must be a unit quaternion [x, y, z, w], not a zero vector")
    return [item / norm for item in quaternion]


def _pose(value: Any, name: str) -> dict | None:
    """A pose dict `{"position": [x, y, z], "orientation": [x, y, z, w]?}` from a
    dict with those keys or a bare 3-vector position."""
    if value is None:
        return None
    if isinstance(value, dict):
        if "position" not in value:
            raise ValueError(f"{name} needs a 'position'")
        pose = {"position": _vector(value["position"], 3, f"{name} position")}
        orientation = _orientation(value.get("orientation"))
        if orientation is not None:
            pose["orientation"] = orientation
        return pose
    return {"position": _vector(value, 3, name)}


def _joints(value: Any, name: str) -> list[float]:
    """A non-empty list of finite joint positions (rad)."""
    try:
        joints = [float(item) for item in np.asarray(value, dtype=np.float64).reshape(-1)]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be joint positions (numbers), not {value!r}") from error
    if not joints or not all(_math.isfinite(item) for item in joints):
        raise ValueError(f"{name} must be finite numbers, one per joint of the arm, not {joints}")
    return joints


def _nonnegative(value: float, name: str) -> float:
    number = float(value)
    if not _math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite number >= 0, not {value!r}")
    return number


def _rgb_image(image: Any, name: str = "image") -> np.ndarray:
    """An H x W x 3 uint8 RGB array from a Frame (its rgb), an RGB or RGBA
    uint8 array, or a grey uint8 array."""
    if isinstance(image, Frame):
        return np.ascontiguousarray(image.rgb)
    array = np.asarray(image)
    if array.dtype != np.uint8:
        raise ValueError(f"{name} must be a Frame or a uint8 RGB array, not dtype {array.dtype}")
    if array.ndim == 2:
        return np.ascontiguousarray(np.repeat(array[:, :, None], 3, axis=2))
    if array.ndim == 3 and array.shape[2] in (3, 4):
        return np.ascontiguousarray(array[:, :, :3])
    raise ValueError(f"{name} must be H x W x 3, not shape {array.shape}")


def depth_to_rgb(depth: np.ndarray) -> np.ndarray:
    """A float depth picture (meters, NaN where invalid) as an RGB uint8 picture:
    the turbo colormap from the nearest valid depth (blue) to the farthest
    (red), black where the depth is NaN, infinite or not above 0."""
    import cv2

    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError(f"a depth picture must be H x W, not shape {depth.shape}")
    valid = np.isfinite(depth) & (depth > 0)
    scaled = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        low = float(depth[valid].min())
        high = float(depth[valid].max())
        span = max(high - low, 1e-6)
        scaled[valid] = np.clip((depth[valid] - low) / span * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return np.ascontiguousarray(colored[:, :, ::-1])


# The robot


class Planner:
    """The collision planning scene of the robot's motion planner (`planner.*`).

    `robot.move_arm_planned` plans around what this scene holds; `robot.move_arm`
    does not read it.
    """

    def get_planning_scene(self) -> dict:
        """The planner's planning scene as the endpoint describes it: the collision
        objects with their ids, poses and shapes, the attached objects and the
        allowed collisions."""
        return _call("planner.get_planning_scene")

    def apply_collision_objects(self, objects: Sequence[dict]) -> dict:
        """Add, move or remove collision objects, all or none, in order.

        Each object is a dict: `id` (str), `operation` ("add", "move" or
        "remove"), `position` [x, y, z] and `orientation` [x, y, z, w] of the
        object in the robot frame (optional `frame` names another frame), and
        `shapes`: a list of dicts with `kind` ("box", "sphere", "cylinder" or
        "mesh"), `dimensions` (a box's full side lengths x, y, z; a sphere's
        radius; a cylinder's height then radius; meters), `position` and
        `orientation` relative to the object, and `mesh_vertices` /
        `mesh_triangles` (empty for a primitive). Returns the endpoint's answer.
        """
        return _call("planner.apply_collision_objects", {"objects": list(objects)})

    def apply_attached_collision_object(
        self, object_id: str, link_name: str, *, touch_links: Sequence[str] = (), operation: str = "attach"
    ) -> dict:
        """Attach the collision object `object_id` of the planning scene to an
        arm's grasp link `link_name` where it stands (operation "attach"), so
        that the planner moves it with the link (an item held in a gripper),
        or detach it where it stands (operation "detach", which reads only
        `object_id`). `touch_links` are the robot links the object may touch
        (the arm's `gripper_links` from `robot.info()`). Returns the
        endpoint's answer."""
        return _call(
            "planner.apply_attached_collision_object",
            {
                "object_id": str(object_id),
                "link_name": str(link_name),
                "touch_links": [str(link) for link in touch_links],
                "operation": str(operation),
            },
        )

    def set_allowed_collision(self, name: str, other_names: Sequence[str], allowed: bool = True) -> dict:
        """Allow (or forbid again) contact between the object or link `name`
        and each of `other_names`. Returns the endpoint's answer."""
        return _call(
            "planner.set_allowed_collision",
            {"name": str(name), "other_names": [str(other) for other in other_names], "allowed": bool(allowed)},
        )

    def clear_occupancy_map(self) -> dict:
        """Empty the planner's occupancy map (the obstacles it measured from
        depth). Returns the endpoint's answer."""
        return _call("planner.clear_occupancy_map")


class Robot:
    """The task's robot. Each method is one gateway operation `robot.<name>`."""

    def __init__(self) -> None:
        self.planner = Planner()

    def info(self) -> dict:
        """What the robot is: a dict with `robot` (its name), `model`,
        `robot_frame` (the frame of every position and orientation of this
        API), `arms` (a list of dicts: `name`, `gripper`, `joint_names`, joint
        limits, `grasp_link`, `approach_axis` and `closing_axis` of the grasp
        frame), `cameras` (a list of dicts: `name`, `kind` ("rgb" for colour only,
        "rgbd" for colour and depth), `frame`, `carried_by` (the arm that carries it, or empty),
        intrinsics) and the park pose. Does not move the robot."""
        return _call("robot.info")

    def state(self) -> dict:
        """The measured state now: a dict with `timestamp`, per arm its joint
        positions (rad) and its grasp-point pose (`position` m and
        `orientation` [x, y, z, w] in the robot frame), per gripper its
        opening (0 closed, 1 open), and the collision readout. Does not move
        the robot."""
        return _call("robot.state")

    def capture(self, camera: str = "chest", after: str | None = None) -> Frame:
        """A fresh picture of `camera` as a `Frame`.

        `after`: an RFC 3339 simulation-clock time; the capture is taken at or
        after it (pass the timestamp of the end of a motion to see its
        result). None takes the next capture.

        The Frame holds `rgb` (H x W x 3 uint8, RGB order), `depth` (h x w
        float32 meters along the optical axis, NaN where invalid, aligned to
        the colour viewpoint; None for a colour-only camera),
        `color_intrinsics` and `depth_intrinsics` (pinhole, pixels),
        `T_base_camera` (4 x 4 float64: maps a point of the camera's optical
        frame, +X right, +Y down, +Z forward, to the robot frame at the
        capture time), `timestamp`, `capture_index`, `camera`, `frame_id`,
        `robot_frame`, `carried_by`. Colour and depth come from the same
        capture index.
        """
        args: dict[str, Any] = {"camera": str(camera), "after": None if after is None else str(after)}
        value = _call("robot.capture", args)
        return value if isinstance(value, Frame) else Frame.from_wire(value)

    def lookup_transform(self, target_frame: str, source_frame: str, timestamp: str | None = None) -> np.ndarray:
        """The 4 x 4 float64 transform that maps a point of `source_frame` to
        `target_frame`, both frames of the robot's tree (the robot frame, a
        camera's optical frame, a link), at `timestamp` (RFC 3339) or at the
        latest time the tree holds when None."""
        value = _call(
            "robot.lookup_transform",
            {
                "target_frame": str(target_frame),
                "source_frame": str(source_frame),
                "timestamp": None if timestamp is None else str(timestamp),
            },
        )
        return np.asarray(value, dtype=np.float64).reshape(4, 4)

    def describe_workspace(self, surface_height: float) -> dict:
        """Where on a flat, level, empty surface at `surface_height` meters above
        the robot's base point the robot can work, from its design and its
        perception camera's field of view (it sees no real surface or obstacle).
        Returns the endpoint's answer."""
        return _call("robot.describe_workspace", {"surface_height": float(surface_height)})

    def check_positions(self, points: Iterable[Sequence[float]]) -> dict:
        """Whether the grasp point can work each of `points` (each [x, y, z] m
        in the robot frame), from the robot's design and its perception
        camera's field of view; obstacles are not checked. Returns the
        endpoint's answer, one verdict per point in order."""
        checked = [_vector(point, 3, "point") for point in points]
        if not checked:
            raise ValueError("points must hold at least one point")
        return _call("robot.check_positions", {"points": checked})

    def check_arm_move(
        self,
        arm: str,
        position: Sequence[float],
        orientation: Sequence[float] | None = None,
        *,
        duration_s: float = 0.0,
    ) -> dict:
        """Whether `move_arm` with the same arguments could start, without moving.

        Returns a dict with `reachable` (bool), `reason` (str, why not) and
        `duration_s` (the duration the move would take, s)."""
        return _call(
            "robot.check_arm_move",
            {
                "arm": str(arm),
                "position": _vector(position, 3, "position"),
                "orientation": _orientation(orientation),
                "duration_s": _nonnegative(duration_s, "duration_s"),
            },
        )

    def plan_arm_move(
        self,
        arm: str,
        position: Sequence[float],
        orientation: Sequence[float] | None = None,
        *,
        position_tolerance_m: float = 0.005,
        orientation_tolerance_rad: float = 0.05,
        free_axis: str = "none",
        planning_time_s: float = 1.0,
    ) -> dict:
        """Whether `move_arm_planned` with the same goal would find a
        collision-free path, without moving: the planner plans the path and
        nothing executes it. Not a robot action (no budget spent).

        The arguments mean what they mean for `move_arm_planned`.

        Returns a dict with `reachable` (bool), `failure_kind` and `message`
        (why not: "unreachable" when no joint positions meet the goal clear of
        obstacles, "no_path" when none joins them, "start_in_collision" when
        the arm starts touching or too near an obstacle; empty when
        reachable), `start_in_collision` (bool), `waypoints` (the number of
        path points), `planning_s`, `final_pose` (the planned grasp-point
        `position` and `orientation` at the path's end, None when not
        reachable) and, when reachable, `final_joint_positions` (the arm's
        joints at the path's end, rad, in the order of `robot.info()` joint
        names). The planner samples its goal joints anew each time, so two
        plans to one pose can end in different arm configurations: pass the
        `final_joint_positions` of the plan you choose to `check_line(...,
        start_joint_positions=...)` and `move_arm_planned_joints`. Raises
        `RobotError` only when the planner refused the request (a rejected
        value, no depth frame yet) or did not answer."""
        return _call(
            "robot.plan_arm_move",
            {
                "arm": str(arm),
                "position": _vector(position, 3, "position"),
                "orientation": _orientation(orientation),
                "position_tolerance_m": _nonnegative(position_tolerance_m, "position_tolerance_m"),
                "orientation_tolerance_rad": _nonnegative(orientation_tolerance_rad, "orientation_tolerance_rad"),
                "free_axis": str(free_axis),
                "planning_time_s": _nonnegative(planning_time_s, "planning_time_s"),
            },
        )

    def check_line(
        self,
        arm: str,
        waypoints: Iterable[Any],
        *,
        avoid_collisions: bool = True,
        start_joint_positions: Sequence[float] | None = None,
    ) -> dict:
        """Whether `arm`'s grasp point can follow straight lines from where it
        stands through `waypoints`, without moving: the planner computes the
        Cartesian path. Each waypoint is a dict `{"position": [x, y, z],
        "orientation": [x, y, z, w]}` or a bare position; a missing
        orientation keeps the grasp point's orientation now. With
        `avoid_collisions` False only reach and precision are checked (no
        obstacle), which tells whether an obstacle is what blocks a line.

        `start_joint_positions` (rad, in the order of `robot.info()` joint
        names, one per joint of the arm) starts the lines from that arm
        configuration instead of where the arm stands, such as the
        `final_joint_positions` of a `plan_arm_move`; the lines then start at
        the grasp-point pose of that configuration, and every waypoint must
        name its orientation.

        Use it before a straight approach or retreat (a descent onto an item,
        a lift) to learn whether `move_arm` can do it. For a descent after a
        planned move, check the line from each candidate plan's end joints
        and move with `move_arm_planned_joints` to the one whose line is
        reachable: the same pose reached in another arm configuration can
        leave the joint limits partway down.

        Returns a dict with `fraction` (0 to 1, the share of the lines the
        arm can follow), `reachable` (bool, fraction >= 0.999), `failure_kind`
        and `message` (why not, empty when reachable), `waypoints` (the number
        of path points) and `final_pose` (where the valid part ends)."""
        poses = [_pose(point, "waypoint") for point in waypoints]
        if not poses:
            raise ValueError("waypoints must hold at least one pose")
        args: dict[str, Any] = {"arm": str(arm), "waypoints": poses, "avoid_collisions": bool(avoid_collisions)}
        if start_joint_positions is not None:
            args["start_joint_positions"] = _joints(start_joint_positions, "start_joint_positions")
            if any("orientation" not in pose for pose in poses):
                raise ValueError("with start_joint_positions every waypoint needs an 'orientation'")
        return _call("robot.check_line", args)

    def check_joint_path(
        self, arm: str, waypoints: Iterable[Sequence[float]], *, start_joint_positions: Sequence[float] | None = None
    ) -> dict:
        """Whether `arm` can run through the joint configurations `waypoints`
        (each a list of joint positions, rad, in the order of `robot.info()`
        joint names) without touching the planning scene, what the depth camera
        has seen or the robot itself, and within its joint limits, without
        moving. Starts where the arm stands, or at `start_joint_positions`.

        Returns a dict with `clear` (bool), `clear_waypoints` (how many
        waypoints from the first pass) and `reason` (what fails and how close
        it comes, empty when clear)."""
        points = [[float(value) for value in np.asarray(point, dtype=np.float64).reshape(-1)] for point in waypoints]
        if not points:
            raise ValueError("waypoints must hold at least one joint configuration")
        args: dict[str, Any] = {"arm": str(arm), "waypoints": points}
        if start_joint_positions is not None:
            args["start_joint_positions"] = [float(value) for value in np.asarray(start_joint_positions, dtype=np.float64).reshape(-1)]
        return _call("robot.check_joint_path", args)

    def move_arm(
        self,
        arm: str,
        position: Sequence[float],
        orientation: Sequence[float] | None = None,
        *,
        duration_s: float = 0.0,
        contact_gap_m: float = 0.0,
        settle_position_tolerance_m: float = 0.02,
        settle_orientation_tolerance_rad: float = 0.15,
        settle_timeout_s: float = 2.0,
    ) -> dict:
        """Move `arm`'s grasp point in a straight line to `position` (m, robot
        frame) with `orientation` (unit quaternion [x, y, z, w], robot frame),
        or keeping the orientation it starts with when `orientation` is None.

        NOT collision-checked against the room or the planning scene: use
        `move_arm_planned` to move around obstacles.

        `duration_s`: requested duration, 0 for the fastest the joint limits
        allow (at most 60). `contact_gap_m`: when > 0, the move ends early
        ("on contact") once the measured grasp point lags the commanded one by
        more than this distance; 0 for no contact detection. The settle
        tolerances: how near the measured grasp point must come to the
        target, and `settle_timeout_s` how long after the planned end it may
        take.

        Returns a dict with `final_pose` (the measured grasp-point pose:
        `position`, `orientation`) and `ended_on_contact` (bool). Raises
        `RobotError`: `failed` with failure_kind "unreachable" when no
        straight line reaches the target (check first with `check_arm_move`
        or `check_line`, or use `move_arm_planned`), `failed` when the arm
        did not settle, `refused` for a leased or halted robot.
        """
        return _call(
            "robot.move_arm",
            {
                "arm": str(arm),
                "position": _vector(position, 3, "position"),
                "orientation": _orientation(orientation),
                "duration_s": _nonnegative(duration_s, "duration_s"),
                "contact_gap_m": _nonnegative(contact_gap_m, "contact_gap_m"),
                "settle_position_tolerance_m": _nonnegative(settle_position_tolerance_m, "settle_position_tolerance_m"),
                "settle_orientation_tolerance_rad": _nonnegative(
                    settle_orientation_tolerance_rad, "settle_orientation_tolerance_rad"
                ),
                "settle_timeout_s": _nonnegative(settle_timeout_s, "settle_timeout_s"),
            },
        )

    def move_arm_planned(
        self,
        arm: str,
        position: Sequence[float],
        orientation: Sequence[float] | None = None,
        *,
        position_tolerance_m: float = 0.005,
        orientation_tolerance_rad: float = 0.05,
        free_axis: str = "none",
        planning_time_s: float = 5.0,
        duration_s: float = 0.0,
    ) -> dict:
        """Move `arm`'s grasp point to `position` (m, robot frame) with
        `orientation` (unit quaternion [x, y, z, w], robot frame; None for no
        orientation goal) along a collision-free joint path: the planner plans
        around the planning scene (`robot.planner`) and the robot executes the
        path.

        `position_tolerance_m` and `orientation_tolerance_rad` bound the goal.
        `free_axis` ("none", "x", "y" or "z") leaves the rotation about that
        axis of the grasp frame free: "z" keeps the approach direction but
        lets the jaws take any heading about it, which the arm reaches in many
        more places (use it when the jaw heading does not matter, such as
        above a round object or to set a held object down).
        `planning_time_s` is the planner's time (its inverse kinematics samples
        until then; more time finds goals in tight places), `duration_s` the
        execution (0 for the fastest).

        Returns a dict with `final_pose` (the measured grasp-point pose).
        Raises `RobotError` (`failed` when no path was found or execution did
        not settle).
        """
        return _call(
            "robot.move_arm_planned",
            {
                "arm": str(arm),
                "position": _vector(position, 3, "position"),
                "orientation": _orientation(orientation),
                "position_tolerance_m": _nonnegative(position_tolerance_m, "position_tolerance_m"),
                "orientation_tolerance_rad": _nonnegative(orientation_tolerance_rad, "orientation_tolerance_rad"),
                "free_axis": str(free_axis),
                "planning_time_s": _nonnegative(planning_time_s, "planning_time_s"),
                "duration_s": _nonnegative(duration_s, "duration_s"),
            },
        )

    def move_arm_planned_joints(
        self,
        arm: str,
        joint_positions: Sequence[float],
        *,
        tolerance_rad: float = 0.01,
        planning_time_s: float = 3.0,
        duration_s: float = 0.0,
    ) -> dict:
        """Move `arm` to the joint configuration `joint_positions` (rad, in the
        order of `robot.info()` joint names, one per joint of the arm) along a
        collision-free joint path: the planner plans around the planning
        scene (`robot.planner`), what the depth camera has seen and the robot
        itself, and the robot executes the path. A robot action.

        Use it to reach a pose in one chosen arm configuration: plan the pose
        with `plan_arm_move` (several times if needed), check the next line
        with `check_line(..., start_joint_positions=...)` from each plan's
        `final_joint_positions`, then pass the chosen ones here.
        `move_arm_planned` to the same pose may end in another configuration.

        `tolerance_rad`: how far each joint may end from its target, either
        side. `planning_time_s`: the planner's time. `duration_s`: the
        execution (0 for the fastest).

        Returns a dict with `final_joint_positions` (the measured joints at
        the end), `final_pose` (the measured grasp-point `position` and
        `orientation`), `planned_pose` (the grasp-point pose at the path's
        end), `waypoints`, `planning_s` and `ended_on_contact`. Raises
        `RobotError`: `refused` with failure_kind "rejected", before anything
        moves, for a target more than 0.001 rad outside a joint limit or of
        the wrong length; `failed` with the planner's failure_kind (such as
        "no_path" or "start_in_collision") and message when no path was
        found; `failed` when execution did not settle.
        """
        return _call(
            "robot.move_arm_planned_joints",
            {
                "arm": str(arm),
                "joint_positions": _joints(joint_positions, "joint_positions"),
                "tolerance_rad": _nonnegative(tolerance_rad, "tolerance_rad"),
                "planning_time_s": _nonnegative(planning_time_s, "planning_time_s"),
                "duration_s": _nonnegative(duration_s, "duration_s"),
            },
        )

    def move_arm_joints(self, arm: str, joint_positions: Sequence[float], *, duration_s: float = 0.0) -> dict:
        """Drive `arm`'s joints to `joint_positions` (rad, in the order of
        `robot.info()` joint names). Not collision-checked against the room.
        Returns a dict with the final measured joint positions."""
        joints = [float(value) for value in np.asarray(joint_positions, dtype=np.float64).reshape(-1)]
        if not joints or not all(_math.isfinite(value) for value in joints):
            raise ValueError("joint_positions must be finite numbers")
        return _call(
            "robot.move_arm_joints",
            {"arm": str(arm), "joint_positions": joints, "duration_s": _nonnegative(duration_s, "duration_s")},
        )

    def move_gripper(self, gripper: str, opening: float, *, max_effort: float = 0.0) -> dict:
        """Drive `gripper` to `opening`, a fraction of full jaw travel: 0 closed,
        1 fully open. `max_effort` caps the grip in the gripper's own effort
        unit, 0 for the gripper's own limit.

        Returns a dict with `final_opening` (the measured opening, 0 to 1) and
        `settled` (bool). A gripper closed on an item stops above 0: compare
        `final_opening` with the item's width to tell a grasp from a miss."""
        opening = float(opening)
        if not (0.0 <= opening <= 1.0):
            raise ValueError(f"opening must be between 0 and 1, not {opening}")
        return _call(
            "robot.move_gripper",
            {"gripper": str(gripper), "opening": opening, "max_effort": _nonnegative(max_effort, "max_effort")},
        )

    def move_to_ready(self, *, duration_s: float = 0.0) -> dict:
        """Move every arm to the robot's ready pose (arms raised in front of the
        body, clear of the table). Not collision-checked against the room."""
        return _call("robot.move_to_ready", {"duration_s": _nonnegative(duration_s, "duration_s")})

    def move_to_home(self, *, duration_s: float = 0.0) -> dict:
        """Move every arm to the robot's home (park) pose. Not collision-checked
        against the room."""
        return _call("robot.move_to_home", {"duration_s": _nonnegative(duration_s, "duration_s")})

    def stop(self, reason: str = "") -> dict:
        """Stop every motion of the robot now. Returns the parts it stopped."""
        return _call("robot.stop", {"reason": str(reason)})


# The Peppy brain backend


def _brain_backend_withheld() -> str | None:
    """Why the host withholds the brain backend in this deployment, or None
    when it offers it (or is a host that does not say)."""
    try:
        answer = _call("session.capabilities")
    except RobotError:
        return None
    if isinstance(answer, dict) and answer.get("brain_backend") == "off":
        return str(answer.get("brain_backend_reason") or "the deployment turned it off")
    return None


class Brain:
    """The existing Peppy brain backend of the robot (`brain.*`): its own item
    perception and its own grasp and place skills. A brain answer with
    `success: false` raises `RobotError` (`failed`).

    The requests carry the argument names of the robot endpoint's brain tools
    (`gripper_name`, `item_id`, `target`, `target_item_id`), which the gateway
    checks against the tool's own schema."""

    def scan_items(self) -> dict:
        """Find the items in view of the perception camera. Returns the
        brain's answer: the items with their ids, labels and positions (m)
        in the frame and at the timestamp the answer names."""
        return _call("brain.scan_items")

    def identify_item(self, description: str) -> dict:
        """Find the one item that matches `description` (natural language, such
        as "the red cube"). Returns the brain's answer with the item's id and
        position."""
        return _call("brain.identify_item", {"description": str(description)})

    def grab_item(self, item_id: str = "", gripper: str = "", target: Any = None) -> dict:
        """Grasp an item with the brain's own grasp skill.

        Give `item_id` from `scan_items` / `identify_item`, or leave it empty
        and give `target`: the grasp-point pose, a dict `{"position": [x, y, z],
        "orientation": [x, y, z, w]}` (orientation optional) or a bare
        position, in the robot frame. `gripper` names the gripper, or empty to
        let the brain choose a free one. Returns the brain's answer naming the
        gripper that took the item."""
        if not item_id and target is None:
            raise ValueError("grab_item needs an item_id or a target")
        args = {"item_id": str(item_id), "gripper_name": str(gripper)}
        if target is not None:
            args["target"] = _pose(target, "target")
        return _call("brain.grab_item", args)

    def place_item(self, gripper: str = "", target_item_id: str = "", target: Any = None) -> dict:
        """Place the item that `gripper` holds (empty: the one gripper that holds
        an item) on the item `target_item_id`, or at `target` (a pose dict or
        a bare position, robot frame). Returns the brain's answer."""
        if not target_item_id and target is None:
            raise ValueError("place_item needs a target_item_id or a target")
        args = {"gripper_name": str(gripper), "target_item_id": str(target_item_id)}
        if target is not None:
            args["target"] = _pose(target, "target")
        return _call("brain.place_item", args)

    def drop_item(self, gripper: str = "", target_item_id: str = "") -> dict:
        """Open `gripper` (empty: the one that holds an item) above where it is,
        or above the item `target_item_id`, and let the item fall. Returns the
        brain's answer."""
        return _call("brain.drop_item", {"gripper_name": str(gripper), "target_item_id": str(target_item_id)})

    def get_state(self) -> dict:
        """The brain's state: the items it knows and what each gripper holds."""
        return _call("brain.get_state")

    def forget(self) -> dict:
        """Make the brain forget the items it found."""
        return _call("brain.forget")

    def abort(self, reason: str = "") -> dict:
        """Abort the brain's running action."""
        return _call("brain.abort", {"reason": str(reason)})


# The vision model


class Vlm:
    """A vision-language model run by the trusted host (counted in the task's
    model budget)."""

    def ask(self, question: str, images: Sequence[Any] = ()) -> str:
        """Ask `question` about `images` (Frames, whose `rgb` is sent, or H x W x 3
        uint8 RGB arrays) and return the model's answer as text. Ask short,
        concrete questions; the answer is a judgement, not a measurement."""
        if isinstance(images, (Frame, np.ndarray)):
            images = [images]
        pictures = [_rgb_image(image, "images[]") for image in images]
        value = _call("vlm.ask", {"question": str(question), "images": pictures})
        return str(value)


# The session


def show(image: Any, caption: str = "") -> None:
    """Show a picture to the Director with `caption`: it appears in the Director's
    next view and in the task's record.

    `image` is a Frame (its rgb is shown), an H x W x 3 (or RGBA, or grey)
    uint8 RGB array, or a float H x W depth array in meters (shown with the
    turbo colormap, near blue, far red, NaN black)."""
    if isinstance(image, np.ndarray) and image.ndim == 2 and np.issubdtype(image.dtype, np.floating):
        picture = depth_to_rgb(image)
    else:
        picture = _rgb_image(image)
    _call("session.show", {"image": picture, "caption": str(caption)})


def progress(message: str) -> None:
    """One short progress line for the user, such as "found the red cube"."""
    _call("session.progress", {"message": str(message)})


robot = Robot()
brain = Brain()
vlm = Vlm()


# The cell namespace

_OPTIONAL_MODULES = ("geometry", "perception", "skills", "policies")


def cell_namespace(import_errors: dict[str, str] | None = None) -> dict:
    """The names a cell starts with.

    The names: robot, brain, vlm, show, progress, RobotError, Frame,
    Intrinsics, np (numpy), cv2, math, time, and the brainlib modules
    geometry, perception, skills and policies when they import. A module that is
    missing or fails to import is left out, and when `import_errors` is
    given it gets the module's name and the error text.
    """
    import importlib
    import math
    import time

    import cv2

    namespace: dict[str, Any] = {
        "__name__": "__cell__",
        "__builtins__": __builtins__,
        "robot": robot,
        "brain": brain,
        "vlm": vlm,
        "show": show,
        "progress": progress,
        "RobotError": RobotError,
        "Frame": Frame,
        "Intrinsics": Intrinsics,
        "np": np,
        "cv2": cv2,
        "math": math,
        "time": time,
    }
    for name in _OPTIONAL_MODULES:
        try:
            namespace[name] = importlib.import_module(f"brainlib.{name}")
        except Exception as error:  # missing, or present and broken
            if import_errors is not None:
                import_errors[name] = f"{type(error).__name__}: {error}"
    return namespace
