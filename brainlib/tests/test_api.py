"""The cell API in-process: argument shapes, return conversions, errors, and the
worker's cell semantics, with a recording transport instead of a container."""

import io
import os
import threading

import numpy as np
import pytest

from brainlib import api, protocol, worker_main
from brainlib.errors import RobotError
from brainlib.frame import Frame, Intrinsics


class Recorder:
    def __init__(self, answers=None):
        self.calls = []
        self.answers = answers or {}

    def call(self, op, args):
        self.calls.append((op, args))
        answer = self.answers.get(op)
        if isinstance(answer, Exception):
            raise answer
        return answer(args) if callable(answer) else answer


@pytest.fixture
def recorder():
    recorder = Recorder()
    api.set_transport(recorder)
    yield recorder
    api.set_transport(None)


def make_frame(height=4, width=6, depth=True):
    intrinsics = Intrinsics(width=width, height=height, fx=100.0, fy=100.0, cx=width / 2, cy=height / 2)
    return Frame(
        camera="chest",
        frame_id="chest_color_optical_frame",
        robot_frame="base_link",
        timestamp="2026-12-03T00:00:01Z",
        capture_index=3,
        rgb=np.full((height, width, 3), 7, dtype=np.uint8),
        color_intrinsics=intrinsics,
        T_base_camera=np.eye(4),
        depth=np.ones((height, width), dtype=np.float32) if depth else None,
        depth_intrinsics=intrinsics if depth else None,
    )


def test_robot_operations_send_their_argument_shapes(recorder):
    api.robot.info()
    api.robot.state()
    api.robot.describe_workspace(0.75)
    api.robot.check_positions([np.array([0.4, 0.0, 0.8]), (0.5, 0.1, 0.8)])
    api.robot.check_arm_move("right_arm", [0.4, -0.2, 0.9])
    api.robot.move_arm("right_arm", np.array([0.4, -0.2, 0.9]), [0, 0, 0, 2], duration_s=2, contact_gap_m=0.01)
    api.robot.move_arm_planned("left_arm", (0.4, 0.2, 0.9), planning_time_s=3)
    api.robot.move_arm_joints("left_arm", np.zeros(7), duration_s=1)
    api.robot.move_gripper("right_gripper", 1, max_effort=5)
    api.robot.move_to_ready(duration_s=3)
    api.robot.move_to_home()
    api.robot.stop("user")
    ops = dict(recorder.calls)
    assert [op for op, _ in recorder.calls] == [
        "robot.info", "robot.state", "robot.describe_workspace", "robot.check_positions", "robot.check_arm_move",
        "robot.move_arm", "robot.move_arm_planned", "robot.move_arm_joints", "robot.move_gripper",
        "robot.move_to_ready", "robot.move_to_home", "robot.stop",
    ]
    assert ops["robot.info"] == {} and ops["robot.state"] == {}
    assert ops["robot.describe_workspace"] == {"surface_height": 0.75}
    assert ops["robot.check_positions"] == {"points": [[0.4, 0.0, 0.8], [0.5, 0.1, 0.8]]}
    assert ops["robot.check_arm_move"] == {
        "arm": "right_arm", "position": [0.4, -0.2, 0.9], "orientation": None, "duration_s": 0.0,
    }
    assert ops["robot.move_arm"] == {
        "arm": "right_arm",
        "position": [0.4, -0.2, 0.9],
        "orientation": [0.0, 0.0, 0.0, 1.0],  # normalized
        "duration_s": 2.0,
        "contact_gap_m": 0.01,
        "settle_position_tolerance_m": 0.02,
        "settle_orientation_tolerance_rad": 0.15,
        "settle_timeout_s": 2.0,
    }
    assert ops["robot.move_arm_planned"] == {
        "arm": "left_arm", "position": [0.4, 0.2, 0.9], "orientation": None, "position_tolerance_m": 0.005,
        "orientation_tolerance_rad": 0.05, "free_axis": "none", "planning_time_s": 3.0, "duration_s": 0.0,
    }
    assert ops["robot.move_arm_joints"] == {"arm": "left_arm", "joint_positions": [0.0] * 7, "duration_s": 1.0}
    assert ops["robot.move_gripper"] == {"gripper": "right_gripper", "opening": 1.0, "max_effort": 5.0}
    assert ops["robot.move_to_ready"] == {"duration_s": 3.0}
    assert ops["robot.move_to_home"] == {"duration_s": 0.0}
    assert ops["robot.stop"] == {"reason": "user"}
    # Every argument is a plain JSON value (no numpy left).
    for _, args in recorder.calls:
        assert protocol.encode_value(args) == args


def test_joint_goal_operations_send_their_argument_shapes(recorder):
    down = {"position": np.array([0.3, -0.2, 0.4]), "orientation": (0, 2, 0, 0)}
    api.robot.check_line("right_arm", [down])
    api.robot.check_line("right_arm", [down], start_joint_positions=np.arange(7) / 10, avoid_collisions=False)
    api.robot.move_arm_planned_joints("right_arm", np.arange(7) / 10)
    api.robot.move_arm_planned_joints("right_arm", [0.1] * 7, tolerance_rad=0.02, planning_time_s=5, duration_s=2)
    assert [op for op, _ in recorder.calls] == ["robot.check_line"] * 2 + ["robot.move_arm_planned_joints"] * 2
    pose = {"position": [0.3, -0.2, 0.4], "orientation": [0.0, 1.0, 0.0, 0.0]}
    assert recorder.calls[0][1] == {"arm": "right_arm", "waypoints": [pose], "avoid_collisions": True}
    assert recorder.calls[1][1] == {
        "arm": "right_arm", "waypoints": [pose], "avoid_collisions": False, "start_joint_positions": [index / 10 for index in range(7)],
    }
    assert recorder.calls[2][1] == {
        "arm": "right_arm", "joint_positions": [index / 10 for index in range(7)], "tolerance_rad": 0.01, "planning_time_s": 3.0, "duration_s": 0.0,
    }
    assert recorder.calls[3][1] == {
        "arm": "right_arm", "joint_positions": [0.1] * 7, "tolerance_rad": 0.02, "planning_time_s": 5.0, "duration_s": 2.0,
    }
    for _, args in recorder.calls:
        assert protocol.encode_value(args) == args


def test_planner_operations(recorder):
    box = {"id": "table", "operation": "add", "position": [0.5, 0, 0.7], "orientation": [0, 0, 0, 1], "shapes": []}
    api.robot.planner.get_planning_scene()
    api.robot.planner.apply_collision_objects([box])
    api.robot.planner.apply_attached_collision_object("cube", "right_gripper_link", touch_links=("finger_a",))
    api.robot.planner.set_allowed_collision("cube", ["table"])
    api.robot.planner.clear_occupancy_map()
    assert recorder.calls == [
        ("planner.get_planning_scene", {}),
        ("planner.apply_collision_objects", {"objects": [box]}),
        ("planner.apply_attached_collision_object",
         {"object_id": "cube", "link_name": "right_gripper_link", "touch_links": ["finger_a"], "operation": "attach"}),
        ("planner.set_allowed_collision", {"name": "cube", "other_names": ["table"], "allowed": True}),
        ("planner.clear_occupancy_map", {}),
    ]


def test_brain_operations(recorder):
    api.brain.scan_items()
    api.brain.identify_item("the red cube")
    api.brain.grab_item(item_id="item_3")
    api.brain.grab_item(target=[0.4, 0.1, 0.8], gripper="left_gripper")
    api.brain.place_item(target={"position": (0.5, 0, 0.8), "orientation": (0, 0, 0, 1)})
    api.brain.drop_item(target_item_id="bowl")
    api.brain.get_state()
    api.brain.forget()
    api.brain.abort("why")
    assert recorder.calls == [
        ("brain.scan_items", {}),
        ("brain.identify_item", {"description": "the red cube"}),
        ("brain.grab_item", {"item_id": "item_3", "gripper_name": ""}),
        ("brain.grab_item", {"item_id": "", "gripper_name": "left_gripper", "target": {"position": [0.4, 0.1, 0.8]}}),
        ("brain.place_item", {"gripper_name": "", "target_item_id": "",
                              "target": {"position": [0.5, 0.0, 0.8], "orientation": [0.0, 0.0, 0.0, 1.0]}}),
        ("brain.drop_item", {"gripper_name": "", "target_item_id": "bowl"}),
        ("brain.get_state", {}),
        ("brain.forget", {}),
        ("brain.abort", {"reason": "why"}),
    ]
    with pytest.raises(ValueError, match="item_id or a target"):
        api.brain.grab_item()


def test_capture_returns_a_frame_from_a_frame_or_its_wire_dict(recorder):
    frame = make_frame()
    recorder.answers["robot.capture"] = frame
    assert api.robot.capture() is frame
    recorder.answers["robot.capture"] = frame.to_wire()
    converted = api.robot.capture("wrist_left", after="2026-12-03T00:00:00Z")
    assert isinstance(converted, Frame) and converted.capture_index == 3
    assert recorder.calls == [
        ("robot.capture", {"camera": "chest", "after": None}),
        ("robot.capture", {"camera": "wrist_left", "after": "2026-12-03T00:00:00Z"}),
    ]


def test_lookup_transform_returns_a_4x4(recorder):
    recorder.answers["robot.lookup_transform"] = np.eye(4).tolist()
    transform = api.robot.lookup_transform("base_link", "chest_color_optical_frame")
    assert transform.shape == (4, 4) and transform.dtype == np.float64
    assert recorder.calls[0] == (
        "robot.lookup_transform", {"target_frame": "base_link", "source_frame": "chest_color_optical_frame",
                                   "timestamp": None},
    )


@pytest.mark.parametrize(
    "call, match",
    [
        (lambda: api.robot.move_arm("a", [0, 0]), "3 numbers"),
        (lambda: api.robot.move_arm("a", [0, 0, float("nan")]), "finite"),
        (lambda: api.robot.move_arm("a", [0, 0, 1], [0, 0, 0, 0]), "unit quaternion"),
        (lambda: api.robot.move_arm("a", [0, 0, 1], duration_s=-1), "duration_s"),
        (lambda: api.robot.move_gripper("g", 1.5), "between 0 and 1"),
        (lambda: api.robot.check_positions([]), "at least one point"),
        (lambda: api.robot.move_arm_planned_joints("a", []), "finite numbers"),
        (lambda: api.robot.move_arm_planned_joints("a", [0.0, float("nan")]), "finite numbers"),
        (lambda: api.robot.move_arm_planned_joints("a", ["x"]), "joint positions"),
        (lambda: api.robot.move_arm_planned_joints("a", [0.0] * 7, tolerance_rad=-0.1), "tolerance_rad"),
        (lambda: api.robot.check_line("a", [[0, 0, 1]], start_joint_positions=[0.0, float("inf")]), "start_joint_positions"),
        (lambda: api.robot.check_line("a", [[0, 0, 1]], start_joint_positions=[0.0] * 7), "orientation"),
        (lambda: api.show(np.zeros((4, 4, 3), dtype=np.float64)), "uint8"),
        (lambda: api.vlm.ask("q", [np.zeros((4, 4, 2), dtype=np.uint8)]), "H x W x 3"),
    ],
)
def test_bad_arguments_fail_before_any_request(recorder, call, match):
    with pytest.raises(ValueError, match=match):
        call()
    assert recorder.calls == []


def test_robot_errors_propagate(recorder):
    recorder.answers["robot.move_arm"] = RobotError("robot.move_arm", "refused", "leased", "leased by bob")
    with pytest.raises(RobotError) as caught:
        api.robot.move_arm("right_arm", [0.4, 0, 0.9])
    assert (caught.value.outcome, caught.value.failure_kind) == ("refused", "leased")


def test_no_transport_is_unavailable():
    api.set_transport(None)
    with pytest.raises(RobotError) as caught:
        api.robot.state()
    assert caught.value.outcome == "unavailable"


def test_vlm_ask_sends_rgb_pictures(recorder):
    recorder.answers["vlm.ask"] = "a red cube"
    frame = make_frame()
    rgba = np.zeros((2, 3, 4), dtype=np.uint8)
    assert api.vlm.ask("what is it?", [frame, rgba]) == "a red cube"
    assert api.vlm.ask("and now?", frame) == "a red cube"
    op, args = recorder.calls[0]
    assert op == "vlm.ask" and args["question"] == "what is it?"
    assert [image.shape for image in args["images"]] == [(4, 6, 3), (2, 3, 3)]
    assert all(image.dtype == np.uint8 for image in args["images"])
    assert len(recorder.calls[1][1]["images"]) == 1


def test_show_and_progress(recorder):
    frame = make_frame()
    depth = np.array([[0.5, 1.0], [np.nan, 2.0]], dtype=np.float32)
    api.show(frame, "chest")
    api.show(depth, "depth")
    api.show(np.zeros((3, 3), dtype=np.uint8))
    api.progress("found it")
    shown = [args for op, args in recorder.calls if op == "session.show"]
    assert shown[0]["caption"] == "chest" and shown[0]["image"].shape == (4, 6, 3)
    picture = shown[1]["image"]
    assert picture.shape == (2, 2, 3) and picture.dtype == np.uint8
    assert picture[1, 0].tolist() == [0, 0, 0]  # NaN is black
    assert picture[0, 0].tolist() != picture[1, 1].tolist()  # near and far differ
    assert shown[2]["image"].shape == (3, 3, 3)
    assert recorder.calls[-1] == ("session.progress", {"message": "found it"})


def test_cell_namespace():
    errors = {}
    namespace = api.cell_namespace(errors)
    for name in ("robot", "brain", "vlm", "show", "progress", "RobotError", "Frame", "np", "cv2", "math", "time"):
        assert name in namespace, name
    assert namespace["robot"] is api.robot and namespace["np"] is np
    for name in ("geometry", "perception", "skills", "policies"):
        assert (name in namespace) != (name in errors)


def test_pipe_transport_matches_replies_and_raises_robot_errors():
    replies = io.BytesIO()
    protocol.write_message(replies, protocol.reply_result(99, "a stale reply"))
    protocol.write_message(replies, protocol.reply_result(1, {"rgb": np.ones((2, 2, 3), dtype=np.uint8)}))
    protocol.write_message(
        replies,
        protocol.reply_error(2, kind="robot", operation="robot.move_gripper", outcome="failed",
                             failure_kind="not_settled", message="the jaws did not settle"),
    )
    replies.seek(0)
    requests = io.BytesIO()
    transport = api.PipeTransport(replies, requests)
    transport.set_cell_runs(True)
    value = transport.call("robot.capture", {"camera": "chest"})
    assert value["rgb"].shape == (2, 2, 3)
    with pytest.raises(RobotError) as caught:
        transport.call("robot.move_gripper", {"gripper": "g", "opening": 0.0})
    assert caught.value.failure_kind == "not_settled" and caught.value.operation == "robot.move_gripper"
    with pytest.raises(RobotError) as gone:
        transport.call("robot.state", {})
    assert gone.value.failure_kind == "host_gone"
    requests.seek(0)
    sent = [protocol.read_message(requests) for _ in range(3)]
    assert [(m["id"], m["op"]) for m in sent] == [(1, "robot.capture"), (2, "robot.move_gripper"), (3, "robot.state")]


def test_a_call_after_its_cell_ended_is_refused_and_the_next_cell_gets_its_replies():
    # A thread a cell started calls after the cell ended: between cells the
    # worker reads the pipe itself, so the call is refused at once without a
    # write, and the next cell's call still gets its reply.
    replies = io.BytesIO()
    protocol.write_message(replies, protocol.reply_result(1, "the next cell's state"))
    replies.seek(0)
    requests = io.BytesIO()
    transport = api.PipeTransport(replies, requests)
    late = threading.Event()
    outcome: dict = {}

    def poll():
        late.wait()
        try:
            outcome["value"] = transport.call("robot.state", {})
        except RobotError as error:
            outcome["error"] = error

    transport.set_cell_runs(True)
    thread = threading.Thread(target=poll)
    thread.start()
    transport.set_cell_runs(False)
    late.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    error = outcome["error"]
    assert (error.outcome, error.failure_kind) == ("blocked", "not_allowed") and "no cell runs" in error.message
    assert requests.getvalue() == b""
    transport.set_cell_runs(True)
    assert transport.call("robot.state", {}) == "the next cell's state"
    requests.seek(0)
    assert protocol.read_message(requests)["id"] == 1


def test_a_cell_ends_only_after_a_call_in_flight_has_its_reply():
    host_read, worker_write = os.pipe()
    worker_read, host_write = os.pipe()
    with os.fdopen(worker_read, "rb") as from_host, os.fdopen(worker_write, "wb") as to_host, \
            os.fdopen(host_read, "rb") as requests, os.fdopen(host_write, "wb") as replies:
        transport = api.PipeTransport(from_host, to_host)
        transport.set_cell_runs(True)
        outcome: dict = {}
        caller = threading.Thread(target=lambda: outcome.update(value=transport.call("robot.state", {})))
        caller.start()
        request = protocol.read_message(requests)
        ended = threading.Event()
        ender = threading.Thread(target=lambda: (transport.set_cell_runs(False), ended.set()))
        ender.start()
        assert not ended.wait(0.2), "the cell's end was recorded while a call waited for its reply"
        protocol.write_message(replies, protocol.reply_result(request["id"], "state"))
        caller.join(timeout=5)
        ender.join(timeout=5)
        assert ended.is_set() and outcome["value"] == "state"


# The worker's cell semantics, in-process


def test_cells_share_one_namespace_and_return_the_last_expression(recorder):
    namespace = api.cell_namespace()
    first = worker_main.run_cell(namespace, 1, "x = 20\ny = x + 1\ny * 2")
    assert first["ok"] and first["value"] == "42"
    second = worker_main.run_cell(namespace, 2, "print('x is', x)\nx = None\nx")
    assert second["ok"] and second["stdout"] == "x is 20\n" and second["value"] is None
    third = worker_main.run_cell(namespace, 3, "_")
    assert third["value"] == "42"


def test_cell_errors_keep_the_cell_frames(recorder):
    namespace = api.cell_namespace()
    worker_main.run_cell(namespace, 1, "def f(v):\n    return 1 / v\n")
    result = worker_main.run_cell(namespace, 2, "import sys\nprint('before', file=sys.stderr)\nf(0)")
    assert not result["ok"]
    assert result["stderr"] == "before\n"
    error = result["error"]
    assert error["type"] == "ZeroDivisionError"
    assert 'File "<cell 2>", line 3' in error["traceback"]
    assert 'File "<cell 1>", line 2, in f' in error["traceback"]
    assert "worker_main" not in error["traceback"]
    syntax = worker_main.run_cell(namespace, 3, "if True print(1)")
    assert syntax["error"]["type"] == "SyntaxError" and "<cell 3>" in syntax["error"]["traceback"]
    exited = worker_main.run_cell(namespace, 4, "raise SystemExit(3)")
    assert exited["error"]["type"] == "SystemExit"


def test_cell_robot_error_carries_its_fields(recorder):
    recorder.answers["robot.move_to_ready"] = RobotError("robot.move_to_ready", "blocked", "motion_locked", "locked")
    result = worker_main.run_cell(api.cell_namespace(), 1, "robot.move_to_ready()")
    assert result["error"]["type"] == "RobotError"
    assert result["error"]["robot_error"] == {
        "operation": "robot.move_to_ready", "outcome": "blocked", "failure_kind": "motion_locked", "message": "locked",
    }


def test_cell_output_is_bounded_head_and_tail(recorder):
    result = worker_main.run_cell(api.cell_namespace(), 1, "for i in range(100000):\n    print(i)\n'x' * 10**6")
    stdout = result["stdout"]
    assert stdout.startswith("0\n1\n2\n") and stdout.endswith("99998\n99999\n")
    assert "characters omitted" in stdout
    assert len(stdout) < worker_main.STREAM_LIMIT_CHARS + 100
    assert len(result["value"]) < worker_main.VALUE_LIMIT_CHARS + 100
