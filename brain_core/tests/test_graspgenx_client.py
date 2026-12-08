"""The GraspGenX client against a fake REP server, the tcp conversion and
the record of a call."""

import math
import threading

import msgpack
import msgpack_numpy
import numpy as np
import pytest
import zmq
from control_core_py.geometry import rotate

from brain_core.manipulators.graspgenx.client import (
    GraspGenXError,
    GraspGenXNoReply,
    GraspReply,
    address_from,
    infer_grasps,
    parse_address,
    parse_points,
    parse_reply,
)
from brain_core.manipulators.graspgenx.frames import T_FIX, best_candidates, pose_of, tcp_poses
from brain_core.manipulators.graspgenx.record import record_dir_from, write_record

POINTS = np.array([[0.30, 0.10, 0.45], [0.31, 0.11, 0.46], [0.29, 0.09, 0.44]], dtype=np.float32)


class FakeServer:
    """A REP socket on a free port of 127.0.0.1 that answers one request
    with `reply`, msgpack with numpy arrays or the bytes as they are, and
    keeps the request it got; with `reply` None no thread reads the socket,
    so no request gets an answer."""

    def __init__(self, reply) -> None:
        self.reply = reply
        self.requests: list[dict] = []
        self.socket = zmq.Context.instance().socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        port = self.socket.bind_to_random_port("tcp://127.0.0.1")
        self.address = f"tcp://127.0.0.1:{port}"
        if reply is not None:
            self.thread = threading.Thread(target=self._serve_one, daemon=True)
            self.thread.start()

    def _serve_one(self) -> None:
        raw = self.socket.recv()
        self.requests.append(msgpack.unpackb(raw, object_hook=msgpack_numpy.decode, raw=False))
        reply = self.reply if isinstance(self.reply, bytes) else msgpack.packb(self.reply, default=msgpack_numpy.encode, use_bin_type=True)
        self.socket.send(reply)

    def close(self) -> None:
        self.socket.close(linger=0)


def a_reply(count: int = 3) -> dict:
    grasps = np.repeat(np.eye(4, dtype=np.float32)[None], count, axis=0)
    grasps[:, 0, 3] = np.arange(count, dtype=np.float32) / 10
    return {"grasps": grasps, "confidences": np.linspace(0.9, 0.5, count, dtype=np.float32), "timing": {"infer_ms": 12.5}}


def test_an_infer_request_carries_the_points_and_the_gripper_and_reads_the_grasps():
    server = FakeServer(a_reply())
    try:
        reply = infer_grasps(POINTS, address=server.address, timeout_ms=5_000)
    finally:
        server.close()
    [request] = server.requests
    assert request["action"] == "infer"
    assert request["gripper_name"] == "openarm_v2"
    assert request["grasp_threshold"] == -1.0
    assert (request["num_grasps"], request["topk_num_grasps"]) == (200, 100)
    np.testing.assert_array_equal(request["point_cloud"], POINTS)
    assert request["point_cloud"].dtype == np.float32
    assert reply.grasps.shape == (3, 4, 4) and reply.grasps.dtype == np.float32
    np.testing.assert_allclose(reply.confidences, [0.9, 0.7, 0.5])
    assert reply.infer_ms == 12.5


def test_an_error_reply_raises_with_the_servers_words():
    server = FakeServer({"error": "ValueError: point_cloud must be (N, 3)"})
    try:
        with pytest.raises(GraspGenXError, match="point_cloud must be"):
            infer_grasps(POINTS, address=server.address, timeout_ms=5_000)
    finally:
        server.close()


@pytest.mark.parametrize("raw", [b"not msgpack", msgpack.packb(a_reply(), default=msgpack_numpy.encode, use_bin_type=True)[:-5]])
def test_a_reply_that_is_not_msgpack_with_numpy_arrays_raises_a_graspgenx_error(raw):
    server = FakeServer(raw)
    try:
        with pytest.raises(GraspGenXError, match="sent a reply that is not msgpack with numpy arrays") as raised:
            infer_grasps(POINTS, address=server.address, timeout_ms=5_000)
    finally:
        server.close()
    assert not isinstance(raised.value, GraspGenXNoReply)


def test_a_server_that_never_answers_raises_and_the_next_call_still_works():
    silent = FakeServer(None)
    try:
        with pytest.raises(GraspGenXNoReply, match="did not answer within 200 ms"):
            infer_grasps(POINTS, address=silent.address, timeout_ms=200)
    finally:
        silent.close()
    server = FakeServer(a_reply(1))
    try:
        assert len(infer_grasps(POINTS, address=server.address, timeout_ms=5_000).grasps) == 1
    finally:
        server.close()


@pytest.mark.parametrize("points", [np.zeros((0, 3)), np.zeros((4, 2)), np.array([[0.0, math.nan, 0.0]])])
def test_points_the_server_cannot_take_are_refused_before_any_call(points):
    with pytest.raises(ValueError):
        parse_points(points)


def _rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


@pytest.mark.parametrize("address", ["tcp://localhost:5556", "tcp://127.0.0.1:5556", "tcp://[::1]:5556", "ipc:///tmp/graspgenx"])
def test_a_zmq_address_parses_to_itself(address):
    assert parse_address(address) == address


@pytest.mark.parametrize("address", [
    "localhost:5556", "", "tcp://localhost", "tcp://:5556", "tcp://localhost:0", "tcp://localhost:99999",
    "tcp://localhost:port", "http://localhost:5556", "ipc://",
])
def test_an_address_zmq_cannot_take_is_refused_with_why(address):
    with pytest.raises(ValueError, match=f"^GRASPGENX_ADDRESS '{address}' "):
        parse_address(address)


def test_the_address_comes_from_the_environment_or_the_default():
    assert address_from({}) == "tcp://localhost:5556"
    assert address_from({"GRASPGENX_ADDRESS": "tcp://10.0.0.2:6000"}) == "tcp://10.0.0.2:6000"
    with pytest.raises(ValueError, match="localhost:5556"):
        address_from({"GRASPGENX_ADDRESS": "localhost:5556"})


def test_an_address_zmq_refuses_at_connect_raises_a_graspgenx_error():
    with pytest.raises(GraspGenXError, match="^the GraspGenX server at localhost:5556: "):
        infer_grasps(POINTS, address="localhost:5556", timeout_ms=200)


def test_a_reply_with_no_grasps_parses_to_empty_arrays():
    reply = parse_reply({"grasps": [], "confidences": []})
    assert reply.grasps.shape == (0, 4, 4) and reply.confidences.shape == (0,)


NOT_K_SHAPES = r"not \(K, 4, 4\) and \(K,\)"


@pytest.mark.parametrize("grasps, confidences, words", [
    (np.zeros((2, 16)), np.zeros(2), NOT_K_SHAPES),
    (np.zeros((2, 4, 4)), np.zeros(3), NOT_K_SHAPES),
    (np.zeros((2, 4, 4)), np.zeros((2, 1)), NOT_K_SHAPES),
    (np.full((1, 4, 4), np.nan), np.zeros(1), "not finite"),
    (np.zeros((1, 4, 4)), np.array([np.inf]), "not finite"),
    ([["a"]], [0.5], "not numbers"),
])
def test_a_reply_with_bad_arrays_is_refused_with_a_graspgenx_error(grasps, confidences, words):
    with pytest.raises(GraspGenXError, match=words):
        parse_reply({"grasps": grasps, "confidences": confidences})


def test_t_fix_is_the_base_rotation_times_the_urdf_tcp_joint():
    base_rotation = np.eye(4)
    base_rotation[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    ee_tcp = np.eye(4)
    ee_tcp[:3, :3] = _rotation_y(math.pi)
    ee_tcp[:3, 3] = (-0.0014, 0.0, -0.16)
    np.testing.assert_allclose(base_rotation @ ee_tcp, T_FIX, atol=1e-12)


def test_the_tcp_of_a_grasp_approaches_along_its_z_and_closes_along_its_x():
    grasp = np.eye(4)
    grasp[:3, :3] = _rotation_y(math.pi)  # pointing down
    grasp[:3, 3] = (0.3, 0.1, 0.6)
    [tcp] = tcp_poses(grasp[None])
    position, q = pose_of(tcp)
    np.testing.assert_allclose(rotate(q, (0, 0, 1)), grasp[:3, 2], atol=1e-9)
    np.testing.assert_allclose(rotate(q, (0, 1, 0)), grasp[:3, 0], atol=1e-9)
    # The grasp point stands 16 cm along the approach from the gripper base.
    np.testing.assert_allclose(position, (0.3, 0.1 - 0.0014, 0.6 - 0.16), atol=1e-9)


def test_a_half_turn_keeps_the_point_and_the_approach_and_turns_the_closing_axis():
    [candidate] = best_candidates(np.eye(4)[None] @ np.linalg.inv(T_FIX), np.array([0.9]))
    turned = candidate.half_turned()
    assert turned.turned and not turned.half_turned().turned
    np.testing.assert_allclose(turned.position, candidate.position, atol=1e-12)
    np.testing.assert_allclose(turned.approach, candidate.approach, atol=1e-12)
    np.testing.assert_allclose(turned.tcp[:3, 1], -candidate.tcp[:3, 1], atol=1e-12)
    np.testing.assert_allclose(turned.half_turned().tcp, candidate.tcp, atol=1e-12)


def test_the_lowest_point_of_the_open_gripper_from_above_is_its_finger_ends_and_from_the_side_its_half_width():
    down = np.eye(4)
    down[:3, :3] = np.diag([-1.0, 1.0, -1.0])
    down[2, 3] = 0.5
    [from_above] = best_candidates((down @ np.linalg.inv(T_FIX))[None], np.array([0.9]))
    # The finger ends stand 0.16 - 0.1467 m back from the tcp along the approach.
    assert from_above.lowest_z == pytest.approx(0.5 + 0.16 - 0.1467)
    side = down.copy()
    side[:3, :3] = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # approach +x, closing axis +z
    [from_the_side] = best_candidates((side @ np.linalg.inv(T_FIX))[None], np.array([0.9]))
    assert from_the_side.lowest_z == pytest.approx(0.5 - 0.0904, abs=2e-3)


def test_the_kept_grasps_are_the_best_at_or_above_the_score_best_first():
    grasps = np.repeat(np.eye(4)[None], 7, axis=0)
    scores = np.array([0.5, 0.95, 0.7, 0.8, 0.99, 0.69, 0.75])
    kept = best_candidates(grasps, scores, min_score=0.7, count=5)
    assert [candidate.index for candidate in kept] == [4, 1, 3, 6, 2]
    assert best_candidates(grasps, scores, min_score=0.96) == best_candidates(grasps, scores)[:1]
    assert best_candidates(grasps, np.full(7, 0.1)) == []


def test_a_record_holds_the_request_and_the_raw_reply_and_leaves_no_partial_file(tmp_path):
    reply = GraspReply(np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0), np.array([0.9, 0.8], dtype=np.float32), 5.0)
    top = best_candidates(reply.grasps, reply.confidences)
    path = write_record(tmp_path / "records", 42, "lime_1-t0", "left_gripper", POINTS, reply, top)
    assert path.name == "42_lime_1-t0.npz"
    assert [p.name for p in path.parent.iterdir()] == [path.name]
    saved = np.load(path)
    np.testing.assert_array_equal(saved["points"], POINTS)
    np.testing.assert_array_equal(saved["grasps"], reply.grasps)
    np.testing.assert_array_equal(saved["confidences"], reply.confidences)
    np.testing.assert_allclose(saved["tcp_poses"], tcp_poses(reply.grasps))
    assert list(saved["top"]) == [0, 1]
    assert str(saved["item_id"]) == "lime_1-t0" and str(saved["gripper"]) == "left_gripper"


def test_the_record_folder_is_the_one_graspgenx_record_dir_names_and_none_when_unset(tmp_path):
    assert record_dir_from({"GRASPGENX_RECORD_DIR": str(tmp_path)}) == tmp_path
    assert record_dir_from({}) is None
    assert record_dir_from({"GRASPGENX_RECORD_DIR": ""}) is None
