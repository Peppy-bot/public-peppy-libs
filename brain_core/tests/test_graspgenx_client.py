"""The GraspGenX client against a fake REP server, the tcp conversion, and
the grasp service the environment names."""

import math
import threading

import msgpack
import msgpack_numpy
import numpy as np
import pytest
import zmq
from control_core_py.geometry import rotate

from brain_core.manipulators.graspgenx import client
from brain_core.manipulators.graspgenx.client import (
    GraspGenXError,
    GraspGenXNoReply,
    GraspService,
    fit_points,
    address_from,
    infer_grasps,
    parse_address,
    parse_points,
    parse_reply,
    service_from,
)
from brain_core.manipulators.graspgenx.frames import T_FIX, best_candidates, pose_of, tcp_poses

TEST_KEY = "test-key-not-real"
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


def test_a_cloud_of_more_points_than_the_service_takes_is_cut_to_the_same_points_each_time():
    cloud = np.arange(25 * 3, dtype=np.float32).reshape(25, 3)
    cut = fit_points(cloud, max_points=10)
    # An even stride over the 25 rows, the first and the last among them.
    np.testing.assert_array_equal(cut, cloud[[0, 3, 5, 8, 11, 13, 16, 19, 21, 24]])
    np.testing.assert_array_equal(fit_points(cloud, max_points=10), cut)


def test_a_cloud_within_the_limit_goes_as_it_is():
    cloud = parse_points(np.ones((client.MAX_POINTS, 3)))
    assert fit_points(cloud) is cloud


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


# The service the environment names.


def test_no_base_gives_localhost_8600_and_no_key():
    assert service_from({}) == GraspService("http://localhost:8600", None)


def test_a_base_and_a_key_are_read_without_the_spaces_around_them():
    named = service_from({"GRASP_SERVICE_API_BASE": "  http://10.0.0.2:8600/grasp \n", "GRASP_SERVICE_API_KEY": f" {TEST_KEY}\t"})
    assert named == GraspService("http://10.0.0.2:8600/grasp", TEST_KEY)
    assert named.url("/health") == "http://10.0.0.2:8600/grasp/health"


def test_a_value_of_spaces_counts_as_not_set():
    assert service_from({"GRASP_SERVICE_API_BASE": "   ", "GRASP_SERVICE_API_KEY": " "}) == GraspService("http://localhost:8600", None)
    assert service_from({"GRASP_SERVICE_API_BASE": "https://grasp.example", "GRASP_SERVICE_API_KEY": " "}).key is None


def test_a_key_with_no_base_is_refused():
    with pytest.raises(ValueError, match="^GRASP_SERVICE_API_KEY is set and GRASP_SERVICE_API_BASE is not") as raised:
        service_from({"GRASP_SERVICE_API_KEY": TEST_KEY})
    assert TEST_KEY not in str(raised.value)


@pytest.mark.parametrize("base", [
    "localhost:8600", "tcp://localhost:8600", "ftp://localhost", "http://", "http://:8600", "http://localhost:99999",
    "http://localhost:port", "http://localhost:0", "http://[::1", "http://local host:8600", "http://localhost:8600/a\tb", "http://lócalhost",
])
def test_a_base_that_is_not_an_http_address_with_a_host_is_refused_and_names_the_variable(base):
    with pytest.raises(ValueError, match="^GRASP_SERVICE_API_BASE must be an http:// or https:// address with a host, such as http://localhost:8600$"):
        service_from({"GRASP_SERVICE_API_BASE": base})


@pytest.mark.parametrize("base, words", [
    ("http://grasp-user:grasp-secret@10.0.0.2:8600", "holds a user or a password"),
    ("http://grasp-user@10.0.0.2:8600", "holds a user or a password"),
    ("http://:grasp-secret@10.0.0.2:8600", "holds a user or a password"),
    ("http://10.0.0.2:8600/?token=grasp-secret", "holds a query or a fragment"),
    ("http://10.0.0.2:8600/#grasp-secret", "holds a query or a fragment"),
])
def test_a_base_with_a_user_or_a_password_is_refused_and_not_shown(base, words):
    with pytest.raises(ValueError, match=f"^GRASP_SERVICE_API_BASE {words}") as raised:
        service_from({"GRASP_SERVICE_API_BASE": base})
    assert "grasp-secret" not in str(raised.value) and "grasp-user" not in str(raised.value) and "10.0.0.2" not in str(raised.value)


@pytest.mark.parametrize("key", ["two words", "line\nbreak", "clé"])
def test_a_key_that_holds_a_character_that_is_not_visible_ascii_is_refused_and_not_shown(key):
    with pytest.raises(ValueError, match="^GRASP_SERVICE_API_KEY holds a character that is not visible ASCII$"):
        service_from({"GRASP_SERVICE_API_BASE": "http://10.0.0.2:8600", "GRASP_SERVICE_API_KEY": key})


def test_the_repr_of_the_service_holds_neither_value():
    text = repr(GraspService("http://10.0.0.2:8600/grasp", TEST_KEY))
    assert "10.0.0.2" not in text and TEST_KEY not in text
