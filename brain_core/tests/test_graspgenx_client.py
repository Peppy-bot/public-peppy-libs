"""The client of the grasp service against a stub HTTP service on
127.0.0.1: the request, the answer, each status, the retries of a busy
service on a fake clock, `/health`, and the service the environment
names."""

import base64
import json
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError

import numpy as np
import pytest

from brain_core.manipulators.graspgenx import client
from brain_core.manipulators.graspgenx.client import (
    GraspGenXError,
    GraspGenXNoReply,
    GraspService,
    Health,
    ask_health,
    fit_points,
    infer_grasps,
    parse_points,
    parse_reply,
    require_gripper,
    service_from,
)

POINTS = np.linspace(0.0, 1.0, 360, dtype=np.float32).reshape(120, 3)
TEST_KEY = "test-key-not-real"
# The answer of a stub that closes the connection with no answer.
CLOSE = "close"


@dataclass(frozen=True)
class Received:
    method: str
    path: str
    headers: object
    body: bytes


class StubService:
    """An HTTP service on 127.0.0.1, on a port the system gives, in a thread
    of its own. It keeps each request and answers it with the next of
    `answers`, then with `default`: a (status, headers, body) or CLOSE."""

    def __init__(self) -> None:
        self.requests: list[Received] = []
        self.answers: list = []
        self.default = (200, {}, b"")
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                stub.requests.append(Received(self.command, self.path, self.headers, body))
                answer = stub.answers.pop(0) if stub.answers else stub.default
                if answer == CLOSE:
                    self.close_connection = True
                    return
                status, headers, payload = answer
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _serve

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def reset(self) -> None:
        self.requests.clear()
        self.answers.clear()
        self.default = (200, {}, b"")

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(scope="module")
def running_stub():
    stub = StubService()
    yield stub
    stub.close()


@pytest.fixture
def stub(running_stub):
    running_stub.reset()
    return running_stub


@pytest.fixture
def closed_port():
    """A port of 127.0.0.1 that the test holds bound and that does not
    listen: a connection to it is refused."""
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        yield bound.getsockname()[1]


class FakeTime:
    """A clock that moves only when the client waits."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def clock(self) -> float:
        return self.now

    def wait(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


def json_answer(status: int, body, headers=None) -> tuple:
    return status, {"Content-Type": "application/json", **(headers or {})}, json.dumps(body).encode()


def error_answer(status: int, code: str, message: str, headers=None, **extra) -> tuple:
    return json_answer(status, {"error": code, "message": message, **extra}, headers)


def grasps_body(count: int = 3) -> dict:
    return {
        "model": "graspgenx",
        "gripper": "openarm_v2",
        "grasps": [
            {"position": [0.1 * i, 0.02, 0.5], "orientation": [0.0, 1.0, 0.0, 0.0], "width_m": 0.132, "score": 0.9 - 0.2 * i}
            for i in range(count)
        ],
        "timing_ms": {"queued": 3.1, "inference": 12.5},
    }


HEALTH_BODY = {
    "status": "ready", "model": "graspgenx", "planner": "diffusion", "grippers": ["openarm_v2"],
    "limits": {"min_points": 100, "max_points": 20000, "max_top_k": 200, "max_queue": 4},
}


def service(stub, key=None, path="") -> GraspService:
    return GraspService(stub.base + path, key)


def sent_points(request: Received) -> np.ndarray:
    return np.frombuffer(base64.b64decode(json.loads(request.body)["object_points"]), dtype="<f4").reshape(-1, 3)


def call(stub, key=None, path="", **options):
    return infer_grasps(POINTS, service=service(stub, key, path), **options)


# The request.


def test_a_request_posts_the_points_the_gripper_and_top_k_to_v1_grasps(stub):
    stub.default = json_answer(200, grasps_body())
    call(stub)
    [request] = stub.requests
    assert (request.method, request.path) == ("POST", "/v1/grasps")
    assert request.headers["Content-Type"] == "application/json"
    body = json.loads(request.body)
    assert set(body) == {"object_points", "gripper", "top_k"}
    assert (body["gripper"], body["top_k"]) == ("openarm_v2", 100)
    np.testing.assert_array_equal(sent_points(request), POINTS)


def test_a_key_goes_in_the_authorization_header_and_no_key_sends_none(stub):
    stub.default = json_answer(200, grasps_body())
    call(stub, key=TEST_KEY)
    call(stub)
    assert stub.requests[0].headers["Authorization"] == f"Bearer {TEST_KEY}"
    assert "Authorization" not in stub.requests[1].headers


def test_a_base_with_a_path_keeps_its_path(stub):
    stub.answers = [json_answer(200, grasps_body()), json_answer(200, HEALTH_BODY), json_answer(200, HEALTH_BODY)]
    call(stub, path="/grasp")
    ask_health(service(stub, path="/grasp/"))
    ask_health(service(stub))
    assert [request.path for request in stub.requests] == ["/grasp/v1/grasps", "/grasp/health", "/health"]


@pytest.mark.parametrize("points", [np.zeros((0, 3)), np.zeros((4, 2)), np.array([[0.0, float("nan"), 0.0]])])
def test_points_the_server_cannot_take_are_refused_before_any_call(stub, points):
    with pytest.raises(ValueError):
        parse_points(points)
    with pytest.raises(ValueError):
        infer_grasps(points, service=service(stub))
    assert stub.requests == []


def test_a_cloud_of_more_points_than_the_service_takes_is_cut_to_the_same_points_each_time(stub):
    cloud = np.arange(25 * 3, dtype=np.float32).reshape(25, 3)
    cut = fit_points(cloud, max_points=10)
    # An even stride over the 25 rows, the first and the last among them.
    np.testing.assert_array_equal(cut, cloud[[0, 3, 5, 8, 11, 13, 16, 19, 21, 24]])
    large = np.arange((client.MAX_POINTS + 7) * 3, dtype=np.float32).reshape(-1, 3)
    stub.default = json_answer(200, grasps_body())
    infer_grasps(large, service=service(stub))
    infer_grasps(large, service=service(stub))
    first, second = (sent_points(request) for request in stub.requests)
    assert len(first) == client.MAX_POINTS
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[[0, -1]], large[[0, -1]])


def test_a_cloud_within_the_limit_goes_as_it_is():
    cloud = parse_points(np.ones((client.MAX_POINTS, 3)))
    assert fit_points(cloud) is cloud


# The answer.


def test_the_grasps_of_an_answer_keep_their_position_orientation_score_and_inference_time(stub):
    stub.default = json_answer(200, grasps_body())
    reply = call(stub)
    np.testing.assert_allclose(reply.positions, [[0.0, 0.02, 0.5], [0.1, 0.02, 0.5], [0.2, 0.02, 0.5]])
    np.testing.assert_allclose(reply.orientations, np.tile([0.0, 1.0, 0.0, 0.0], (3, 1)))
    np.testing.assert_allclose(reply.scores, [0.9, 0.7, 0.5])
    assert reply.infer_ms == 12.5


def test_an_answer_with_no_grasps_is_an_empty_reply():
    reply = parse_reply(json.dumps({"grasps": []}).encode())
    assert reply.positions.shape == (0, 3) and reply.orientations.shape == (0, 4) and reply.scores.shape == (0,)
    assert np.isnan(reply.infer_ms)


def a_grasp(**change) -> dict:
    return {"position": [0.0, 0.0, 0.5], "orientation": [0.0, 0.0, 0.0, 1.0], "score": 0.8, **change}


@pytest.mark.parametrize("body, words", [
    (b"<html>", "the grasp answer is not JSON"),
    (b"\xff\xfe", "the grasp answer is not JSON"),
    (b"[]", "the grasp answer is not a JSON object"),
    (b"{}", "the grasp answer has no list of grasps"),
    (json.dumps({"grasps": {"0": a_grasp()}}).encode(), "the grasp answer has no list of grasps"),
    (json.dumps({"grasps": [[0.0, 0.0]]}).encode(), "grasp 0 of the answer is not an object"),
    (json.dumps({"grasps": [a_grasp(position=[0.0, 0.5])]}).encode(), "the position of grasp 0 is not a list of 3 numbers"),
    (json.dumps({"grasps": [a_grasp(orientation=[0.0, 0.0, 1.0])]}).encode(), "the orientation of grasp 0 is not a list of 4 numbers"),
    (json.dumps({"grasps": [a_grasp(orientation=[0.0, 0.0, 0.0, 0.9])]}).encode(), "the orientation of grasp 0 is not a unit quaternion: its length is 0.9000"),
    (b'{"grasps": [{"position": [0.0, NaN, 0.5], "orientation": [0, 0, 0, 1], "score": 0.8}]}', "the position of grasp 0 holds a value that is not finite"),
    (json.dumps({"grasps": [a_grasp(position=[0.0, "0", 0.5])]}).encode(), "the position of grasp 0 holds a value that is not a number"),
    (json.dumps({"grasps": [a_grasp(score=None)]}).encode(), "the score of grasp 0 holds a value that is not a number"),
    (json.dumps({"grasps": [a_grasp(score=True)]}).encode(), "the score of grasp 0 holds a value that is not a number"),
    (json.dumps({"grasps": [a_grasp(score=0.5), a_grasp(score=0.9)]}).encode(), "the scores of the grasp answer are not best first"),
])
def test_a_bad_answer_is_refused_with_what_is_wrong(stub, body, words):
    with pytest.raises(GraspGenXError, match=f"^{words}$") as raised:
        parse_reply(body)
    assert not isinstance(raised.value, GraspGenXNoReply)
    stub.default = (200, {"Content-Type": "application/json"}, body)
    with pytest.raises(GraspGenXError, match=f"^{words}$"):
        call(stub)


def test_a_quaternion_within_the_tolerance_is_made_unit():
    reply = parse_reply(json.dumps({"grasps": [a_grasp(orientation=[0.0, 0.0, 0.0, 1.0009]), a_grasp(orientation=[0.0, 0.0, 0.0, 0.9991])]}).encode())
    np.testing.assert_allclose(reply.orientations, [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], atol=1e-15)


# Each status.


def test_a_401_fails_at_once_and_names_the_key_variable(stub):
    stub.default = error_answer(401, "unauthorized", "a token is needed", {"WWW-Authenticate": "Bearer"})
    with pytest.raises(GraspGenXError, match="GRASP_SERVICE_API_KEY") as raised:
        call(stub, key=TEST_KEY)
    assert str(raised.value) == "the grasp service refused the call as unauthorized (401): GRASP_SERVICE_API_KEY is not set, or is not its token"
    assert len(stub.requests) == 1


def test_a_422_gives_the_message_of_the_service(stub):
    stub.default = error_answer(422, "invalid_request", "the request is not valid", fields=[{"field": "object_points", "problem": "fewer than 100 points"}])
    with pytest.raises(GraspGenXError, match=r"^the grasp service refused the request \(422 invalid_request\): the request is not valid$"):
        call(stub)


def test_an_unknown_gripper_lists_the_known_grippers(stub):
    stub.default = error_answer(422, "unknown_gripper", "the gripper is not served", known_grippers=["franka", "robotiq_2f_140"])
    with pytest.raises(GraspGenXError) as raised:
        call(stub)
    assert str(raised.value) == "the grasp service refused the request (422 unknown_gripper): the gripper is not served; it serves franka, robotiq_2f_140"


@pytest.mark.parametrize("status, code", [(413, "body_too_large"), (500, "internal_error")])
def test_a_413_and_a_500_fail_with_their_code(stub, status, code):
    stub.default = error_answer(status, code, "a fixed message")
    with pytest.raises(GraspGenXError, match=rf"^the grasp service failed \({status} {code}\)$") as raised:
        call(stub)
    assert not isinstance(raised.value, GraspGenXNoReply)


@pytest.mark.parametrize("status, code", [(429, "queue_full"), (503, "queue_timeout"), (503, "gpu_out_of_memory")])
@pytest.mark.parametrize("retry_after", [None, "soon", "1.5", "-1", ""])
def test_a_429_or_a_503_with_no_retry_after_fails_with_its_code(stub, status, code, retry_after):
    stub.default = error_answer(status, code, "busy", {} if retry_after is None else {"Retry-After": retry_after})
    time = FakeTime()
    with pytest.raises(GraspGenXError, match=rf"^the grasp service failed \({status} {code}\)$"):
        call(stub, wait=time.wait, clock=time.clock)
    assert len(stub.requests) == 1 and time.waits == []


def test_an_error_body_of_another_shape_fails_with_the_status(stub):
    stub.default = (502, {"Content-Type": "text/html"}, b"<html>bad gateway</html>")
    with pytest.raises(GraspGenXError, match=r"^the grasp service failed \(502\)$"):
        call(stub)
    stub.default = json_answer(500, {"error": "internal_error"})
    with pytest.raises(GraspGenXError, match=r"^the grasp service failed \(500\)$"):
        call(stub)


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_redirect_is_refused_and_no_second_request_is_sent(stub, status):
    stub.answers = [(status, {"Location": f"{stub.base}/elsewhere"}, b"")]
    with pytest.raises(GraspGenXError, match=f"^the grasp service answered {status}, a redirect, which the client does not follow$"):
        call(stub, key=TEST_KEY)
    assert [request.path for request in stub.requests] == ["/v1/grasps"]


# No answer.


def test_a_refused_connection_raises_no_reply(closed_port):
    with pytest.raises(GraspGenXNoReply, match="^the grasp service refused the connection: it does not run at its address$"):
        infer_grasps(POINTS, service=GraspService(f"http://127.0.0.1:{closed_port}", None))


def test_a_connection_closed_with_no_answer_raises_no_reply(stub):
    stub.answers = [CLOSE]
    with pytest.raises(GraspGenXNoReply, match="^the grasp service closed the connection with no answer$"):
        call(stub)


class TimingOut:
    """An opener whose request gets no answer in time, as urllib raises it
    at the connect (a URLError) or at the read (a TimeoutError)."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.timeouts: list[float] = []

    def open(self, request, timeout):
        self.timeouts.append(timeout)
        raise self.error


@pytest.mark.parametrize("error", [TimeoutError("timed out"), URLError(TimeoutError("timed out"))])
def test_a_timeout_raises_no_reply_and_the_next_call_still_works(stub, monkeypatch, error):
    opener = TimingOut(error)
    with monkeypatch.context() as patch:
        patch.setattr(client, "_OPENER", opener)
        with pytest.raises(GraspGenXNoReply, match=r"^the grasp service did not answer within 30\.0 s$"):
            call(stub, clock=FakeTime().clock)
    assert opener.timeouts == [30.0]
    stub.default = json_answer(200, grasps_body(1))
    assert len(call(stub).scores) == 1


def test_no_message_holds_the_base_or_the_key(stub, closed_port, monkeypatch):
    path = "/secret-path"
    messages = []

    def failure(call_it) -> None:
        with pytest.raises(GraspGenXError) as raised:
            call_it()
        messages.append(f"{raised.value} {raised.value!r}")

    for answer in [
        error_answer(401, "unauthorized", "no"), error_answer(422, "invalid_request", "no"), error_answer(500, "internal_error", "no"),
        error_answer(429, "queue_full", "busy"), error_answer(503, "queue_timeout", "busy", {"Retry-After": "60"}),
        (302, {"Location": f"{stub.base}/elsewhere"}, b""), (200, {}, b"not json"), CLOSE,
    ]:
        stub.answers = [answer]
        failure(lambda: call(stub, key=TEST_KEY, path=path))
    stub.answers = [error_answer(500, "internal_error", "no")]
    failure(lambda: ask_health(service(stub, TEST_KEY, path)))
    failure(lambda: infer_grasps(POINTS, service=GraspService(f"http://127.0.0.1:{closed_port}{path}", TEST_KEY)))
    failure(lambda: ask_health(GraspService(f"http://127.0.0.1:{closed_port}{path}", TEST_KEY)))
    with monkeypatch.context() as patch:
        patch.setattr(client, "_OPENER", TimingOut(URLError(TimeoutError(f"{stub.base}{path}"))))
        failure(lambda: call(stub, key=TEST_KEY, path=path))
    assert len(messages) == 12
    for message in messages:
        assert TEST_KEY not in message and "127.0.0.1" not in message and path not in message, message


# The retries of a busy service, on a fake clock.


@pytest.mark.parametrize("status, code", [(429, "queue_full"), (503, "queue_timeout")])
def test_a_429_or_a_503_then_a_200_gives_the_grasps_after_one_wait_of_retry_after(stub, status, code):
    stub.answers = [error_answer(status, code, "busy", {"Retry-After": "1"}), json_answer(200, grasps_body())]
    time = FakeTime()
    reply = call(stub, key=TEST_KEY, wait=time.wait, clock=time.clock)
    assert len(reply.scores) == 3 and time.waits == [1]
    assert len(stub.requests) == 2 and stub.requests[0].body == stub.requests[1].body
    assert stub.requests[1].headers["Authorization"] == f"Bearer {TEST_KEY}"


def test_a_line_of_429_answers_ends_at_the_deadline_with_no_reply(stub):
    stub.default = error_answer(429, "queue_full", "busy", {"Retry-After": "1"})
    time = FakeTime()
    with pytest.raises(GraspGenXNoReply) as raised:
        call(stub, timeout_s=5.0, wait=time.wait, clock=time.clock)
    assert str(raised.value) == "the grasp service is busy (429 queue_full), and its wait of 1 s ends after the deadline of the call (5 s)"
    # The fifth answer comes with 1 s left: its wait would end at the deadline.
    assert time.waits == [1, 1, 1, 1] and len(stub.requests) == 5


def test_a_retry_after_longer_than_the_time_left_ends_at_once(stub):
    stub.default = error_answer(503, "gpu_out_of_memory", "busy", {"Retry-After": "60"})
    time = FakeTime()
    with pytest.raises(GraspGenXNoReply, match=r"^the grasp service is busy \(503 gpu_out_of_memory\), and its wait of 60 s"):
        call(stub, wait=time.wait, clock=time.clock)
    assert time.waits == [] and len(stub.requests) == 1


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


# /health.


def test_health_gives_the_grippers_and_sends_no_authorization_header(stub):
    stub.default = json_answer(200, {**HEALTH_BODY, "grippers": ["openarm_v2", "franka"]})
    assert ask_health(service(stub, TEST_KEY)) == Health(("openarm_v2", "franka"))
    [request] = stub.requests
    assert (request.method, request.path) == ("GET", "/health")
    assert "Authorization" not in request.headers


def test_health_with_no_answer_raises_no_reply(stub, closed_port):
    with pytest.raises(GraspGenXNoReply, match="refused the connection"):
        ask_health(GraspService(f"http://127.0.0.1:{closed_port}", None))
    stub.answers = [CLOSE]
    with pytest.raises(GraspGenXNoReply, match="closed the connection with no answer"):
        ask_health(service(stub))


@pytest.mark.parametrize("answer, words", [
    ((200, {}, b"ready"), "^the health answer is not JSON$"),
    (json_answer(200, ["openarm_v2"]), "^the health answer is not a JSON object$"),
    (json_answer(200, {"status": "ready"}), "^the health answer has no list of gripper names$"),
    (json_answer(200, {"grippers": [1]}), "^the health answer has no list of gripper names$"),
    (error_answer(503, "loading", "the model loads"), r"^the grasp service failed \(503 loading\)$"),
])
def test_a_bad_health_answer_is_refused(stub, answer, words):
    stub.default = answer
    with pytest.raises(GraspGenXError, match=words):
        ask_health(service(stub))


def test_a_service_that_does_not_serve_the_gripper_is_refused_with_the_grippers_it_serves():
    require_gripper(Health(("franka", "openarm_v2")))
    with pytest.raises(GraspGenXError, match="^the grasp service does not serve the gripper 'openarm_v2': it serves 'franka', 'robotiq'$"):
        require_gripper(Health(("franka", "robotiq")))
    with pytest.raises(GraspGenXError, match="^the grasp service does not serve the gripper 'openarm_v2': it serves none$"):
        require_gripper(Health(()))


def test_the_import_leaves_zmq_and_msgpack_out():
    loaded = subprocess.run(
        [sys.executable, "-c", "import sys, brain_core.manipulators.graspgenx; print(' '.join(sorted(sys.modules)))"],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    assert "brain_core.manipulators.graspgenx.client" in loaded
    assert [name for name in loaded if name.split(".")[0] in ("zmq", "msgpack", "msgpack_numpy")] == []
