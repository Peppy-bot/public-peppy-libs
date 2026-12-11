"""The client of the GraspGenX grasp service: `POST /v1/grasps` and
`GET /health` over HTTP with JSON, version 1 of the contract that
`grasp_service/README.md` of Peppy-bot/GraspGenX gives.

The service (`service_from`) comes from the node's environment:
GRASP_SERVICE_API_BASE, the base address of the service, and
GRASP_SERVICE_API_KEY, the token it checks. No base gives `DEFAULT_BASE`;
no key sends no Authorization header. A key with no base, or a base that
is not an http:// or https:// address with a host, is a ValueError. A
value of spaces counts as not set, and each value is read without the
spaces around it. A base keeps its path: the client adds `/v1/grasps` and
`/health` after it.

A request carries the item's points, (N, 3) float32 metres as base64 of
little-endian values, the name of the gripper and `top_k`. A cloud of more
than `MAX_POINTS` points is cut to `MAX_POINTS` rows at an even stride
(`fit_points`). The answer holds the grasps, best score first, each the
tcp pose of the gripper in the frame of the points: its position and its
unit quaternion [x, y, z, w], +Z the approach, +Y the axis the jaws close
on.

A call (`infer_grasps`) has one deadline, `CALL_TIMEOUT_S`, its retries
included: a 429 or a 503 with a `Retry-After` of whole seconds waits that
long and sends again while the deadline allows. Each fault is a
`GraspGenXError` that says what is wrong; `GraspGenXNoReply` when no
answer came. The client follows no redirect: urllib would send the
Authorization header again to the target. No message holds the base or
the key: the words of each fault are the client's own, never the text of a
urllib error. The calls block: a caller in the event loop runs them in a
thread of its own.
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import os
import re
import socket
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import SplitResult, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

BASE_VARIABLE = "GRASP_SERVICE_API_BASE"
KEY_VARIABLE = "GRASP_SERVICE_API_KEY"
# The service on the VLA box, beside the brain.
DEFAULT_BASE = "http://localhost:8600"
GRIPPER_NAME = "openarm_v2"
# The grasps a call asks for: the service takes 1 to 200.
TOP_K = 100
# The service refuses a cloud of fewer points, and by default one of more.
MIN_POINTS = 100
MAX_POINTS = 20_000
# One deadline for a call, its retries included: a request can wait 10 s in
# the line of the service, then run one pass of 0.15 to 0.3 s, so 30 s
# holds two full waits and their passes.
CALL_TIMEOUT_S = 30.0
HEALTH_TIMEOUT_S = 5.0
# How far the length of a quaternion of an answer may be from 1.
QUATERNION_TOLERANCE = 1e-3
BASE_SCHEMES = ("http", "https")
GRASPS_PATH = "/v1/grasps"
HEALTH_PATH = "/health"
# The statuses of a full line and of a wait or a pass that did not run.
BUSY_STATUSES = (429, 503)
_WHOLE_SECONDS = re.compile(r"[0-9]+")
# A token the service takes: visible ASCII alone.
_VISIBLE_ASCII = re.compile(r"[\x21-\x7e]+")
_SPACE_OR_CONTROL = re.compile(r"[\x00-\x20\x7f]")


class GraspGenXError(Exception):
    """The grasp service answered with an error, or with an answer the
    client cannot use."""


class GraspGenXNoReply(GraspGenXError):
    """No answer came: no connection, a connection closed with no answer,
    no answer in time, or a service busy until the deadline."""


@dataclass(frozen=True)
class GraspService:
    """The grasp service a call goes to: its base address and its key, none
    for no Authorization header. Neither value is in the repr."""

    base: str = field(repr=False)
    key: Optional[str] = field(repr=False)

    def url(self, path: str) -> str:
        return self.base.rstrip("/") + path


@dataclass(frozen=True)
class GraspReply:
    """The grasps of one answer, best score first, in the frame of the
    points sent: the tcp positions, (K, 3) metres, the unit quaternions
    [x, y, z, w], (K, 4), the scores, (K,), and the time of the model pass
    (ms, NaN when the answer gives none)."""

    positions: np.ndarray
    orientations: np.ndarray
    scores: np.ndarray
    infer_ms: float


@dataclass(frozen=True)
class Health:
    """What `GET /health` gives: the names of the grippers the service
    serves."""

    grippers: tuple[str, ...]


def service_from(environ: Mapping[str, str] = os.environ) -> GraspService:
    """The grasp service `environ` names. A ValueError names the variable
    that is wrong and never holds its value: a key with no base, a base
    that is not an http:// or https:// address with a host, a base that
    holds a user, a password, a query or a fragment, or a key that holds a
    character that is not visible ASCII."""
    base = environ.get(BASE_VARIABLE, "").strip()
    key = environ.get(KEY_VARIABLE, "").strip()
    if key and not _VISIBLE_ASCII.fullmatch(key):
        raise ValueError(f"{KEY_VARIABLE} holds a character that is not visible ASCII")
    if not base:
        if key:
            raise ValueError(f"{KEY_VARIABLE} is set and {BASE_VARIABLE} is not: set {BASE_VARIABLE} to the address of the grasp service")
        return GraspService(DEFAULT_BASE, None)
    _check_base(base)
    return GraspService(base, key or None)


def _check_base(base: str) -> None:
    parts = _http_address(base)
    if parts is None:
        raise ValueError(f"{BASE_VARIABLE} must be an http:// or https:// address with a host, such as {DEFAULT_BASE}")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{BASE_VARIABLE} holds a user or a password: give the token in {KEY_VARIABLE}")
    if parts.query or parts.fragment:
        raise ValueError(f"{BASE_VARIABLE} holds a query or a fragment: give the address of the service alone")


def _http_address(base: str) -> Optional[SplitResult]:
    """The parts of `base` when it is an http:// or https:// address with a
    host and a valid port or none, else none. http.client refuses a space,
    a control character or a character that is not ASCII in an address,
    with words that hold the address, so such a base is none here."""
    if not base.isascii() or _SPACE_OR_CONTROL.search(base):
        return None
    try:
        parts = urlsplit(base)
        port = parts.port
    except ValueError:
        # A port that is not a number from 0 to 65535, or a malformed
        # address, such as an IPv6 host with no closing bracket.
        return None
    if parts.scheme not in BASE_SCHEMES or not parts.hostname or port == 0:
        return None
    return parts


def parse_points(points) -> np.ndarray:
    """`points` as the request takes them, (N, 3) float32, C order; a
    ValueError for an empty cloud, another shape or a value that is not
    finite."""
    cloud = np.ascontiguousarray(points, dtype=np.float32)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) == 0:
        raise ValueError(f"the points must be a non-empty (N, 3) array, got shape {cloud.shape}")
    if not np.isfinite(cloud).all():
        raise ValueError("the points hold a value that is not finite")
    return cloud


def fit_points(cloud: np.ndarray, max_points: int = MAX_POINTS) -> np.ndarray:
    """`cloud` as it is when it has `max_points` rows or fewer, else the
    `max_points` rows at an even stride over it, the first and the last
    among them: no random number, so the same cloud gives the same rows."""
    if len(cloud) <= max_points:
        return cloud
    rows = np.linspace(0, len(cloud) - 1, max_points).round().astype(np.intp)
    return cloud[rows]


def parse_reply(body: bytes) -> GraspReply:
    """The grasps of the body of a 200. A GraspGenXError that says what is
    wrong: a body that is not a JSON object, no list of grasps, a grasp
    that is not an object, a position that is not 3 finite numbers, an
    orientation that is not 4, a quaternion whose length is further than
    `QUATERNION_TOLERANCE` from 1, a score that is not a finite number, or
    scores that are not best first. Each quaternion is divided by its
    length. `width_m` is not read."""
    answer = _json_object(body, "grasp answer")
    grasps = answer.get("grasps")
    if not isinstance(grasps, list):
        raise GraspGenXError("the grasp answer has no list of grasps")
    positions, orientations, scores = [], [], []
    for index, grasp in enumerate(grasps):
        if not isinstance(grasp, dict):
            raise GraspGenXError(f"grasp {index} of the answer is not an object")
        positions.append(_numbers(grasp.get("position"), 3, f"the position of grasp {index}"))
        orientations.append(_unit_quaternion(_numbers(grasp.get("orientation"), 4, f"the orientation of grasp {index}"), index))
        scores.append(_numbers([grasp.get("score")], 1, f"the score of grasp {index}")[0])
    if any(later > earlier for earlier, later in zip(scores, scores[1:])):
        raise GraspGenXError("the scores of the grasp answer are not best first")
    return GraspReply(
        np.array(positions, dtype=np.float64).reshape(-1, 3),
        np.array(orientations, dtype=np.float64).reshape(-1, 4),
        np.array(scores, dtype=np.float64),
        _infer_ms(answer),
    )


def _json_object(body: bytes, what: str) -> dict:
    try:
        answer = json.loads(body)
    except ValueError:
        # A UnicodeDecodeError is a ValueError too.
        raise GraspGenXError(f"the {what} is not JSON") from None
    if not isinstance(answer, dict):
        raise GraspGenXError(f"the {what} is not a JSON object")
    return answer


def _numbers(values, count: int, what: str) -> list[float]:
    """`values` as `count` finite floats; a GraspGenXError naming `what`
    for anything else. A boolean is not a number here."""
    if not isinstance(values, list) or len(values) != count:
        raise GraspGenXError(f"{what} is not a list of {count} numbers")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        raise GraspGenXError(f"{what} holds a value that is not a number")
    if not all(math.isfinite(value) for value in values):
        raise GraspGenXError(f"{what} holds a value that is not finite")
    return [float(value) for value in values]


def _unit_quaternion(q: list[float], index: int) -> list[float]:
    length = math.sqrt(sum(value * value for value in q))
    if abs(length - 1.0) > QUATERNION_TOLERANCE:
        raise GraspGenXError(f"the orientation of grasp {index} is not a unit quaternion: its length is {length:.4f}")
    return [value / length for value in q]


def _infer_ms(answer: dict) -> float:
    """The time of the model pass (ms), NaN when the answer gives no number
    for it."""
    timing = answer.get("timing_ms")
    inference = timing.get("inference") if isinstance(timing, dict) else None
    if isinstance(inference, (int, float)) and not isinstance(inference, bool):
        return float(inference)
    return float("nan")


def infer_grasps(
    points,
    *,
    service: GraspService,
    gripper_name: str = GRIPPER_NAME,
    top_k: int = TOP_K,
    timeout_s: float = CALL_TIMEOUT_S,
    wait: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> GraspReply:
    """The grasps the service gives for `points` (`fit_points` cuts a large
    cloud), in the frame of the points, within `timeout_s`. A 429 or a 503
    with a `Retry-After` of whole seconds waits that long (`wait`) and
    sends again; when that wait would end at or after the deadline, or no
    time is left, a GraspGenXNoReply with the last status. A ValueError for
    points the service cannot take, before any call."""
    cloud = fit_points(parse_points(points))
    body = json.dumps({
        "object_points": base64.b64encode(cloud.astype("<f4").tobytes()).decode("ascii"),
        "gripper": gripper_name,
        "top_k": int(top_k),
    }).encode("ascii")
    headers = {"Content-Type": "application/json"}
    if service.key is not None:
        headers["Authorization"] = f"Bearer {service.key}"
    deadline = clock() + timeout_s
    while True:
        answer = _send(Request(service.url(GRASPS_PATH), data=body, headers=headers, method="POST"), deadline - clock())
        if answer.status == 200:
            return parse_reply(answer.body)
        retry_after = answer.retry_after()
        if answer.status not in BUSY_STATUSES or retry_after is None:
            raise _status_error(answer)
        if retry_after >= deadline - clock():
            raise GraspGenXNoReply(
                f"the grasp service is busy ({answer.describe()}), and its wait of {retry_after} s ends after the deadline of the call ({timeout_s:g} s)"
            )
        wait(retry_after)


def ask_health(service: GraspService, timeout_s: float = HEALTH_TIMEOUT_S) -> Health:
    """What `GET /health` of the service gives, with no token. A
    GraspGenXError with the same rules as a call, or for an answer that
    has no list of gripper names."""
    answer = _send(Request(service.url(HEALTH_PATH), method="GET"), timeout_s)
    if answer.status != 200:
        raise _status_error(answer)
    grippers = _json_object(answer.body, "health answer").get("grippers")
    if not isinstance(grippers, list) or not all(isinstance(name, str) for name in grippers):
        raise GraspGenXError("the health answer has no list of gripper names")
    return Health(tuple(grippers))


def require_gripper(health: Health, gripper_name: str = GRIPPER_NAME) -> None:
    """A GraspGenXError that lists the grippers served when `health` does
    not serve `gripper_name`."""
    if gripper_name in health.grippers:
        return
    served = ", ".join(f"'{name}'" for name in health.grippers) or "none"
    raise GraspGenXError(f"the grasp service does not serve the gripper '{gripper_name}': it serves {served}")


@dataclass(frozen=True)
class _Answer:
    """An HTTP answer: its status, its headers and its body."""

    status: int
    headers: Mapping[str, str]
    body: bytes

    def retry_after(self) -> Optional[int]:
        """The `Retry-After` header in whole seconds; none when the header
        is not there or is not whole seconds."""
        value = (self.headers.get("Retry-After") or "").strip()
        return int(value) if _WHOLE_SECONDS.fullmatch(value) else None

    def error(self) -> Optional[dict]:
        """The error body of the service, `{"error": <code>, "message":
        <text>, ...}`; none for a body of another shape."""
        try:
            body = json.loads(self.body)
        except ValueError:
            return None
        if isinstance(body, dict) and isinstance(body.get("error"), str) and isinstance(body.get("message"), str):
            return body
        return None

    def describe(self) -> str:
        """The status and the code of the error body, when it has one."""
        error = self.error()
        return f"{self.status} {error['error']}" if error else str(self.status)


def _status_error(answer: _Answer) -> GraspGenXError:
    """The fault of an answer that is not a 200: a 401 names the key
    variable; a 422 gives the words of the service, and the known grippers
    for `unknown_gripper`; a redirect says the client does not follow it;
    each other status gives its code."""
    if answer.status == 401:
        return GraspGenXError(f"the grasp service refused the call as unauthorized (401): {KEY_VARIABLE} is not set, or is not its token")
    if 300 <= answer.status < 400:
        return GraspGenXError(f"the grasp service answered {answer.status}, a redirect, which the client does not follow")
    error = answer.error()
    if answer.status == 422 and error is not None:
        known = error.get("known_grippers")
        served = f"; it serves {', '.join(str(name) for name in known)}" if isinstance(known, list) else ""
        return GraspGenXError(f"the grasp service refused the request ({answer.describe()}): {error['message']}{served}")
    return GraspGenXError(f"the grasp service failed ({answer.describe()})")


class _NoRedirect(HTTPRedirectHandler):
    """Follows no redirect: the 3xx answer comes back as it is."""

    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = build_opener(_NoRedirect)


def _send(request: Request, timeout_s: float) -> _Answer:
    """The answer to `request`, an error status included. A
    GraspGenXNoReply with the client's own words when no answer came."""
    if timeout_s <= 0:
        raise GraspGenXNoReply("the grasp service gave no answer before the deadline of the call")
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            return _Answer(response.status, response.headers, response.read())
    except HTTPError as error:
        with error:
            return _Answer(error.code, error.headers, _body_of(error))
    except (OSError, http.client.HTTPException) as error:
        raise _no_reply(error, timeout_s) from None


def _body_of(error: HTTPError) -> bytes:
    try:
        return error.read()
    except (OSError, http.client.HTTPException):
        return b""


def _no_reply(error: BaseException, timeout_s: float) -> GraspGenXNoReply:
    """The fault of a call with no answer, in fixed words for each kind:
    the text of `error` can hold the address."""
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, TimeoutError):
        return GraspGenXNoReply(f"the grasp service did not answer within {timeout_s:.1f} s")
    if isinstance(reason, ConnectionRefusedError):
        return GraspGenXNoReply("the grasp service refused the connection: it does not run at its address")
    if isinstance(reason, socket.gaierror):
        return GraspGenXNoReply("the host of the grasp service does not resolve")
    if isinstance(reason, (ConnectionError, http.client.HTTPException)):
        return GraspGenXNoReply("the grasp service closed the connection with no answer")
    return GraspGenXNoReply("the grasp service cannot be reached")
