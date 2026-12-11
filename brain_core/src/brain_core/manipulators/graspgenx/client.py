"""The GraspGenX client: one `infer` request to a GraspGenX server over ZMQ
REQ/REP, msgpack with msgpack-numpy, as `graspgenx/serving/zmq_server.py`
of GraspGenX takes it.

The request carries the item's points, (N, 3) float32 metres, and the name
of the gripper; the reply carries the grasps, (K, 4, 4) float32, in the
frame of the points, and their confidences, (K,) in [0, 1]. Each grasp is
the pose of the GraspGenX gripper frame: the origin of the gripper base,
+Z the approach, +X the axis the jaws close on.

Each call opens its own socket and closes it, so a reply that does not come
in time leaves no REQ socket in a bad state for the next call. The call
blocks: a caller in the event loop runs it in a thread of its own.

The grasp service (`service_from`) comes from the node's environment:
GRASP_SERVICE_API_BASE, the base address of the HTTP grasp service of
GraspGenX, and GRASP_SERVICE_API_KEY, the token it checks. No base gives
`DEFAULT_BASE`; no key gives none. A key with no base, or a base that is
not an http:// or https:// address with a host, is a ValueError. A value
of spaces counts as not set, and each value is read without the spaces
around it. A base keeps its path. Neither value is in a message or in the
repr of the service.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Mapping, Optional
from urllib.parse import SplitResult, urlsplit

import msgpack
import msgpack_numpy
import numpy as np
import zmq

# The server on the VLA box, beside the brain; GRASPGENX_ADDRESS overrides it.
DEFAULT_ADDRESS = "tcp://localhost:5556"
GRIPPER_NAME = "openarm_v2"
NUM_GRASPS = 200
TOPK_NUM_GRASPS = 100
# The first call after the server starts warms CUDA up and takes longer than
# the next ones, which take 150 to 270 ms on the VLA box.
TIMEOUT_MS = 30_000
WARM_TIMEOUT_MS = 5_000
# The service refuses a cloud of fewer points, and by default one of more.
MIN_POINTS = 100
MAX_POINTS = 20_000
BASE_VARIABLE = "GRASP_SERVICE_API_BASE"
KEY_VARIABLE = "GRASP_SERVICE_API_KEY"
# The service on the VLA box, beside the brain.
DEFAULT_BASE = "http://localhost:8600"
BASE_SCHEMES = ("http", "https")
# A token the service takes: visible ASCII alone.
_VISIBLE_ASCII = re.compile(r"[\x21-\x7e]+")
_SPACE_OR_CONTROL = re.compile(r"[\x00-\x20\x7f]")


class GraspGenXError(Exception):
    """The server did not answer in time, or answered with an error."""


class GraspGenXNoReply(GraspGenXError):
    """No reply came back: the server did not answer in time, or ZMQ could
    not send the request."""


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
    """The grasps of one reply in the frame of the points sent, (K, 4, 4)
    float32, their confidences, (K,) float32, and the server's time for the
    inference (ms)."""

    grasps: np.ndarray
    confidences: np.ndarray
    infer_ms: float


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


def address_from(environ=os.environ) -> str:
    """The server address GRASPGENX_ADDRESS gives, `DEFAULT_ADDRESS` when
    unset, parsed (`parse_address`)."""
    return parse_address(environ.get("GRASPGENX_ADDRESS", DEFAULT_ADDRESS))


def parse_address(text: str) -> str:
    """`text` as a ZMQ REQ socket connects to it: `tcp://<host>:<port>`
    (an IPv6 host in brackets, not the bind wildcard `*`) or
    `ipc://<path>`; a ValueError that says why for any other text."""
    parts = urlsplit(text)
    if (parts.scheme == "tcp" and parts.path) or parts.query or parts.fragment:
        raise ValueError(f"GRASPGENX_ADDRESS '{text}' has a path, a query or a fragment after tcp://<host>:<port>")
    if parts.scheme == "ipc":
        if not (parts.netloc + parts.path):
            raise ValueError(f"GRASPGENX_ADDRESS '{text}' names no ipc path")
        return text
    if parts.scheme != "tcp":
        raise ValueError(f"GRASPGENX_ADDRESS '{text}' is not tcp://<host>:<port> or ipc://<path>")
    try:
        port = parts.port
    except ValueError:
        port = None
    if not parts.hostname or parts.hostname == "*" or port is None or port == 0:
        raise ValueError(f"GRASPGENX_ADDRESS '{text}' is not tcp://<host>:<port> with a port from 1 to 65535")
    return text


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


def parse_reply(reply: dict) -> GraspReply:
    """The grasps and confidences of a reply; a GraspGenXError for a reply
    that is not a map, the server's error, grasps that are not (K, 4, 4),
    confidences that are not (K,), a value that is not finite, or a timing
    that is not a map."""
    if not isinstance(reply, dict):
        raise GraspGenXError(f"the reply is a {type(reply).__name__}, not a map")
    if not isinstance(reply.get("timing", {}), dict):
        raise GraspGenXError("the reply's timing is not a map")
    if "error" in reply:
        raise GraspGenXError(f"the GraspGenX server failed: {reply['error']}")
    try:
        grasps = np.asarray(reply.get("grasps", ()), dtype=np.float32)
        confidences = np.asarray(reply.get("confidences", ()), dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise GraspGenXError(f"the reply holds arrays that are not numbers: {error}") from None
    if grasps.size == 0 and confidences.size == 0:
        return GraspReply(grasps.reshape(0, 4, 4), confidences.reshape(0), _infer_ms(reply))
    if grasps.ndim != 3 or grasps.shape[1:] != (4, 4) or confidences.shape != grasps.shape[:1]:
        raise GraspGenXError(f"the reply has grasps of shape {grasps.shape} and confidences of shape {confidences.shape}, not (K, 4, 4) and (K,)")
    if not (np.isfinite(grasps).all() and np.isfinite(confidences).all()):
        raise GraspGenXError("the reply holds a value that is not finite")
    return GraspReply(grasps, confidences, _infer_ms(reply))


def _infer_ms(reply: dict) -> float:
    """The server's time for the inference (ms), NaN when the reply gives
    no number for it."""
    try:
        return float(reply.get("timing", {}).get("infer_ms", float("nan")))
    except (TypeError, ValueError):
        return float("nan")


def infer_grasps(
    points,
    *,
    address: str = DEFAULT_ADDRESS,
    gripper_name: str = GRIPPER_NAME,
    num_grasps: int = NUM_GRASPS,
    topk_num_grasps: int = TOPK_NUM_GRASPS,
    timeout_ms: int = TIMEOUT_MS,
) -> GraspReply:
    """The grasps the server at `address` gives for `points`, in the frame
    of the points. No threshold on the server: the caller keeps the grasps
    it wants by their confidences."""
    request = {
        "action": "infer",
        "point_cloud": parse_points(points),
        "gripper_name": gripper_name,
        "num_grasps": int(num_grasps),
        "grasp_threshold": -1.0,
        "topk_num_grasps": int(topk_num_grasps),
    }
    socket = zmq.Context.instance().socket(zmq.REQ)
    try:
        socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        socket.setsockopt(zmq.LINGER, 0)
        # An IPv6 host connects only with IPv6 on.
        socket.setsockopt(zmq.IPV6, 1)
        socket.connect(address)
        socket.send(msgpack.packb(request, default=msgpack_numpy.encode, use_bin_type=True))
        raw = socket.recv()
    except zmq.Again:
        raise GraspGenXNoReply(f"the GraspGenX server at {address} did not answer within {timeout_ms} ms") from None
    except zmq.ZMQError as error:
        raise GraspGenXNoReply(f"the GraspGenX server at {address}: {error}") from None
    finally:
        socket.close(linger=0)
    try:
        reply = msgpack.unpackb(raw, object_hook=msgpack_numpy.decode, raw=False)
    except Exception as error:  # noqa: BLE001 - msgpack and msgpack_numpy raise many kinds for a reply they cannot read
        raise GraspGenXError(f"the GraspGenX server at {address} sent a reply that is not msgpack with numpy arrays: {error!r}") from None
    return parse_reply(reply)
