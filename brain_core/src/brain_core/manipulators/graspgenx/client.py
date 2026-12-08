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
"""

from __future__ import annotations

import os
from dataclasses import dataclass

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
# the next ones.
TIMEOUT_MS = 30_000


class GraspGenXError(Exception):
    """The server did not answer in time, or answered with an error."""


@dataclass(frozen=True)
class GraspReply:
    """The grasps of one reply in the frame of the points sent, (K, 4, 4)
    float32, their confidences, (K,) float32, and the server's time for the
    inference (ms)."""

    grasps: np.ndarray
    confidences: np.ndarray
    infer_ms: float


def address_from(environ=os.environ) -> str:
    return environ.get("GRASPGENX_ADDRESS", DEFAULT_ADDRESS)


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


def parse_reply(reply: dict) -> GraspReply:
    """The grasps and confidences of a reply; a GraspGenXError for the
    server's error or a reply whose arrays do not agree."""
    if "error" in reply:
        raise GraspGenXError(f"the GraspGenX server failed: {reply['error']}")
    grasps = np.asarray(reply.get("grasps", ()), dtype=np.float32).reshape(-1, 4, 4)
    confidences = np.asarray(reply.get("confidences", ()), dtype=np.float32).reshape(-1)
    if len(grasps) != len(confidences):
        raise GraspGenXError(f"the reply has {len(grasps)} grasps and {len(confidences)} confidences")
    infer_ms = float(reply.get("timing", {}).get("infer_ms", float("nan")))
    return GraspReply(grasps, confidences, infer_ms)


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
        socket.connect(address)
        socket.send(msgpack.packb(request, default=msgpack_numpy.encode, use_bin_type=True))
        raw = socket.recv()
    except zmq.Again:
        raise GraspGenXError(f"the GraspGenX server at {address} did not answer within {timeout_ms} ms") from None
    finally:
        socket.close(linger=0)
    return parse_reply(msgpack.unpackb(raw, object_hook=msgpack_numpy.decode, raw=False))
