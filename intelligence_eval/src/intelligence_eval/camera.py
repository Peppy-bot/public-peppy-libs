"""The chest camera's view, for the record and for the T5 visibility check.

The evaluator reads the robot's chest RGB-D capture through the robot's MCP
endpoint (read-only: it never moves the robot) and places it in the world
with the robot's base pose from the simulation. A target's visible pixels are
the depth pixels whose back-projected point lies inside the target's
ground-truth bounding box.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from intelligence_brain.mcp import McpClient, McpToolError

from .geometry import transform_matrix
from .snapshot import ObjectState

ROBOT_ENDPOINT = "http://127.0.0.1:8900/robot_control/v1/mcp"
# A pixel counts for the target when its point is inside the target's box
# grown by this margin, and at least `TABLE_CLEARANCE_M` above the box's
# bottom (so the table top under the target does not count).
BOX_MARGIN_M = 0.004
TABLE_CLEARANCE_M = 0.008
SYNC_READS = 4


@dataclass
class ChestCapture:
    rgb: np.ndarray
    # Metres, NaN where the camera measured nothing; aligned to the colour view.
    depth: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    T_world_camera: np.ndarray
    timestamp: str
    capture_index: int


def decode_color(blob: bytes) -> np.ndarray:
    picture = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        raise ValueError("the colour picture does not decode")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def decode_depth(blob: bytes, depth_unit: float) -> np.ndarray:
    samples = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if samples is None or samples.ndim != 2 or samples.dtype != np.uint16:
        raise ValueError("the depth picture is not a single-channel 16-bit PNG")
    depth = samples.astype(np.float32) * np.float32(depth_unit)
    depth[samples == 0] = np.nan
    return depth


def _index(metadata: dict) -> int:
    return int((metadata.get("header") or {}).get("capture_index", -1))


async def capture_chest(robot: McpClient, base_position: list[float], base_orientation: list[float], *, robot_name: str = "alpha", camera: str = "chest") -> ChestCapture:
    """One synchronized chest RGB-D capture placed in the world frame."""
    color_resource = f"{robot_name}/{camera}/depth_camera.latest_frame"
    depth_resource = f"{robot_name}/{camera}/depth_camera.latest_depth_samples"
    sensors, intrinsics, info = await asyncio.gather(
        robot.run_tool("robot.describe_sensors", {"robot": robot_name}, deadline_s=20.0),
        robot.run_tool("camera_geometry.depth_intrinsics", {"robot": robot_name, "camera": camera}, deadline_s=20.0),
        robot.run_tool("depth_camera.depth_info", {"robot": robot_name, "camera": camera}, deadline_s=20.0),
    )
    frame = sensors["sensor_frames"][sensors["sensor_names"].index(camera)]
    (color_meta, color_blob), (depth_meta, depth_blob) = await asyncio.gather(robot.read_resource(color_resource), robot.read_resource(depth_resource))
    for _ in range(SYNC_READS):
        if _index(color_meta) == _index(depth_meta):
            break
        if _index(color_meta) < _index(depth_meta):
            color_meta, color_blob = await robot.read_resource(color_resource)
        else:
            depth_meta, depth_blob = await robot.read_resource(depth_resource)
    if color_blob is None or depth_blob is None:
        raise ValueError("the chest capture carried no picture")
    timestamp = str((color_meta.get("header") or {}).get("timestamp", ""))
    args = {"robot": robot_name, "target_frame": sensors["robot_frame"], "source_frame": frame, "timeout_s": 0.5}
    try:
        pose = await robot.run_tool("robot.lookup_transform", {**args, "source_timestamp": timestamp}, deadline_s=20.0)
    except McpToolError:
        pose = await robot.run_tool("robot.lookup_transform", args, deadline_s=20.0)
    rgb = decode_color(color_blob)
    depth = decode_depth(depth_blob, float(info.get("depth_unit") or 0.001))
    scale_x = depth.shape[1] / float(intrinsics["width"])
    scale_y = depth.shape[0] / float(intrinsics["height"])
    T_world_base = transform_matrix(base_position, base_orientation)
    T_base_camera = transform_matrix(pose["position"], pose["orientation"])
    return ChestCapture(
        rgb=rgb,
        depth=depth,
        fx=float(intrinsics["fx"]) * scale_x,
        fy=float(intrinsics["fy"]) * scale_y,
        cx=float(intrinsics["cx"]) * scale_x,
        cy=float(intrinsics["cy"]) * scale_y,
        T_world_camera=T_world_base @ T_base_camera,
        timestamp=timestamp,
        capture_index=_index(color_meta),
    )


def world_points(capture: ChestCapture) -> np.ndarray:
    """H x W x 3 world points of the depth pixels (NaN where no depth)."""
    height, width = capture.depth.shape
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    z = capture.depth.astype(np.float64)
    camera_points = np.stack([(u - capture.cx) * z / capture.fx, (v - capture.cy) * z / capture.fy, z, np.ones_like(z)], axis=-1)
    return (camera_points @ capture.T_world_camera.T)[..., :3]


def target_mask(points: np.ndarray, state: ObjectState) -> np.ndarray:
    """The depth pixels whose point lies in the target's bounding box."""
    if state.bounds_min is None or state.bounds_max is None:
        return np.zeros(points.shape[:2], dtype=bool)
    low = np.asarray(state.bounds_min) - BOX_MARGIN_M
    high = np.asarray(state.bounds_max) + BOX_MARGIN_M
    low[2] = state.bounds_min[2] + TABLE_CLEARANCE_M
    with np.errstate(invalid="ignore"):
        return np.all((points >= low) & (points <= high), axis=-1)


def visible_pixels(capture: ChestCapture, state: ObjectState) -> int:
    return int(target_mask(world_points(capture), state).sum())


def save_picture(path: Path, capture: ChestCapture, highlight: ObjectState | None = None) -> None:
    """The colour picture as JPEG; with `highlight`, the target's visible
    depth pixels are outlined in green."""
    picture = cv2.cvtColor(capture.rgb, cv2.COLOR_RGB2BGR)
    if highlight is not None:
        mask = target_mask(world_points(capture), highlight).astype(np.uint8)
        mask = cv2.resize(mask, (picture.shape[1], picture.shape[0]), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(picture, contours, -1, (0, 255, 0), 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
