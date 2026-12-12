"""Plain geometry of the evaluator: quaternions, footprints on the table and
their clearances, and line fits. All values are in metres and radians, in the
world frame of the simulation (+z up)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def rotation_matrix(orientation: Sequence[float]) -> np.ndarray:
    """3 x 3 rotation of a unit quaternion [x, y, z, w]."""
    x, y, z, w = np.asarray(orientation, dtype=np.float64) / np.linalg.norm(orientation)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def transform_matrix(position: Sequence[float], orientation: Sequence[float]) -> np.ndarray:
    """4 x 4 transform p_parent = R p_child + t."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_matrix(orientation)
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def tilt_deg(orientation: Sequence[float]) -> float:
    """Angle between the object's own +z axis and the world's +z axis."""
    up = rotation_matrix(orientation)[:, 2]
    return math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0))))


def yaw_of(orientation: Sequence[float]) -> float:
    """Heading of the object's own +x axis about the world's +z axis."""
    axis = rotation_matrix(orientation)[:, 0]
    return math.atan2(float(axis[1]), float(axis[0]))


def yaw_quaternion(yaw: float) -> list[float]:
    """The unit quaternion [x, y, z, w] of a turn by `yaw` about +z."""
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]


@dataclass(frozen=True)
class Circle:
    """A round footprint on the table."""

    x: float
    y: float
    r: float


@dataclass(frozen=True)
class Rect:
    """An axis-aligned rectangular footprint on the table (half sizes hx, hy)."""

    x: float
    y: float
    hx: float
    hy: float


Footprint = Circle | Rect


def clearance(a: Footprint, b: Footprint) -> float:
    """The free distance between two footprints; negative when they overlap
    (then the depth of the overlap along the shorter way out)."""
    if isinstance(a, Rect) and isinstance(b, Circle):
        a, b = b, a
    if isinstance(a, Circle) and isinstance(b, Circle):
        return math.hypot(a.x - b.x, a.y - b.y) - a.r - b.r
    if isinstance(a, Circle) and isinstance(b, Rect):
        dx = abs(a.x - b.x) - b.hx
        dy = abs(a.y - b.y) - b.hy
        if dx <= 0 and dy <= 0:
            return max(dx, dy) - a.r
        return math.hypot(max(dx, 0.0), max(dy, 0.0)) - a.r
    assert isinstance(a, Rect) and isinstance(b, Rect)
    dx = abs(a.x - b.x) - (a.hx + b.hx)
    dy = abs(a.y - b.y) - (a.hy + b.hy)
    if dx <= 0 and dy <= 0:
        return max(dx, dy)
    return math.hypot(max(dx, 0.0), max(dy, 0.0))


def footprint_bounds(footprint: Footprint) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) of a footprint."""
    if isinstance(footprint, Circle):
        return footprint.x - footprint.r, footprint.x + footprint.r, footprint.y - footprint.r, footprint.y + footprint.r
    return footprint.x - footprint.hx, footprint.x + footprint.hx, footprint.y - footprint.hy, footprint.y + footprint.hy


def fit_line(points: Sequence[Sequence[float]]) -> tuple[np.ndarray, np.ndarray, list[float], list[float]]:
    """Total least squares line through 2D points: (centroid, unit direction,
    signed position of each point along the line, distance of each point
    from the line)."""
    xy = np.asarray(points, dtype=np.float64)
    centroid = xy.mean(axis=0)
    _, _, vt = np.linalg.svd(xy - centroid)
    direction = vt[0] / np.linalg.norm(vt[0])
    normal = np.array([-direction[1], direction[0]])
    along = [float(value) for value in (xy - centroid) @ direction]
    across = [abs(float(value)) for value in (xy - centroid) @ normal]
    return centroid, direction, along, across


def segment_position(point: Sequence[float], start: Sequence[float], end: Sequence[float]) -> tuple[float, float]:
    """Where a 2D point stands relative to the segment start-end: (t, the
    fraction along the segment of its projection, d, its distance from the
    segment's line)."""
    p, a, b = (np.asarray(value, dtype=np.float64)[:2] for value in (point, start, end))
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length == 0.0:
        return 0.0, float(np.linalg.norm(p - a))
    unit = axis / length
    t = float((p - a) @ unit) / length
    normal = np.array([-unit[1], unit[0]])
    return t, abs(float((p - a) @ normal))
