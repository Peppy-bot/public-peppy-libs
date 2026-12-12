"""Rigid transforms, quaternions, pinhole projection, plane fits and footprints.

Conventions used by every function here:

- Lengths are meters, angles radians.
- Quaternions are unit quaternions `[x, y, z, w]` (scalar last), the order of
  `robot.state`, `robot.move_arm` and `robot.lookup_transform`.
- A 4 x 4 transform `T_a_b` maps a point expressed in frame `b` to frame `a`:
  `p_a = T_a_b @ [p_b, 1]`. `Frame.T_base_camera` maps the camera's optical
  frame to the robot frame (`base_link` for openarm_v2).
- Camera optical frame: +X to the right of the picture, +Y down the picture,
  +Z along the viewing direction. Pixel `(u, v)` is column `u`, row `v`, with
  integer values at pixel centres.
- Depth is the optical-axis distance `z` (not the ray length), in meters.
- The robot frame has +Z up; "yaw" is a turn about +Z of the robot frame,
  0 along +X, positive towards +Y.

Only numpy is used, so the module runs both in the worker and on the host.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from brainlib.frame import Frame, Intrinsics

# ---------------------------------------------------------------------------
# Quaternions ([x, y, z, w])
# ---------------------------------------------------------------------------


def quat_normalize(q) -> np.ndarray:
    """Unit quaternion `[x, y, z, w]` of `q`, with `w >= 0` (the same rotation).

    Raises ValueError for a zero quaternion.
    """
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("zero quaternion")
    q = q / n
    return -q if q[3] < 0 else q


def quat_multiply(q1, q2) -> np.ndarray:
    """Hamilton product `q1 * q2` of `[x, y, z, w]` quaternions: rotate by `q2` first, then by `q1`."""
    x1, y1, z1, w1 = np.asarray(q1, dtype=np.float64).reshape(4)
    x2, y2, z2, w2 = np.asarray(q2, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def quat_conjugate(q) -> np.ndarray:
    """Inverse rotation of a unit quaternion `[x, y, z, w]`."""
    x, y, z, w = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([-x, -y, -z, w])


def quat_to_matrix(q) -> np.ndarray:
    """3 x 3 rotation matrix of quaternion `[x, y, z, w]` (normalized first).

    Column `i` of the result is the i-th axis of the rotated frame expressed in
    the parent frame.
    """
    x, y, z, w = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quat_from_matrix(R) -> np.ndarray:
    """Unit quaternion `[x, y, z, w]` (with `w >= 0`) of a 3 x 3 rotation matrix."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    return quat_normalize(q)


def quat_rotate(q, v) -> np.ndarray:
    """Vector(s) `v` (shape (3,) or (N, 3)) rotated by quaternion `q`."""
    v = np.asarray(v, dtype=np.float64)
    return v @ quat_to_matrix(q).T


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    """Quaternion of a turn by `angle` radians about `axis` (any non-zero 3-vector, right-hand rule)."""
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        raise ValueError("zero rotation axis")
    s = math.sin(angle / 2.0)
    return quat_normalize(np.append(axis / n * s, math.cos(angle / 2.0)))


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Quaternion of fixed-axis roll about X, then pitch about Y, then yaw about Z.

    The rotation matrix is `Rz(yaw) @ Ry(pitch) @ Rx(roll)` (the ROS RPY convention).
    """
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return quat_normalize(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ]
    )


def quat_to_euler(q) -> tuple[float, float, float]:
    """(roll, pitch, yaw) of quaternion `q` in the convention of `quat_from_euler`."""
    R = quat_to_matrix(q)
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(R[2, 0]) < 1.0 - 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put the whole turn into yaw
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


def quat_from_yaw(yaw: float) -> np.ndarray:
    """Quaternion of a turn by `yaw` radians about +Z."""
    return np.array([0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)])


def yaw_of_quat(q) -> float:
    """Heading in the XY plane of the rotated +X axis of `q`, radians in (-pi, pi]."""
    R = quat_to_matrix(q)
    return math.atan2(R[1, 0], R[0, 0])


def quat_angle(q1, q2) -> float:
    """Angle in radians (0..pi) of the rotation that takes orientation `q1` to `q2`."""
    a = quat_normalize(q1)
    b = quat_normalize(q2)
    dot = abs(float(np.dot(a, b)))
    return 2.0 * math.acos(min(1.0, dot))


def wrap_angle(angle: float) -> float:
    """`angle` wrapped to (-pi, pi]."""
    a = math.fmod(angle + math.pi, 2.0 * math.pi)
    if a <= 0:
        a += 2.0 * math.pi
    return a - math.pi


# ---------------------------------------------------------------------------
# Rigid transforms (4 x 4)
# ---------------------------------------------------------------------------


def make_transform(position, quaternion) -> np.ndarray:
    """4 x 4 transform with rotation `quaternion` `[x, y, z, w]` and translation `position` (m).

    With a pose of frame `b` in frame `a` (as `robot.lookup_transform` gives it),
    the result is `T_a_b`: `p_a = R(quaternion) p_b + position`.
    """
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(quaternion)
    T[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    return T


def transform_to_pose(T) -> tuple[np.ndarray, np.ndarray]:
    """(position (3,), quaternion [x, y, z, w]) of a 4 x 4 rigid transform."""
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3].copy(), quat_from_matrix(T[:3, :3])


def invert_transform(T) -> np.ndarray:
    """Inverse of a 4 x 4 rigid transform: `T_b_a` from `T_a_b`."""
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    inv = np.eye(4)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ T[:3, 3]
    return inv


def transform_points(T, points) -> np.ndarray:
    """Points (shape (3,), (N, 3) or (H, W, 3)) mapped by the 4 x 4 transform `T`.

    NaN coordinates stay NaN. The result has the input's shape, float64.
    """
    T = np.asarray(T, dtype=np.float64)
    p = np.asarray(points, dtype=np.float64)
    return p @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------------------
# Pinhole projection
# ---------------------------------------------------------------------------


def deproject(intrinsics: Intrinsics, u, v, depth) -> np.ndarray:
    """Camera-frame points of pixels `(u, v)` at optical-axis depth `depth` (m).

    `u`, `v`, `depth` are scalars or arrays of one shape S; the result has
    shape S + (3,), in the camera's optical frame (+X right, +Y down, +Z
    forward). NaN depth gives NaN points. Lens distortion is ignored (the
    simulated cameras have none).
    """
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    z = np.asarray(depth, dtype=np.float64)
    x = (u - intrinsics.cx) / intrinsics.fx * z
    y = (v - intrinsics.cy) / intrinsics.fy * z
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def deproject_depth_image(frame: Frame) -> np.ndarray:
    """h x w x 3 camera-frame points (m) of every pixel of `frame.depth`.

    Uses `frame.depth_intrinsics`. Pixels without a measurement (NaN or
    non-positive depth) are NaN. Raises ValueError for a colour-only frame.
    """
    if frame.depth is None or frame.depth_intrinsics is None:
        raise ValueError(f"camera {frame.camera!r} has no depth picture")
    depth = np.asarray(frame.depth, dtype=np.float64)
    depth = np.where(depth > 0, depth, np.nan)
    h, w = depth.shape
    intr = frame.depth_intrinsics
    if (intr.width, intr.height) != (w, h):
        intr = intr.scaled_to(w, h)
    vv, uu = np.mgrid[0:h, 0:w]
    return deproject(intr, uu, vv, depth)


def points_in_base(frame: Frame) -> np.ndarray:
    """h x w x 3 robot-frame points (m) of the depth picture, NaN where depth is missing.

    Pixel `[r, c]` of the result is the measurement of depth pixel row `r`,
    column `c`; map colour pixels with `color_to_depth_pixel`.
    """
    return transform_points(frame.T_base_camera, deproject_depth_image(frame))


def project(intrinsics: Intrinsics, T_base_camera, points_base):
    """Pixels of robot-frame points in a camera.

    Returns `(uv, depth, visible)`: `uv` (N, 2) float pixel coordinates (u
    column, v row) in the picture `intrinsics` describes, `depth` (N,)
    optical-axis depth in meters, `visible` (N,) bool: in front of the camera
    (depth > 1 mm) and inside the picture. Visibility ignores occlusion. A
    single point (3,) gives arrays of length 1.
    """
    p = np.atleast_2d(np.asarray(points_base, dtype=np.float64))
    pc = transform_points(invert_transform(T_base_camera), p)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = intrinsics.fx * pc[:, 0] / z + intrinsics.cx
        v = intrinsics.fy * pc[:, 1] / z + intrinsics.cy
    uv = np.stack([u, v], axis=-1)
    visible = (
        (z > 1e-3)
        & (u >= -0.5)
        & (u < intrinsics.width - 0.5)
        & (v >= -0.5)
        & (v < intrinsics.height - 0.5)
    )
    return uv, z, visible


def color_to_depth_pixel(frame: Frame, u, v) -> tuple[np.ndarray, np.ndarray]:
    """Depth-picture pixel coordinates of colour pixel `(u, v)` of the same frame.

    The depth picture is aligned to the colour viewpoint, so this is the same
    viewing ray expressed with the depth intrinsics (for the chest camera, half
    the colour resolution). Returns float `(u_depth, v_depth)`.
    """
    if frame.depth_intrinsics is None:
        raise ValueError(f"camera {frame.camera!r} has no depth picture")
    c, d = frame.color_intrinsics, frame.depth_intrinsics
    ud = (np.asarray(u, dtype=np.float64) - c.cx) / c.fx * d.fx + d.cx
    vd = (np.asarray(v, dtype=np.float64) - c.cy) / c.fy * d.fy + d.cy
    return ud, vd


def pixel_to_base(frame: Frame, u: float, v: float, window: int = 5) -> np.ndarray | None:
    """Measured robot-frame point (3,) under colour pixel `(u, v)`, or None.

    The colour pixel is mapped to the depth picture; the depth is the median of
    the valid depth pixels in a `window` x `window` neighbourhood (odd, in depth
    pixels) and at least a third of them must be valid. The point lies on the
    colour pixel's viewing ray at that depth. Returns None when the frame has no
    depth, the pixel is outside the picture, or too few depth pixels are valid:
    the depth is never guessed. Near an object's outline the median follows
    whichever surface covers most of the window.
    """
    if frame.depth is None or frame.depth_intrinsics is None:
        return None
    c = frame.color_intrinsics
    if not (-0.5 <= u < c.width - 0.5 and -0.5 <= v < c.height - 0.5):
        return None
    ud, vd = color_to_depth_pixel(frame, u, v)
    h, w = frame.depth.shape
    col, row = int(round(float(ud))), int(round(float(vd)))
    half = max(0, int(window) // 2)
    r0, r1 = max(0, row - half), min(h, row + half + 1)
    c0, c1 = max(0, col - half), min(w, col + half + 1)
    if r0 >= r1 or c0 >= c1:
        return None
    patch = np.asarray(frame.depth[r0:r1, c0:c1], dtype=np.float64).ravel()
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size == 0 or valid.size * 3 < patch.size:
        return None
    z = float(np.median(valid))
    p_cam = deproject(c, u, v, z)
    return transform_points(frame.T_base_camera, p_cam)


def camera_ray_base(frame: Frame, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Viewing ray of colour pixel `(u, v)` in the robot frame: `(origin (3,), unit direction (3,))`."""
    d_cam = deproject(frame.color_intrinsics, u, v, 1.0)
    T = np.asarray(frame.T_base_camera, dtype=np.float64)
    direction = T[:3, :3] @ d_cam
    return T[:3, 3].copy(), direction / np.linalg.norm(direction)


def plane_coefficients(plane: Any) -> tuple[np.ndarray, float]:
    """(unit normal (3,), d) with `normal . p + d = 0` for a plane given as:

    - an object with `.normal` and `.d` (e.g. `perception.Plane`),
    - a tuple `(normal, d)` or a sequence `[a, b, c, d]`,
    - a number `z`: the horizontal plane at height `z` in the robot frame.
    """
    if isinstance(plane, (int, float, np.floating, np.integer)):
        return np.array([0.0, 0.0, 1.0]), -float(plane)
    if hasattr(plane, "normal") and hasattr(plane, "d"):
        n, d = np.asarray(plane.normal, dtype=np.float64), float(plane.d)
    elif isinstance(plane, (tuple, list)) and len(plane) == 2:
        n, d = np.asarray(plane[0], dtype=np.float64), float(plane[1])
    else:
        arr = np.asarray(plane, dtype=np.float64).reshape(4)
        n, d = arr[:3], float(arr[3])
    norm = float(np.linalg.norm(n))
    if norm < 1e-12:
        raise ValueError("plane normal is zero")
    return n / norm, d / norm


def ray_plane_intersection(frame: Frame, u: float, v: float, plane: Any) -> np.ndarray | None:
    """Robot-frame point (3,) where colour pixel `(u, v)`'s viewing ray meets `plane`, or None.

    For colour-only cameras (the wrist cameras) this locates a pixel that shows
    a point of a known surface, e.g. the table top (`plane` = the table height
    z in meters, or a `perception.Plane`). It is an estimate that is exact only
    when the pixel really shows that plane; for a pixel on top of an object it
    returns the point of the plane behind the object along the ray. Returns
    None when the ray is parallel to the plane or meets it behind the camera.
    """
    n, d = plane_coefficients(plane)
    origin, direction = camera_ray_base(frame, u, v)
    denom = float(n @ direction)
    if abs(denom) < 1e-9:
        return None
    t = -(float(n @ origin) + d) / denom
    if t <= 0:
        return None
    return origin + t * direction


# ---------------------------------------------------------------------------
# Plane fit
# ---------------------------------------------------------------------------


def fit_plane_svd(points) -> tuple[np.ndarray, float]:
    """Least-squares plane `(unit normal (3,), d)` through (N, 3) points, N >= 3.

    The normal is oriented with `normal[2] >= 0` (upwards in the robot frame).
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    centroid = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - centroid, full_matrices=False)
    n = vt[-1]
    if n[2] < 0:
        n = -n
    return n, -float(n @ centroid)


def fit_plane_ransac(
    points,
    *,
    threshold_m: float = 0.005,
    iterations: int = 200,
    max_tilt_rad: float | None = None,
    seed: int = 0,
):
    """Dominant plane of (N, 3) points by RANSAC, refined by least squares on its inliers.

    `threshold_m` is the inlier distance. `max_tilt_rad`, if given, accepts only
    planes whose normal is within that angle of +Z (horizontal planes in the
    robot frame). Deterministic for a fixed `seed`. NaN rows are ignored.

    Returns `(normal (3,), d, inlier_mask (N,) bool)` with `normal . p + d = 0`
    and `normal[2] >= 0`, or None if fewer than 3 valid points or no plane
    satisfies the tilt limit.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    finite = np.all(np.isfinite(p), axis=1)
    idx = np.flatnonzero(finite)
    if idx.size < 3:
        return None
    q = p[idx]
    rng = np.random.default_rng(seed)
    cos_tilt = math.cos(max_tilt_rad) if max_tilt_rad is not None else -1.0
    best_count, best = -1, None
    picks = rng.integers(0, q.shape[0], size=(iterations, 3))
    for a, b, c in picks:
        n = np.cross(q[b] - q[a], q[c] - q[a])
        norm = float(np.linalg.norm(n))
        if norm < 1e-12:
            continue
        n /= norm
        if n[2] < 0:
            n = -n
        if n[2] < cos_tilt:
            continue
        d = -float(n @ q[a])
        count = int(np.count_nonzero(np.abs(q @ n + d) < threshold_m))
        if count > best_count:
            best_count, best = count, (n, d)
    if best is None:
        return None
    n, d = best
    for _ in range(2):
        inl = np.abs(q @ n + d) < threshold_m
        if np.count_nonzero(inl) < 3:
            break
        n2, d2 = fit_plane_svd(q[inl])
        if n2[2] < cos_tilt:
            break
        n, d = n2, d2
    mask = np.zeros(p.shape[0], dtype=bool)
    with np.errstate(invalid="ignore"):
        mask[idx] = np.abs(q @ n + d) < threshold_m
    return n, d, mask


# ---------------------------------------------------------------------------
# Footprints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Extent2D:
    """Minimum-area rectangle around points in the robot XY plane.

    `center` (2,) is the rectangle centre (m), `size_major` >= `size_minor` its
    side lengths (m), `yaw` the heading of the major side in radians in
    (-pi/2, pi/2] (a rectangle has no front, so yaw and yaw + pi are the same).
    For a nearly round footprint (`size_major` close to `size_minor`) the yaw
    carries no information.
    """

    center: np.ndarray
    size_major: float
    size_minor: float
    yaw: float

    def corners(self) -> np.ndarray:
        """(4, 2) XY corners of the rectangle, counter-clockwise."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        major = np.array([c, s]) * self.size_major / 2
        minor = np.array([-s, c]) * self.size_minor / 2
        return np.array(
            [self.center - major - minor, self.center + major - minor,
             self.center + major + minor, self.center - major + minor]
        )


def _monotone_chain(pts: np.ndarray) -> np.ndarray:
    """Convex hull (counter-clockwise) of points sorted by x then y, without duplicates."""

    def half(points):
        chain: list[np.ndarray] = []
        for pt in points:
            while len(chain) >= 2:
                o, a = chain[-2], chain[-1]
                if (a[0] - o[0]) * (pt[1] - o[1]) - (a[1] - o[1]) * (pt[0] - o[0]) <= 0:
                    chain.pop()
                else:
                    break
            chain.append(pt)
        return chain

    lower = half(pts)
    upper = half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _convex_hull_2d(p: np.ndarray) -> np.ndarray:
    if p.shape[0] == 0:
        return p.reshape(0, 2)
    # Points strictly inside the polygon of the extremes along 32 directions
    # cannot be hull vertices (Akl-Toussaint); drop them before the exact pass.
    if p.shape[0] > 64:
        ang = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        extreme = np.unique(np.argmax(p @ dirs.T, axis=0))
        if extreme.size >= 3:
            poly = p[extreme]
            centre = poly.mean(axis=0)
            order = np.argsort(np.arctan2(poly[:, 1] - centre[1], poly[:, 0] - centre[0]))
            poly = poly[order]
            edges = np.roll(poly, -1, axis=0) - poly
            rel = p[:, None, :] - poly[None, :, :]
            cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
            strictly_inside = np.all(cross > 1e-12, axis=1)
            p = p[~strictly_inside]
    order = np.lexsort((p[:, 1], p[:, 0]))
    pts = p[order]
    keep = np.ones(pts.shape[0], dtype=bool)
    keep[1:] = np.any(np.abs(np.diff(pts, axis=0)) > 1e-12, axis=1)
    pts = pts[keep]
    if pts.shape[0] < 3:
        return pts
    return _monotone_chain(pts)


def convex_hull_xy(points) -> np.ndarray:
    """(K, 2) counter-clockwise convex hull of the XY coordinates of (N, 2) or (N, 3) points.

    NaN rows are ignored. Fewer than 3 distinct points are returned as they are.
    """
    p = np.asarray(points, dtype=np.float64)
    p = p.reshape(-1, p.shape[-1])[:, :2]
    return _convex_hull_2d(p[np.all(np.isfinite(p), axis=1)])


def inside_convex_xy(hull, points, margin_m: float = 0.0) -> np.ndarray:
    """(N,) bool: XY of each point lies inside the counter-clockwise convex polygon `hull` grown by `margin_m`.

    The growth is by half-planes (each edge moved outwards by `margin_m`), so
    near sharp corners it reaches a little further than `margin_m`.
    """
    hull = np.asarray(hull, dtype=np.float64).reshape(-1, 2)
    p = np.asarray(points, dtype=np.float64)
    p = p.reshape(-1, p.shape[-1])[:, :2]
    if hull.shape[0] < 3:
        if hull.shape[0] == 0:
            return np.zeros(p.shape[0], dtype=bool)
        d = np.min(np.linalg.norm(p[:, None, :] - hull[None, :, :], axis=2), axis=1)
        return d <= margin_m
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 1e-12
    hull, edges, lengths = hull[keep], edges[keep], lengths[keep]
    rel = p[:, None, :] - hull[None, :, :]
    signed = (edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]) / lengths[None, :]
    return np.all(signed >= -margin_m, axis=1)


def oriented_extent_xy(points) -> Extent2D:
    """Minimum-area rectangle of the XY coordinates of (N, 2) or (N, 3) points (Z is ignored).

    Exact over the convex hull (rotating calipers). NaN rows are ignored.
    Raises ValueError with no valid point. A single point gives a zero-size
    rectangle with yaw 0.
    """
    p = np.asarray(points, dtype=np.float64)
    p = p.reshape(-1, p.shape[-1])[:, :2]
    p = p[np.all(np.isfinite(p), axis=1)]
    if p.shape[0] == 0:
        raise ValueError("no valid points")
    hull = _convex_hull_2d(p)
    if hull.shape[0] < 3:
        if hull.shape[0] == 1:
            return Extent2D(hull[0].copy(), 0.0, 0.0, 0.0)
        delta = hull[1] - hull[0]
        yaw = _fold_yaw(math.atan2(delta[1], delta[0]))
        return Extent2D((hull[0] + hull[1]) / 2, float(np.linalg.norm(delta)), 0.0, yaw)
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), math.pi / 2))
    c, s = np.cos(angles), np.sin(angles)
    # Coordinates of every hull point in every candidate rectangle frame.
    a = hull[:, 0:1] * c + hull[:, 1:2] * s  # (H, K) along the edge direction
    b = -hull[:, 0:1] * s + hull[:, 1:2] * c  # (H, K) across it
    wa = a.max(axis=0) - a.min(axis=0)
    wb = b.max(axis=0) - b.min(axis=0)
    k = int(np.argmin(wa * wb))
    ca, cb = (a[:, k].max() + a[:, k].min()) / 2, (b[:, k].max() + b[:, k].min()) / 2
    center = np.array([ca * c[k] - cb * s[k], ca * s[k] + cb * c[k]])
    theta = float(angles[k])
    if wa[k] >= wb[k]:
        major, minor, yaw = float(wa[k]), float(wb[k]), theta
    else:
        major, minor, yaw = float(wb[k]), float(wa[k]), theta + math.pi / 2
    return Extent2D(center, major, minor, _fold_yaw(yaw))


def _fold_yaw(yaw: float) -> float:
    """`yaw` folded into (-pi/2, pi/2]."""
    y = math.fmod(yaw, math.pi)
    if y <= -math.pi / 2:
        y += math.pi
    elif y > math.pi / 2:
        y -= math.pi
    return y


# ---------------------------------------------------------------------------
# Grasp orientations
# ---------------------------------------------------------------------------


def gripper_down_quaternion(yaw: float) -> np.ndarray:
    """Orientation `[x, y, z, w]` of an openarm_v2 grasp point for a top-down grasp.

    The openarm_v2 grasp frame approaches along its +Z axis and closes its jaws
    along its +Y axis (`robot.info` reports `approach_axis "+z"`,
    `closing_axis "+y"`). The returned orientation, in the robot frame, has:

    - grasp +Z (approach) = (0, 0, -1): pointing straight down,
    - grasp +Y (closing)  = (cos yaw, sin yaw, 0): the jaws close along the
      horizontal direction at angle `yaw` from robot +X,
    - grasp +X = (-sin yaw, cos yaw, 0).

    To grasp an object across its narrow side, pass the yaw of the object's
    minor axis (`Extent2D.yaw + pi/2`). `yaw` and `yaw + pi` give the same jaw
    line with the wrist turned half a turn; choose the one the arm reaches with
    less wrist rotation. `gripper_down_quaternion(pi/2)` is `[0, 1, 0, 0]`.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array(
        [
            [-s, c, 0.0],
            [c, s, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    return quat_from_matrix(R)
