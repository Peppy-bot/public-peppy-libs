"""The camera model: what turns a pixel and its depth into a position in
the robot frame. The camera contracts carry image size and encoding, and
the frame each picture names: the intrinsics come from the camera through
camera_geometry, once it has answered, and the place of the frame a picture
names at its capture time from the robot's tree of frames through
transform_lookup.

Conventions, camera_geometry's and transforms': the optical frame has +X
to the right of the image, +Y down it and +Z along the view; a depth
sample is the distance along the optical axis; the pose is the optical
frame's `Placement` in the robot frame, position in metres and a unit
quaternion [x, y, z, w], so a point p of the optical frame is R(q) p + t
of the robot frame, R(q) the turn of control_core_py's `rotate`.

A pixel becomes a ray through `pixel_to_ray`, in camera_geometry:v1's
terms: the pixel through fx, fy, cx, cy to a normalised point, then the
lens taken off. The distortion models are the contract's: "none";
"plumb_bob", OpenCV's k1, k2, p1, p2, k3 taking an undistorted point to
the distorted one, so undistorting solves it for the undistorted point;
and
"inverse_plumb_bob", the same polynomial run from the distorted point to
the undistorted one, applied once. Any other name is refused.

The arithmetic of a pixel's way to the robot frame (`pixel_to_ray`,
`undistort`, and control_core_py's `rotate`) takes numbers and numpy arrays
alike, so
`CameraModel.deproject_points` takes a whole grid of pixels through it in
one pass, as `CameraModel.deproject` takes one pixel.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Sequence, Optional

import numpy as np
from control_core_py.geometry import Placement

from ..ports import Vec3

# The models camera_geometry:v1 names, and how a pixel is undistorted
# under each.
NONE = "none"
PLUMB_BOB = "plumb_bob"
INVERSE_PLUMB_BOB = "inverse_plumb_bob"
DISTORTION_MODELS = (NONE, PLUMB_BOB, INVERSE_PLUMB_BOB)

# The solve of "plumb_bob" is camera_core's (camera_core/src/pinhole.rs),
# step for step, with its limits, which its docs measure.
#
# The most steps of the search for the radius the radial part of a lens
# takes to a given one: a Newton step where it lands inside the bracket that
# holds the radius, a halving of the bracket where it does not. Halvings
# alone close a bracket of a unit radius to the spacing of floats in 53.
_RADIUS_STEPS = 100

# The most Newton steps on the whole polynomial, tangential terms with the
# radial ones, from the point the radial search gives.
_NEWTON_STEPS = 20

# The most times a Newton step is halved to find one that brings the
# polynomial's image of the point closer to the distorted point. Halved 53
# times, a step of a unit falls below the spacing of floats near a unit.
_STEP_HALVINGS = 53


@dataclass(frozen=True)
class Intrinsics:
    """Where the pixels of an image of `width` x `height` point: OpenCV's
    pinhole through fx, fy, cx, cy, with the lens named by `distortion_model`
    as camera_geometry:v1 reports it."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = NONE
    distortion: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"intrinsics need a positive image size, got {self.width}x{self.height}")
        if not all(math.isfinite(v) for v in (self.fx, self.fy, self.cx, self.cy)) or self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError(f"intrinsics need positive finite focal lengths, got fx {self.fx} fy {self.fy}")
        if self.distortion_model not in DISTORTION_MODELS:
            raise ValueError(f"unknown distortion model {self.distortion_model!r}; known: {', '.join(DISTORTION_MODELS)}")

    def scaled_to(self, width: int, height: int) -> "Intrinsics":
        """The same camera at another image size: focal lengths and the
        principal point follow the pixels (pixel centres, so (c + 0.5) s - 0.5)."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return Intrinsics(width, height, self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5, self.distortion_model, self.distortion)


@dataclass(frozen=True)
class CameraModel:
    """The camera the brain looks through: its intrinsics, from the camera
    itself once it has answered, and the place of its optical frame in the
    robot frame when one picture was taken. It places a pixel once it holds
    both."""

    pose: Optional[Placement] = None
    intrinsics: Optional[Intrinsics] = None

    def with_pose(self, pose: Placement) -> "CameraModel":
        return CameraModel(pose, self.intrinsics)

    def with_intrinsics(self, intrinsics: Intrinsics) -> "CameraModel":
        return CameraModel(self.pose, intrinsics)

    def deproject(self, u: float, v: float, depth_m: float, width: int, height: int) -> Vec3:
        """The robot-frame position of pixel (u, v), x right and y down,
        seen at `depth_m` along the optical axis in an image of `width` x
        `height`: the pixel through the intrinsics, scaled to that image
        size when the stream is not at the size the intrinsics were given
        for, the lens taken off, then the ray placed by the pose."""
        x, y, z = self._deprojected(u, v, depth_m, width, height)
        return (float(x), float(y), float(z))

    def deproject_points(self, us: np.ndarray, vs: np.ndarray, depths_m: np.ndarray, width: int, height: int) -> np.ndarray:
        """The robot-frame positions, one row of x, y, z each, of the pixels
        (`us`, `vs`) seen at `depths_m`, three arrays of one length, as
        `deproject` gives the position of one pixel, in one pass."""
        return np.stack(self._deprojected(us, vs, depths_m, width, height), axis=-1)

    def _deprojected(self, u, v, depth_m, width: int, height: int):
        """The path of `deproject`, on numbers or on numpy arrays of
        pixels, as x, y and z."""
        if self.intrinsics is None:
            raise ValueError("the camera's intrinsics are not known yet")
        if self.pose is None:
            raise ValueError("the camera's pose is not known yet")
        k = self.intrinsics.scaled_to(width, height)
        x, y = pixel_to_ray(u, v, k.fx, k.fy, k.cx, k.cy, k.distortion_model, k.distortion)
        camera = (x * depth_m, y * depth_m, depth_m)
        turned = self.pose.orientation.rotate(camera)
        return (
            self.pose.position[0] + turned[0],
            self.pose.position[1] + turned[1],
            self.pose.position[2] + turned[2],
        )

    def forward(self) -> Vec3:
        """The robot-frame direction the camera looks along."""
        if self.pose is None:
            raise ValueError("the camera's pose is not known yet")
        return self.pose.orientation.rotate((0.0, 0.0, 1.0))


def pixel_to_ray(
    u: float,
    v: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    distortion_model: str,
    distortion: Sequence[float],
) -> tuple[float, float]:
    """The ideal image point (x, y) at unit depth that pixel (u, v) shows,
    x right and y down as camera_geometry:v1 has them: the pixel through
    fx, fy, cx, cy, then the lens taken off under `distortion_model`."""
    xd, yd = (u - cx) / fx, (v - cy) / fy
    return undistort(distortion_model, distortion, xd, yd)


def undistort(model: str, coefficients: Sequence[float], xd: float, yd: float) -> tuple[float, float]:
    """The undistorted normalised point behind the distorted one (xd, yd)."""
    if model == NONE:
        if len(coefficients) != 0:
            raise ValueError(f"distortion model {model!r} carries no coefficients, got {len(coefficients)}")
        return xd, yd
    if model not in (PLUMB_BOB, INVERSE_PLUMB_BOB):
        raise ValueError(f"distortion model {model!r} is not one camera_geometry names: {DISTORTION_MODELS}")
    if len(coefficients) != 5:
        raise ValueError(f"distortion model {model!r} takes k1, k2, p1, p2, k3, got {len(coefficients)} coefficients")
    if any(not math.isfinite(c) for c in coefficients):
        raise ValueError(f"distortion coefficients must be finite, got {list(coefficients)}")
    if model == INVERSE_PLUMB_BOB:
        # The polynomial already runs from the distorted point to the
        # undistorted one: one application, nothing to invert.
        return _apply(coefficients, xd, yd)
    # "plumb_bob" runs the other way, so the undistorted point is solved
    # for from the distorted one. The solve runs in IEEE arithmetic: an
    # overflow is infinite and a step that is not a number is refused.
    with np.errstate(all="ignore"):
        x, y = _invert(np.asarray(coefficients, dtype=np.float64), np.asarray(xd, dtype=np.float64), np.asarray(yd, dtype=np.float64))
    return x[()], y[()]


def _invert(k: np.ndarray, xd: np.ndarray, yd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The point the polynomial `k` takes to each point (xd, yd): the
    radial part solved along the direction of (xd, yd), then Newton's
    method on the whole polynomial from there, each step halved until it
    brings the image of the point closer without leaving the first fold.
    For a point no point inside the first fold reaches, the search starts at
    the fold in that direction, and the point is where it stops."""
    distorted = np.hypot(xd, yd)
    at_origin = distorted == 0.0
    fold_radius = _fold_radius(k)
    scale = np.where(at_origin, 0.0, _radius_to(k, fold_radius, distorted) / distorted)
    x, y = np.where(at_origin, xd, xd * scale), np.where(at_origin, yd, yd * scale)
    miss_x, miss_y = _miss(k, x, y, xd, yd)
    searching = ~at_origin
    for _ in range(_NEWTON_STEPS):
        if not searching.any():
            break
        (a, b), (c, d) = _jacobian(k, x, y)
        det = a * d - b * c
        step_x, step_y = (d * miss_x - b * miss_y) / det, (a * miss_y - c * miss_x) / det
        miss = np.hypot(miss_x, miss_y)
        halving, moved = searching, np.zeros_like(searching)
        share = 1.0
        for _ in range(_STEP_HALVINGS):
            next_x, next_y = x - share * step_x, y - share * step_y
            halving = halving & ((next_x != x) | (next_y != y))
            next_miss_x, next_miss_y = _miss(k, next_x, next_y, xd, yd)
            # A step that is not a number fails this comparison too.
            closer = halving & (np.hypot(next_x, next_y) <= fold_radius) & (np.hypot(next_miss_x, next_miss_y) < miss)
            x, y = np.where(closer, next_x, x), np.where(closer, next_y, y)
            miss_x, miss_y = np.where(closer, next_miss_x, miss_x), np.where(closer, next_miss_y, miss_y)
            moved, halving = moved | closer, halving & ~closer
            if not halving.any():
                break
            share /= 2.0
        searching = moved
    return x, y


def _radius_to(k: np.ndarray, fold_radius: float, target: np.ndarray) -> np.ndarray:
    """The radius the radial part of `k` takes to each `target`, the first
    it reaches it at; `fold_radius` where it folds before reaching it. The
    radial part grows from 0 at radius 0 up to the fold, so each radius lies
    in a bracket that each step narrows: up to the fold, or for a radial
    part that grows at every radius, between the powers of 2 around the
    radius."""
    folded = np.zeros_like(target, dtype=bool)
    low = np.zeros_like(target)
    if math.isfinite(fold_radius):
        folded = _radial(k, fold_radius)[0] <= target
        high = np.full_like(target, fold_radius)
    else:
        high = np.ones_like(target)
        short = np.isfinite(high) & (_radial(k, high)[0] < target)
        while short.any():
            low, high = np.where(short, high, low), np.where(short, high * 2.0, high)
            short = np.isfinite(high) & (_radial(k, high)[0] < target)
    r = np.fmin(np.fmax(target, low), high)
    searching = ~folded
    for _ in range(_RADIUS_STEPS):
        if not searching.any():
            break
        value, slope = _radial(k, r)
        searching = searching & (value != target)
        below = value < target
        low, high = np.where(searching & below, r, low), np.where(searching & ~below, r, high)
        newton = r - (value - target) / slope
        searching = searching & (newton != r)
        bracketed = np.where((newton > low) & (newton < high), newton, low + (high - low) / 2.0)
        searching = searching & ~((bracketed <= low) | (bracketed >= high))
        r = np.where(searching, bracketed, r)
    return np.where(folded, fold_radius, r)


def _radial(k, r):
    """The radial part r (1 + k1 r^2 + k2 r^4 + k3 r^6) of `k` at radius
    `r`, and its slope there."""
    t = r * r
    return r * _radial_factor(k, t), _radial_slope(k, t)


def _fold_radius(k: np.ndarray) -> float:
    """The radius at which the radial part of `k` stops growing for the
    first time; infinite when it grows at every radius. Its slope, a cubic
    in the square of the radius, is 1 at 0 and runs one way between the
    turns of the cubic and past the bound on its roots, so the first place
    it reaches 0 lies in the first of those pieces whose far end has a
    slope of 0 or below, or one that is not a number."""
    k1, k2, _, _, k3 = k
    turns = _positive_roots(21.0 * k3, 10.0 * k2, 3.0 * k1)
    ends = [end for end in (*turns, _slope_root_bound(k)) if math.isfinite(end) and end > 0.0]
    start = 0.0
    for end in ends:
        # A slope that is not a number, where coefficients past a fifth of
        # the largest float overflow against each other, counts as no
        # growth.
        if not _radial_slope(k, end) > 0.0:
            return math.sqrt(_last_growing(k, start, end))
        start = end
    return math.inf


def _last_growing(k: np.ndarray, growing: float, folded: float) -> float:
    """The last square of a radius found between `growing` and `folded` at
    which the radial part of `k` still grows, by halving the interval until
    it closes."""
    while True:
        middle = growing + (folded - growing) / 2.0
        if middle <= growing or middle >= folded:
            return growing
        if _radial_slope(k, middle) > 0.0:
            growing = middle
        else:
            folded = middle


def _positive_roots(a: float, b: float, c: float) -> tuple[float, float]:
    """The positive roots of a t^2 + b t + c, smallest first, with not a
    number for each one it lacks. The larger root in size is q / a, with
    q = -(b + sign(b) sqrt(b^2 - 4ac)) / 2 adding two numbers of one sign,
    and the other is c / q, so a small root keeps its digits where b^2
    dwarfs 4ac."""
    if a == 0.0:
        roots = (math.nan, math.nan) if b == 0.0 else (-c / b, math.nan)
    else:
        q = -0.5 * (b + math.copysign(float(np.sqrt(b * b - 4.0 * a * c)), b))
        if q == 0.0:
            # b and c are 0: a double root at 0.
            roots = (0.0, 0.0)
        else:
            r1, r2 = q / a, c / q
            roots = (float(np.fmin(r1, r2)), float(np.fmax(r1, r2)))
    return tuple(root if root > 0.0 else math.nan for root in roots)


def _slope_root_bound(k: Sequence[float]) -> float:
    """A bound past every real root of the slope 1 + 3 k1 t + 5 k2 t^2 +
    7 k3 t^3 of `k`: Cauchy's, 1 + the largest of the lower coefficients
    over the highest one that is not 0, held to the largest float; 1 for the
    slope 1, which has no root."""
    k1, k2, _, _, k3 = k
    coefficients = (1.0, 3.0 * k1, 5.0 * k2, 7.0 * k3)
    degree = next((i for i in (3, 2, 1) if coefficients[i] != 0.0), 0)
    lead = abs(coefficients[degree])
    largest = np.fmax.reduce([0.0, *(abs(c) / lead for c in coefficients[:degree])])
    return float(np.fmin(1.0 + largest, sys.float_info.max))


def _miss(k: np.ndarray, x, y, xd, yd):
    """How far the polynomial `k` takes (x, y) from (xd, yd), across and
    down."""
    xa, ya = _apply(k, x, y)
    return xa - xd, ya - yd


def _jacobian(k: np.ndarray, x, y):
    """The derivatives of the polynomial `k` at (x, y): the rows are the
    distorted x and y, the columns the undistorted x and y."""
    k1, k2, p1, p2, k3 = k
    r2 = x * x + y * y
    radial = _radial_factor(k, r2)
    # Twice the derivative of the radial factor by r^2.
    growth = 2.0 * (k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2))
    cross = growth * x * y + 2.0 * (p1 * x + p2 * y)
    return (
        (radial + growth * x * x + 2.0 * p1 * y + 6.0 * p2 * x, cross),
        (cross, radial + growth * y * y + 6.0 * p1 * y + 2.0 * p2 * x),
    )


def _apply(coefficients: Sequence[float], x: float, y: float) -> tuple[float, float]:
    """The Brown-Conrady polynomial applied once to (x, y)."""
    radial, dx, dy = _terms(coefficients, x, y)
    return x * radial + dx, y * radial + dy


def _terms(coefficients: Sequence[float], x: float, y: float) -> tuple[float, float, float]:
    """The radial factor and the tangential shift of the polynomial at
    (x, y), with k1, k2, p1, p2, k3 as OpenCV orders them."""
    _, _, p1, p2, _ = coefficients
    r2 = x * x + y * y
    radial = _radial_factor(coefficients, r2)
    dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return radial, dx, dy


def _radial_factor(coefficients: Sequence[float], t):
    """The factor 1 + k1 t + k2 t^2 + k3 t^3 by which the polynomial scales
    a point whose radius squared is `t`."""
    k1, k2, _, _, k3 = coefficients
    return 1.0 + t * (k1 + t * (k2 + t * k3))


def _radial_slope(coefficients: Sequence[float], t):
    """The slope of the radial part of the polynomial at the radius whose
    square is `t`: 1 + 3 k1 t + 5 k2 t^2 + 7 k3 t^3."""
    k1, k2, _, _, k3 = coefficients
    return 1.0 + t * (3.0 * k1 + t * (5.0 * k2 + t * (7.0 * k3)))
