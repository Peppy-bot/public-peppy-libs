"""Table-top scene segmentation of one RGB-D frame.

`segment_tabletop(frame)` finds the support surface (the table) in the robot
frame and the object instances standing on it, measured from the depth picture
alone; colours come from the colour picture. Everything is in the robot frame
(`frame.robot_frame`, +Z up), in meters, unless a field says pixels.

What the measurements are:

- An instance is one connected group of depth pixels that stands at least
  `min_height_m` (default 8 mm) above the table. Objects that touch each other
  in the picture are separated only where the depth jumps between them (one
  in front of and apart from the other). Objects in physical contact (side by
  side, stacked, or lying in a bowl or tray) come out as ONE instance; its
  `color_fractions` then often shows two colours. Objects lower than
  `min_height_m` (a sheet of paper, a coin) are not found.
- The camera sees each object from one side. Sizes and centres come from the
  visible surface: the footprint is the rectangle around the visible points
  seen from above, which for round objects seen from above at an angle is a few
  millimetres short on the far side, and which includes handles. Heights are
  reliable when the top is visible.
- `top_z` is a robust maximum (95th percentile of the heights). For a bowl or a
  plate it is the rim height.
- Depth-only geometry: transparent or mirror-like surfaces that the depth
  camera does not measure are missing or wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from brainlib import geometry as geo
from brainlib.frame import Frame

__all__ = [
    "Plane",
    "Instance",
    "Scene",
    "Matching",
    "segment_tabletop",
    "fit_support_plane",
    "heights_above_plane",
    "object_points",
    "crop",
    "annotate",
    "match_instances",
    "color_name_of",
    "footprint_shape",
]


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass
class Plane:
    """The support plane in the robot frame: `normal . p + d = 0`, `normal` unit and pointing up.

    `height_z` is the plane's z (m) at the middle of its measured extent.
    `extent` is the minimum-area XY rectangle (`geometry.Extent2D`) around the
    depth pixels measured on the plane: the visible part of the table, which can
    be smaller than the table. `inlier_fraction` is the share of valid depth
    pixels on the plane. `tilt_deg` is the angle between `normal` and +Z.
    """

    normal: np.ndarray
    d: float
    height_z: float
    extent: geo.Extent2D
    inlier_fraction: float
    tilt_deg: float

    def height_of(self, points) -> np.ndarray:
        """Signed distance (m) above the plane of points (..., 3); positive above."""
        return np.asarray(points, dtype=np.float64) @ self.normal + self.d

    def z_at(self, x: float, y: float) -> float:
        """The plane's z (m) at robot-frame `(x, y)`."""
        n = self.normal
        return float(-(self.d + n[0] * x + n[1] * y) / n[2])

    def contains_xy(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        """Whether `(x, y)` lies inside the measured extent grown by `margin_m`."""
        e = self.extent
        c, s = math.cos(e.yaw), math.sin(e.yaw)
        dx, dy = x - e.center[0], y - e.center[1]
        a, b = dx * c + dy * s, -dx * s + dy * c
        return abs(a) <= e.size_major / 2 + margin_m and abs(b) <= e.size_minor / 2 + margin_m

    def to_dict(self) -> dict:
        return {
            "normal": [round(float(v), 5) for v in self.normal],
            "d": round(float(self.d), 5),
            "height_z": round(float(self.height_z), 4),
            "extent": {
                "center_xy": [round(float(v), 4) for v in self.extent.center],
                "size_major": round(self.extent.size_major, 3),
                "size_minor": round(self.extent.size_minor, 3),
                "yaw": round(self.extent.yaw, 4),
            },
            "inlier_fraction": round(self.inlier_fraction, 3),
            "tilt_deg": round(self.tilt_deg, 2),
        }


@dataclass
class Instance:
    """One object standing on the support plane, measured in one frame.

    Positions are robot-frame meters. `id` numbers the instances 1..n from the
    left of the picture to the right; ids are per frame (use `match_instances`
    to follow objects across frames).

    - `mask`: bool H x W at colour-picture resolution; `mask_depth`: bool h x w at depth resolution.
    - `bbox`: (u_min, v_min, u_max, v_max) colour pixels, inclusive.
    - `pixel_center`: (u, v) colour pixel well inside the mask (where the mark is drawn).
    - `points`: (N, 3) robot-frame points of the visible surface (a subsample of at most 2000).
    - `n_points`: number of depth pixels with depth in the instance (before subsampling).
    - `centroid`: mean of all visible surface points (biased towards the camera side).
    - `footprint_center`: (x, y, z) centre of the XY footprint rectangle, z on the plane.
    - `center`: footprint centre XY at mid height: the estimated centre of the object's bounding box.
    - `bottom_z`: the plane height under the footprint centre; `top_z`: 95th
      percentile of the surface heights (the rim of a bowl); `height_m` = top_z - bottom_z.
    - `size_major`, `size_minor`: footprint rectangle sides (m); `yaw`: heading of the
      major side in (-pi/2, pi/2] (meaningless when the footprint is near round).
    - `color_rgb`: mean colour of the mask pixels; `color_name`: the most common
      coarse colour of its pixels; `color_fractions`: share of each coarse colour (top 3).
    - `truncated`: the instance touches the picture border, pixels without
      depth, or a closer instance, so part of it may be unseen (`notes` says which).
    - `occluded_by`: ids of closer instances it touches in the picture.
    - `is_container_like`: hint only: the middle of the footprint is lower than
      the rim (bowl, plate, open box, mug seen from above).
    - `quality`: `valid_depth_fraction` (share of colour-mask pixels with
      depth), `min_height_m` (lowest visible point above the plane, the 0.5th
      percentile), `footprint_fill` (area of the convex outline seen from above
      / area of the footprint rectangle: about 0.79 for round, 1.0 for
      rectangular footprints).
    """

    id: int
    mask: np.ndarray
    mask_depth: np.ndarray
    bbox: tuple[int, int, int, int]
    pixel_center: tuple[int, int]
    points: np.ndarray
    n_points: int
    centroid: np.ndarray
    footprint_center: np.ndarray
    center: np.ndarray
    bottom_z: float
    top_z: float
    height_m: float
    size_major: float
    size_minor: float
    yaw: float
    color_rgb: tuple[int, int, int]
    color_name: str
    color_fractions: dict[str, float]
    truncated: bool
    occluded_by: list[int]
    is_container_like: bool
    quality: dict[str, float]
    notes: list[str] = field(default_factory=list)

    @property
    def extent(self) -> geo.Extent2D:
        return geo.Extent2D(self.footprint_center[:2].copy(), self.size_major, self.size_minor, self.yaw)

    @property
    def size(self) -> tuple[float, float, float]:
        """(size_major, size_minor, height_m) in meters."""
        return (self.size_major, self.size_minor, self.height_m)

    def to_dict(self) -> dict:
        """Plain-value summary (no masks or point arrays)."""
        r = lambda v, k=4: round(float(v), k)  # noqa: E731
        return {
            "id": self.id,
            "color": self.color_name,
            "color_rgb": list(self.color_rgb),
            "center": [r(v) for v in self.center],
            "footprint_center": [r(v) for v in self.footprint_center],
            "centroid": [r(v) for v in self.centroid],
            "size_major": r(self.size_major),
            "size_minor": r(self.size_minor),
            "height_m": r(self.height_m),
            "yaw": r(self.yaw),
            "bottom_z": r(self.bottom_z),
            "top_z": r(self.top_z),
            "bbox": list(self.bbox),
            "pixel_center": list(self.pixel_center),
            "n_points": self.n_points,
            "truncated": self.truncated,
            "occluded_by": list(self.occluded_by),
            "is_container_like": self.is_container_like,
            "quality": {k: r(v, 3) for k, v in self.quality.items()},
            "notes": list(self.notes),
        }


def footprint_shape(inst: "Instance") -> str:
    """Coarse footprint shape from above: "round", "square", "elongated" or "irregular".

    From the side ratio of the footprint rectangle and the share of it the
    convex outline fills (a disc fills pi/4 = 0.79, a rectangle 1.0).
    """
    ratio = inst.size_major / max(inst.size_minor, 1e-6)
    fill = inst.quality.get("footprint_fill", 1.0)
    if ratio < 1.15:
        if fill < 0.86:
            return "round"
        if fill > 0.92:
            return "square"
        return "irregular"
    return "elongated" if fill > 0.7 else "irregular"


def _yaw_text(inst: "Instance") -> str:
    shape = footprint_shape(inst)
    if shape == "round":
        return "round"
    deg = math.degrees(inst.yaw)
    if shape == "square":
        return f"{deg:.0f} (square: also {deg - 90 if deg > 0 else deg + 90:.0f})"
    return f"{deg:.0f}"


@dataclass
class Scene:
    """Result of `segment_tabletop`: the plane, the instances on it and what was set aside.

    `floating` holds groups of pixels above the plane that do not reach down to
    it (typically robot parts over the table; see `segment_tabletop` for the
    rule) or whose footprint centre lies outside the visible table; they have
    ids 101, 102, ... (left to right) and are not counted as objects.
    `timings_s` is the measured duration of each step.
    """

    camera: str
    frame_id: str
    robot_frame: str
    timestamp: str
    capture_index: int
    plane: Plane
    instances: list[Instance]
    floating: list[Instance]
    image_size: tuple[int, int]
    timings_s: dict[str, float] = field(default_factory=dict)

    def get(self, instance_id: int) -> Instance:
        """The instance (or floating group) with `instance_id`; KeyError if none."""
        for inst in self.instances + self.floating:
            if inst.id == instance_id:
                return inst
        raise KeyError(instance_id)

    def describe(self) -> str:
        """Text table of the instances for a language model: one line each, robot frame, meters."""
        lines = [
            f"camera {self.camera}, capture {self.capture_index} at {self.timestamp}; "
            f"table plane z={self.plane.height_z:.3f} m (tilt {self.plane.tilt_deg:.1f} deg); "
            f"{len(self.instances)} object(s) on it"
            + (f", {len(self.floating)} group(s) above it not touching it (robot parts or off-table)" if self.floating else ""),
            "id | colour | centre x,y,z (m) | size LxWxH (m) | yaw (deg) | notes",
        ]
        for inst in self.instances:
            notes = list(inst.notes)
            if inst.is_container_like:
                notes.append("container-like (middle lower than rim)")
            lines.append(
                f"{inst.id} | {inst.color_name} | "
                f"{inst.center[0]:.3f},{inst.center[1]:.3f},{inst.center[2]:.3f} | "
                f"{inst.size_major:.3f}x{inst.size_minor:.3f}x{inst.height_m:.3f} | "
                + _yaw_text(inst)
                + " | "
                + ("; ".join(notes) if notes else "-")
            )
        for inst in self.floating:
            lines.append(
                f"({inst.id}) | {inst.color_name} | {inst.centroid[0]:.3f},{inst.centroid[1]:.3f},{inst.centroid[2]:.3f} (centroid) | "
                f"- | - | not on the table: {'; '.join(inst.notes)}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "camera": self.camera,
            "frame_id": self.frame_id,
            "robot_frame": self.robot_frame,
            "timestamp": self.timestamp,
            "capture_index": self.capture_index,
            "plane": self.plane.to_dict(),
            "instances": [inst.to_dict() for inst in self.instances],
            "floating": [inst.to_dict() for inst in self.floating],
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fit_support_plane(
    frame: Frame,
    *,
    max_tilt_deg: float = 15.0,
    threshold_m: float = 0.006,
    sample: int = 6000,
    seed: int = 0,
    points: np.ndarray | None = None,
) -> Plane:
    """The support plane (table top) of an RGB-D frame, in the robot frame.

    Candidate planes are near-horizontal (normal within `max_tilt_deg` of +Z)
    and below the camera. Horizontal planes are found as peaks of the height
    histogram, each refined by RANSAC; the one with the most depth pixels wins,
    so the floor beside the table only wins when more floor than table is in
    view. Raises ValueError if no plane is found.
    """
    if points is None:
        points = geo.points_in_base(frame)
    flat = points.reshape(-1, 3)
    finite = np.all(np.isfinite(flat), axis=1)
    cam_z = float(np.asarray(frame.T_base_camera)[2, 3])
    z = flat[:, 2]
    usable = finite & (z < cam_z - 0.05)
    idx = np.flatnonzero(usable)
    if idx.size < 50:
        raise ValueError("too few depth points to find a support plane")
    rng = np.random.default_rng(seed)
    if idx.size > sample:
        idx = np.sort(rng.choice(idx, size=sample, replace=False))
    zs = flat[idx, 2]
    bins = np.arange(zs.min() - 0.01, zs.max() + 0.02, 0.01)
    hist, edges = np.histogram(zs, bins=bins)
    # Up to four separate height peaks, best first.
    order = np.argsort(hist)[::-1]
    peaks: list[float] = []
    for i in order:
        if hist[i] < max(30, 0.02 * idx.size) or len(peaks) >= 4:
            break
        zc = (edges[i] + edges[i + 1]) / 2
        if all(abs(zc - p) > 0.05 for p in peaks):
            peaks.append(zc)
    best = None
    for zc in peaks:
        near = np.abs(zs - zc) < 0.06
        if np.count_nonzero(near) < 30:
            continue
        fit = geo.fit_plane_ransac(
            flat[idx][near], threshold_m=threshold_m, iterations=150,
            max_tilt_rad=math.radians(max_tilt_deg), seed=seed,
        )
        if fit is None:
            continue
        n, d, _ = fit
        count = int(np.count_nonzero(np.abs(flat[idx] @ n + d) < threshold_m))
        if best is None or count > best[0]:
            best = (count, n, d)
    if best is None:
        raise ValueError("no near-horizontal support plane in view")
    _, n, d = best
    with np.errstate(invalid="ignore"):
        dist_all = flat @ n + d
    inliers = finite & (np.abs(dist_all) < threshold_m)
    inl_idx = np.flatnonzero(inliers)
    if inl_idx.size > 20000:
        inl_idx = inl_idx[:: inl_idx.size // 20000 + 1]
    # Refine on all inliers (deterministic).
    n, d = geo.fit_plane_svd(flat[inl_idx])
    extent = geo.oriented_extent_xy(flat[inl_idx])
    plane = Plane(
        normal=n,
        d=float(d),
        height_z=0.0,
        extent=extent,
        inlier_fraction=float(np.count_nonzero(inliers) / max(1, np.count_nonzero(finite))),
        tilt_deg=float(math.degrees(math.acos(min(1.0, abs(n[2]))))),
    )
    plane.height_z = plane.z_at(float(extent.center[0]), float(extent.center[1]))
    return plane


def heights_above_plane(frame: Frame, plane: Plane, points: np.ndarray | None = None) -> np.ndarray:
    """h x w float32 heights (m) above `plane` of every depth pixel; NaN without depth."""
    if points is None:
        points = geo.points_in_base(frame)
    with np.errstate(invalid="ignore"):
        return (points @ plane.normal + plane.d).astype(np.float32)


def _depth_index_maps(frame: Frame) -> tuple[np.ndarray, np.ndarray]:
    """For each colour row and column, the nearest depth-picture row and column."""
    c = frame.color_intrinsics
    h, w = frame.depth.shape
    ud, _ = geo.color_to_depth_pixel(frame, np.arange(c.width), np.full(c.width, c.cy))
    _, vd = geo.color_to_depth_pixel(frame, np.full(c.height, c.cx), np.arange(c.height))
    cols = np.clip(np.rint(ud).astype(np.int64), 0, w - 1)
    rows = np.clip(np.rint(vd).astype(np.int64), 0, h - 1)
    return rows, cols


def _mask_to_depth(frame: Frame, mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    h, w = frame.depth.shape
    if mask.shape == (h, w):
        return mask
    c = frame.color_intrinsics
    if mask.shape != (c.height, c.width):
        raise ValueError(f"mask shape {mask.shape} matches neither the colour {(c.height, c.width)} nor the depth {(h, w)} picture")
    # A depth pixel is in the mask when the colour pixel at its centre is.
    d = frame.depth_intrinsics
    us = (np.arange(w) - d.cx) / d.fx * c.fx + c.cx
    vs = (np.arange(h) - d.cy) / d.fy * c.fy + c.cy
    cu = np.clip(np.rint(us).astype(np.int64), 0, c.width - 1)
    cv_ = np.clip(np.rint(vs).astype(np.int64), 0, c.height - 1)
    return mask[cv_[:, None], cu[None, :]]


def object_points(frame: Frame, mask: np.ndarray) -> np.ndarray:
    """(N, 3) robot-frame points (m) of the valid depth pixels inside `mask`.

    `mask` is bool at colour or depth resolution. Pixels without depth are left out.
    """
    m = _mask_to_depth(frame, mask)
    pts = geo.points_in_base(frame)[m]
    return pts[np.all(np.isfinite(pts), axis=1)]


def crop(frame: Frame, bbox, margin: int | float = 16) -> np.ndarray:
    """Colour-picture crop (H' x W' x 3 uint8 RGB) around `bbox` = (u_min, v_min, u_max, v_max).

    `margin` is in pixels if >= 1, else a fraction of the box size; the crop is
    clipped to the picture.
    """
    u0, v0, u1, v1 = (int(round(float(b))) for b in bbox)
    if margin < 1:
        mu, mv = int(round((u1 - u0) * margin)), int(round((v1 - v0) * margin))
    else:
        mu = mv = int(margin)
    H, W = frame.rgb.shape[:2]
    a0, b0 = max(0, u0 - mu), max(0, v0 - mv)
    a1, b1 = min(W, u1 + mu + 1), min(H, v1 + mv + 1)
    return frame.rgb[b0:b1, a0:a1].copy()


# Coarse colour names from HSV (OpenCV ranges: H 0..179, S and V 0..255).
COLOR_NAMES = ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "white", "grey", "black")


def _pixel_color_names(rgb_pixels: np.ndarray) -> np.ndarray:
    """Index into COLOR_NAMES of each (N, 3) uint8 RGB pixel."""
    hsv = cv2.cvtColor(rgb_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.int32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    out = np.empty(h.shape, dtype=np.int64)
    # Chromatic hues.
    hue = np.select(
        [h < 8, h < 20, h < 34, h < 85, h < 130, h < 150, h < 170],
        [0, 1, 2, 3, 4, 5, 6],
        default=0,
    )
    out[:] = hue
    # Dull orange or yellow, or dark orange, reads as brown (cardboard, wood).
    brownish = (s >= 50) & (((hue == 1) & ((v < 150) | (s < 130))) | ((hue == 2) & (s < 110)))
    out[brownish] = 7
    # Pink: light, weakly saturated red/magenta.
    pinkish = ((hue == 0) | (hue == 6)) & (s < 140) & (v > 170)
    out[pinkish] = 6
    achromatic = s < 50
    out[achromatic & (v >= 190)] = 8
    out[achromatic & (v < 190)] = 9
    out[v < 45] = 10
    return out


def color_name_of(rgb_pixels: np.ndarray) -> tuple[str, dict[str, float]]:
    """Coarse colour name of (N, 3) uint8 RGB pixels (the most common pixel colour) and the top-3 shares."""
    px = np.asarray(rgb_pixels, dtype=np.uint8).reshape(-1, 3)
    if px.shape[0] == 0:
        return "unknown", {}
    counts = np.bincount(_pixel_color_names(px), minlength=len(COLOR_NAMES)).astype(np.float64)
    shares = counts / counts.sum()
    top = np.argsort(shares)[::-1][:3]
    fractions = {COLOR_NAMES[i]: round(float(shares[i]), 3) for i in top if shares[i] > 0}
    return COLOR_NAMES[int(top[0])], fractions


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

_SHIFTS4 = ((0, 1), (0, -1), (1, 0), (-1, 0))
_SHIFTS8 = _SHIFTS4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def _shifted(a: np.ndarray, dr: int, dc: int, fill) -> np.ndarray:
    """`out[r, c] = a[r + dr, c + dc]`, `fill` outside."""
    out = np.full_like(a, fill)
    h, w = a.shape[:2]
    rs_dst = slice(max(0, -dr), h - max(0, dr))
    cs_dst = slice(max(0, -dc), w - max(0, dc))
    rs_src = slice(max(0, dr), h - max(0, -dr))
    cs_src = slice(max(0, dc), w - max(0, -dc))
    out[rs_dst, cs_dst] = a[rs_src, cs_src]
    return out


def _split_by_depth_jumps(mask: np.ndarray, depth: np.ndarray, jump_m: float, jump_rel: float) -> np.ndarray:
    """Label image (int32, 0 = none) of `mask` with 4-neighbour links cut where depth jumps.

    Of two 4-neighbours whose depths differ by more than `jump_m + jump_rel * z`,
    the farther one is taken out before labelling and then given to the label of
    its nearest-depth labelled neighbour.
    """
    z = np.where(mask, depth, np.nan)
    farther = np.zeros(mask.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        for dr, dc in _SHIFTS4:
            zn = _shifted(z, dr, dc, np.nan)
            farther |= (z - zn) > (jump_m + jump_rel * zn)
    core = mask & ~farther
    _, labels = cv2.connectedComponents(core.astype(np.uint8), connectivity=4)
    labels = labels.astype(np.int32)
    pending = mask & (labels == 0)
    for _ in range(8):
        if not pending.any():
            break
        best_label = np.zeros(mask.shape, dtype=np.int32)
        best_diff = np.full(mask.shape, np.inf, dtype=np.float32)
        for dr, dc in _SHIFTS8:
            ln = _shifted(labels, dr, dc, 0)
            zn = _shifted(z, dr, dc, np.nan)
            with np.errstate(invalid="ignore"):
                diff = np.abs(z - zn).astype(np.float32)
            better = pending & (ln > 0) & (diff < best_diff)
            best_label[better] = ln[better]
            best_diff[better] = diff[better]
        got = pending & (best_label > 0)
        labels[got] = best_label[got]
        pending &= ~got
    return labels


def _polygon_area(poly: np.ndarray) -> float:
    if poly.shape[0] < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _container_like(points: np.ndarray, heights: np.ndarray, extent: geo.Extent2D, top_h: float) -> bool:
    """Whether the middle of the footprint is clearly lower than the rim, or empty."""
    if top_h < 0.015 or extent.size_minor < 0.04:
        return False
    c, s = math.cos(extent.yaw), math.sin(extent.yaw)
    dx = points[:, 0] - extent.center[0]
    dy = points[:, 1] - extent.center[1]
    a = (dx * c + dy * s) / max(extent.size_major / 2, 1e-6)
    b = (-dx * s + dy * c) / max(extent.size_minor / 2, 1e-6)
    inner = (a * a + b * b) < 0.25 * 0.25
    if np.count_nonzero(inner) < 10:
        # Nothing above `min_height_m` in the middle: an inside floor near the table.
        return True
    return float(np.median(heights[inner])) < top_h - max(0.008, 0.3 * top_h)


@dataclass
class _Piece:
    label: int
    slc: tuple[slice, slice]
    mask: np.ndarray  # bool, inside slc (depth resolution)
    points: np.ndarray  # (n, 3) robot frame, all valid pixels
    heights: np.ndarray  # (n,)
    hull: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.points.shape[0])

    def top(self) -> float:
        return float(np.percentile(self.heights, 95)) if self.n else 0.0

    def get_hull(self) -> np.ndarray:
        if self.hull is None:
            self.hull = geo.convex_hull_xy(self.points[:: max(1, self.n // 3000)])
        return self.hull


def _adjacent_pairs(labels: np.ndarray) -> set[tuple[int, int]]:
    """Pairs (a < b) of labels that are 8-neighbours somewhere in the picture."""
    pairs: set[tuple[int, int]] = set()
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        other = _shifted(labels, dr, dc, 0)
        touch = (labels > 0) & (other > 0) & (labels != other)
        if touch.any():
            a, b = labels[touch], other[touch]
            for x, y in set(zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist())):
                pairs.add((x, y))
    return pairs


def _merge_self_occlusions(pieces: dict[int, _Piece], labels: np.ndarray, hull_margin_m: float, inside_fraction: float) -> dict[int, int]:
    """Map label -> representative label after merging pieces of one object cut by a self-occlusion.

    A depth jump also appears inside one object (the near rim of a mug or bowl
    in front of its own inside, a grazing side wall). Piece B joins an
    adjacent piece A when at least `inside_fraction` of B's points lie within
    A's XY convex hull grown by `hull_margin_m` and B's top is not more than
    1 cm above A's. A separate object in front of another has its own
    footprint and is not merged back. Objects in contact with each other are
    usually not cut apart in the first place (no depth jump where they touch).
    """
    parent = {lab: lab for lab in pieces}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = sorted(p for p in _adjacent_pairs(labels) if p[0] in pieces and p[1] in pieces)
    tops = {lab: pc.top() for lab, pc in pieces.items()}
    changed = True
    while changed:
        changed = False
        for a, b in pairs:
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            for big, small in ((a, b), (b, a)):
                pb, ps = pieces[big], pieces[small]
                if ps.n == 0 or pb.n < 3:
                    continue
                if tops[small] > tops[big] + 0.01:
                    continue
                sub = ps.points[:: max(1, ps.n // 1500)]
                frac = float(np.mean(geo.inside_convex_xy(pb.get_hull(), sub, hull_margin_m)))
                if frac >= inside_fraction:
                    parent[find(small)] = find(big)
                    changed = True
                    break
    return {lab: find(lab) for lab in pieces}


def segment_tabletop(
    frame: Frame,
    *,
    min_height_m: float = 0.008,
    max_height_m: float = 0.6,
    touch_tolerance_m: float = 0.03,
    min_pixels: int = 40,
    min_area_m2: float = 1e-4,
    jump_m: float = 0.012,
    jump_rel: float = 0.01,
    hull_margin_m: float = 0.01,
    table_margin_m: float = 0.02,
    max_points: int = 2000,
    plane: Plane | None = None,
    seed: int = 0,
) -> Scene:
    """Support plane and object instances of an RGB-D frame (robot frame, meters).

    Steps:

    1. The support plane (`fit_support_plane`, unless `plane` is given) and every
       depth pixel's height above it.
    2. Pixels between `min_height_m` and `max_height_m` above the plane, cleaned
       by a 3 x 3 morphological opening.
    3. Groups of 4-connected pixels, cut where the depth jumps by more than
       `jump_m + jump_rel * depth` between neighbours (an object in front of
       another). Pieces of one object cut by its own rim or side wall are joined
       again: a piece whose points lie (80 %) inside the XY outline of a
       neighbouring piece grown by `hull_margin_m`, and whose top is not above
       that piece's top, belongs to it.
    4. Groups with fewer than `min_pixels` depth pixels or a footprint under
       `min_area_m2` are dropped.
    5. A group goes to `Scene.floating` instead of `Scene.instances` when its
       lowest visible point is more than `touch_tolerance_m` + 0.35 x its
       footprint width (at most 0.08 m in all) above the plane (robot parts
       over the table; the allowance covers round objects, whose underside is
       out of view), or when its footprint centre lies outside the visible
       table grown by `table_margin_m`.

    Measurements use all depth pixels of the group; `Instance.points` keeps a
    subsample of at most `max_points` (deterministic for a fixed `seed`).
    Raises ValueError for a frame without depth or without a near-horizontal
    plane in view. Typical time: well under 0.5 s for a 640 x 360 depth picture
    (`Scene.timings_s` has the measured split).
    """
    import time

    t0 = time.perf_counter()
    if frame.depth is None or frame.depth_intrinsics is None:
        raise ValueError(f"camera {frame.camera!r} has no depth: segment_tabletop needs an RGB-D frame")
    pts = geo.points_in_base(frame)
    t_pts = time.perf_counter()
    if plane is None:
        plane = fit_support_plane(frame, points=pts, seed=seed)
    t_plane = time.perf_counter()
    heights = heights_above_plane(frame, plane, pts)
    depth = np.where(np.isfinite(frame.depth) & (frame.depth > 0), frame.depth, np.nan).astype(np.float32)
    valid = np.isfinite(heights)
    with np.errstate(invalid="ignore"):
        above = valid & (heights > min_height_m) & (heights < max_height_m)
    kernel = np.ones((3, 3), np.uint8)
    above = cv2.morphologyEx(above.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
    labels = _split_by_depth_jumps(above, depth, jump_m, jump_rel)
    t_label = time.perf_counter()

    # Pieces and their merge into objects.
    from scipy import ndimage

    pieces: dict[int, _Piece] = {}
    for lab, slc in enumerate(ndimage.find_objects(labels), start=1):
        if slc is None:
            continue
        m = labels[slc] == lab
        p = pts[slc][m]
        hts = heights[slc][m].astype(np.float64)
        ok = np.isfinite(hts)
        pieces[lab] = _Piece(lab, slc, m, p[ok], hts[ok])
    rep = _merge_self_occlusions(pieces, labels, hull_margin_m, 0.8)
    if any(lab != r for lab, r in rep.items()):
        lut = np.arange(labels.max() + 1, dtype=np.int32)
        for lab, r in rep.items():
            lut[lab] = r
        labels = lut[labels]
        merged: dict[int, list[_Piece]] = {}
        for lab, r in rep.items():
            merged.setdefault(r, []).append(pieces[lab])
        groups = {}
        for r, members in merged.items():
            r0 = min(pc.slc[0].start for pc in members)
            r1 = max(pc.slc[0].stop for pc in members)
            c0 = min(pc.slc[1].start for pc in members)
            c1 = max(pc.slc[1].stop for pc in members)
            slc = (slice(r0, r1), slice(c0, c1))
            groups[r] = _Piece(
                r, slc, labels[slc] == r,
                np.concatenate([pc.points for pc in members]),
                np.concatenate([pc.heights for pc in members]),
            )
        pieces = groups
    t_merge = time.perf_counter()

    h, w = depth.shape
    rows_map, cols_map = _depth_index_maps(frame)
    H, W = frame.rgb.shape[:2]
    rng = np.random.default_rng(seed)
    invalid = ~valid

    # Mean depth per final label, to tell which neighbour is closer.
    n_labels = int(labels.max())
    counts = np.bincount(labels.ravel(), minlength=n_labels + 1)
    sums = np.bincount(labels.ravel(), weights=np.nan_to_num(depth).ravel(), minlength=n_labels + 1)
    mean_depth = sums / np.maximum(counts, 1)

    built = []
    for lab in sorted(pieces):
        pc = pieces[lab]
        if pc.n < min_pixels:
            continue
        if pc.n > max_points:
            pick = np.sort(rng.choice(pc.n, size=max_points, replace=False))
            p_sub = pc.points[pick]
            h_sub = pc.heights[pick]
        else:
            p_sub, h_sub = pc.points, pc.heights
        hull = geo.convex_hull_xy(pc.points[:: max(1, pc.n // 6000)])
        extent = geo.oriented_extent_xy(hull)
        if extent.size_major * extent.size_minor < min_area_m2:
            continue
        k = max(0, pc.n // 200)
        bottom_h = float(np.partition(pc.heights, k)[k])
        top_h = float(np.percentile(pc.heights, 95))
        fx, fy = float(extent.center[0]), float(extent.center[1])
        bottom_z = plane.z_at(fx, fy)

        # Depth-resolution neighbourhood of the piece (one-pixel border).
        rs, cs = pc.slc
        R0, R1 = max(0, rs.start - 1), min(h, rs.stop + 1)
        C0, C1 = max(0, cs.start - 1), min(w, cs.stop + 1)
        m_big = labels[R0:R1, C0:C1] == lab
        ring = cv2.dilate(m_big.astype(np.uint8), kernel).astype(bool) & ~m_big
        border = rs.start == 0 or cs.start == 0 or rs.stop == h or cs.stop == w
        gaps = int(np.count_nonzero(ring & invalid[R0:R1, C0:C1])) > 2
        neighbour_labels = np.unique(labels[R0:R1, C0:C1][ring])
        closer = [int(nl) for nl in neighbour_labels if nl > 0 and nl != lab and mean_depth[nl] < mean_depth[lab]]

        # Colour-resolution mask, computed inside the piece's colour box.
        u_lo = int(np.searchsorted(cols_map, cs.start, side="left"))
        u_hi = int(np.searchsorted(cols_map, cs.stop - 1, side="right"))
        v_lo = int(np.searchsorted(rows_map, rs.start, side="left"))
        v_hi = int(np.searchsorted(rows_map, rs.stop - 1, side="right"))
        sub = labels[rows_map[v_lo:v_hi, None], cols_map[None, u_lo:u_hi]] == lab
        mask_c = np.zeros((H, W), dtype=bool)
        mask_c[v_lo:v_hi, u_lo:u_hi] = sub
        ys, xs = np.nonzero(sub)
        rgb_box = frame.rgb[v_lo:v_hi, u_lo:u_hi]
        pixels = rgb_box[sub]
        if pixels.shape[0] > 200:
            inner = cv2.erode(sub.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            if np.count_nonzero(inner) > 50:
                pixels = rgb_box[inner]
        cname, cfrac = color_name_of(pixels)
        mean_rgb = tuple(int(round(float(v))) for v in pixels.reshape(-1, 3).mean(axis=0))
        dist = cv2.distanceTransform(np.pad(sub.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        pv, pu = np.unravel_index(int(np.argmax(dist)), dist.shape)
        valid_c = valid[rows_map[v_lo:v_hi, None], cols_map[None, u_lo:u_hi]]

        notes: list[str] = []
        if border:
            notes.append("touches the picture border")
        if gaps:
            notes.append("next to pixels without depth")
        mask_d = np.zeros((h, w), dtype=bool)
        mask_d[rs, cs] = pc.mask
        inst = Instance(
            id=0,
            mask=mask_c,
            mask_depth=mask_d,
            bbox=(int(u_lo + xs.min()), int(v_lo + ys.min()), int(u_lo + xs.max()), int(v_lo + ys.max())),
            pixel_center=(int(u_lo + pu), int(v_lo + pv)),
            points=p_sub,
            n_points=pc.n,
            centroid=pc.points.mean(axis=0),
            footprint_center=np.array([fx, fy, bottom_z]),
            center=np.array([fx, fy, bottom_z + top_h / 2]),
            bottom_z=bottom_z,
            top_z=bottom_z + top_h,
            height_m=top_h,
            size_major=extent.size_major,
            size_minor=extent.size_minor,
            yaw=extent.yaw,
            color_rgb=mean_rgb,
            color_name=cname,
            color_fractions=cfrac,
            truncated=False,
            occluded_by=[],
            is_container_like=_container_like(p_sub, h_sub, extent, top_h),
            quality={
                "valid_depth_fraction": float(np.count_nonzero(valid_c & sub) / max(1, np.count_nonzero(sub))),
                "min_height_m": bottom_h,
                "footprint_fill": _polygon_area(hull) / max(extent.size_major * extent.size_minor, 1e-12),
            },
            notes=notes,
        )
        allowance = min(0.08, touch_tolerance_m + 0.35 * extent.size_minor)
        floating = bottom_h > allowance
        off_table = not plane.contains_xy(fx, fy, table_margin_m)
        if floating:
            inst.notes.append(f"lowest visible point {bottom_h:.3f} m above the table")
        if off_table:
            inst.notes.append("footprint centre outside the visible table")
        built.append((lab, inst, floating or off_table, border or gaps, closer))

    on_table = sorted([b for b in built if not b[2]], key=lambda b: b[1].pixel_center[0])
    off = sorted([b for b in built if b[2]], key=lambda b: b[1].pixel_center[0])
    id_of = {}
    for i, b in enumerate(on_table, start=1):
        id_of[b[0]] = i
    for i, b in enumerate(off, start=101):
        id_of[b[0]] = i
    for lab, inst, _, cut, closer in built:
        inst.id = id_of[lab]
        inst.occluded_by = sorted(id_of[c] for c in closer if c in id_of)
        if inst.occluded_by:
            inst.notes.append("partly hidden behind " + ", ".join(f"#{c}" for c in inst.occluded_by))
        inst.truncated = bool(cut or inst.occluded_by)
    t_end = time.perf_counter()
    return Scene(
        camera=frame.camera,
        frame_id=frame.frame_id,
        robot_frame=frame.robot_frame,
        timestamp=frame.timestamp,
        capture_index=frame.capture_index,
        plane=plane,
        instances=[b[1] for b in on_table],
        floating=[b[1] for b in off],
        image_size=(W, H),
        timings_s={
            "points": t_pts - t0,
            "plane": t_plane - t_pts,
            "label": t_label - t_plane,
            "merge": t_merge - t_label,
            "measure": t_end - t_merge,
            "total": t_end - t0,
        },
    )



# ---------------------------------------------------------------------------
# Set-of-Mark annotation
# ---------------------------------------------------------------------------

_MARK_COLORS = (
    (255, 220, 0), (0, 200, 255), (255, 80, 200), (60, 255, 60), (255, 140, 0),
    (170, 120, 255), (0, 255, 200), (255, 255, 255), (255, 60, 60), (120, 200, 0),
)


def annotate(frame: Frame, scene: Scene, *, show_floating: bool = False) -> np.ndarray:
    """Colour picture (H x W x 3 uint8 RGB) with each instance's outline and its id number.

    Each instance gets a coloured outline and a numbered label box placed at its
    `pixel_center` (Set-of-Mark), so a model can refer to objects by id. With
    `show_floating`, the floating groups are outlined in grey with their ids.
    """
    img = np.ascontiguousarray(frame.rgb.copy())
    H, W = img.shape[:2]
    scale = max(0.8, min(W, H) / 720 * 1.2)
    thick = max(2, int(round(scale * 2)))
    items = [(inst, _MARK_COLORS[(inst.id - 1) % len(_MARK_COLORS)]) for inst in scene.instances]
    if show_floating:
        items += [(inst, (160, 160, 160)) for inst in scene.floating]
    for inst, color in items:
        contours, _ = cv2.findContours(inst.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 0, 0), thick + 2)
        cv2.drawContours(img, contours, -1, color, thick)
    for inst, color in items:
        text = str(inst.id)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        u, v = inst.pixel_center
        pad = int(round(6 * scale))
        x0 = int(np.clip(u - tw // 2 - pad, 0, W - tw - 2 * pad - 1))
        y0 = int(np.clip(v - th // 2 - pad, 0, H - th - 2 * pad - base - 1))
        x1, y1 = x0 + tw + 2 * pad, y0 + th + 2 * pad + base
        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), 2)
        cv2.putText(img, text, (x0 + pad, y1 - pad - base // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# Tracking across frames
# ---------------------------------------------------------------------------


@dataclass
class Matching:
    """Result of `match_instances`.

    `pairs`: (id in scene a, id in scene b, XY distance between footprint centres in m).
    `unmatched_a` / `unmatched_b`: ids without a partner (gone, moved further
    than the gate, newly seen or newly split/merged).
    """

    pairs: list[tuple[int, int, float]]
    unmatched_a: list[int]
    unmatched_b: list[int]

    def b_for(self, id_a: int) -> int | None:
        """The id in scene b matched to `id_a` of scene a, or None."""
        return next((b for a, b, _ in self.pairs if a == id_a), None)

    def a_for(self, id_b: int) -> int | None:
        """The id in scene a matched to `id_b` of scene b, or None."""
        return next((a for a, b, _ in self.pairs if b == id_b), None)


def match_instances(
    scene_a: Scene,
    scene_b: Scene,
    *,
    max_distance_m: float = 0.06,
    size_weight: float = 1.0,
    color_penalty: float = 0.5,
) -> Matching:
    """One-to-one matching of the instances of two scenes (same robot frame).

    Cost of a pair = XY distance of footprint centres / `max_distance_m`
    + `size_weight` * relative difference of (size_major, size_minor, height)
    + `color_penalty` if the colour names differ. Pairs farther apart than
    `max_distance_m` are never matched. Solved optimally (Hungarian method).
    An object that moved more than `max_distance_m` between the frames shows
    up as unmatched in both scenes.
    """
    from scipy.optimize import linear_sum_assignment

    A, B = scene_a.instances, scene_b.instances
    if not A or not B:
        return Matching([], [i.id for i in A], [i.id for i in B])
    big = 1e6
    cost = np.full((len(A), len(B)), big)
    dist = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        sa = np.array(a.size)
        for j, b in enumerate(B):
            dxy = float(np.linalg.norm(a.footprint_center[:2] - b.footprint_center[:2]))
            dist[i, j] = dxy
            if dxy > max_distance_m:
                continue
            sb = np.array(b.size)
            rel = float(np.mean(np.abs(sa - sb) / np.maximum(np.maximum(sa, sb), 0.01)))
            cost[i, j] = dxy / max_distance_m + size_weight * rel + (color_penalty if a.color_name != b.color_name else 0.0)
    rows, cols = linear_sum_assignment(cost)
    pairs = [(A[r].id, B[c].id, round(float(dist[r, c]), 4)) for r, c in zip(rows, cols) if cost[r, c] < big]
    ma = {p[0] for p in pairs}
    mb = {p[1] for p in pairs}
    return Matching(
        pairs=sorted(pairs),
        unmatched_a=[i.id for i in A if i.id not in ma],
        unmatched_b=[i.id for i in B if i.id not in mb],
    )
