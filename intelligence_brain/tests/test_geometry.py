"""Unit tests of brainlib.geometry, plus checks against the recorded fixtures."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from brainlib import geometry as geo
from brainlib.frame import Intrinsics
from fixtures.load import load_frame, load_meta

RNG = np.random.default_rng(1234)


def random_quaternions(n: int) -> np.ndarray:
    q = RNG.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Quaternions
# ---------------------------------------------------------------------------


def test_quaternion_matrix_roundtrip():
    for q in random_quaternions(200):
        R = geo.quat_to_matrix(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)
        q2 = geo.quat_from_matrix(R)
        assert geo.quat_angle(q, q2) < 1e-7
        assert q2[3] >= 0


def test_quaternion_multiply_matches_matrix_product():
    for q1, q2 in zip(random_quaternions(100), random_quaternions(100)):
        lhs = geo.quat_to_matrix(geo.quat_multiply(q1, q2))
        rhs = geo.quat_to_matrix(q1) @ geo.quat_to_matrix(q2)
        assert np.allclose(lhs, rhs, atol=1e-12)
        ident = geo.quat_multiply(q1, geo.quat_conjugate(q1))
        assert np.allclose(geo.quat_normalize(ident), [0, 0, 0, 1], atol=1e-12)


def test_known_rotations():
    # [0, 1, 0, 0]: half turn about Y maps +Z to -Z and keeps +Y.
    R = geo.quat_to_matrix([0, 1, 0, 0])
    assert np.allclose(R @ [0, 0, 1], [0, 0, -1])
    assert np.allclose(R @ [0, 1, 0], [0, 1, 0])
    q = geo.quat_from_yaw(math.pi / 2)
    assert np.allclose(geo.quat_rotate(q, [1, 0, 0]), [0, 1, 0], atol=1e-12)
    assert math.isclose(geo.yaw_of_quat(q), math.pi / 2)
    assert np.allclose(geo.quat_from_axis_angle([0, 0, 2], 0.7), geo.quat_from_yaw(0.7))


def test_euler_roundtrip_and_convention():
    for _ in range(200):
        roll, yaw = RNG.uniform(-math.pi, math.pi, size=2)
        pitch = RNG.uniform(-1.5, 1.5)
        q = geo.quat_from_euler(roll, pitch, yaw)
        expected = (
            geo.quat_to_matrix(geo.quat_from_axis_angle([0, 0, 1], yaw))
            @ geo.quat_to_matrix(geo.quat_from_axis_angle([0, 1, 0], pitch))
            @ geo.quat_to_matrix(geo.quat_from_axis_angle([1, 0, 0], roll))
        )
        assert np.allclose(geo.quat_to_matrix(q), expected, atol=1e-12)
        r2, p2, y2 = geo.quat_to_euler(q)
        assert geo.quat_angle(q, geo.quat_from_euler(r2, p2, y2)) < 1e-7


def test_wrap_angle():
    assert math.isclose(geo.wrap_angle(3 * math.pi), math.pi)
    assert math.isclose(geo.wrap_angle(-math.pi), math.pi)
    assert math.isclose(geo.wrap_angle(0.5), 0.5)
    assert math.isclose(geo.wrap_angle(-7.0), -7.0 + 2 * math.pi)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


def test_transform_identities():
    for q in random_quaternions(50):
        t = RNG.uniform(-1, 1, size=3)
        T = geo.make_transform(t, q)
        assert np.allclose(T @ geo.invert_transform(T), np.eye(4), atol=1e-12)
        pts = RNG.uniform(-2, 2, size=(10, 3))
        back = geo.transform_points(geo.invert_transform(T), geo.transform_points(T, pts))
        assert np.allclose(back, pts, atol=1e-12)
        pos, quat = geo.transform_to_pose(T)
        assert np.allclose(pos, t) and geo.quat_angle(quat, q) < 1e-7
    grid = RNG.uniform(size=(4, 5, 3))
    assert geo.transform_points(np.eye(4), grid).shape == (4, 5, 3)


def test_make_transform_matches_fixture_convention():
    # meta chest_T_base: p_base = R(orientation) p_cam + position.
    meta = load_meta("a")["chest_T_base"]
    T = geo.make_transform(meta["position"], meta["orientation"])
    assert np.allclose(geo.transform_points(T, [0, 0, 0]), meta["position"])
    # The chest camera looks forward and down: its +Z has +x and -z components in the base.
    z_axis = T[:3, 2]
    assert z_axis[0] > 0.3 and z_axis[2] < -0.5
    # Picture right (+X optical) is base -Y.
    assert np.allclose(T[:3, 0], [0, -1, 0], atol=1e-6)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

INTR = Intrinsics(width=640, height=360, fx=369.05, fy=369.05, cx=319.5, cy=179.5)


def test_project_deproject_roundtrip():
    T = geo.make_transform([0.08, 0.03, 0.79], geo.quat_normalize(RNG.normal(size=4)))
    u = RNG.uniform(0, 639, size=500)
    v = RNG.uniform(0, 359, size=500)
    z = RNG.uniform(0.2, 3.0, size=500)
    p_cam = geo.deproject(INTR, u, v, z)
    p_base = geo.transform_points(T, p_cam)
    uv, depth, visible = geo.project(INTR, T, p_base)
    assert visible.all()
    assert np.allclose(uv[:, 0], u, atol=1e-9) and np.allclose(uv[:, 1], v, atol=1e-9)
    assert np.allclose(depth, z, atol=1e-12)
    # Behind the camera and outside the picture are not visible.
    behind = geo.transform_points(T, [[0.0, 0.0, -1.0]])
    outside = geo.transform_points(T, geo.deproject(INTR, 2000.0, 10.0, 1.0)[None])
    assert not geo.project(INTR, T, behind)[2][0]
    assert not geo.project(INTR, T, outside)[2][0]


def test_deproject_depth_image_and_points_in_base():
    frame = load_frame("a")
    cam = geo.deproject_depth_image(frame)
    assert cam.shape == frame.depth.shape + (3,)
    assert np.allclose(cam[..., 2], frame.depth, equal_nan=True)
    r, c = 200, 300
    uv, depth, vis = geo.project(frame.depth_intrinsics, frame.T_base_camera, geo.points_in_base(frame)[r, c])
    assert vis[0] and np.allclose(uv[0], [c, r], atol=1e-6)
    assert math.isclose(float(depth[0]), float(frame.depth[r, c]), rel_tol=1e-6)


def test_deproject_marks_missing_depth_nan():
    frame = load_frame("a")
    depth = frame.depth.copy()
    depth[10:20, 10:20] = np.nan
    depth[30, 30] = 0.0
    f2 = dataclasses.replace(frame, depth=depth)
    pts = geo.points_in_base(f2)
    assert np.isnan(pts[15, 15]).all() and np.isnan(pts[30, 30]).all()
    assert np.isfinite(pts[100, 100]).all()


def test_pixel_to_base_uses_measured_depth_only():
    frame = load_frame("a")
    # Colour pixel (2u+0.5, 2v+0.5) is the ray of depth pixel (u, v) for half-resolution aligned depth.
    u_d, v_d = 300, 200
    u_c, v_c = 2 * u_d + 0.5, 2 * v_d + 0.5
    p = geo.pixel_to_base(frame, u_c, v_c, window=1)
    assert np.allclose(p, geo.points_in_base(frame)[v_d, u_d], atol=1e-9)
    # Window median on a flat table patch agrees with the single pixel within 2 mm.
    p5 = geo.pixel_to_base(frame, u_c, v_c, window=5)
    assert np.linalg.norm(p5 - p) < 0.002
    # No depth at all around the pixel: None, never a guess.
    depth = frame.depth.copy()
    depth[v_d - 5 : v_d + 6, u_d - 5 : u_d + 6] = np.nan
    f2 = dataclasses.replace(frame, depth=depth)
    assert geo.pixel_to_base(f2, u_c, v_c) is None
    assert geo.pixel_to_base(frame, -5.0, 10.0) is None
    assert geo.pixel_to_base(load_frame("a", "wrist_left"), 100.0, 100.0) is None


# ---------------------------------------------------------------------------
# Ray / plane
# ---------------------------------------------------------------------------


def test_ray_plane_intersection_inverts_projection():
    frame = load_frame("a", "wrist_left")
    T = frame.T_base_camera
    table_z = 0.33
    point = np.array([0.6, 0.2, table_z])
    uv, _, vis = geo.project(frame.color_intrinsics, T, point)
    assert vis[0]
    hit = geo.ray_plane_intersection(frame, uv[0, 0], uv[0, 1], table_z)
    assert hit is not None and np.allclose(hit, point, atol=1e-9)
    hits = 0
    for u in range(0, 960, 120):
        for v in range(0, 600, 100):
            hit = geo.ray_plane_intersection(frame, float(u), float(v), table_z)
            if hit is None:
                continue
            hits += 1
            assert abs(hit[2] - table_z) < 1e-9
            uv, _, _ = geo.project(frame.color_intrinsics, T, hit)
            assert np.allclose(uv[0], [u, v], atol=1e-6)
    assert hits >= 10
    # Plane given as (normal, d) and as an object with .normal/.d agree with the number form.
    class P:
        normal = np.array([0.0, 0.0, 2.0])
        d = -2 * table_z

    a = geo.ray_plane_intersection(frame, 900.0, 300.0, table_z)
    b = geo.ray_plane_intersection(frame, 900.0, 300.0, (np.array([0, 0, 1.0]), -table_z))
    c = geo.ray_plane_intersection(frame, 900.0, 300.0, P())
    assert a is not None and np.allclose(a, b) and np.allclose(a, c)
    # A plane above the camera is behind every downward ray of that pixel: None.
    assert geo.ray_plane_intersection(frame, 900.0, 550.0, 5.0) is None


def test_ray_plane_on_wrist_picture_lands_on_the_table():
    # wrist_left pixel (900, 300) shows the wooden table top (see the fixture picture).
    frame = load_frame("a", "wrist_left")
    hit = geo.ray_plane_intersection(frame, 900.0, 300.0, 0.3295)
    assert hit is not None
    # The table spans x from about 0.06 m to beyond 1 m ahead of the robot, |y| < 0.45 m.
    assert 0.05 < hit[0] < 1.2 and abs(hit[1]) < 0.45, hit


# ---------------------------------------------------------------------------
# Plane fit and footprints
# ---------------------------------------------------------------------------


def test_fit_plane_ransac_recovers_tilted_plane_with_outliers():
    n_true = np.array([0.05, -0.03, 1.0])
    n_true /= np.linalg.norm(n_true)
    d_true = -0.33
    xy = RNG.uniform(-0.5, 0.5, size=(3000, 2))
    z = -(d_true + n_true[0] * xy[:, 0] + n_true[1] * xy[:, 1]) / n_true[2]
    pts = np.column_stack([xy, z]) + RNG.normal(scale=0.001, size=(3000, 3))
    outliers = RNG.uniform([-0.5, -0.5, 0.3], [0.5, 0.5, 0.8], size=(1500, 3))
    allp = np.vstack([pts, outliers, [[np.nan, np.nan, np.nan]]])
    n, d, inl = geo.fit_plane_ransac(allp, threshold_m=0.004, max_tilt_rad=math.radians(10))
    assert np.degrees(np.arccos(abs(n @ n_true))) < 0.3
    assert abs(d - d_true) < 0.002
    assert inl[:3000].mean() > 0.95 and inl[3000:4500].mean() < 0.05 and not inl[-1]
    # A tilt limit that excludes the plane yields no near-horizontal plane among vertical walls.
    wall = np.column_stack([RNG.uniform(-1, 1, 500), np.zeros(500), RNG.uniform(0, 1, 500)])
    assert geo.fit_plane_ransac(wall, max_tilt_rad=math.radians(10)) is None


def test_oriented_extent_xy_rectangle():
    for yaw in (0.0, 0.3, -1.2, math.pi / 2):
        L, W = 0.20, 0.06
        a = RNG.uniform(-L / 2, L / 2, size=2000)
        b = RNG.uniform(-W / 2, W / 2, size=2000)
        a = np.concatenate([a, [-L / 2, L / 2, L / 2, -L / 2]])
        b = np.concatenate([b, [-W / 2, -W / 2, W / 2, W / 2]])
        c, s = math.cos(yaw), math.sin(yaw)
        pts = np.column_stack([0.4 + a * c - b * s, -0.1 + a * s + b * c, np.zeros_like(a)])
        e = geo.oriented_extent_xy(pts)
        assert abs(e.size_major - L) < 1e-6 and abs(e.size_minor - W) < 1e-6
        assert np.allclose(e.center, [0.4, -0.1], atol=1e-6)
        dyaw = abs(geo.wrap_angle(2 * (e.yaw - yaw))) / 2
        assert dyaw < 1e-6
        assert -math.pi / 2 < e.yaw <= math.pi / 2
        corners = e.corners()
        assert corners.shape == (4, 2)


def test_convex_hull_and_inside():
    pts = RNG.uniform(-1, 1, size=(5000, 2))
    hull = geo.convex_hull_xy(pts)
    # Counter-clockwise, every point inside.
    area2 = np.sum(hull[:, 0] * np.roll(hull[:, 1], -1) - np.roll(hull[:, 0], -1) * hull[:, 1])
    assert area2 > 0
    assert geo.inside_convex_xy(hull, pts, 1e-9).all()
    assert not geo.inside_convex_xy(hull, [[1.5, 0.0]]).any()
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.7]])
    sq_hull = geo.convex_hull_xy(square)
    assert len(sq_hull) == 4
    assert geo.inside_convex_xy(sq_hull, [[1.005, 0.5]], margin_m=0.01).all()
    assert not geo.inside_convex_xy(sq_hull, [[1.02, 0.5]], margin_m=0.01).any()


# ---------------------------------------------------------------------------
# Grasp orientation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("yaw", [0.0, 0.4, math.pi / 2, -2.0, math.pi])
def test_gripper_down_quaternion_axes(yaw):
    q = geo.gripper_down_quaternion(yaw)
    R = geo.quat_to_matrix(q)
    assert np.allclose(R @ [0, 0, 1], [0, 0, -1], atol=1e-12)  # approach +Z points down
    assert np.allclose(R @ [0, 1, 0], [math.cos(yaw), math.sin(yaw), 0], atol=1e-12)  # closing +Y
    assert np.isclose(np.linalg.det(R), 1.0)
    assert math.isclose(float(np.linalg.norm(q)), 1.0)


def test_gripper_down_quaternion_special_cases():
    assert geo.quat_angle(geo.gripper_down_quaternion(math.pi / 2), [0, 1, 0, 0]) < 1e-9
    assert geo.quat_angle(geo.gripper_down_quaternion(0.0), [math.sqrt(0.5), math.sqrt(0.5), 0, 0]) < 1e-9


def test_fixture_grasp_points_follow_the_axis_convention():
    # At the recorded ready posture both grasp frames approach (+Z) forward
    # along base +X, and the two arms are mirror images about the base XZ
    # plane: mirrored approach axes agree, mirrored closing axes are opposite
    # (a mirror image of a right-handed frame keeps right-handedness only with
    # one axis flipped).
    gp = load_meta("a")["limb_state"]["grasp_points"]
    Rl = geo.quat_to_matrix(gp[0]["orientation"])
    Rr = geo.quat_to_matrix(gp[1]["orientation"])
    assert Rl[0, 2] > 0.95 and Rr[0, 2] > 0.95
    mirror = np.diag([1.0, -1.0, 1.0])
    assert np.allclose(mirror @ Rl[:, 2], Rr[:, 2], atol=1e-5)
    assert np.allclose(mirror @ Rl[:, 1], -Rr[:, 1], atol=1e-5)
