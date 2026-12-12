"""Table-top segmentation on the recorded fixtures, checked against the evaluator ground truth.

Run with `-s` to see the measured error table. Annotated pictures are written
to a temporary directory (path printed) for visual inspection.
"""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import pytest
from PIL import Image

from brainlib import geometry as geo
from brainlib import perception as perc
from brainlib.frame import Frame, Intrinsics
from fixtures.load import SCENES, load_frame, load_ground_truth

# Objects in the chest picture of each scene (checked by looking at the
# fixture pictures: every spawned object is fully in view).
VISIBLE = {
    "a": {"apple", "plate", "can", "cube"},
    "b": {"beans", "tuna", "soup", "bowl"},
    "c": {"lemon", "ball", "apple", "mug", "box"},
}

# Heights (m) known from the assets: YCB tuna can 0.034, tomato soup can
# 0.102, the beans can 0.148, the primitive cube 0.05; the ball's from its
# ground-truth centre height (its origin is its centre), computed in the test.
TRUE_HEIGHT = {"tuna": 0.034, "soup": 0.102, "can": 0.102, "beans": 0.148, "cube": 0.05}
# Assets whose origin is the bottom centre: their origin z is the table top.
BOTTOM_ORIGIN = {"plate", "can", "soup", "tuna", "beans", "bowl", "mug", "box"}
# Assets whose origin is the centre of the body (z is not the bottom).
CENTRE_ORIGIN = {"cube", "ball"}

XY_TOL = 0.025
HEIGHT_TOL = 0.015
PLANE_TOL = 0.01


@pytest.fixture(scope="module")
def scenes():
    out = {}
    for s in SCENES:
        frame = load_frame(s)
        out[s] = (frame, perc.segment_tabletop(frame), load_ground_truth(s))
    return out


def table_height_truth(truth) -> float:
    zs = [o.position_base[2] for o in truth["objects"] if o.name in BOTTOM_ORIGIN]
    return float(np.median(zs))


def test_table_height_truth_is_world_080_minus_base_047(scenes):
    for s in SCENES:
        z = table_height_truth(scenes[s][2])
        assert abs(z - (0.80 - 0.47)) < 0.002, (s, z)


@pytest.mark.parametrize("scene", SCENES)
def test_support_plane_matches_ground_truth(scenes, scene):
    frame, sc, truth = scenes[scene]
    z_true = table_height_truth(truth)
    assert abs(sc.plane.height_z - z_true) < PLANE_TOL, (sc.plane.height_z, z_true)
    assert sc.plane.tilt_deg < 1.0
    assert sc.plane.normal[2] > 0.99
    # The visible table lies ahead of the robot.
    assert sc.plane.extent.size_major > 0.4 and sc.plane.contains_xy(0.3, 0.0)


def match_truth(sc, truth, visible):
    """GT name -> list of instance ids whose footprint centre is within XY_TOL."""
    out = {}
    for o in truth["objects"]:
        if o.name not in visible:
            continue
        out[o.name] = [
            inst.id
            for inst in sc.instances
            if np.linalg.norm(inst.footprint_center[:2] - o.position_base[:2]) < XY_TOL
        ]
    return out


def test_instances_match_ground_truth(scenes):
    rows = []
    failures = []
    for s in SCENES:
        frame, sc, truth = scenes[s]
        visible = VISIBLE[s]
        z_table = table_height_truth(truth)
        if len(sc.instances) != len(visible):
            failures.append(f"scene {s}: {len(sc.instances)} instances for {len(visible)} visible objects")
        matches = match_truth(sc, truth, visible)
        used: dict[int, str] = {}
        for o in truth["objects"]:
            if o.name not in visible:
                continue
            ids = matches[o.name]
            if len(ids) != 1:
                failures.append(f"scene {s}: {o.name} matched {ids}")
                continue
            inst = sc.get(ids[0])
            if ids[0] in used:
                failures.append(f"scene {s}: instance {ids[0]} matched both {used[ids[0]]} and {o.name}")
            used[ids[0]] = o.name
            err_xy = float(np.linalg.norm(inst.footprint_center[:2] - o.position_base[:2]))
            true_h = TRUE_HEIGHT.get(o.name)
            if o.name == "ball":
                true_h = 2.0 * (o.position_base[2] - z_table)
            err_h = None if true_h is None else inst.height_m - true_h
            rows.append((s, o.name, inst.id, inst.color_name, err_xy, inst.height_m, true_h, err_h,
                         inst.size_major, inst.size_minor, inst.is_container_like))
            if err_xy >= XY_TOL:
                failures.append(f"scene {s}: {o.name} XY error {err_xy:.4f}")
            if err_h is not None and abs(err_h) >= HEIGHT_TOL:
                failures.append(f"scene {s}: {o.name} height error {err_h:.4f}")
    print("\nscene object  id colour  xy_err(mm) height(m) true_h(m) h_err(mm) size_major x size_minor (m) container")
    for s, name, iid, col, exy, h, th, eh, sM, sm, cont in rows:
        th_s = f"{th:.3f}" if th is not None else "  -  "
        eh_s = f"{eh * 1000:+6.1f}" if eh is not None else "   -  "
        print(f"  {s}   {name:7s} {iid:2d} {col:7s} {exy * 1000:6.1f}     {h:.3f}     {th_s}    {eh_s}    "
              f"{sM:.3f} x {sm:.3f}   {cont}")
    assert not failures, failures


def test_robot_parts_are_floating_not_objects(scenes):
    for s in SCENES:
        _, sc, _ = scenes[s]
        assert sc.floating, s
        for inst in sc.floating:
            assert inst.id > 100
            assert inst.quality["min_height_m"] > 0.1  # the arms hang about 0.2 m above the table here
        for inst in sc.instances:
            assert inst.id <= len(sc.instances)


def test_instance_fields_are_consistent(scenes):
    for s in SCENES:
        frame, sc, _ = scenes[s]
        H, W = frame.rgb.shape[:2]
        us = [inst.pixel_center[0] for inst in sc.instances]
        assert us == sorted(us), "ids run left to right"
        assert [inst.id for inst in sc.instances] == list(range(1, len(sc.instances) + 1))
        for inst in sc.instances:
            assert inst.mask.shape == (H, W) and inst.mask.dtype == bool
            assert inst.mask_depth.shape == frame.depth.shape
            u0, v0, u1, v1 = inst.bbox
            ys, xs = np.nonzero(inst.mask)
            assert (u0, v0, u1, v1) == (xs.min(), ys.min(), xs.max(), ys.max())
            assert inst.mask[inst.pixel_center[1], inst.pixel_center[0]]
            assert inst.points.shape[1] == 3 and len(inst.points) <= 2000
            assert inst.n_points >= len(inst.points)
            assert math.isclose(inst.top_z - inst.bottom_z, inst.height_m, abs_tol=1e-9)
            assert inst.size_major >= inst.size_minor > 0
            assert inst.quality["valid_depth_fraction"] > 0.95
            assert not inst.truncated or inst.notes
            # Points re-derived from the mask agree with the instance's points.
            pts = perc.object_points(frame, inst.mask_depth)
            assert len(pts) == inst.n_points
        text = sc.describe()
        assert text.count("\n") >= len(sc.instances) + 1
        d = sc.to_dict()
        assert len(d["instances"]) == len(sc.instances)


def test_colour_names(scenes):
    expected = {
        ("a", "cube"): "red", ("a", "plate"): "red", ("a", "apple"): "red",
        ("b", "bowl"): "red", ("b", "tuna"): "grey",
        ("c", "ball"): "blue", ("c", "lemon"): "yellow", ("c", "box"): "brown",
        ("c", "apple"): "red", ("c", "mug"): "red",
    }
    for (s, name), colour in expected.items():
        _, sc, truth = scenes[s]
        ids = match_truth(sc, truth, {name})[name]
        assert len(ids) == 1
        assert sc.get(ids[0]).color_name == colour, (s, name, sc.get(ids[0]).color_fractions)


def test_containers_flagged_as_hint(scenes):
    for s, name in [("a", "plate"), ("b", "bowl"), ("c", "mug")]:
        _, sc, truth = scenes[s]
        (iid,) = match_truth(sc, truth, {name})[name]
        assert sc.get(iid).is_container_like, (s, name)
    for s, name in [("a", "cube"), ("b", "soup"), ("b", "beans"), ("c", "box"), ("c", "ball")]:
        _, sc, truth = scenes[s]
        (iid,) = match_truth(sc, truth, {name})[name]
        assert not sc.get(iid).is_container_like, (s, name)


def test_box_and_cube_yaw(scenes):
    # Square footprints: yaw is defined modulo 90 degrees.
    for s, name in [("a", "cube"), ("c", "box")]:
        _, sc, truth = scenes[s]
        (iid,) = match_truth(sc, truth, {name})[name]
        inst = sc.get(iid)
        obj = next(o for o in truth["objects"] if o.name == name)
        true_yaw = geo.yaw_of_quat(obj.orientation_world)
        diff = math.remainder(inst.yaw - true_yaw, math.pi / 2)
        assert abs(math.degrees(diff)) < 3.0, (name, math.degrees(inst.yaw), math.degrees(true_yaw))
        assert perc.footprint_shape(inst) == "square"


def test_annotation_is_written(scenes, tmp_path_factory):
    out = tmp_path_factory.mktemp("annotated")
    for s in SCENES:
        frame, sc, _ = scenes[s]
        img = perc.annotate(frame, sc)
        assert img.shape == frame.rgb.shape and img.dtype == np.uint8
        assert not np.array_equal(img, frame.rgb)
        Image.fromarray(img).save(out / f"scene_{s}.png")
    print(f"\nannotated pictures: {out}")


def test_segmentation_speed(scenes):
    timings = {}
    for s in SCENES:
        frame = scenes[s][0]
        perc.segment_tabletop(frame)
        best = min(_timed(lambda: perc.segment_tabletop(frame)) for _ in range(3))
        timings[s] = best
    print("\nsegment_tabletop seconds (best of 3):", {k: round(v, 3) for k, v in timings.items()})
    assert max(timings.values()) < 0.5


def _timed(fn) -> float:
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def test_deterministic(scenes):
    frame, sc, _ = scenes["c"]
    again = perc.segment_tabletop(frame)
    assert again.describe() == sc.describe()


# ---------------------------------------------------------------------------
# Helpers and tracking
# ---------------------------------------------------------------------------


def test_pixel_to_base_on_an_object_top(scenes):
    frame, sc, truth = scenes["b"]
    (iid,) = match_truth(sc, truth, {"beans"})["beans"]
    inst = sc.get(iid)
    p = geo.pixel_to_base(frame, *inst.pixel_center)
    assert p is not None
    beans = next(o for o in truth["objects"] if o.name == "beans")
    # The mark sits on the can's lid: height 0.148 above the table, within the can's radius.
    assert abs(p[2] - (beans.position_base[2] + 0.148)) < 0.01
    assert np.linalg.norm(p[:2] - beans.position_base[:2]) < 0.045


def test_crop_and_object_points(scenes):
    frame, sc, _ = scenes["a"]
    inst = sc.instances[0]
    img = perc.crop(frame, inst.bbox, margin=10)
    u0, v0, u1, v1 = inst.bbox
    assert img.shape[1] == min(frame.rgb.shape[1], u1 + 11) - max(0, u0 - 10)
    assert img.shape[0] == min(frame.rgb.shape[0], v1 + 11) - max(0, v0 - 10)
    pts_c = perc.object_points(frame, inst.mask)
    assert abs(len(pts_c) - inst.n_points) <= 0.02 * inst.n_points
    with pytest.raises(ValueError):
        perc.object_points(frame, np.zeros((10, 10), bool))


def test_heights_above_plane(scenes):
    frame, sc, _ = scenes["a"]
    h = perc.heights_above_plane(frame, sc.plane)
    assert h.shape == frame.depth.shape
    table = sc.plane.extent
    # Most of the picture is the table: the median height is ~0.
    assert abs(float(np.nanmedian(h))) < 0.003
    assert table.size_major > 0


def test_match_instances_tracks_a_moved_object(scenes):
    frame, sc, truth = scenes["c"]
    # Identity: every instance matches itself.
    m = perc.match_instances(sc, sc)
    assert [(a, b) for a, b, _ in m.pairs] == [(i.id, i.id) for i in sc.instances]
    assert not m.unmatched_a and not m.unmatched_b
    # Shift the second scene's instances by 2 cm and drop one: matching follows them.
    moved = dataclasses.replace(sc, instances=[
        dataclasses.replace(i, footprint_center=i.footprint_center + [0.02, 0.0, 0.0]) for i in sc.instances[1:]
    ])
    m2 = perc.match_instances(sc, moved)
    assert [(a, b) for a, b, _ in m2.pairs] == [(i.id, i.id) for i in sc.instances[1:]]
    assert m2.unmatched_a == [sc.instances[0].id] and m2.unmatched_b == []
    assert m2.b_for(sc.instances[1].id) == sc.instances[1].id
    # Beyond the gate: no match.
    far = dataclasses.replace(sc, instances=[
        dataclasses.replace(i, footprint_center=i.footprint_center + [0.0, 1.0, 0.0]) for i in sc.instances
    ])
    assert perc.match_instances(sc, far).pairs == []


def test_colour_only_frame_is_rejected():
    frame = load_frame("a", "wrist_left")
    with pytest.raises(ValueError):
        perc.segment_tabletop(frame)


# ---------------------------------------------------------------------------
# Synthetic scenes: touching objects split by a depth jump, floating parts
# ---------------------------------------------------------------------------


def render_boxes(boxes, *, table_z=0.0, cam_pos=(0.0, 0.0, 0.55), pitch_deg=60.0, w=640, h=360):
    """Ray-cast axis-aligned boxes [(min xyz, max xyz, rgb)] on the plane z = table_z.

    The camera looks along +X of the base, pitched down by `pitch_deg`, with
    picture right = base -Y (like the chest camera). Colour and depth share one
    resolution.
    """
    p = math.radians(pitch_deg)
    z_c = np.array([math.cos(p), 0.0, -math.sin(p)])
    x_c = np.array([0.0, -1.0, 0.0])
    y_c = np.cross(z_c, x_c)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x_c, y_c, z_c])
    T[:3, 3] = cam_pos
    intr = Intrinsics(width=w, height=h, fx=0.577 * w, fy=0.577 * w, cx=(w - 1) / 2, cy=(h - 1) / 2)
    vv, uu = np.mgrid[0:h, 0:w]
    d_cam = np.stack([(uu - intr.cx) / intr.fx, (vv - intr.cy) / intr.fy, np.ones_like(uu, float)], axis=-1)
    d = d_cam @ T[:3, :3].T  # base direction scaled so optical depth == t
    o = np.asarray(cam_pos, float)
    t_best = np.full((h, w), np.inf)
    rgb = np.zeros((h, w, 3), np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_table = (table_z - o[2]) / d[..., 2]
    hit = t_table > 0
    t_best[hit] = t_table[hit]
    rgb[hit] = (150, 100, 60)
    for lo, hi, colour in boxes:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / d
            t2 = (hi - o) / d
        tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
        tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < t_best)
        t_best[hit] = tmin[hit]
        rgb[hit] = colour
    depth = np.where(np.isfinite(t_best), t_best, np.nan).astype(np.float32)
    return Frame(
        camera="synthetic", frame_id="synthetic_optical_frame", robot_frame="base_link",
        timestamp="0", capture_index=0, rgb=rgb, color_intrinsics=intr, T_base_camera=T,
        depth=depth, depth_intrinsics=intr,
    )


def test_synthetic_occluding_objects_are_split():
    # A tall red box in front of a lower blue box that it partly hides in the picture.
    frame = render_boxes([
        ((0.30, -0.03, 0.0), (0.36, 0.03, 0.12), (200, 30, 30)),
        ((0.38, -0.06, 0.0), (0.46, 0.04, 0.05), (30, 60, 200)),
    ])
    sc = perc.segment_tabletop(frame)
    assert abs(sc.plane.height_z) < 0.002
    assert len(sc.instances) == 2, sc.describe()
    by_colour = {i.color_name: i for i in sc.instances}
    red, blue = by_colour["red"], by_colour["blue"]
    assert abs(red.height_m - 0.12) < 0.01 and abs(blue.height_m - 0.05) < 0.01
    assert np.allclose(red.footprint_center[:2], [0.33, 0.0], atol=0.01)
    # The blue box is seen from its top only around the red one; its footprint centre is near the truth.
    assert np.linalg.norm(blue.footprint_center[:2] - [0.42, -0.01]) < 0.02
    assert red.id in blue.occluded_by and blue.truncated


def test_synthetic_floating_part_is_reported_separately():
    frame = render_boxes([
        ((0.30, -0.03, 0.0), (0.35, 0.03, 0.05), (30, 160, 30)),
        ((0.40, 0.05, 0.15), (0.48, 0.12, 0.25), (128, 128, 128)),  # hangs 0.15 m above the table
    ])
    sc = perc.segment_tabletop(frame)
    assert len(sc.instances) == 1 and sc.instances[0].color_name == "green"
    assert len(sc.floating) == 1 and sc.floating[0].id == 101
    assert sc.floating[0].quality["min_height_m"] > 0.14
