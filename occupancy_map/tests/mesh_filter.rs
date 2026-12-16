//! MoveIt's mesh filter on a box drawn into a camera's image: a box's mesh, as
//! geometric_shapes builds it, pads each corner along its diagonal, so its faces move out
//! by the padding over the square root of 3; a point in front of the drawn face is a hit,
//! one up to the shadow threshold behind it is cut out, one deeper is ignored; a point no
//! deeper than the near plane is ignored; a pixel with no mesh stands at the far plane,
//! and a point past it reads at it; the padding's scale grows with the square of a
//! vertex's depth; a pixel is drawn where its center, half a pixel past its index, is
//! covered; a box the near plane cuts stands on the plane where it is nearer than it, so a
//! point inside it past the plane is never a hit, and a face the plane cuts is drawn over
//! all of the part past it; a box that holds the camera shows it no face; the settings
//! refuse a near plane at or past the far one; the settings of a depth stream's range draw
//! from the padding's offset short of its least depth, 1 cm from the lens at the nearest,
//! and refuse a least depth at or past the most; and the map inserts the labels.

use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole};
use collision_geometry::shapes::Shape;
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use frame_tree::{FrameName, Transform};
use hegel::TestCase;
use hegel::generators as gs;
use nalgebra::Isometry3;
use nalgebra::{Translation3, UnitQuaternion, Vector3};
use occupancy_map::{
    Bounds, ClippingPlanesError, DepthRangeError, DrawnMesh, MeshFilter, MeshFilterSettings,
    PointLabel, Scan, ScanFilter, VoxelMap,
};

/// The image's pixels across and down, and its focal length in pixels: the optical axis
/// meets the center of pixel (32, 24).
const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const FOCAL_PX: f64 = 50.0;

/// MoveIt's depth image updater defaults (moveit2 2.15.2,
/// `depth_image_octomap_updater.cpp:68-75`): the near and the far clipping plane, the
/// shadow threshold and the padding's offset, in meters.
const NEAR_M: f64 = 0.3;
const FAR_M: f64 = 5.0;
const SHADOW_M: f64 = 0.04;
const OFFSET_M: f64 = 0.02;

/// The padding per square meter of a vertex's depth that one unit of the padding's scale
/// adds: the disparity resolution over the focal length times the baseline of MoveIt's
/// registered PrimeSense camera model (`stereo_camera_model.cpp:51`, `:111`).
const STEREO_PADDING_PER_M2: f64 = 0.125 / (525.0 * 0.075);

/// How far a face of a box's mesh moves out when each corner moves `padding` along its
/// diagonal.
fn face_moved(padding: f64) -> f64 {
    padding / 3.0_f64.sqrt()
}

fn lens() -> Pinhole {
    Pinhole::parse(&Intrinsics {
        width: WIDTH,
        height: HEIGHT,
        fx: FOCAL_PX,
        fy: FOCAL_PX,
        cx: 32.0,
        cy: 24.0,
        distortion_model: "none",
        distortion: &[],
    })
    .expect("a pinhole model")
}

/// The settings of the near and the far plane `planes`, the shadow threshold `shadow`,
/// and the padding's offset `padding_offset` and scale `padding_scale`.
fn settings_of(
    planes: [f64; 2],
    shadow: f64,
    padding_offset: f64,
    padding_scale: f64,
) -> MeshFilterSettings {
    MeshFilterSettings::new(
        PositiveFinite::parse(planes[0]).expect("positive"),
        PositiveFinite::parse(planes[1]).expect("positive"),
        NonNegativeFinite::parse(shadow).expect("0 or more"),
        NonNegativeFinite::parse(padding_offset).expect("0 or more"),
        NonNegativeFinite::parse(padding_scale).expect("0 or more"),
    )
    .expect("the near plane nearer than the far one")
}

/// MoveIt's defaults with the padding's offset `padding_offset` and scale `padding_scale`.
fn settings_padded(padding_offset: f64, padding_scale: f64) -> MeshFilterSettings {
    settings_of([NEAR_M, FAR_M], SHADOW_M, padding_offset, padding_scale)
}

fn settings(padding_scale: f64) -> MeshFilterSettings {
    settings_padded(OFFSET_M, padding_scale)
}

/// The label of each of `points`, of the camera's optical frame, with `shape` drawn at
/// `pose` in that frame under `settings`; the filter's frame is the camera's.
fn labels_of(
    shape: &Shape,
    pose: Isometry3<f64>,
    settings: MeshFilterSettings,
    points: &[[f64; 3]],
) -> Vec<PointLabel> {
    let (lens, frame) = (lens(), FrameName::parse("camera").expect("a frame"));
    let meshes = [DrawnMesh {
        mesh: shape.filter_mesh(),
        pose,
    }];
    let filter = MeshFilter::new(&frame, &lens, &meshes, settings);
    let points: Vec<[f32; 3]> = points.iter().map(|p| p.map(|c| c as f32)).collect();
    filter.labels(&Transform::IDENTITY, &points)
}

/// The label of each of `points` with a box of side `side` centered `center` along the
/// camera's axis drawn at `padding_scale`.
fn labels(side: f64, center: f64, padding_scale: f64, points: &[[f64; 3]]) -> Vec<PointLabel> {
    let cube = Shape::cuboid([side; 3]).expect("a box");
    let pose = Isometry3::translation(0.0, 0.0, center);
    labels_of(&cube, pose, settings(padding_scale), points)
}

/// The point at `depth` that the lens takes to the center of pixel (`u`, `v`).
fn at_pixel(u: u32, v: u32, depth: f64) -> [f64; 3] {
    [
        (f64::from(u) - 32.0) / FOCAL_PX * depth,
        (f64::from(v) - 24.0) / FOCAL_PX * depth,
        depth,
    ]
}

/// The point `depth` meters along the camera's axis.
fn on_axis(depth: f64) -> [f64; 3] {
    [0.0, 0.0, depth]
}

/// The point at `depth` along the camera's axis in the pixel 25 columns right of the
/// axis's, which a box of 20 cm a meter out does not cover.
fn aside(depth: f64) -> [f64; 3] {
    [depth * 25.0 / FOCAL_PX, 0.0, depth]
}

// A box of 20 cm a meter out: its near face, at 0.9 m, drawn 0.02 / sqrt(3) m nearer. In
// front of the drawn face a point is a hit, behind it by up to the shadow threshold it is
// cut out, deeper it is ignored, a point past the far plane behind the box is ignored, as
// it reads at the far plane, far behind the face, and a point no deeper than the near
// plane is ignored.
#[test]
fn a_point_is_judged_against_the_padded_face_drawn_at_its_pixel() {
    let face = 0.9 - face_moved(OFFSET_M);
    let cases = [
        (on_axis(face - 0.005), PointLabel::Hit),
        (on_axis(face + 0.001), PointLabel::CutOut),
        (on_axis(0.9), PointLabel::CutOut),
        (on_axis(face + SHADOW_M - 0.001), PointLabel::CutOut),
        (on_axis(face + SHADOW_M + 0.001), PointLabel::Ignored),
        (on_axis(1.0), PointLabel::Ignored),
        (on_axis(FAR_M + 1.0), PointLabel::Ignored),
        (on_axis(NEAR_M - 0.001), PointLabel::Ignored),
        (on_axis(0.2), PointLabel::Ignored),
    ];
    let (points, want): (Vec<_>, Vec<_>) = cases.into_iter().unzip();
    assert_eq!(labels(0.2, 1.0, 0.0, &points), want);
}

// A pixel with no mesh stands at the far plane, as the depth buffer's cleared depth
// does, and a point at or past the far plane reads at it, as the depth texture clamps a
// sensor's depth: in front of the plane a point is a hit, and at it or past it, cut out,
// the shader's far clip.
#[test]
fn a_pixel_with_no_mesh_stands_at_the_far_plane() {
    let cases = [
        (aside(2.0), PointLabel::Hit),
        (aside(FAR_M), PointLabel::CutOut),
        (aside(FAR_M + SHADOW_M / 2.0), PointLabel::CutOut),
        (aside(FAR_M + 2.0 * SHADOW_M), PointLabel::CutOut),
    ];
    let (points, want): (Vec<_>, Vec<_>) = cases.into_iter().unzip();
    assert_eq!(labels(0.2, 1.0, 0.0, &points), want);
}

// The padding's scale moves each vertex by that many times the stereo term of the square
// of its depth: at a scale of 10 the near face of a box of 20 cm two meters out, its
// corners 1.9 m deep, comes nearer by its offset plus 10 * STEREO_PADDING_PER_M2 * 1.9^2,
// over the square root of 3. A point half the shadow threshold behind that face is cut
// out; the face a padding of the depth itself or of its cube would draw puts the point in
// front of it, a hit, or past the threshold, ignored.
#[test]
fn the_padding_scale_grows_with_the_square_of_a_vertex_s_depth() {
    let corner_depth: f64 = 1.9;
    let face_at = |power: i32| {
        0.9 + 1.0 - face_moved(OFFSET_M + 10.0 * STEREO_PADDING_PER_M2 * corner_depth.powi(power))
    };
    let probe = face_at(2) + SHADOW_M / 2.0;
    assert!(
        probe < face_at(1),
        "the depth's padding would put the probe in front"
    );
    assert!(
        probe > face_at(3) + SHADOW_M,
        "the cube's padding would put the probe in the shadow"
    );
    assert_eq!(
        labels(0.2, 2.0, 10.0, &[on_axis(probe)]),
        [PointLabel::CutOut]
    );
}

// A pixel is drawn where the triangle covers its center, half a pixel past its index on
// each axis, as MoveIt's renderer samples it: a box of 33 cm, with no padding, its near
// face a meter out, ends at 8.25 pixels right of the axis's pixel, 40.25 across, so it
// covers the center of pixel 39, at 39.5, and not that of pixel 40, at 40.5. A point
// 2 cm behind the face is cut out at pixel 39 and a hit at pixel 40, where the pixel's
// index, 40.0, would lie on the box.
#[test]
fn a_pixel_is_drawn_where_its_center_half_a_pixel_past_its_index_is_covered() {
    let side = 0.33;
    let cube = Shape::cuboid([side; 3]).expect("a box");
    let pose = Isometry3::translation(0.0, 0.0, 1.0 + side / 2.0);
    let points = [at_pixel(39, 24, 1.02), at_pixel(40, 24, 1.02)];
    assert_eq!(
        labels_of(&cube, pose, settings_padded(0.0, 0.0), &points),
        [PointLabel::CutOut, PointLabel::Hit]
    );
}

// A box from 0.2 to 0.5 m along the axis: its near face, nearer than the near plane at
// 0.3 m, stands on the plane at the axis's pixel, so a point inside the box 1 cm past the
// plane is cut out, and one 0.4 m out, deeper than the shadow threshold, is ignored.
#[test]
fn a_box_the_near_plane_cuts_stands_on_the_plane() {
    assert_eq!(
        labels(0.3, 0.35, 0.0, &[on_axis(NEAR_M + 0.01), on_axis(0.4)]),
        [PointLabel::CutOut, PointLabel::Ignored]
    );
}

// OpenArm v2's forearm 15.1 cm from its ZED, whose least depth is 0.199 m, at the
// planner's padding offset, 6 cm, and shadow threshold, 0.1 m: the near plane, at
// 0.139 m, cuts the forearm's padded face, drawn 0.035 m nearer than its own, and the
// forearm's own face stands past the plane, so a reading 1 mm past the camera's least
// depth, behind that face, is cut out.
#[test]
fn a_point_behind_a_face_whose_padding_the_near_plane_cuts_is_cut_out() {
    let (least, offset, shadow) = (0.199, 0.06, 0.1);
    let (face, side) = (0.151, 0.1);
    assert!(
        face - face_moved(offset) < least - offset,
        "the near plane cuts the padded face"
    );
    let cube = Shape::cuboid([side; 3]).expect("a box");
    let pose = Isometry3::translation(0.0, 0.0, face + side / 2.0);
    let settings = settings_of([least - offset, FAR_M], shadow, offset, 0.0);
    assert_eq!(
        labels_of(&cube, pose, settings, &[on_axis(least + 0.001)]),
        [PointLabel::CutOut]
    );
}

#[test]
fn near_padding_filters_close_returns_and_preserves_the_scene_beyond_it() {
    let (lens, frame) = (lens(), FrameName::parse("camera").unwrap());
    let mount = Shape::cuboid([0.06; 3]).unwrap();
    let arm = Shape::cuboid([0.2; 3]).unwrap();
    // Only the padding of the two mounts covers the center ray, at 55 and 95 mm.
    // The arm behind them covers it at 515 mm padded and 550 mm unpadded.
    let mut meshes = [
        DrawnMesh {
            mesh: mount.filter_mesh(),
            pose: Isometry3::translation(0.06, 0.0, 0.12),
        },
        DrawnMesh {
            mesh: mount.filter_mesh(),
            pose: Isometry3::translation(-0.06, 0.0, 0.16),
        },
        DrawnMesh {
            mesh: arm.filter_mesh(),
            pose: Isometry3::translation(0.0, 0.0, 0.65),
        },
    ];
    let settings = settings_of([0.04, 10.0], 0.1, 0.06, 0.0);
    let points = [0.05, 0.07, 0.11, 0.17, 0.35, 0.55, 0.72].map(|z| [0.0, 0.0, z]);
    let check = |meshes: &[DrawnMesh]| {
        let filter = MeshFilter::new(&frame, &lens, meshes, settings);
        assert_eq!(
            filter.labels(&Transform::IDENTITY, &points),
            [
                PointLabel::Hit,
                PointLabel::CutOut,
                PointLabel::CutOut,
                PointLabel::CutOut,
                PointLabel::Hit,
                PointLabel::CutOut,
                PointLabel::Ignored
            ]
        );
    };
    check(&meshes);
    meshes.reverse();
    check(&meshes);
}

// For any box on the axis 1 cm or more from the lens, any padding, shadow threshold and
// clipping planes, a point on the axis inside the box, past the near plane and short of
// the far one, is never a hit: the part of the box nearer than the near plane stands on
// the plane, the rest at its own depth, and its padding draws it nearer still.
#[hegel::test]
fn a_point_inside_a_box_past_the_near_plane_is_never_a_hit(tc: TestCase) {
    let near: f64 = tc.draw(gs::floats().min_value(0.1).max_value(0.5));
    let far: f64 = tc.draw(gs::floats().min_value(near + 1.0).max_value(8.0));
    let shadow: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.2));
    let offset: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.1));
    let scale: f64 = tc.draw(gs::floats().min_value(0.0).max_value(2.0));
    let side: f64 = tc.draw(gs::floats().min_value(0.2).max_value(1.0));
    // The box's far face lies 1 cm or more past the near plane.
    let face: f64 = tc.draw(
        gs::floats()
            .min_value((near - side).max(0.0) + 0.01)
            .max_value(far - side),
    );
    let depth: f64 = tc.draw(
        gs::floats()
            .min_value(face.max(near) + 1e-3)
            .max_value(face + side - 1e-3),
    );
    let cube = Shape::cuboid([side; 3]).expect("a box");
    let pose = Isometry3::translation(0.0, 0.0, face + side / 2.0);
    let settings = settings_of([near, far], shadow, offset, scale);
    assert_ne!(
        labels_of(&cube, pose, settings, &[on_axis(depth)]),
        [PointLabel::Hit],
        "a point {depth} m out in a box from {face} m to {} m, the near plane at {near} m",
        face + side
    );
}

/// A slab 2 m square and 10 cm thick, its near face's plane through the point `depth`
/// along the camera's axis and running `slope` meters deeper per meter along x and y,
/// drawn without padding: each pixel whose center sees that face between the planes, a
/// centimeter or more inside its edges, with the face's depth there, and the label of a
/// point 1 cm behind the face at each.
fn slanted_face(slope: [f64; 2], depth: f64) -> (Vec<(u32, u32, f64)>, Vec<PointLabel>) {
    let (on_face, half_side, thickness) = (Vector3::new(0.0, 0.0, depth), 1.0, 0.1);
    let toward_camera = Vector3::new(slope[0], slope[1], -1.0).normalize();
    let slab = Shape::cuboid([2.0 * half_side, 2.0 * half_side, thickness]).expect("a slab");
    let turned = UnitQuaternion::rotation_between(&Vector3::new(0.0, 0.0, -1.0), &toward_camera)
        .expect("less than a quarter turn");
    let center = on_face - toward_camera * (thickness / 2.0);
    let pose = Isometry3::from_parts(Translation3::from(center), turned);
    let seen = |u: u32, v: u32| {
        let sample = Vector3::new(
            (f64::from(u) + 0.5 - 32.0) / FOCAL_PX,
            (f64::from(v) + 0.5 - 24.0) / FOCAL_PX,
            1.0,
        );
        let depth = toward_camera.dot(&on_face) / toward_camera.dot(&sample);
        let on_slab = pose.inverse_transform_point(&(sample * depth).into());
        let inside = on_slab.x.abs().max(on_slab.y.abs()) < half_side - 0.01;
        let between_the_planes = depth > NEAR_M + 1e-6 && depth < FAR_M - 0.02;
        (inside && between_the_planes).then_some((u, v, depth))
    };
    let past_the_plane: Vec<(u32, u32, f64)> = (0..HEIGHT)
        .flat_map(|v| (0..WIDTH).map(move |u| (u, v)))
        .filter_map(|(u, v)| seen(u, v))
        .collect();
    let points: Vec<[f64; 3]> = past_the_plane
        .iter()
        .map(|(u, v, depth)| at_pixel(*u, *v, depth + 0.01))
        .collect();
    let labels = labels_of(&slab, pose, settings_padded(0.0, 0.0), &points);
    (past_the_plane, labels)
}

/// The pixels of `seen` whose point is not cut out.
fn undrawn(seen: &[(u32, u32, f64)], labels: &[PointLabel]) -> Vec<((u32, u32), PointLabel)> {
    seen.iter()
        .zip(labels)
        .filter(|(_, label)| **label != PointLabel::CutOut)
        .map(|((u, v, _), label)| ((*u, *v), *label))
        .collect()
}

// A slab seen at a slant, its near face running from nearer than the near plane at the
// image's left to 0.8 m at its right: the near plane cuts each triangle of the face, and
// every pixel whose center sees the face past the plane draws it.
#[test]
fn a_face_the_near_plane_cuts_is_drawn_over_all_of_the_part_past_it() {
    let (seen, labels) = slanted_face([0.8, 0.0], 0.4);
    assert!(
        seen.len() < (WIDTH * HEIGHT) as usize,
        "the near plane cuts the face"
    );
    assert!(
        seen.iter().any(|(_, _, depth)| *depth < NEAR_M + 0.01),
        "the face is seen up to the plane"
    );
    let undrawn = undrawn(&seen, &labels);
    assert!(undrawn.is_empty(), "the face is not drawn at {undrawn:?}");
}

// A slab square to the camera's axis a meter out: its near face's two triangles share the
// diagonal through the axis, which runs through the centers of the pixels 8 columns right
// of their row's index, and one of the two triangles draws each of those pixels.
#[test]
fn a_pixel_center_on_the_edge_two_triangles_share_is_drawn() {
    let (seen, labels) = slanted_face([0.0, 0.0], 1.0);
    let on_the_diagonal = |(u, v, _): &&(u32, u32, f64)| *u == *v + 8;
    assert!(
        seen.iter().filter(on_the_diagonal).count() > 20,
        "the diagonal crosses the image"
    );
    let undrawn = undrawn(&seen, &labels);
    assert!(undrawn.is_empty(), "the face is not drawn at {undrawn:?}");
}

// A face at any slant up to 45 degrees each way, through any point between the near
// plane and 1.5 m along the axis, is drawn at every pixel whose center sees it past the
// near plane.
#[hegel::test]
fn a_slanted_face_is_drawn_at_every_pixel_that_sees_it(tc: TestCase) {
    let slope: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-1.0).max_value(1.0)));
    let depth: f64 = tc.draw(gs::floats().min_value(NEAR_M).max_value(1.5));
    let (seen, labels) = slanted_face(slope, depth);
    let undrawn = undrawn(&seen, &labels);
    assert!(undrawn.is_empty(), "the face is not drawn at {undrawn:?}");
}

// For any box on the axis, any padding, shadow threshold and clipping planes, a point on
// the axis is labeled by its depth against the box's near face, drawn nearer by the
// padding of its corners over the square root of 3, or against the far plane where the
// face lies past it: no deeper than the near plane, ignored; read in front of the face, a
// hit; read up to the shadow threshold behind it, cut out; deeper, ignored. A point past
// the far plane reads at it.
#[hegel::test]
fn a_point_on_the_axis_is_labeled_by_its_depth_against_the_padded_face(tc: TestCase) {
    let near: f64 = tc.draw(gs::floats().min_value(0.1).max_value(0.5));
    let far: f64 = tc.draw(gs::floats().min_value(near + 1.0).max_value(8.0));
    let shadow: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.2));
    let offset: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.05));
    let scale: f64 = tc.draw(gs::floats().min_value(0.0).max_value(2.0));
    let side: f64 = tc.draw(gs::floats().min_value(0.2).max_value(1.0));
    // The unpadded face lies far enough past the near plane that the most padding drawn,
    // an offset of 5 cm and a scale of 2 at 9 m, which moves the face 0.33 m nearer, keeps
    // it past the plane.
    let corner_depth: f64 = tc.draw(gs::floats().min_value(near + 0.4).max_value(far + 1.0));
    let face = corner_depth
        - face_moved(offset + scale * STEREO_PADDING_PER_M2 * corner_depth * corner_depth);
    // Each read lies 0.1 mm to 6 cm before or past a depth where its label changes: the
    // near plane, the drawn face, the face's shadow threshold, or the far plane.
    let edges = [near, face, face + shadow, far];
    let reads: Vec<f64> = (0..5)
        .map(|_| {
            let edge = edges[tc.draw(gs::integers::<usize>().max_value(edges.len() - 1))];
            let off: f64 = tc.draw(gs::floats().min_value(1e-4).max_value(0.06));
            let past = tc.draw(gs::booleans());
            f64::from((if past { edge + off } else { edge - off }) as f32)
        })
        .collect();
    let apart = |a: f64, b: f64| (a - b).abs() > 1e-5;
    tc.assume(apart(face, far));
    tc.assume(
        reads
            .iter()
            .all(|&depth| edges.iter().all(|&edge| apart(depth, edge))),
    );
    let expected = |depth: f64| {
        let read = depth.min(far);
        let drawn = face.min(far);
        if depth <= near {
            PointLabel::Ignored
        } else if read < drawn {
            PointLabel::Hit
        } else if read - drawn <= shadow {
            PointLabel::CutOut
        } else {
            PointLabel::Ignored
        }
    };
    let cube = Shape::cuboid([side; 3]).expect("a box");
    let pose = Isometry3::translation(0.0, 0.0, corner_depth + side / 2.0);
    let points: Vec<[f64; 3]> = reads.iter().map(|&depth| on_axis(depth)).collect();
    let settings = settings_of([near, far], shadow, offset, scale);
    let want: Vec<PointLabel> = reads.iter().map(|&depth| expected(depth)).collect();
    assert_eq!(labels_of(&cube, pose, settings, &points), want);
}

// A box of a meter about the camera shows it no face, each facing away: a point 2 cm past
// its far face, which a face drawn would cut out, is a hit.
#[test]
fn a_box_that_holds_the_camera_shows_it_no_face() {
    let past_the_far_face = 0.5 + face_moved(OFFSET_M) + 0.02;
    assert_eq!(
        labels(1.0, 0.0, 0.0, &[on_axis(past_the_far_face)]),
        [PointLabel::Hit]
    );
}

// A near plane at or past the far one is refused, naming both.
#[test]
fn the_settings_refuse_a_near_plane_at_or_past_the_far_one() {
    let planes = |near: f64, far: f64| {
        MeshFilterSettings::new(
            PositiveFinite::parse(near).expect("positive"),
            PositiveFinite::parse(far).expect("positive"),
            NonNegativeFinite::parse(SHADOW_M).expect("0 or more"),
            NonNegativeFinite::parse(OFFSET_M).expect("0 or more"),
            NonNegativeFinite::parse(0.0).expect("0 or more"),
        )
    };
    assert!(planes(0.3, 5.0).is_ok());
    for (near, far) in [(5.0, 5.0), (6.0, 5.0)] {
        assert_eq!(planes(near, far), Err(ClippingPlanesError { near, far }));
    }
    assert_eq!(
        planes(6.0, 5.0).unwrap_err().to_string(),
        "the near clipping plane, 6 m, lies at or past the far one, 5 m: give a near plane \
         nearer than the far one"
    );
}

/// The nearest depth (m) the near plane of a depth stream's range lies at.
const NEAREST_NEAR_PLANE_M: f64 = 0.01;

/// The settings of a depth stream that reports the depths from `least` to `most`, with
/// MoveIt's shadow threshold, the padding's offset `padding_offset` and no scale.
fn settings_for_range(
    least: f64,
    most: f64,
    padding_offset: f64,
) -> Result<MeshFilterSettings, DepthRangeError> {
    MeshFilterSettings::for_depth_range(
        NonNegativeFinite::parse(least).expect("0 or more"),
        PositiveFinite::parse(most).expect("positive"),
        NonNegativeFinite::parse(SHADOW_M).expect("0 or more"),
        NonNegativeFinite::parse(padding_offset).expect("0 or more"),
        NonNegativeFinite::parse(0.0).expect("0 or more"),
    )
}

// A ZED's depth stream reports depths from 0.199 m: at OpenArm v2's padding offset, 6 cm,
// its near plane lies at 0.139 m, and its far plane at the most depth.
#[test]
fn the_near_plane_of_a_depth_range_lies_the_padding_short_of_its_least_depth() {
    let (least, most, offset) = (0.199, 5.0, 0.06);
    assert_eq!(
        settings_for_range(least, most, offset),
        Ok(settings_of([least - offset, most], SHADOW_M, offset, 0.0))
    );
}

// A RealSense's depth stream reports depths from one depth step, 1 mm: within the padding
// of its lens, its near plane lies at 1 cm, as does that of a stream that reports depths
// from 0, or from just short of the padding offset plus 1 cm.
#[test]
fn a_least_depth_within_the_padding_of_the_lens_draws_from_1_cm() {
    let (most, offset) = (5.0, 0.06);
    for least in [0.001, 0.0, 0.069] {
        assert_eq!(
            settings_for_range(least, most, offset),
            Ok(settings_of(
                [NEAREST_NEAR_PLANE_M, most],
                SHADOW_M,
                offset,
                0.0
            )),
            "a least depth of {least} m"
        );
    }
}

// For any least depth below a most depth past 1 cm and any padding offset, the near plane
// lies the offset short of the least depth, 1 cm from the lens at the nearest, and at or
// short of the least depth wherever that lies 1 cm out or more.
#[hegel::test]
fn the_near_plane_of_any_depth_range_lies_the_padding_short_of_its_least_depth(tc: TestCase) {
    let least: f64 = tc.draw(gs::floats().min_value(0.0).max_value(3.0));
    let most: f64 = tc.draw(
        gs::floats()
            .min_value(least.max(NEAREST_NEAR_PLANE_M) + 1e-6)
            .max_value(8.0),
    );
    let offset: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.1));
    let near = (least - offset).max(NEAREST_NEAR_PLANE_M);
    if least >= NEAREST_NEAR_PLANE_M {
        assert!(
            near <= least,
            "the near plane {near} m past the least depth {least} m"
        );
    }
    assert_eq!(
        settings_for_range(least, most, offset),
        Ok(settings_of([near, most], SHADOW_M, offset, 0.0))
    );
}

// A least depth at or past the most is refused, naming both; a range whose most depth lies
// at or short of 1 cm draws a near plane at or past its far one, and is refused, naming
// both planes.
#[test]
fn the_settings_of_a_depth_range_refuse_an_empty_range_and_one_within_1_cm() {
    for (least, most) in [(5.0, 5.0), (6.0, 5.0)] {
        assert_eq!(
            settings_for_range(least, most, OFFSET_M),
            Err(DepthRangeError::Empty { least, most })
        );
    }
    assert_eq!(
        settings_for_range(6.0, 5.0, OFFSET_M)
            .unwrap_err()
            .to_string(),
        "the least depth, 6 m, lies at or past the most, 5 m: give a least depth below the \
         most"
    );
    for (least, most) in [(0.0, NEAREST_NEAR_PLANE_M), (0.001, 0.005)] {
        assert_eq!(
            settings_for_range(least, most, OFFSET_M),
            Err(DepthRangeError::Planes(ClippingPlanesError {
                near: NEAREST_NEAR_PLANE_M,
                far: most
            }))
        );
    }
}

// The map inserts the filter's labels: a hit marks its voxel, a point cut out takes the
// lowest log-odds and clears its ray, and a point ignored changes nothing.
#[test]
fn the_map_inserts_the_filter_s_labels() {
    let (lens, frame) = (lens(), FrameName::parse("camera").expect("a frame"));
    let cube = Shape::cuboid([0.2; 3]).expect("a box");
    let meshes = [DrawnMesh {
        mesh: cube.filter_mesh(),
        pose: Isometry3::translation(0.0, 0.0, 1.0),
    }];
    let filter = MeshFilter::new(&frame, &lens, &meshes, settings(0.0));
    let inserted = |depth: f64| {
        let mut map = VoxelMap::new(
            frame.clone(),
            PositiveFinite::parse(0.02).expect("positive"),
            Bounds {
                min: [-1.0, -1.0, 0.0],
                max: [1.0, 1.0, 2.0],
            },
        )
        .expect("a valid map");
        let point = on_axis(depth).map(|c| c as f32);
        let observed = map
            .insert(
                &Scan {
                    frame: &frame,
                    sensor: Transform::IDENTITY,
                    points: &[point],
                    max_range_m: PositiveFinite::parse(3.0).expect("positive"),
                },
                Some(&filter),
            )
            .expect("the map's frame");
        assert_eq!(observed, map.known().next().is_some());
        map
    };
    assert_eq!(inserted(0.8).occupied().count(), 1, "the hit");
    let cut = inserted(0.9);
    assert_eq!(
        cut.occupied().count(),
        0,
        "the point cut out marked a voxel"
    );
    assert!(cut.known().count() > 1, "the point cut out cleared nothing");
    assert_eq!(inserted(1.0).known().count(), 0, "the point ignored");
}

#[test]
fn scaled_padding_crossing_the_near_plane_keeps_the_background_visible() {
    let cube = Shape::cuboid([0.06; 3]).unwrap();
    let pose = Isometry3::translation(0.034, 0.0, 0.331);
    assert_eq!(
        labels_of(
            &cube,
            pose,
            settings_padded(0.0, 10.0),
            &[on_axis(0.31), on_axis(0.55)]
        ),
        [PointLabel::CutOut, PointLabel::Hit]
    );
}

// The box isolates the lens correction at the edge of a 640 x 360 image.
// With zero padding the ray alone decides whether the box covers a reading.
#[test]
fn a_depth_ray_and_the_mesh_it_sees_use_the_same_projection() {
    let frame = FrameName::parse("camera").unwrap();
    let shape = Shape::cuboid([0.014, 0.014, 0.020]).unwrap();
    let focal = 369.0547;
    for (model, k, u) in [
        ("plumb_bob", 0.2, 580.0),
        ("inverse_plumb_bob", -0.2, 580.0),
        // These measured rays cross the ideal image plane beyond its right edge.
        ("plumb_bob", -0.2, 615.0),
        ("inverse_plumb_bob", 0.2, 625.0),
    ] {
        let lens = Pinhole::parse(&Intrinsics {
            width: 640,
            height: 360,
            fx: focal,
            fy: focal,
            cx: 319.5,
            cy: 179.5,
            distortion_model: model,
            distortion: &[k, 0.0, 0.0, 0.0, 0.0],
        })
        .unwrap();
        let point = |column, z| lens.deproject(column, 180.0, z, DepthModel::Z);
        let [x, y, _] = point(u, 1.0);
        let points = [point(u, 1.0), point(320.0, 1.0), point(u, 1.1)].map(|p| p.map(|v| v as f32));
        let labels = |at: f64| {
            let meshes = [DrawnMesh {
                mesh: shape.filter_mesh(),
                pose: Isometry3::translation(at, y, 1.005),
            }];
            MeshFilter::new(&frame, &lens, &meshes, settings_padded(0.0, 0.0))
                .labels(&Transform::IDENTITY, &points)
        };
        assert_eq!(
            labels(x),
            [PointLabel::CutOut, PointLabel::Hit, PointLabel::Ignored],
            "{model}, column {u}"
        );
        assert_eq!(
            labels((u - 319.5) / focal),
            [PointLabel::Hit; 3],
            "{model}, column {u}"
        );
    }
}
