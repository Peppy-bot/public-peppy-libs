//! Waldo chest depth samples at the desk corner and after an OpenArm v2 cube drop.

use std::collections::HashMap;

use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
use collision_geometry::chain::BodyGeometry;
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use frame_tree::{FrameName, Transform};
use occupancy_map::{
    Bounds, DrawnMesh, MeshFilter, MeshFilterSettings, PointLabel, Reading, Scan, ScanFilter,
    VoxelMap, depth_points,
};
use robot_description::{PerArm, states};

#[path = "common/arms.rs"]
mod arms;
use arms::{ARMS, JOINTS, LEFT, OPENARM_V2, OPENARM_V2_ARMS, posture};

type Joints = PerArm<[f64; JOINTS], ARMS>;

fn robot_meshes(body: &BodyGeometry, joints: Joints, opening: f64) -> Vec<DrawnMesh<'_>> {
    let tree = OPENARM_V2_ARMS[LEFT].chain().tree();
    let mut positions = vec![0.0; tree.joints().len()];
    for (arm, angles) in OPENARM_V2.arms().iter().zip(joints) {
        let arm_joints = arm.joints.iter().map(String::as_str).zip(angles);
        for (name, value) in arm_joints.chain(arm.gripper.finger_positions_at(opening)) {
            positions[tree.joint_index(name).unwrap()] = value;
        }
    }
    let poses: HashMap<_, _> = tree
        .subtree_from(tree.root(), &|i| positions[i])
        .into_iter()
        .map(|(i, pose)| (tree.link(i).name.as_str(), pose))
        .collect();
    let mut meshes: Vec<_> = body
        .filter_meshes()
        .map(|(mesh, pose)| DrawnMesh { mesh, pose })
        .collect();
    for arm in OPENARM_V2_ARMS.iter() {
        for link in arm.links() {
            let pose = poses[link.name()];
            for piece in link.pieces() {
                meshes.push(DrawnMesh {
                    mesh: piece.filter_mesh(),
                    pose,
                });
            }
        }
        for finger in arm.carried() {
            let pose = poses[finger.rider().name];
            for mesh in finger.filter_meshes() {
                meshes.push(DrawnMesh { mesh, pose });
            }
        }
    }
    meshes
}

fn check_samples(
    joints: Joints,
    opening: f64,
    pixels_mm: &[(usize, usize, u16)],
    center: [f64; 3],
    expected: PointLabel,
) {
    let tree = OPENARM_V2_ARMS[LEFT].chain().tree();
    let root = FrameName::parse(OPENARM_V2.root_link()).unwrap();
    let chest = tree
        .fixed_path_to(tree.root(), "chest_optical_frame")
        .unwrap();
    let body = BodyGeometry::from_urdf(
        OPENARM_V2.urdf(),
        concat!(env!("CARGO_TARGET_TMPDIR"), "/openarm_v2_meshes"),
    )
    .unwrap();
    let meshes = robot_meshes(&body, joints, opening);
    let focal = 369.0546914842733;
    let lens = Pinhole::parse(&Intrinsics {
        width: 640,
        height: 360,
        fx: focal,
        fy: focal,
        cx: 319.5,
        cy: 179.5,
        distortion_model: "none",
        distortion: &[],
    })
    .unwrap();
    let mut image = vec![0; (lens.width() * lens.height() * 2) as usize];
    for &(u, v, mm) in pixels_mm {
        let offset = 2 * (v * lens.width() as usize + u);
        image[offset..offset + 2].copy_from_slice(&mm.to_le_bytes());
    }
    let points = depth_points(&image, &PixelRays::of(&lens), 0.001, DepthModel::Z).unwrap();
    let scan = Scan {
        frame: &root,
        sensor: Transform::try_from(&chest).unwrap(),
        points: &points,
        max_range_m: PositiveFinite::parse(1.36).unwrap(),
    };
    let settings = MeshFilterSettings::for_depth_range(
        NonNegativeFinite::parse(0.1).unwrap(),
        PositiveFinite::parse(10.0).unwrap(),
        NonNegativeFinite::parse(0.1).unwrap(),
        NonNegativeFinite::parse(0.06).unwrap(),
        NonNegativeFinite::parse(0.0).unwrap(),
    )
    .unwrap();
    let filter = MeshFilter::new(&root, &lens, &meshes, settings);
    let mut map = VoxelMap::new(
        root.clone(),
        PositiveFinite::parse(0.02).unwrap(),
        Bounds {
            min: [-0.66, -0.82, 0.04],
            max: [0.66, 0.82, 1.36],
        },
    )
    .unwrap();
    let key = map.key(center).unwrap();
    assert_eq!(points.len(), pixels_mm.len());
    assert!(
        scan.readings()
            .all(|r| matches!(r, Reading::Return(p) if map.key(p) == Some(key)))
    );
    map.insert(&scan, Some(&filter)).unwrap();
    assert_eq!(map.is_occupied(key), expected == PointLabel::Hit);
    assert_eq!(
        filter.labels(&scan.sensor, &points),
        vec![expected; pixels_mm.len()]
    );
}

#[test]
fn the_desk_corner_stays_visible_with_arms_down() {
    check_samples(
        posture(states::HOME),
        0.0,
        &[(540, 314, 545)],
        [0.15, -0.29, 0.21],
        PointLabel::Hit,
    );
}

#[test]
fn the_left_upper_arm_stays_out_of_the_map_after_a_drop() {
    let joints = PerArm::new([
        [
            1.39626013,
            -3.29993108,
            -0.59347009,
            1.08206738,
            -1.42892290,
            -0.59934816,
            -0.66497570,
        ],
        [
            -0.27932556,
            0.26457388,
            0.55353519,
            1.79818032,
            0.91496582,
            0.72266539,
            0.15093827,
        ],
    ]);
    let pixels = [(35, 173, 100), (39, 184, 101), (43, 197, 103)];
    check_samples(joints, 1.0, &pixels, [0.13, 0.11, 0.71], PointLabel::CutOut);
}
