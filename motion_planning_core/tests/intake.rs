//! The map's intake replays a recorded stream of OpenArm v2: the joint positions measured
//! every 100 ms while the left elbow bends, and the frames a depth camera facing the robot
//! took between them, each arriving after the next measurement. Each frame, cut out where
//! the history puts the robot at its stamp, marks nothing; cut out where the robot stood at
//! the newest measurement, it marks the arm. A depth point inside an object of the planning
//! scene, inside an object the left hand holds where the hand stood at the frame's stamp, or
//! inside the arm, marks nothing, in a map in the root's frame and in a map in odom, where the
//! root stands turned and shifted.

mod common;
mod openarm_v2;

use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole};
use collision_geometry::chain::{BodyMask, Padding, PlacedMask, Rider, RiderBody};
use control_core::positive_finite::PositiveFinite;
use frame_tree::{FrameName, Transform};
use motion_planning_core::{
    Arms, AttachRequest, DepthCamera, JointHistory, ObjectRequest, PlanningScene, RobotLinks,
    RobotMask, ShapeFields, insert_cut_out,
};
use nalgebra::{Isometry3, Matrix3, Point3, Rotation3, Translation3, UnitQuaternion, Vector3};
use occupancy_map::{Bounds, Scan, VoxelMap};
use robot_description::{ArmId, PerArm, states};

use common::{MESHES, root_frame};
use kinematics_properties::fixed_base;
use openarm_v2::{ARMS, DESCRIPTION, JOINTS, LEFT, Robot, posture};

/// The joints of both arms.
const BOTH: usize = ARMS * JOINTS;

/// Both arms' joint positions, the left arm's first.
type Joints = [f64; BOTH];

/// The rendered image's pixels across and down, and its focal length in pixels.
const WIDTH: u32 = 48;
const HEIGHT: u32 = 36;
const FOCAL_PX: f64 = 30.0;
/// Meters per count of a depth frame.
const DEPTH_UNIT: f32 = 0.001;
/// The depths a ray is sampled over, and the step between samples (m).
const NEAREST_M: f64 = 0.2;
const FARTHEST_M: f64 = 1.8;
const STEP_M: f64 = 0.004;

/// How far the left elbow bends between two measurements (rad): the hand moves some
/// 3 cm in half the interval.
const ELBOW_STEP_RAD: f64 = 0.2;

/// The padding the replay cuts the robot out with: under how far the hand moves in half
/// an interval.
const PADDING_OFFSET_M: f64 = 0.01;

/// OpenArm v2 as the map cuts it out.
static OPENARM_V2: LazyLock<Robot> = LazyLock::new(|| Robot::new(&MESHES));

/// The fingers of both arms where the self model hangs them.
fn fingers() -> PerArm<Vec<Rider<'static>>, ARMS> {
    OPENARM_V2.fingers(&OPENARM_V2.self_model)
}

/// The robot at `joints`, grown by `padding`.
fn robot_at<'a>(
    joints: &Joints,
    riders: &'a PerArm<Vec<Rider<'a>>, ARMS>,
    padding: Padding,
) -> RobotMask<'a, JOINTS> {
    OPENARM_V2.mask(&PerArm::from_fn(|id| arm(joints, id)), riders, padding)
}

/// The arm `id` of `joints`.
fn arm(joints: &Joints, id: ArmId) -> [f64; JOINTS] {
    Arms::<JOINTS, BOTH>::slice(joints, id.place())
}

/// Both arms at Ready, the left elbow bent by `bend` from it.
fn bent(bend: f64) -> Joints {
    let mut ready = posture(states::READY);
    ready[LEFT][3] += bend;
    Arms::<JOINTS, BOTH>::join(&ready.into_array())
}

/// The instant `ms` milliseconds into the recording.
fn at_ms(ms: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(1_000) + Duration::from_millis(ms)
}

/// A camera 0.8 m in front of the robot at shoulder height facing it, image right
/// across its optical axis and the robot's +z.
fn camera_pose() -> Isometry3<f64> {
    let eye = Vector3::new(0.8, 0.0, 0.6);
    let forward = (Vector3::new(0.0, 0.0, 0.6) - eye).normalize();
    let across = forward.cross(&Vector3::z()).normalize();
    let axes = Matrix3::from_columns(&[across, forward.cross(&across), forward]);
    let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(axes));
    Isometry3::from_parts(Translation3::from(eye), rotation)
}

/// The camera: its color optical frame at `camera_pose`, its depth frame there too.
fn depth_camera() -> DepthCamera {
    let lens = Pinhole::parse(&Intrinsics {
        width: WIDTH,
        height: HEIGHT,
        fx: FOCAL_PX,
        fy: FOCAL_PX,
        cx: f64::from(WIDTH) / 2.0,
        cy: f64::from(HEIGHT) / 2.0,
        distortion_model: "none",
        distortion: &[],
    })
    .expect("a pinhole model");
    let identity = Transform::IDENTITY;
    DepthCamera::new(
        &Transform::try_from(&camera_pose()).expect("a finite pose"),
        &identity,
        lens,
        DepthModel::Z,
        DEPTH_UNIT,
    )
}

/// The z16 frame the camera takes of the robot at `joints`: each pixel's depth along its
/// ray to the first sample inside the robot's pieces, 0 where it sees nothing. The
/// renderer places the pieces itself.
fn frame_of(joints: &Joints) -> Vec<u8> {
    let none = Padding::new(1.0, 0.0).expect("the padding that grows nothing");
    let chains = PerArm::<_, ARMS>::from_fn(|id| {
        let geometry = &OPENARM_V2.arms[id];
        (id, fixed_base(geometry.chain()), geometry.mask(none))
    });
    let riders = fingers();
    let carried = BodyMask::of(
        PerArm::<(), ARMS>::ids().flat_map(|id| {
            let chain = OPENARM_V2.arms[id].chain();
            let posed = chain.at(&fixed_base(chain), &arm(joints, id));
            riders[id].iter().map(move |finger| {
                let hand = posed.link_pose_root(finger.segment);
                let RiderBody::Part(part) = finger.body else {
                    panic!("a finger is a part of the robot");
                };
                (finger.name, part.pieces(), hand * finger.offset)
            })
        }),
        none,
    );
    let body = OPENARM_V2
        .body
        .place(&[])
        .expect("OpenArm v2's body stands on fixed joints")
        .mask(none);
    let parts: Vec<PlacedMask> = chains
        .iter()
        .map(|(id, base, mask)| mask.at(base, &arm(joints, *id)))
        .chain([carried.placed(), body.placed()])
        .collect();
    let camera = camera_pose();
    let samples = ((FARTHEST_M - NEAREST_M) / STEP_M) as usize;
    (0..HEIGHT)
        .flat_map(|v| (0..WIDTH).map(move |u| (u, v)))
        .map(|(u, v)| {
            let x = (f64::from(u) - f64::from(WIDTH) / 2.0) / FOCAL_PX;
            let y = (f64::from(v) - f64::from(HEIGHT) / 2.0) / FOCAL_PX;
            let ray = Vector3::new(x, y, 1.0).normalize();
            (0..=samples)
                .map(|k| ray * (NEAREST_M + STEP_M * k as f64))
                .find(|seen| {
                    let point = camera * Point3::from(*seen);
                    parts.iter().any(|part| part.contains(&point))
                })
                .map_or(0, |seen| (seen.z / f64::from(DEPTH_UNIT)).round() as u16)
        })
        .flat_map(u16::to_le_bytes)
        .collect()
}

/// The recording: a measurement every 100 ms from 0 to 600 ms, the left elbow bending by
/// `ELBOW_STEP_RAD` between two, and a frame at the middle of each interval, of the robot
/// where it stood then. Each event is in the order it arrived: a frame 70 ms after its
/// stamp, after the next measurement.
enum Event {
    Measured(SystemTime, Joints),
    Frame(SystemTime, Vec<u8>),
}

fn recording() -> Vec<Event> {
    (0..=6_u64)
        .flat_map(|k| {
            let measured = Event::Measured(at_ms(100 * k), bent(ELBOW_STEP_RAD * k as f64));
            let previous = (k > 0).then(|| {
                let between = bent(ELBOW_STEP_RAD * (k as f64 - 0.5));
                Event::Frame(at_ms(100 * k - 50), frame_of(&between))
            });
            std::iter::once(measured).chain(previous)
        })
        .collect()
}

/// Where the replay cuts the robot out of a frame: at the frame's stamp, or where the
/// newest measurement puts it.
#[derive(Clone, Copy)]
enum CutAt {
    Stamp,
    Newest,
}

/// The box about the robot and the camera, in the frame of the URDF root.
const ABOUT_THE_ROBOT: Bounds = Bounds {
    min: [-0.4, -1.0, 0.0],
    max: [1.2, 1.0, 1.6],
};

/// An empty map of 2.5 cm voxels about the robot and the camera.
fn empty_map() -> VoxelMap {
    map_about_the_robot(&root_frame(), &Isometry3::identity())
}

/// An empty map of 2.5 cm voxels in `frame`, over the box along its axes that holds
/// `ABOUT_THE_ROBOT` where `root` places it.
fn map_about_the_robot(frame: &FrameName, root: &Isometry3<f64>) -> VoxelMap {
    let Bounds { min, max } = ABOUT_THE_ROBOT;
    let corners: Vec<Point3<f64>> = (0..8)
        .map(|k| {
            let pick = |axis: usize| {
                if k >> axis & 1 == 0 {
                    min[axis]
                } else {
                    max[axis]
                }
            };
            root * Point3::new(pick(0), pick(1), pick(2))
        })
        .collect();
    let along = |axis: usize, pick: fn(f64, f64) -> f64| {
        corners
            .iter()
            .map(|corner| corner[axis])
            .reduce(pick)
            .expect("eight corners")
    };
    VoxelMap::new(
        frame.clone(),
        PositiveFinite::parse(0.025).expect("a positive voxel size"),
        Bounds {
            min: std::array::from_fn(|axis| along(axis, f64::min)),
            max: std::array::from_fn(|axis| along(axis, f64::max)),
        },
    )
    .expect("a map")
}

/// The map the recording builds, each frame inserted with the robot cut out as `cut_at`
/// says.
fn replay(recording: &[Event], cut_at: CutAt) -> VoxelMap {
    let root = root_frame();
    let mut map = empty_map();
    let camera = depth_camera();
    let riders = fingers();
    let padding = Padding::new(1.0, PADDING_OFFSET_M).expect("a padding");
    let mut history = JointHistory::new(Duration::from_secs(2));
    for event in recording {
        match event {
            Event::Measured(at, joints) => history.push(*at, *joints),
            Event::Frame(stamp, frame) => {
                let joints = match cut_at {
                    CutAt::Stamp => history.at(*stamp).expect("the history spans the stamp"),
                    CutAt::Newest => *history.latest().expect("a measurement"),
                };
                let points = camera.points(frame).expect("a frame of the lens's size");
                let scan = Scan {
                    frame: &root,
                    sensor: camera.sensor,
                    points: &points,
                    max_range_m: PositiveFinite::parse(2.0).expect("a positive range"),
                };
                insert_cut_out(
                    &mut map,
                    &scan,
                    &robot_at(&joints, &riders, padding),
                    Transform::IDENTITY,
                )
                .expect("the scan stands in the map's frame");
            }
        }
    }
    map
}

#[test]
fn a_replayed_frame_cut_out_at_its_stamp_marks_nothing() {
    let recording = recording();
    let seen = recording
        .iter()
        .filter_map(|event| match event {
            Event::Frame(_, frame) => Some(
                depth_camera()
                    .points(frame)
                    .expect("a frame of the lens's size")
                    .len(),
            ),
            Event::Measured(..) => None,
        })
        .min()
        .expect("frames");
    assert!(
        seen > 100,
        "each frame sees the robot: {seen} points at least"
    );

    let at_stamps = replay(&recording, CutAt::Stamp);
    assert!(
        at_stamps.known().count() > 0,
        "the frames' rays reach the map"
    );
    assert_eq!(
        at_stamps.occupied().count(),
        0,
        "the robot's own points marked the map"
    );

    let at_newest = replay(&recording, CutAt::Newest);
    assert!(
        at_newest.occupied().count() > 10,
        "the arm marks the map where the newest measurement put it: {} voxels",
        at_newest.occupied().count()
    );
}

/// A box of `size` at `position`, as apply_collision_objects adds it.
fn add_box(id: &str, [x, y, z]: [f64; 3], size: [f64; 3]) -> ObjectRequest {
    ObjectRequest::Add {
        id: id.to_string(),
        pose: Isometry3::translation(x, y, z),
        shapes: vec![ShapeFields {
            kind: "box".to_string(),
            dimensions: size.to_vec(),
            mesh_vertices: Vec::new(),
            mesh_triangles: Vec::new(),
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
        }],
    }
}

/// Whether the voxel of `map` that holds `point` is occupied.
fn occupied(map: &VoxelMap, point: [f64; 3]) -> bool {
    map.is_occupied(map.key(point).expect("a point inside the map"))
}

/// What a frame marks of the scene where the left hand holds a block 8 cm past its grasp
/// point, attached where the arm stands now, and a table stands apart from the robot, in a
/// map in `frame` where the robot's URDF root stands at `root`, the scene holding the table
/// there. The frame, taken with the left elbow bent half a radian from now, sees a point on
/// the table, a point at the block's center where the hand then held it, one at its center
/// where the hand holds it now, and the origin of a link of the left arm inside the arm, each
/// placed by `root`: whether each marks the map, cut out with the scene, and cut out with the
/// robot alone.
fn marks_with_the_root_at(frame: &FrameName, root: &Isometry3<f64>) -> ([bool; 4], [bool; 4]) {
    let grasp_links: Vec<String> = DESCRIPTION
        .arms()
        .iter()
        .map(|arm| arm.grasp_link.clone())
        .collect();
    let left_grasp = grasp_links[LEFT.place()].as_str();
    let mut scene = PlanningScene::new(RobotLinks::new(grasp_links.clone(), grasp_links.clone()));
    let mut map = map_about_the_robot(frame, root);
    let (now, then) = (bent(0.0), bent(0.5));
    let left = &OPENARM_V2.arms[LEFT];
    let left_base = fixed_base(left.chain());
    let hand_at = |joints: &Joints| left.chain().root_ee_pose(&left_base, &arm(joints, LEFT));
    let held_at = |joints: &Joints| hand_at(joints) * Point3::new(0.0, 0.0, 0.08);
    let table = Point3::new(1.0, 0.0, 0.1);
    let in_map = |point: Point3<f64>| -> [f64; 3] { (root * point).coords.into() };
    scene
        .apply_collision_objects(
            &[
                add_box("table", in_map(table), [0.3, 0.3, 0.04]),
                add_box("block", in_map(held_at(&now)), [0.04; 3]),
            ],
            &mut map,
        )
        .expect("the objects apply");
    scene
        .apply_attached_collision_object(
            &AttachRequest::Attach {
                object_id: "block".to_string(),
                link_name: left_grasp.to_string(),
                touch_links: Vec::new(),
            },
            |link| (link == left_grasp).then(|| root * hand_at(&now)),
            &mut map,
        )
        .expect("the block attaches to the left hand");
    let fingers = fingers();
    let riders = PerArm::from_fn(|id| {
        let held = if id == LEFT {
            scene.riders(left_grasp, left, &left_base)
        } else {
            Vec::new()
        };
        fingers[id].iter().copied().chain(held).collect::<Vec<_>>()
    });
    let padding = Padding::new(1.0, 0.0).expect("the padding that grows nothing");
    let joints = PerArm::from_fn(|id| arm(&then, id));
    let with_scene = OPENARM_V2
        .mask(&joints, &riders, padding)
        .with_objects(scene.standing_shapes());
    let robot_alone = OPENARM_V2.mask(&joints, &fingers, padding);
    let inside_the_arm = {
        let posed = left.chain().at(&left_base, &arm(&then, LEFT));
        let parts = robot_alone.placed();
        (0..JOINTS)
            .map(|k| Point3::from(posed.link_pose_root(k).translation.vector))
            .find(|origin| parts.iter().any(|part| part.contains(origin)))
            .expect("the origin of a link of the left arm inside the arm")
    };
    let points = [table, held_at(&then), held_at(&now), inside_the_arm].map(in_map);
    let sensor = Transform::new(
        in_map(Point3::new(0.4, 0.0, 1.5)),
        frame_tree::UnitQuaternion::IDENTITY,
    )
    .expect("a pose");
    let relative: Vec<[f32; 3]> = points
        .iter()
        .map(|p| std::array::from_fn(|i| (p[i] - sensor.position()[i]) as f32))
        .collect();
    let scan = Scan {
        frame,
        sensor,
        points: &relative,
        max_range_m: PositiveFinite::parse(3.0).expect("a positive range"),
    };
    let root_pose = Transform::try_from(root).expect("a finite pose");
    let marked = |robot: &RobotMask<JOINTS>| {
        let mut fresh = map_about_the_robot(frame, root);
        insert_cut_out(&mut fresh, &scan, robot, root_pose)
            .expect("the scan stands in the map's frame");
        points.map(|point| occupied(&fresh, point))
    };
    (marked(&with_scene), marked(&robot_alone))
}

// A frame cut out with the scene marks nothing on the table or in the block where the hand
// held it at the frame's stamp, nor inside the arm, and marks the block where the hand holds
// it now; cut out with the robot alone, it marks the table and the block both times.
#[test]
fn a_depth_point_inside_an_object_or_a_held_one_marks_nothing() {
    let (with_scene, robot_alone) = marks_with_the_root_at(&root_frame(), &Isometry3::identity());
    assert_eq!(
        with_scene,
        [false, false, true, false],
        "cut out with the scene"
    );
    assert_eq!(
        robot_alone,
        [true, true, true, false],
        "cut out with the robot alone"
    );
}

// A frame in odom, where the robot's root stands turned and shifted, as on a mobile base: the
// map cuts the arm and the block the hand holds out where the root places them, and the table
// where it stands in odom, so each point marks as it does in the root's own frame.
#[test]
fn a_frame_in_another_frame_cuts_the_robot_out_where_its_root_stands() {
    let odom = FrameName::parse("odom").expect("a frame name");
    let root = Isometry3::from_parts(
        Translation3::new(2.0, 1.0, 0.0),
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.7),
    );
    let (with_scene, robot_alone) = marks_with_the_root_at(&odom, &root);
    assert_eq!(
        with_scene,
        [false, false, true, false],
        "cut out with the scene"
    );
    assert_eq!(
        robot_alone,
        [true, true, true, false],
        "cut out with the robot alone"
    );
}
