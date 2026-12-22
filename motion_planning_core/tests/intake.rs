//! The map's intake replays a recorded stream of OpenArm v2: the joint positions measured
//! every 100 ms while the left elbow bends, and the frames a depth camera facing the robot
//! took between them, each arriving after the next measurement. Each frame, cut out where
//! the history puts the robot at its stamp, marks nothing; cut out where the robot stood at
//! the newest measurement, it marks the arm. A depth point inside an object of the planning
//! scene, or inside an object the left hand holds where the hand stood at the frame's
//! stamp, seen from above, marks nothing.

mod common;
mod openarm_v2;

use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
use collision_geometry::chain::{Rider, RiderBody};
use collision_geometry::filter_mesh::FilterMesh;
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use frame_tree::Transform;
use motion_planning_core::{
    Arms, AttachRequest, DepthCamera, JointHistory, ObjectRequest, PlanningScene, RobotLinks,
    RobotMeshes, ShapeFields, Vacated, insert_cut_out,
};
use nalgebra::{Isometry3, Matrix3, Point3, Rotation3, Translation3, UnitQuaternion, Vector3};
use occupancy_map::{Bounds, MeshFilterSettings, Scan, VoxelMap};
use robot_description::{ArmId, PerArm, states};

use common::{MESHES, root_frame};
use openarm_v2::{ARMS, DESCRIPTION, JOINTS, LEFT, Robot, posture};

/// The joints of both arms.
const BOTH: usize = ARMS * JOINTS;

/// Both arms' joint positions, the left arm's first.
type Joints = [f64; BOTH];

/// The rendered image's pixels across and down, and its focal length in pixels: half a
/// pixel spans 6.7 mm 0.8 m out, under the padding of a mesh's corner along a face,
/// `PADDING_OFFSET_M / sqrt(3)`. MoveIt's mesh filter samples the robot at a pixel's
/// center half a pixel past its index, where its frame's points were read at the index,
/// so the padding covers that half pixel at the robot's outline.
const WIDTH: u32 = 96;
const HEIGHT: u32 = 72;
const FOCAL_PX: f64 = 60.0;
/// Meters per count of a depth frame.
const DEPTH_UNIT: f32 = 0.001;

/// How far the left elbow bends between two measurements (rad): the hand moves some
/// 3 cm in half the interval.
const ELBOW_STEP_RAD: f64 = 0.2;

/// The padding the replay cuts the robot out with: the planner's, MoveIt's depth image
/// updater default (moveit2 2.15.2, `depth_image_octomap_updater.cpp:72`), under how far
/// the hand moves in half an interval.
const PADDING_OFFSET_M: f64 = 0.02;

/// OpenArm v2 as the map cuts it out.
static OPENARM_V2: LazyLock<Robot> = LazyLock::new(|| Robot::new(&MESHES));

/// The fingers of both arms where the self model hangs them.
fn fingers() -> PerArm<Vec<Rider<'static>>, ARMS> {
    OPENARM_V2.fingers(&OPENARM_V2.self_model)
}

/// The meshes of the robot at `joints`.
fn robot_at<'a>(joints: &Joints, riders: &'a PerArm<Vec<Rider<'a>>, ARMS>) -> RobotMeshes<'a> {
    OPENARM_V2.meshes(&PerArm::from_fn(|id| arm(joints, id)), riders)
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

/// The lens of the camera's depth stream.
static LENS: LazyLock<Pinhole> = LazyLock::new(|| {
    Pinhole::parse(&Intrinsics {
        width: WIDTH,
        height: HEIGHT,
        fx: FOCAL_PX,
        fy: FOCAL_PX,
        cx: f64::from(WIDTH) / 2.0,
        cy: f64::from(HEIGHT) / 2.0,
        distortion_model: "none",
        distortion: &[],
    })
    .expect("a pinhole model")
});

/// The rays of the camera's depth pixels.
static RAYS: LazyLock<PixelRays> = LazyLock::new(|| PixelRays::of(&LENS));

/// MoveIt's mesh filter at the depth image updater's defaults (moveit2 2.15.2,
/// `depth_image_octomap_updater.cpp:68-75`), but for the padding's offset.
fn filter_settings(padding_offset: f64) -> MeshFilterSettings {
    MeshFilterSettings::new(
        PositiveFinite::parse(0.3).expect("positive"),
        PositiveFinite::parse(5.0).expect("positive"),
        NonNegativeFinite::parse(0.04).expect("0 or more"),
        NonNegativeFinite::parse(padding_offset).expect("0 or more"),
        NonNegativeFinite::parse(0.0).expect("0 or more"),
    )
    .expect("the near plane nearer than the far one")
}

/// The camera: its color optical frame at `camera_pose`, its depth frame there too.
fn depth_camera() -> DepthCamera<'static> {
    let identity = Transform::IDENTITY;
    DepthCamera::new(
        &Transform::try_from(&camera_pose()).expect("a finite pose"),
        &identity,
        &RAYS,
        DepthModel::Z,
        DEPTH_UNIT,
    )
}

/// The z16 frame the camera takes of the robot at `joints`: each pixel's depth to the
/// first triangle of the robot's collision meshes its ray meets, 0 where it meets none.
/// The renderer places the meshes itself.
fn frame_of(joints: &Joints) -> Vec<u8> {
    let riders = fingers();
    let meshes: Vec<(&FilterMesh, Isometry3<f64>)> = PerArm::<(), ARMS>::ids()
        .flat_map(|id| {
            let geometry = &OPENARM_V2.arms[id];
            let posed = geometry.chain().at(&arm(joints, id));
            let links: Vec<_> = geometry.place_at(&posed).filter_meshes().collect();
            let fingers: Vec<_> = riders[id]
                .iter()
                .flat_map(|finger| {
                    let RiderBody::Part(part) = finger.body else {
                        panic!("a finger is a part of the robot");
                    };
                    let pose = posed.link_pose_root(finger.segment) * finger.offset;
                    part.filter_meshes().iter().map(move |mesh| (mesh, pose))
                })
                .collect();
            links.into_iter().chain(fingers)
        })
        .chain(OPENARM_V2.body.filter_meshes())
        .collect();
    let camera = camera_pose();
    (0..HEIGHT)
        .flat_map(|v| (0..WIDTH).map(move |u| (u, v)))
        .map(|(u, v)| {
            let x = (f64::from(u) - f64::from(WIDTH) / 2.0) / FOCAL_PX;
            let y = (f64::from(v) - f64::from(HEIGHT) / 2.0) / FOCAL_PX;
            // A ray of unit depth along the camera's axis: its distances are depths.
            let along = camera.rotation * Vector3::new(x, y, 1.0);
            let from = Point3::from(camera.translation.vector);
            meshes
                .iter()
                .filter_map(|(mesh, pose)| first_hit(mesh, pose, &from, &along))
                .min_by(f64::total_cmp)
                .map_or(0, |depth| (depth / f64::from(DEPTH_UNIT)).round() as u16)
        })
        .flat_map(u16::to_le_bytes)
        .collect()
}

/// How far along `along` from `from`, in lengths of `along`, the line first meets a
/// triangle of `mesh` placed at `pose`, both sides of a triangle alike (Moller and
/// Trumbore); none when it meets none ahead.
fn first_hit(
    mesh: &FilterMesh,
    pose: &Isometry3<f64>,
    from: &Point3<f64>,
    along: &Vector3<f64>,
) -> Option<f64> {
    let (from, along) = (
        pose.inverse_transform_point(from),
        pose.inverse_transform_vector(along),
    );
    let vertices = mesh.vertices();
    mesh.triangles()
        .iter()
        .filter_map(|triangle| {
            let [a, b, c] = triangle.map(|vertex| vertices[vertex as usize]);
            let (ab, ac) = (b - a, c - a);
            let p = along.cross(&ac);
            let det = ab.dot(&p);
            if det.abs() < 1e-15 {
                return None;
            }
            let to = from - a;
            let s = to.dot(&p) / det;
            let q = to.cross(&ab);
            let t = along.dot(&q) / det;
            let depth = ac.dot(&q) / det;
            (s >= 0.0 && t >= 0.0 && s + t <= 1.0 && depth > 0.0).then_some(depth)
        })
        .min_by(f64::total_cmp)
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

/// An empty map of 2.5 cm voxels about the robot and the camera.
fn empty_map() -> VoxelMap {
    VoxelMap::new(
        root_frame(),
        PositiveFinite::parse(0.025).expect("a positive voxel size"),
        Bounds {
            min: [-0.4, -1.0, 0.0],
            max: [1.2, 1.0, 1.6],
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
    let settings = filter_settings(PADDING_OFFSET_M);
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
                    &LENS,
                    &robot_at(&joints, &riders),
                    settings,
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

// The left hand holds a block 8 cm past its grasp point, attached where the arm stands
// now; a table stands apart from the robot. A frame taken with the left elbow bent half a
// radian from now sees a point on the table, a point at the block's center where the hand
// then held it, and one at its center where the hand holds it now. Cut out with the
// scene, the first two mark nothing and the third is a hit; cut out with the robot alone,
// the first two are hits.
#[test]
fn a_depth_point_inside_an_object_or_a_held_one_marks_nothing() {
    let grasp_links: Vec<String> = DESCRIPTION
        .arms()
        .iter()
        .map(|arm| arm.grasp_link.clone())
        .collect();
    let left_grasp = grasp_links[LEFT.place()].as_str();
    let mut scene = PlanningScene::new(RobotLinks::new(grasp_links.clone(), grasp_links.clone()));
    let mut map = empty_map();
    let (now, then) = (bent(0.0), bent(0.5));
    let left = &OPENARM_V2.arms[LEFT];
    let hand_at = |joints: &Joints| left.chain().root_ee_pose(&arm(joints, LEFT));
    let held_at = |joints: &Joints| -> [f64; 3] {
        (hand_at(joints) * Point3::new(0.0, 0.0, 0.08))
            .coords
            .into()
    };
    let table = [1.0, 0.0, 0.1];
    scene
        .apply_collision_objects(
            &[
                add_box("table", table, [0.3, 0.3, 0.04]),
                add_box("block", held_at(&now), [0.04; 3]),
            ],
            &mut map,
            Vacated::Cleared,
        )
        .expect("the objects apply");
    scene
        .apply_attached_collision_object(
            &AttachRequest::Attach {
                object_id: "block".to_string(),
                link_name: left_grasp.to_string(),
                touch_links: Vec::new(),
            },
            |link| (link == left_grasp).then(|| hand_at(&now)),
            &mut map,
        )
        .expect("the block attaches to the left hand");
    let points = [table, held_at(&then), held_at(&now)];
    let fingers = fingers();
    let riders = PerArm::from_fn(|id| {
        let held = if id == LEFT {
            scene.riders(left_grasp, left)
        } else {
            Vec::new()
        };
        fingers[id].iter().copied().chain(held).collect::<Vec<_>>()
    });
    let joints = PerArm::from_fn(|id| arm(&then, id));
    let with_scene = OPENARM_V2
        .meshes(&joints, &riders)
        .with_objects(scene.standing_shapes());
    let robot_alone = OPENARM_V2.meshes(&joints, &fingers);
    // A camera 1.5 m up, looking straight down.
    let down = frame_tree::UnitQuaternion::parse([1.0, 0.0, 0.0, 0.0]).expect("a unit quaternion");
    let sensor = Transform::new([0.4, 0.0, 1.5], down).expect("a pose");
    let relative: Vec<[f32; 3]> = points
        .iter()
        .map(|p| sensor.inverse().apply(*p).map(|c| c as f32))
        .collect();
    let root = root_frame();
    let scan = Scan {
        frame: &root,
        sensor,
        points: &relative,
        max_range_m: PositiveFinite::parse(3.0).expect("a positive range"),
    };
    let marked = |robot: &RobotMeshes| {
        let mut fresh = empty_map();
        insert_cut_out(&mut fresh, &scan, &LENS, robot, filter_settings(0.0))
            .expect("the scan stands in the map's frame");
        points.map(|point| occupied(&fresh, point))
    };
    assert_eq!(
        marked(&with_scene),
        [false, false, true],
        "cut out with the scene"
    );
    assert_eq!(
        marked(&robot_alone),
        [true, true, true],
        "cut out with the robot alone"
    );
}
