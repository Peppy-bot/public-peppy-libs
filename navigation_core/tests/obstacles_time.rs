//! The time, on the machine that runs it, that one depth frame takes to insert into the
//! live obstacles, that the stop's points take to read in the base's frame, and that one
//! decision of the stop takes on them, at the values of the botshare base's navigator
//! (`launchers-hub/botshare/fragments/base_navigator.json5`): a grid of 5 m with voxels of
//! 5 cm, obstacles from 5 cm to 30 cm, an obstacle range of 2.5 m, a time before collision
//! of 2 s in steps of 0.1 s. A camera 30 cm up on the base's front, looking 20 degrees down,
//! sees the floor, a box from 1 m ahead and a wall 2.2 m ahead, in frames of 640x360 and
//! 1280x720. The base drives at 0.2 m/s, so the projection reaches neither the box nor the
//! wall, and each of its poses tests each point.
//!
//! It also times one projection of the live obstacles ([`LiveObstacles::project`]) after a
//! drive: the base drives around a square of 2 m, as the driver of the profiles of the
//! navigator drives it, in a room of 4.8 m with a box in its middle, and its camera inserts
//! a 640x360 frame every 0.25 m. The projection goes onto the grid of the map's columns,
//! as the navigator's occupancy takes it, and onto a grid of 5 cm cells turned and moved
//! against the map, as a plan in map takes it.
//!
//! `cargo test --release --test obstacles_time -- --ignored --nocapture` prints the
//! median of the runs.

mod common;

use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
use common::finite::{non_negative, positive};
use common::footprints::padded;
use control_core::planar_pose::PlanarPose;
use control_core::twist::PlanarTwist;
use frame_tree::{FrameName, Transform, UnitQuaternion};
use navigation_core::grid::{FREE, GridGeometry, LETHAL};
use navigation_core::obstacles::{
    DepthImage, GridPoses, LiveObstacles, ObstacleHeights, ObstacleHeightsParams,
};
use navigation_core::stop::{Stop, StopDecision, StopParams};
use occupancy_map::Bounds;

/// The runs the test times, for each frame size.
const RUNS: usize = 9;

/// The sizes of the frames, in pixels.
const SIZES: [(u32, u32); 2] = [(640, 360), (1280, 720)];

/// Meters per count of the depth frame.
const DEPTH_UNIT: f32 = 0.001;

/// The camera's pitch below the horizontal, in radians.
const PITCH: f64 = 20.0 * std::f64::consts::PI / 180.0;

/// The time now of each decision, in nanoseconds.
const NOW_NS: i64 = 10_000_000_000;

/// A box of its lowest and its highest corner, in meters.
type Box3 = ([f64; 3], [f64; 3]);

/// The scene the camera sees, in the base's frame: the floor's plane, a box from 1 m
/// ahead and a wall 2.2 m ahead.
const BOXES: [Box3; 2] = [
    ([1.0, -0.5, 0.0], [1.4, 0.5, 0.25]),
    ([2.2, -3.0, 0.0], [2.4, 3.0, 1.0]),
];

/// The room of the drive, in the map's frame: the floor's plane, four walls 1 m high
/// inside the map's bounds, and a box in the room's middle, inside the square of the
/// drive.
const ROOM: [Box3; 5] = [
    ([2.2, -2.4, 0.0], [2.4, 2.4, 1.0]),
    ([-2.4, -2.4, 0.0], [-2.2, 2.4, 1.0]),
    ([-2.4, 2.2, 0.0], [2.4, 2.4, 1.0]),
    ([-2.4, -2.4, 0.0], [2.4, -2.2, 1.0]),
    ([-0.3, -0.3, 0.0], [0.3, 0.3, 0.25]),
];

/// Half the side of the square the base drives around, in meters.
const DRIVE_HALF_SIDE_M: f64 = 1.0;

/// How far the base drives between two frames, in meters.
const DRIVE_STEP_M: f64 = 0.25;

/// The camera on the base: 25 cm ahead of its center and 30 cm up, its optical frame
/// pitched [`PITCH`] down from the base's +X.
fn camera_on_base() -> Transform {
    let optical = UnitQuaternion::parse([-0.5, 0.5, -0.5, 0.5]).expect("a unit quaternion");
    let half = PITCH / 2.0;
    let pitch = UnitQuaternion::parse([0.0, half.sin(), 0.0, half.cos()]).expect("a unit one");
    Transform::new([0.25, 0.0, 0.3], pitch.compose(optical)).expect("a pose")
}

/// A camera of `width` by `height` pixels whose image spans about 87 degrees across.
fn camera(width: u32, height: u32) -> Pinhole {
    let focal = 0.576_6 * f64::from(width);
    Pinhole::parse(&Intrinsics {
        width,
        height,
        fx: focal,
        fy: focal,
        cx: (f64::from(width) - 1.0) / 2.0,
        cy: (f64::from(height) - 1.0) / 2.0,
        distortion_model: "none",
        distortion: &[],
    })
    .expect("a valid model")
}

/// How far along `direction` from `origin` the ray first enters the box from `min` to
/// `max`, by the slab method.
fn box_entry(origin: [f64; 3], direction: [f64; 3], min: [f64; 3], max: [f64; 3]) -> Option<f64> {
    let (mut near, mut far) = (0.0_f64, f64::INFINITY);
    for axis in 0..3 {
        if direction[axis] == 0.0 {
            if origin[axis] < min[axis] || origin[axis] > max[axis] {
                return None;
            }
            continue;
        }
        let (a, b) = (
            (min[axis] - origin[axis]) / direction[axis],
            (max[axis] - origin[axis]) / direction[axis],
        );
        near = near.max(a.min(b));
        far = far.min(a.max(b));
    }
    (near <= far).then_some(near)
}

/// The z16 frame the camera at `pose` reads of the floor's plane and `scene`, both in the
/// frame that `pose` places the camera in.
fn render(camera: &Pinhole, pose: &Transform, scene: &[Box3]) -> Vec<u8> {
    let origin = pose.position();
    (0..camera.height())
        .flat_map(|v| (0..camera.width()).map(move |u| (u, v)))
        .flat_map(|(u, v)| {
            // The pixel's ray at unit depth: the distance along it is the depth along
            // the axis.
            let (x, y) = camera.ray(f64::from(u), f64::from(v));
            let tip = pose.apply([x, y, 1.0]);
            let direction = [0, 1, 2].map(|axis| tip[axis] - origin[axis]);
            let floor = (direction[2] < 0.0).then(|| -origin[2] / direction[2]);
            let depth = scene
                .iter()
                .filter_map(|(min, max)| box_entry(origin, direction, *min, *max))
                .chain(floor)
                .min_by(f64::total_cmp);
            let sample = depth.map_or(0, |depth| (depth / f64::from(DEPTH_UNIT)).round() as u16);
            sample.to_le_bytes()
        })
        .collect()
}

/// The live obstacles of the navigator, in odom, about the base at the origin.
fn live_obstacles() -> LiveObstacles {
    let heights = ObstacleHeights::parse(ObstacleHeightsParams {
        min_obstacle_height_m: 0.05,
        max_obstacle_height_m: 0.3,
        max_step_down_m: 0.15,
        voxel_m: positive(0.05),
    })
    .expect("heights of whole voxels");
    LiveObstacles::new(
        FrameName::parse("odom").expect("a frame name"),
        Bounds {
            min: [-2.5, -2.5, -0.4],
            max: [2.5, 2.5, 0.3],
        },
        heights,
        positive(2.5),
        padded(
            &[[-0.3, -0.25], [0.3, -0.25], [0.3, 0.25], [-0.3, 0.25]],
            0.01,
        ),
        NonZeroUsize::MIN,
    )
    .expect("a map")
}

/// The median time of [`RUNS`] runs of `run`, and what the last run gave.
fn median<T>(mut run: impl FnMut() -> T) -> (Duration, T) {
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..RUNS {
        let started = Instant::now();
        let value = run();
        times.push(started.elapsed());
        last = Some(value);
    }
    times.sort();
    (times[times.len() / 2], last.expect("a run"))
}

#[test]
#[ignore = "a measurement: it prints the times on the machine that runs it"]
fn time_one_depth_frame_and_one_stop_decision() {
    let on_base = camera_on_base();
    let base = PlanarPose::IDENTITY;
    for (width, height) in SIZES {
        let camera = camera(width, height);
        let frame = render(&camera, &on_base, &BOXES);
        let rays = PixelRays::of(&camera);
        let (decoded, image) = median(|| {
            DepthImage::read(&frame, &rays, DEPTH_UNIT, DepthModel::Z, non_negative(0.0))
                .expect("a frame of the camera's size")
        });
        let empty = live_obstacles();
        let (inserted, live) = median(|| {
            let mut live = empty.clone();
            live.insert_depth_frame(0, &image, base, on_base, positive(5.0))
                .expect("a source of the live obstacles");
            live
        });
        let layer = live
            .project(PlanarPose::IDENTITY, live.columns())
            .expect("a finite placement");
        let poses = GridPoses {
            grid_from_map: PlanarPose::IDENTITY,
            base,
        };
        let (seen, occupied) = median(|| live.occupied_seen_from(layer.grid(), poses));
        let mut stop = Stop::parse(StopParams {
            time_before_collision_s: positive(2.0),
            simulation_time_step_s: positive(0.1),
            source_timeout_s: positive(2.0),
        })
        .expect("a stop");
        stop.reading_arrived(&live, 0, NOW_NS)
            .expect("a source of the live obstacles");
        let forward = PlanarTwist::new(0.2, 0.0, 0.0).expect("a finite velocity");
        let (decided, decision) = median(|| stop.decide(&live, forward, &occupied, NOW_NS));
        assert_eq!(decision, StopDecision::Continue { velocity: forward });
        println!(
            "{width}x{height} frame, {} stop points, decoded in {decoded:?}, inserted in \
             {inserted:?}, the stop's points read in {seen:?}, one decision in {decided:?}; \
             median of {RUNS}",
            occupied.points.len(),
        );
    }
}

/// The poses of the base around the square of the drive, counterclockwise from its corner
/// at the lowest x and y, one every [`DRIVE_STEP_M`], each heading along its side.
fn drive() -> Vec<PlanarPose> {
    let half = DRIVE_HALF_SIDE_M;
    let steps = (2.0 * half / DRIVE_STEP_M).round() as u32;
    let sides = [
        ([-half, -half], [1.0, 0.0]),
        ([half, -half], [0.0, 1.0]),
        ([half, half], [-1.0, 0.0]),
        ([-half, half], [0.0, -1.0]),
    ];
    sides
        .into_iter()
        .flat_map(|(start, along)| {
            (0..steps).map(move |step| {
                let driven = f64::from(step) * DRIVE_STEP_M;
                PlanarPose::new(
                    start[0] + along[0] * driven,
                    start[1] + along[1] * driven,
                    along[1].atan2(along[0]),
                )
                .expect("a finite pose")
            })
        })
        .collect()
}

#[test]
#[ignore = "a measurement: it prints the times on the machine that runs it"]
fn time_one_projection_after_a_drive() {
    let on_base = camera_on_base();
    let camera = camera(640, 360);
    let rays = PixelRays::of(&camera);
    let mut live = live_obstacles();
    let poses = drive();
    for &base in &poses {
        let frame = render(&camera, &base.to_transform().compose(&on_base), &ROOM);
        let image = DepthImage::read(&frame, &rays, DEPTH_UNIT, DepthModel::Z, non_negative(0.0))
            .expect("a frame of the camera's size");
        live.insert_depth_frame(0, &image, base, on_base, positive(5.0))
            .expect("a source of the live obstacles");
    }
    let columns = live.columns();
    let (on_columns, layer) = median(|| {
        live.project(PlanarPose::IDENTITY, columns)
            .expect("a finite placement")
    });
    let count = |cost: u8| layer.grid().costs().iter().filter(|&&c| c == cost).count();
    let map_grid = GridGeometry::new(200, 200, positive(0.05), [-5.0, -5.0]).expect("a grid");
    let map_from_odom = PlanarPose::new(0.3, -0.2, 0.5).expect("a finite pose");
    let (on_map, _) = median(|| {
        live.project(map_from_odom, map_grid)
            .expect("a finite placement")
    });
    println!(
        "{} frames of 640x360 around a square of {} m: {} of the {} columns known, {} of \
         them lethal; projected onto the grid of the columns in {on_columns:?}, onto a turned \
         grid of 200x200 cells of 5 cm in {on_map:?}; median of {RUNS}",
        poses.len(),
        2.0 * DRIVE_HALF_SIDE_M,
        count(FREE) + count(LETHAL),
        columns.cell_count(),
        count(LETHAL),
    );
}
