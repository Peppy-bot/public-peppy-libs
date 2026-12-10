//! The time, on the machine that runs it, that two planar poses take to place many points
//! in one frame and then read them in another, as the live obstacles of navigation_core
//! give the stop its points: through `PlanarPose::apply` and `PlanarPose::apply_inverse`,
//! which compute the sine and the cosine of the heading at each point, and through one
//! `PlanarPose::placement` of each pose, which computes them one time. The points are
//! 273 040, the points that the stop of the botshare base reads in a depth frame of
//! 1280x720 (`navigation_core/tests/obstacles_time.rs`), and 67 942, those of a frame of
//! 640x360.
//! They are in groups, as the live obstacles keep one group for each source: over a flat
//! slice the compiler can take the sine and the cosine out of the loop itself, and over
//! groups it does not.
//! `cargo test --release --test placement_time -- --ignored --nocapture` prints the
//! median of the runs.

use std::hint::black_box;
use std::time::{Duration, Instant};

use control_core::planar_pose::PlanarPose;

/// The runs the test times, for each count of points.
const RUNS: usize = 9;

/// The median time of `RUNS` runs of `run`.
fn median(mut run: impl FnMut()) -> Duration {
    let mut times: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let started = Instant::now();
            run();
            started.elapsed()
        })
        .collect();
    times.sort();
    times[times.len() / 2]
}

#[test]
#[ignore = "prints times; run it by hand"]
fn time_placing_points_by_a_pose_and_by_its_placement() {
    let pose = PlanarPose::new(1.25, -0.5, 0.7).expect("a finite pose");
    let other = PlanarPose::new(-0.3, 2.0, -1.1).expect("a finite pose");
    for count in [67_942_u32, 273_040] {
        let points: Vec<Vec<[f64; 2]>> = vec![
            (0..count)
                .map(|index| {
                    let index = f64::from(index);
                    [(index * 0.001).sin() * 2.5, (index * 0.0007).cos() * 2.5]
                })
                .collect(),
        ];
        let by_pose = median(|| {
            let placed: Vec<[f64; 2]> = black_box(&points)
                .iter()
                .flatten()
                .map(|&point| other.apply_inverse(pose.apply(point)))
                .collect();
            black_box(placed);
        });
        let by_placement = median(|| {
            let (to_pose, to_other) = (pose.placement(), other.placement());
            let placed: Vec<[f64; 2]> = black_box(&points)
                .iter()
                .flatten()
                .map(|&point| to_other.apply_inverse(to_pose.apply(point)))
                .collect();
            black_box(placed);
        });
        println!(
            "{count} points placed and read in another frame: by the pose in {by_pose:?}, by its \
             placement in {by_placement:?}; median of {RUNS}"
        );
    }
}
