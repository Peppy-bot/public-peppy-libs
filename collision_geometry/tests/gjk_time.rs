//! The time, on the machine that runs it, that `gjk::distance` takes between the fitted
//! pieces of the first arm of OpenArm v2, as a self-collision check of the motion planner
//! reads them: every pair of pieces of two different links, at two configurations, one
//! with the arm stretched and one with it folded on itself, where more pairs come near.
//! `cargo test --release --test gjk_time -- --ignored --nocapture` prints the median of
//! the runs.

use std::hint::black_box;
use std::time::{Duration, Instant};

use chain_kinematics::{ChainSpec, JointSelection};
use collision_geometry::chain::ChainGeometry;
use collision_geometry::gjk::{self, Placed};

/// The runs the test times, for each configuration.
const RUNS: usize = 9;

/// The configurations the test places the arm at, by name, in radians.
const CONFIGURATIONS: [(&str, [f64; 7]); 2] = [
    ("stretched", [0.0; 7]),
    ("folded", [0.4, -0.3, 0.5, 2.2, -0.6, 0.9, 0.3]),
];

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
fn time_the_distances_between_the_pieces_of_an_arm() {
    let model =
        robot_description::model("openarm_v2").expect("robot_description bundles OpenArm v2");
    let meshes = model.directory().join("meshes");
    let description = model.description();
    let first = &description.arms()[0];
    let joints: Vec<&str> = first.joints.iter().map(String::as_str).collect();
    let arm = ChainGeometry::<7>::from_urdf(
        description.urdf(),
        meshes.to_str().expect("the model's directory is UTF-8"),
        &ChainSpec {
            base_link: None,
            tip_link: &first.grasp_link,
            joints: JointSelection::Named(&joints),
        },
    )
    .expect("the arm's geometry fits");
    for (name, configuration) in CONFIGURATIONS {
        let placed = arm.place(&configuration);
        let pieces: Vec<(&str, Placed<'_>)> = placed.pieces().collect();
        let pairs: Vec<(&Placed<'_>, &Placed<'_>)> = pieces
            .iter()
            .enumerate()
            .flat_map(|(index, (link, piece))| {
                pieces[index + 1..]
                    .iter()
                    .filter(move |(other_link, _)| other_link != link)
                    .map(move |(_, other)| (piece, other))
            })
            .collect();
        let time = median(|| {
            for &(a, b) in black_box(&pairs) {
                black_box(gjk::distance(a, b));
            }
        });
        println!(
            "{name}: {} pairs of the arm's {} pieces, all distances in {time:?}, {:?} for each; \
             median of {RUNS}",
            pairs.len(),
            pieces.len(),
            time / pairs.len() as u32
        );
    }
}
