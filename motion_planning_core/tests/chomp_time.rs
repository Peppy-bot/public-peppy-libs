//! The time, on the machine that runs it, of one CHOMP refinement of the first scene of
//! each committed CHOMP refinement scenario of the ROS reference harness
//! (`ros_reference::chomp_refinement`): the plan of the scene refined by CHOMP, less the
//! same plan with no refinement, which plans the same path from the same seed. The
//! difference is CHOMP's iterations and the walks of the trajectories it weighs.
//! `cargo test --release --test chomp_time -- --ignored --nocapture` prints the median of
//! the runs.

mod arm_scenes;
mod openarm_v2;

use std::time::{Duration, Instant};

use ros_reference::arm_planning::Refiner;
use ros_reference::chomp_refinement::Case;

use arm_scenes::{on_the_arms, plan_scene, samplers};
use openarm_v2::{ARMS, JOINTS};

/// The runs the test times, for each plan.
const RUNS: usize = 9;

/// The median time of `RUNS` runs of `run`.
fn median<T>(mut run: impl FnMut() -> T) -> Duration {
    let mut times: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let started = Instant::now();
            std::hint::black_box(run());
            started.elapsed()
        })
        .collect();
    times.sort();
    times[times.len() / 2]
}

#[test]
#[ignore = "prints times; run it by hand"]
fn time_one_chomp_refinement_of_each_scenario() {
    for case in Case::load_all() {
        on_the_arms::<JOINTS, ARMS, _>(
            std::slice::from_ref(&case.arm),
            &case.robot,
            |arms, standing| {
                let samplers = samplers(arms);
                let [plain, refined] = [Refiner::None, Refiner::Chomp].map(|refiner| {
                    let plans = case.refinements.plans(refiner);
                    let scene = &plans.scenes[0];
                    median(|| {
                        plan_scene::<JOINTS, JOINTS, ARMS, _>(
                            arms, standing, &samplers, &plans, scene,
                        )
                        .ours
                    })
                });
                println!(
                    "{}, scene 0: the plan in {plain:?}, refined by CHOMP in {refined:?}, so \
                     the refinement in {:?}; median of {RUNS}",
                    case.name,
                    refined.saturating_sub(plain)
                );
            },
        );
    }
}
