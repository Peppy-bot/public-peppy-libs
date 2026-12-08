//! The follow against Nav2's controller server (nav2_controller 1.5.2
//! `ControllerServer::computeControl`), whose cycle and ending rule the reference program
//! transliterates over the packaged plugins of `ros_reference_pure_pursuit.rs`:
//! `Follow::step` ports one cycle, the plan pruned, the goal judged, the progress judged
//! and the command computed, with the server's patience for a cycle that has no valid
//! command. For the same plan, poses, speeds, times, cost grid and failure tolerance, the
//! follow started at the scenario's start, each step before the follow's end gives the
//! server's command, its forward speed and turn rate within 1e-9, or no command where the
//! server sends zero velocity within its failure tolerance, and the step that ends the
//! follow ends it as the server does: the goal reached, no progress for
//! `FailedToMakeProgress`, no valid control for `NoValidControl` and patience exceeded for
//! `PatienceExceeded`. The sides differ as the pure pursuit test says. The evidence: every
//! controller server scenario of the ROS reference harness, cycle by cycle.

mod common;

use common::finite::non_negative;
use common::footprints::padded;
use common::poses::pose_of;
use common::scenes::{
    BOUND, controller_params, goal_checker, grid, inflation, path_handler, progress_checker,
};
use control_core::planar_pose::PlanarPose;
use control_core::twist::PlanarTwist;
use navigation_core::controller::ControlError;
use navigation_core::controller_server::{Follow, FollowError, FollowParams, Followed};
use ros_reference::controller_server::{Cases, Ends};
use ros_reference::pure_pursuit::Outcome;

/// The follow of the scenario's plan on its scene, from the scenario's start.
fn follow(cases: &Cases) -> Follow {
    let (name, scene) = (&cases.name, &cases.scene);
    let params = FollowParams {
        controller: controller_params(name, scene),
        path_handler: path_handler(name, scene),
        goal_checker: goal_checker(name, scene),
        progress_checker: progress_checker(scene),
        failure_tolerance_s: non_negative(cases.failure_tolerance),
    };
    let footprint = padded(&scene.footprint, 0.0);
    Follow::new(
        cases.plan.iter().copied().map(pose_of).collect(),
        params,
        &inflation(scene, &footprint),
        cases.start_ns,
    )
    .expect("the scenario's plan")
}

// Each step before the follow's end gives the server's command within the bound, or no
// command where the server sends zero velocity, and the last step ends the follow as the
// server ends it.
#[test]
fn each_cycle_and_the_ending_are_the_controller_servers() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a controller server scenario"
    );
    for cases in &scenarios {
        let grid = grid(&cases.scene);
        let mut follow = follow(cases);
        let last = cases.steps.len() - 1;
        for (index, step) in cases.steps.iter().enumerate() {
            let what = format!("{} step {index}", cases.name);
            let [vx, vy, wz] = step.speed;
            let speed = PlanarTwist::new(vx, vy, wz).expect("finite");
            let ours = follow.step(
                pose_of(step.pose),
                speed,
                &grid,
                step.at_ns,
                PlanarPose::IDENTITY,
            );
            if let Some((first, _)) = step.pruned {
                assert_eq!(
                    follow.closest_index(),
                    first,
                    "{what}: the pose the handler found"
                );
            }
            let ends_here = (index == last && cases.ends != Ends::Steps).then_some(cases.ends);
            match (ours, ends_here, step.outcome, step.twist) {
                (Ok(Followed::Command(command)), None, Outcome::Command, Some(theirs)) => {
                    let worst = command
                        .axes()
                        .iter()
                        .zip(theirs)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    assert!(
                        worst <= BOUND,
                        "{what}: ours {command:?}, Nav2's {theirs:?}, {worst:e} apart"
                    );
                }
                (Ok(Followed::NoCommand), None, Outcome::NoValidControl, None)
                | (Ok(Followed::Reached), Some(Ends::Reached), Outcome::GoalReached, None)
                | (Err(FollowError::NoProgress(_)), Some(Ends::FailedToMakeProgress), _, _)
                | (
                    Err(FollowError::NoValidControl(ControlError::NoValidControl)),
                    Some(Ends::NoValidControl),
                    Outcome::NoValidControl,
                    None,
                )
                | (
                    Err(FollowError::PatienceExceeded {
                        error: ControlError::NoValidControl,
                        ..
                    }),
                    Some(Ends::PatienceExceeded),
                    Outcome::NoValidControl,
                    None,
                ) => {}
                (ours, ends_here, outcome, theirs) => panic!(
                    "{what}: ours {ours:?}, Nav2's {outcome:?} {theirs:?}, the follow's end \
                     {ends_here:?}"
                ),
            }
        }
    }
}
