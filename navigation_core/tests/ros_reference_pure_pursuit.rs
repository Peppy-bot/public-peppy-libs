//! The controller, the plan pruning and the checkers against Nav2's regulated pure pursuit
//! and controller server (nav2_regulated_pure_pursuit_controller and nav2_controller
//! 1.5.2): `GlobalPlan::prune` ports the feasible path handler, `GoalChecker` and
//! `ProgressChecker` the simple goal and progress checkers, and `PurePursuit::compute`
//! `computeVelocityCommands`, so for the same plan, poses, speeds and cost grid, each step
//! prunes the plan to the same poses, the checkers give the same verdicts, and the forward
//! speed and turn rate lie within 1e-9 of Nav2's, or the command fails as Nav2's does, with
//! each speed limit set before the step the scenario names, as `set_speed_limit` ports RPP's
//! `setSpeedLimit` with an absolute limit, 0 for none. The sides differ only in the
//! rounding of the base-frame transforms and of their libm's sines and cosines. The
//! evidence: every pure pursuit scenario of the ROS reference
//! harness, run step by step as the controller server runs it.

mod common;

use common::footprints::padded;
use common::poses::{pose_of, poses_of};
use common::scenes::{
    BOUND, controller_params, goal_checker, grid, inflation, path_handler, progress_checker,
};
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use control_core::twist::PlanarTwist;
use navigation_core::controller::{ControlError, PurePursuit};
use navigation_core::path_handler::{GlobalPlan, PruneError};
use navigation_core::progress_checker::ProgressChecker;
use ros_reference::pure_pursuit::{Cases, Outcome};

fn global_plan(cases: &Cases) -> GlobalPlan {
    GlobalPlan::new(
        poses_of(&cases.plan),
        path_handler(&cases.name, &cases.scene),
        goal_checker(&cases.name, &cases.scene),
    )
    .expect("the scenario's plan")
}

// Each step prunes the plan to Nav2's poses, the goal and progress checkers give Nav2's
// verdicts, and the command lies within the bound of Nav2's or fails as Nav2's does.
#[test]
fn each_step_is_the_controller_servers() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a pure pursuit scenario"
    );
    for cases in &scenarios {
        let footprint = padded(&cases.scene.footprint, 0.0);
        assert_eq!(
            (
                footprint.inscribed_radius_m().to_bits(),
                footprint.circumscribed_radius_m().to_bits()
            ),
            (
                cases.inscribed_radius.to_bits(),
                cases.circumscribed_radius.to_bits()
            ),
            "{}: the footprint's radii are Nav2's",
            cases.name
        );
        let grid = grid(&cases.scene);
        let geometry = grid.geometry();
        let mut plan = global_plan(cases);
        let mut progress_checker = ProgressChecker::new(progress_checker(&cases.scene));
        let mut controller = PurePursuit::new(
            controller_params(&cases.name, &cases.scene),
            &inflation(&cases.scene, &footprint),
        );
        for (index, step) in cases.steps.iter().enumerate() {
            let what = format!("{} step {index}", cases.name);
            for limit in cases.speed_limits.iter().filter(|l| l.before_step == index) {
                controller.set_speed_limit(PositiveFinite::parse(limit.speed_limit).ok());
            }
            let base = pose_of(step.pose);
            let pruned = match plan.prune(base, PlanarPose::IDENTITY, &geometry) {
                Ok(pruned) => pruned,
                Err(PruneError::OffGrid) => {
                    assert_eq!(step.outcome, Outcome::PlanOffGrid, "{what}: the prune");
                    continue;
                }
                Err(refused @ PruneError::NotFinite { .. }) => {
                    panic!("{what}: the plan in the grid's own frame: {refused}")
                }
            };
            assert_eq!(
                Some((plan.closest_index(), pruned.poses().len())),
                step.pruned,
                "{what}: the pruned plan's first pose and count"
            );
            let reached = plan.goal_checker().is_goal_reached(base, &pruned);
            assert_eq!(Some(reached), step.goal_reached, "{what}: the goal checker");
            if reached {
                assert_eq!(step.outcome, Outcome::GoalReached, "{what}");
                continue;
            }
            let progress = progress_checker.check(base, step.at_ns).is_ok();
            assert_eq!(
                Some(progress),
                step.progress,
                "{what}: the progress checker"
            );
            let [vx, vy, wz] = step.speed;
            let speed = PlanarTwist::new(vx, vy, wz).expect("finite");
            let ours = controller.compute(base, speed, plan.goal_checker(), &pruned, &grid);
            match (ours, step.outcome, step.twist) {
                (Ok(command), Outcome::Command, Some(theirs)) => {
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
                (Err(ControlError::NoValidControl), Outcome::NoValidControl, None)
                | (Err(ControlError::BaseOffGrid), Outcome::BaseOffGrid, None) => {}
                (ours, outcome, theirs) => {
                    panic!("{what}: ours {ours:?}, Nav2's {outcome:?} {theirs:?}")
                }
            }
        }
    }
}
