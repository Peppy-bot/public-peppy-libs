//! The path through goals against the loop of Nav2's planner server that plans through
//! poses (nav2_planner 1.5.2 `PlannerServer::computePlanThroughPoses`), which the reference
//! program transliterates over Smac 2D's own planner (nav2_smac_planner 1.5.2):
//! `planner::plan_through` plans a leg to each goal with `planner::plan`, the first from
//! the start and each later one from the last pose of the path so far, and joins the legs
//! as the server joins them. On the same cost grid, padded footprint, start, goals and
//! parameters, a goal tolerance of 0, the path is the reference's pose for pose: with the
//! smoother off its positions are the reference's bit for bit, and smoothed at the same
//! iteration bound they lie within `SMOOTHED_M` of it. A plan that a leg ends, ends at the
//! reference's leg, with the failure that `ros_reference_smac_2d.rs` pairs with Smac's.
//! `Goals::new` refuses the goals of no pose, which the server refuses with
//! `NoViapointsGiven`. The evidence: every plan of every path through poses scenario of the
//! ROS reference harness, whose committed outputs hold the bits of Nav2's amd64 build.
#![cfg(target_arch = "x86_64")]

mod common;

use common::footprints::padded;
use common::planners::{
    HEADING_RAD, SMOOTHED_M, cell_of, grid_of, heading_difference, not_cancelled, raw_params,
    smoothed_params,
};
use common::poses::pose_of;
use control_core::planar_pose::PlanarPose;
use navigation_core::PaddedFootprint;
use navigation_core::goals::{Goals, NoGoals};
use navigation_core::grid::CostGrid;
use navigation_core::planner::{LegError, PlanError, PlannerParams, plan_through};
use ros_reference::path_through_poses::{Cases, Plan, Planned};

/// What ours gives for a plan: the refusal of goals of no pose, or the path through the
/// goals, or the leg that ends the plan.
type Ours = Result<Result<Vec<PlanarPose>, LegError>, NoGoals>;

/// Whether a coordinate of ours is the reference's, bit for bit.
fn the_same_bits(ours: f64, theirs: f64) -> bool {
    ours.to_bits() == theirs.to_bits()
}

/// Whether a coordinate of ours lies within `SMOOTHED_M` of the reference's.
fn within_the_smoothed_bound(ours: f64, theirs: f64) -> bool {
    (ours - theirs).abs() <= SMOOTHED_M
}

fn planned(
    grid: &CostGrid,
    footprint: &PaddedFootprint,
    plan: &Plan,
    params: &PlannerParams,
) -> Ours {
    let goals = Goals::new(plan.goals.iter().copied().map(pose_of).collect())?;
    Ok(plan_through(
        grid,
        footprint,
        pose_of(plan.start),
        &goals,
        params,
        &not_cancelled,
    ))
}

/// Our failure of `plan` that pairs with `expected`, the reference's failure of a leg, as
/// `ros_reference_smac_2d.rs` pairs a plan's. A leg after the first starts on the goal the
/// leg before ended on.
fn leg_error(grid: &CostGrid, plan: &Plan, expected: &Planned) -> Option<LegError> {
    let cell = |pose: [f64; 3]| cell_of(grid, pose_of(pose));
    let leg_start = |leg: usize| match leg.checked_sub(1) {
        Some(before) => plan.goals[before],
        None => plan.start,
    };
    let (leg, error) = match *expected {
        Planned::StartOccupied { leg } => (leg, PlanError::StartOccupied(cell(leg_start(leg)))),
        Planned::GoalOccupied { leg } => (leg, PlanError::GoalOccupied(cell(plan.goals[leg]))),
        Planned::NoValidPath { leg } | Planned::TimedOut { leg } => (leg, PlanError::NoPath),
        Planned::Path { .. } | Planned::NoViapointsGiven => return None,
    };
    Some(LegError { leg, error })
}

/// Panics unless `ours` is `expected`, the reference's plan of `plan`, its positions the
/// reference's as `same_position` judges a coordinate.
fn assert_the_references(
    what: &str,
    grid: &CostGrid,
    plan: &Plan,
    ours: Ours,
    expected: &Planned,
    same_position: fn(f64, f64) -> bool,
) {
    match (ours, expected) {
        (Err(NoGoals), Planned::NoViapointsGiven) => {}
        (Ok(Ok(path)), Planned::Path { poses }) => {
            assert_eq!(path.len(), poses.len(), "{what}: the path's length");
            for (i, (ours, theirs)) in path.iter().zip(poses).enumerate() {
                assert!(
                    same_position(ours.x(), theirs[0]) && same_position(ours.y(), theirs[1]),
                    "{what} pose {i}: ours ({}, {}), the reference's ({}, {})",
                    ours.x(),
                    ours.y(),
                    theirs[0],
                    theirs[1]
                );
                assert!(
                    heading_difference(ours.yaw(), theirs[2]) <= HEADING_RAD,
                    "{what} pose {i}: our heading {}, the reference's {}",
                    ours.yaw(),
                    theirs[2]
                );
            }
        }
        (Ok(Err(ours)), expected) => assert_eq!(
            Some(ours),
            leg_error(grid, plan, expected),
            "{what}: the reference ended it {expected:?}"
        ),
        (ours, expected) => panic!("{what}: ours {ours:?}, the reference's {expected:?}"),
    }
}

// The path through the goals is the reference's pose for pose, bit for bit with the
// smoother off and within SMOOTHED_M smoothed, a leg's failure is the reference's at its
// leg, and goals of no pose are refused as the server refuses them.
#[test]
fn the_path_through_goals_is_the_planner_servers() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a path through poses scenario"
    );
    for cases in &scenarios {
        assert_eq!(
            cases.planner.tolerance, 0.0,
            "{}: Smac plans with a goal tolerance of 0, as ours does",
            cases.name
        );
        let grid = grid_of(cases.grid, &cases.costs);
        let footprint = padded(&cases.footprint, 0.0);
        let raw = raw_params(&cases.planner);
        let smoothed = smoothed_params(&cases.planner, &cases.smoother);
        for (index, plan) in cases.plans.iter().enumerate() {
            let what = format!("{} plan {index}", cases.name);
            assert_the_references(
                &what,
                &grid,
                plan,
                planned(&grid, &footprint, plan, &raw),
                &plan.raw,
                the_same_bits,
            );
            assert_the_references(
                &format!("{what} smoothed"),
                &grid,
                plan,
                planned(&grid, &footprint, plan, &smoothed),
                &plan.smoothed,
                within_the_smoothed_bound,
            );
        }
    }
}
