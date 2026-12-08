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

use common::planners::{
    Planning, assert_the_references_path, failure_paired_with, not_cancelled, planning,
    the_same_bits, within_the_smoothed_bound,
};
use common::poses::{pose_of, poses_of};
use control_core::planar_pose::PlanarPose;
use navigation_core::PaddedFootprint;
use navigation_core::goals::{Goals, NoGoals};
use navigation_core::grid::CostGrid;
use navigation_core::planner::{LegError, PlannerParams, plan_through};
use ros_reference::path_through_poses::{Cases, Plan, Planned};
use ros_reference::smac_2d::Outcome;

/// What ours gives for a plan: the refusal of goals of no pose, or the path through the
/// goals, or the leg that ends the plan.
type Ours = Result<Result<Vec<PlanarPose>, LegError>, NoGoals>;

fn planned(
    grid: &CostGrid,
    footprint: &PaddedFootprint,
    plan: &Plan,
    params: &PlannerParams,
) -> Ours {
    let goals = Goals::new(poses_of(&plan.goals))?;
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
/// `failure_paired_with` pairs Smac's failure of the leg's plan. A leg after the first
/// starts on the goal the leg before ended on.
fn leg_error(grid: &CostGrid, plan: &Plan, expected: &Planned) -> Option<LegError> {
    let (leg, outcome) = match *expected {
        Planned::StartOccupied { leg } => (leg, Outcome::StartOccupied),
        Planned::GoalOccupied { leg } => (leg, Outcome::GoalOccupied),
        Planned::NoValidPath { leg } => (leg, Outcome::NoValidPath),
        Planned::TimedOut { leg } => (leg, Outcome::TimedOut),
        Planned::Path { .. } | Planned::NoViapointsGiven => return None,
    };
    let leg_start = match leg.checked_sub(1) {
        Some(before) => plan.goals[before],
        None => plan.start,
    };
    let error = failure_paired_with(grid, outcome, pose_of(leg_start), pose_of(plan.goals[leg]))?;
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
            assert_the_references_path(what, &path, poses, same_position)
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
        let Planning {
            grid,
            footprint,
            raw,
            smoothed,
        } = planning(
            &cases.name,
            cases.grid,
            &cases.costs,
            &cases.footprint,
            &cases.planner,
            &cases.smoother,
        );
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
