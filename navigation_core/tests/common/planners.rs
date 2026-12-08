//! What the parity tests of the planner share: the planner's settings, the cost grid and
//! the poses of a scenario that Smac 2D plans on, the bounds within which a path agrees
//! with Smac's, and the failure of ours that pairs with each of Smac's.

use std::num::NonZeroU32;

use control_core::planar_pose::PlanarPose;
use frame_tree::arithmetic::normalize_angle;
use navigation_core::PaddedFootprint;
use navigation_core::grid::{Cell, CostGrid};
use navigation_core::planner::{PlanError, PlannerParams, SearchParams, SmootherParams};
use ros_reference::Grid;
use ros_reference::smac_2d::{Outcome, PlannerParameters, SmootherParameters};

use super::clouds::geometry_of;
use super::finite::{multiplier, non_negative};
use super::footprints::padded;

/// How far a smoothed pose may lie from Smac's, in meters.
pub const SMOOTHED_M: f64 = 1e-9;

/// How far a pose's heading may lie from Smac's, in radians: Smac carries a heading as
/// its quaternion, which reads back within rounding of the angle that made it.
pub const HEADING_RAD: f64 = 1e-9;

/// Smac 2D's default `terminal_checking_interval` (nav2_smac_planner
/// include/nav2_smac_planner/smac_planner_2d_impl.hpp:83-84).
pub const TERMINAL_CHECKING_INTERVAL: NonZeroU32 = NonZeroU32::new(5000).unwrap();

/// A cancel checker that never reads true: the plans of the suites run to their end.
pub fn not_cancelled() -> bool {
    false
}

fn count(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).expect("the scenario's bound is positive")
}

/// The planner settings of `planner`, with the smoother off.
pub fn raw_params(planner: &PlannerParameters) -> PlannerParams {
    PlannerParams {
        search: SearchParams {
            cost_travel_multiplier: multiplier(planner.cost_travel_multiplier),
            allow_unknown: planner.allow_unknown,
            max_iterations: count(planner.max_iterations),
            terminal_checking_interval: count(planner.terminal_checking_interval),
        },
        use_final_approach_orientation: planner.use_final_approach_orientation,
        smoother: None,
    }
}

/// The planner settings of `planner`, smoothed by `smoother` at its iteration bound.
pub fn smoothed_params(
    planner: &PlannerParameters,
    smoother: &SmootherParameters,
) -> PlannerParams {
    PlannerParams {
        smoother: Some(SmootherParams {
            tolerance_m: non_negative(smoother.tolerance),
            max_iterations: count(smoother.max_iterations),
            w_data: non_negative(smoother.w_data),
            w_smooth: non_negative(smoother.w_smooth),
            refinements: if smoother.do_refinement {
                smoother.refinement_num
            } else {
                0
            },
        }),
        ..raw_params(planner)
    }
}

/// What ours plans a scenario's starts and goals on: the scenario's cost grid, its
/// footprint, which is the padded footprint Smac reads and so padded by 0, and the
/// planner's settings with the smoother off and smoothed.
pub struct Planning {
    pub grid: CostGrid,
    pub footprint: PaddedFootprint,
    pub raw: PlannerParams,
    pub smoothed: PlannerParams,
}

/// The planning of the scenario `name` from its fields, Smac's goal tolerance of 0 checked
/// first.
pub fn planning(
    name: &str,
    grid: Grid,
    costs: &[u8],
    footprint: &[[f64; 2]],
    planner: &PlannerParameters,
    smoother: &SmootherParameters,
) -> Planning {
    assert_eq!(
        planner.tolerance, 0.0,
        "{name}: Smac plans with a goal tolerance of 0, as ours does"
    );
    Planning {
        grid: grid_of(grid, costs),
        footprint: padded(footprint, 0.0),
        raw: raw_params(planner),
        smoothed: smoothed_params(planner, smoother),
    }
}

/// The cost grid of `grid` with `costs`, a cost a cell, row by row from the first cell.
pub fn grid_of(grid: Grid, costs: &[u8]) -> CostGrid {
    CostGrid::from_costs(geometry_of(&grid), costs.to_vec()).expect("a cost a cell")
}

/// The cell of `grid` holding the position of `pose`, a scenario's start or goal.
pub fn cell_of(grid: &CostGrid, pose: PlanarPose) -> Cell {
    grid.geometry()
        .cell_of([pose.x(), pose.y()])
        .expect("the scenario's start and goal lie in its grid")
}

/// The difference of two headings, on the circle.
pub fn heading_difference(a: f64, b: f64) -> f64 {
    normalize_angle(a - b).abs()
}

/// Our failure that pairs with `outcome`, how Smac ended a plan from `start` to `goal` on
/// `grid`, or none for a path: `StartOccupied` at the start's cell, `GoalOccupied` at the
/// goal's cell, and `NoPath` for Smac's `NoValidPathCouldBeFound` and `PlannerTimedOut`.
pub fn failure_paired_with(
    grid: &CostGrid,
    outcome: Outcome,
    start: PlanarPose,
    goal: PlanarPose,
) -> Option<PlanError> {
    match outcome {
        Outcome::Path => None,
        Outcome::StartOccupied => Some(PlanError::StartOccupied(cell_of(grid, start))),
        Outcome::GoalOccupied => Some(PlanError::GoalOccupied(cell_of(grid, goal))),
        Outcome::NoValidPath | Outcome::TimedOut => Some(PlanError::NoPath),
    }
}

/// Whether a coordinate of ours is the reference's, bit for bit.
pub fn the_same_bits(ours: f64, theirs: f64) -> bool {
    ours.to_bits() == theirs.to_bits()
}

/// Whether a coordinate of ours lies within `SMOOTHED_M` of the reference's.
pub fn within_the_smoothed_bound(ours: f64, theirs: f64) -> bool {
    (ours - theirs).abs() <= SMOOTHED_M
}

/// Panics unless `ours` is `theirs`, the reference's path, pose for pose: each position the
/// reference's as `same_position` judges a coordinate, each heading within `HEADING_RAD` of
/// the reference's.
pub fn assert_the_references_path(
    what: &str,
    ours: &[PlanarPose],
    theirs: &[[f64; 3]],
    same_position: fn(f64, f64) -> bool,
) {
    assert_eq!(ours.len(), theirs.len(), "{what}: the path's length");
    for (i, (ours, theirs)) in ours.iter().zip(theirs).enumerate() {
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
