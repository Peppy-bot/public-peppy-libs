//! What the parity tests of the planner share: the planner's settings, the cost grid and
//! the poses of a scenario that Smac 2D plans on, and the bounds within which a path
//! agrees with Smac's.

use std::num::NonZeroU32;

use control_core::planar_pose::PlanarPose;
use frame_tree::arithmetic::normalize_angle;
use navigation_core::grid::{Cell, CostGrid};
use navigation_core::planner::{PlannerParams, SearchParams, SmootherParams};
use ros_reference::Grid;
use ros_reference::smac_2d::{PlannerParameters, SmootherParameters};

use super::clouds::geometry_of;
use super::finite::{multiplier, non_negative};

/// How far a smoothed pose may lie from Smac's, in meters: the ticket's bound.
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
