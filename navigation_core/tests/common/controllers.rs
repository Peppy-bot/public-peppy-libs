//! The controller's settings, the grids and the plans that the suites of the
//! controller and of the follow drive on.

use control_core::planar_pose::PlanarPose;
use control_core::twist::PlanarTwist;
use navigation_core::PaddedFootprint;
use navigation_core::controller::{Lookahead, PurePursuitParams};
use navigation_core::goal_checker::GoalCheckerParams;
use navigation_core::grid::{CostGrid, FREE, GridGeometry};
use navigation_core::inflation::{Inflation, InflationParams};
use navigation_core::path_handler::PathHandlerParams;

use super::finite::{non_negative, positive};
use super::footprints::padded;
use super::poses::planar;

/// The forward speed of a straight arc far from obstacles, in m/s.
pub const MAX_SPEED: f64 = 0.5;
/// The arc radius below which the speed falls with the curvature, in m.
pub const MIN_RADIUS: f64 = 0.9;

pub fn params() -> PurePursuitParams {
    PurePursuitParams {
        max_linear_vel_m_s: positive(MAX_SPEED),
        lookahead: Lookahead::Fixed(positive(0.3)),
        rotate_to_heading_angular_vel_rad_s: positive(1.8),
        rotate_to_heading_min_angle_rad: non_negative(0.785),
        max_angular_accel_rad_s2: positive(3.2),
        min_approach_linear_velocity_m_s: positive(0.05),
        approach_velocity_scaling_dist_m: non_negative(0.6),
        regulated_linear_scaling_min_radius_m: non_negative(MIN_RADIUS),
        regulated_linear_scaling_min_speed_m_s: non_negative(0.05),
        cost_scaling_dist_m: positive(0.6),
        cost_scaling_gain: non_negative(1.0),
        max_allowed_time_to_collision_up_to_carrot_s: non_negative(1.0),
        min_distance_to_obstacle_m: None,
        controller_frequency_hz: positive(20.0),
    }
}

/// The inflation of the grids the controller drives on: Nav2's defaults.
pub fn inflation() -> Inflation {
    inflation_scaled_by(3.0)
}

/// The inflation of Nav2's default radius whose cost falls by `cost_scaling_factor`.
pub fn inflation_scaled_by(cost_scaling_factor: f64) -> Inflation {
    Inflation::parse(
        InflationParams {
            inflation_radius_m: non_negative(0.55),
            cost_scaling_factor: non_negative(cost_scaling_factor),
        },
        &footprint(),
    )
    .expect("Nav2's radius covers the footprint's inscribed radius")
}

fn footprint() -> PaddedFootprint {
    padded(
        &[[-0.15, -0.1], [0.15, -0.1], [0.15, 0.1], [-0.15, 0.1]],
        0.0,
    )
}

pub fn goal_checker() -> GoalCheckerParams {
    GoalCheckerParams {
        xy_goal_tolerance_m: non_negative(0.25),
        xy_goal_tolerance_buffer_m: non_negative(0.0),
        yaw_goal_tolerance_rad: non_negative(0.25),
        path_length_tolerance_m: non_negative(1.0),
    }
}

/// A free grid of 12 m a side about the origin, in cells of 5 cm.
pub fn free_grid() -> CostGrid {
    let geometry = GridGeometry::new(240, 240, positive(0.05), [-6.0, -6.0]).expect("a grid");
    CostGrid::filled(geometry, FREE)
}

/// `grid` with `cost` over the cells whose centers lie in the rectangle
/// from `low` to `high`.
pub fn with_block(grid: &CostGrid, low: [f64; 2], high: [f64; 2], cost: u8) -> CostGrid {
    let geometry = grid.geometry();
    let costs = geometry
        .cells()
        .map(|cell| {
            let [x, y] = geometry.center_of(cell);
            let inside = (low[0]..=high[0]).contains(&x) && (low[1]..=high[1]).contains(&y);
            if inside { cost } else { grid.cost(cell) }
        })
        .collect();
    CostGrid::from_costs(geometry, costs).expect("the same grid")
}

/// The path handler's settings: a search of 3 m and a pruned plan of 2 m.
pub fn path_handler() -> PathHandlerParams {
    PathHandlerParams {
        max_robot_pose_search_dist_m: non_negative(3.0),
        prune_distance_m: non_negative(2.0),
    }
}

/// A straight plan from the origin along +X, `length` long, in steps of
/// 5 cm.
pub fn straight(length: f64) -> Vec<PlanarPose> {
    let steps = (length / 0.05).round() as u32;
    (0..=steps)
        .map(|i| planar(f64::from(i) * 0.05, 0.0, 0.0))
        .collect()
}

pub fn origin() -> PlanarPose {
    planar(0.0, 0.0, 0.0)
}

/// A base's velocity of `linear` m/s ahead and `angular` rad/s.
pub fn moving(linear: f64, angular: f64) -> PlanarTwist {
    PlanarTwist::new(linear, 0.0, angular).expect("finite")
}
