//! What the parity tests of the controller and of the follow share: the settings of each
//! of Nav2's controller server plugins, the inflation and the cost grid of a pure pursuit
//! scenario's scene, and the bound within which a command agrees with Nav2's.

use navigation_core::PaddedFootprint;
use navigation_core::controller::{Lookahead, PurePursuitParams, VelocityScaledLookahead};
use navigation_core::goal_checker::GoalCheckerParams;
use navigation_core::grid::CostGrid;
use navigation_core::inflation::{Inflation, InflationParams};
use navigation_core::path_handler::PathHandlerParams;
use navigation_core::progress_checker::ProgressCheckerParams;
use ros_reference::pure_pursuit::Scene;

use super::finite::{non_negative, positive};
use super::planners::grid_of;

/// How far a forward speed or a turn rate may lie from Nav2's.
pub const BOUND: f64 = 1e-9;

/// The port's parameters for the controller of `scene`, the scene of the scenario `name`,
/// Nav2's switches the port holds fixed checked first.
pub fn controller_params(name: &str, scene: &Scene) -> PurePursuitParams {
    let c = &scene.controller;
    assert!(
        c.use_rotate_to_heading
            && c.use_regulated_linear_velocity_scaling
            && c.use_cost_regulated_linear_velocity_scaling
            && c.use_collision_detection
            && !c.allow_reversing
            && !c.use_fixed_curvature_lookahead
            && !c.interpolate_curvature_after_goal
            && !c.use_dynamic_window
            && !c.allow_obstacle_checking_beyond_goal
            && !c.use_cancel_deceleration
            && scene.track_unknown_space,
        "{name}: the scenario runs the controller as the port does: rotation to heading, both \
         regulations and collision detection on; reversing, the fixed curvature lookahead, \
         the dynamic window and the cancel deceleration off; on a grid that tracks unknown \
         cells, as every grid compose makes does"
    );
    let lookahead = if c.use_velocity_scaled_lookahead_dist {
        Lookahead::VelocityScaled(
            VelocityScaledLookahead::parse(
                positive(c.lookahead_time),
                non_negative(c.min_lookahead_dist),
                non_negative(c.max_lookahead_dist),
            )
            .expect("the scenario's lookahead bounds"),
        )
    } else {
        Lookahead::Fixed(positive(c.lookahead_dist))
    };
    PurePursuitParams {
        max_linear_vel_m_s: positive(c.max_linear_vel),
        lookahead,
        rotate_to_heading_angular_vel_rad_s: positive(c.rotate_to_heading_angular_vel),
        rotate_to_heading_min_angle_rad: non_negative(c.rotate_to_heading_min_angle),
        max_angular_accel_rad_s2: positive(c.max_angular_accel),
        min_approach_linear_velocity_m_s: positive(c.min_approach_linear_velocity),
        approach_velocity_scaling_dist_m: non_negative(c.approach_velocity_scaling_dist),
        regulated_linear_scaling_min_radius_m: non_negative(c.regulated_linear_scaling_min_radius),
        regulated_linear_scaling_min_speed_m_s: non_negative(c.regulated_linear_scaling_min_speed),
        cost_scaling_dist_m: positive(c.cost_scaling_dist),
        cost_scaling_gain: non_negative(c.cost_scaling_gain),
        max_allowed_time_to_collision_up_to_carrot_s: non_negative(
            c.max_allowed_time_to_collision_up_to_carrot,
        ),
        min_distance_to_obstacle_m: (c.min_distance_to_obstacle > 0.0)
            .then(|| positive(c.min_distance_to_obstacle)),
        controller_frequency_hz: positive(scene.controller_frequency),
    }
}

/// The inflation of a base of `footprint` at the scene's scaling factor, from which the
/// controller reads the footprint, for its arc check, and the footprint's inscribed radius
/// and the scaling factor, for its cost regulation. The controller reads no inflation
/// radius, and the scene's grid comes inflated, so the radius is the least an inflation
/// takes, the inscribed radius.
pub fn inflation(scene: &Scene, footprint: &PaddedFootprint) -> Inflation {
    Inflation::parse(
        InflationParams {
            inflation_radius_m: non_negative(footprint.inscribed_radius_m()),
            cost_scaling_factor: non_negative(scene.controller.inflation_cost_scaling_factor),
        },
        footprint,
    )
    .expect("an inflation of the inscribed radius")
}

/// The goal checker's settings of `scene`, the scene of the scenario `name`.
pub fn goal_checker(name: &str, scene: &Scene) -> GoalCheckerParams {
    let g = &scene.goal_checker;
    assert!(
        g.stateful && !g.symmetric_yaw_tolerance,
        "{name}: the goal checker is stateful, its yaw tolerance one-sided"
    );
    GoalCheckerParams {
        xy_goal_tolerance_m: non_negative(g.xy_goal_tolerance),
        xy_goal_tolerance_buffer_m: non_negative(g.xy_goal_tolerance_buffer),
        yaw_goal_tolerance_rad: non_negative(g.yaw_goal_tolerance),
        path_length_tolerance_m: non_negative(g.path_length_tolerance),
    }
}

/// The path handler's settings of `scene`, the scene of the scenario `name`.
pub fn path_handler(name: &str, scene: &Scene) -> PathHandlerParams {
    let p = &scene.path_handler;
    assert!(
        !p.reject_unit_path && !p.enforce_path_inversion && !p.enforce_path_rotation,
        "{name}: the path handler takes a plan of one pose and enforces no inversion or rotation"
    );
    PathHandlerParams {
        max_robot_pose_search_dist_m: non_negative(p.max_robot_pose_search_dist),
        prune_distance_m: non_negative(p.prune_distance),
    }
}

/// The progress checker's settings of `scene`.
pub fn progress_checker(scene: &Scene) -> ProgressCheckerParams {
    ProgressCheckerParams {
        required_movement_m: non_negative(scene.progress_checker.required_movement_radius),
        movement_time_allowance_s: non_negative(scene.progress_checker.movement_time_allowance),
    }
}

/// The cost grid of `scene`.
pub fn grid(scene: &Scene) -> CostGrid {
    grid_of(scene.grid, &scene.costs)
}
