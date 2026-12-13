//! Pure pursuit. The reference is Nav2's regulated pure pursuit controller
//! (nav2_regulated_pure_pursuit_controller 1.5.2) as Nav2's controller server (nav2_controller
//! 1.5.2) runs it with its feasible path handler, simple goal checker and simple progress
//! checker: on each scenario's cost grid and footprint, following the scenario's plan, it
//! takes each step at its own time with the base's pose and speed, and gives the pruned
//! plan, whether the goal is reached, whether the base makes progress, and the command or
//! the exception that ended the step. Before a step, the controller takes each speed limit
//! the scenario gives there, as the controller server hands its controllers each limit it
//! takes (`ControllerServer::speedLimitCallback`). A scenario's grid, costs and plan are each
//! given, or named by `planned_by`, the path through poses scenario that plans them.

use crate::path_through_poses::GivenOrPlanned;
use crate::{Grid, Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a pure pursuit scenario and of its reference output, which refuses every
/// other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "pure_pursuit")]
    PurePursuit,
}

/// The controller's parameters, by Nav2's names: every parameter it declares.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControllerParameters {
    pub max_linear_vel: f64,
    pub min_linear_vel: f64,
    pub max_angular_vel: f64,
    pub min_angular_vel: f64,
    pub lookahead_dist: f64,
    pub min_lookahead_dist: f64,
    pub max_lookahead_dist: f64,
    pub lookahead_time: f64,
    pub rotate_to_heading_angular_vel: f64,
    pub use_velocity_scaled_lookahead_dist: bool,
    pub min_approach_linear_velocity: f64,
    pub approach_velocity_scaling_dist: f64,
    pub max_allowed_time_to_collision_up_to_carrot: f64,
    pub min_distance_to_obstacle: f64,
    pub use_regulated_linear_velocity_scaling: bool,
    pub use_cost_regulated_linear_velocity_scaling: bool,
    pub cost_scaling_dist: f64,
    pub cost_scaling_gain: f64,
    pub inflation_cost_scaling_factor: f64,
    pub regulated_linear_scaling_min_radius: f64,
    pub regulated_linear_scaling_min_speed: f64,
    pub use_fixed_curvature_lookahead: bool,
    pub curvature_lookahead_dist: f64,
    pub use_rotate_to_heading: bool,
    pub rotate_to_heading_min_angle: f64,
    pub max_linear_accel: f64,
    pub max_linear_decel: f64,
    pub max_angular_accel: f64,
    pub max_angular_decel: f64,
    pub use_cancel_deceleration: bool,
    pub cancel_deceleration: f64,
    pub allow_reversing: bool,
    pub interpolate_curvature_after_goal: bool,
    pub use_collision_detection: bool,
    pub use_dynamic_window: bool,
    pub allow_obstacle_checking_beyond_goal: bool,
}

/// The simple goal checker's parameters, by Nav2's names.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoalCheckerParameters {
    pub xy_goal_tolerance: f64,
    pub xy_goal_tolerance_buffer: f64,
    pub yaw_goal_tolerance: f64,
    pub path_length_tolerance: f64,
    pub stateful: bool,
    pub symmetric_yaw_tolerance: bool,
}

/// The simple progress checker's parameters, by Nav2's names.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgressCheckerParameters {
    pub required_movement_radius: f64,
    pub movement_time_allowance: f64,
}

/// The feasible path handler's parameters, by Nav2's names.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PathHandlerParameters {
    pub reject_unit_path: bool,
    pub max_robot_pose_search_dist: f64,
    pub prune_distance: f64,
    pub enforce_path_inversion: bool,
    pub enforce_path_rotation: bool,
    pub inversion_xy_tolerance: f64,
    pub inversion_yaw_tolerance: f64,
    pub minimum_rotation_angle: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    grid: GivenOrPlanned<Grid>,
    /// One row of cells a member, from the first row.
    costs: GivenOrPlanned<Vec<Vec<u8>>>,
    track_unknown_space: bool,
    footprint: Vec<[f64; 2]>,
    controller_frequency: f64,
    controller: ControllerParameters,
    goal_checker: GoalCheckerParameters,
    progress_checker: ProgressCheckerParameters,
    path_handler: PathHandlerParameters,
    /// Each pose x and y in meters and a heading in radians.
    plan: GivenOrPlanned<Vec<[f64; 3]>>,
    /// The speed limits the controller takes, each before the step it names.
    speed_limits: Vec<SpeedLimit>,
    steps: Vec<StepInput>,
}

/// A speed limit message: the index of the step the controller takes it before, and the
/// absolute limit in m/s, 0 for no limit (`setSpeedLimit` with `percentage` false).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeedLimit {
    pub before_step: usize,
    pub speed_limit: f64,
}

/// A step: when it runs, in nanoseconds, the base's pose, and its speed, linear x, linear y
/// and angular z.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StepInput {
    at_ns: i64,
    pose: [f64; 3],
    speed: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    inscribed_radius: f64,
    circumscribed_radius: f64,
    /// One record a step of the scenario, in its order.
    steps: Vec<StepRead>,
}

/// The record of a step as the reference gives it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StepRead {
    pruned: Vec<usize>,
    outcome: Outcome,
    /// Null when the step ended before the check; each field is required.
    #[serde(deserialize_with = "Option::deserialize")]
    goal_reached: Option<bool>,
    #[serde(deserialize_with = "Option::deserialize")]
    progress: Option<bool>,
    twist: Vec<f64>,
}

/// How a step ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The controller gave a command.
    Command,
    /// The goal checker found the goal reached, so no command ran.
    GoalReached,
    /// The controller threw `NoValidControl`: a contact along the arc ahead.
    NoValidControl,
    /// The controller threw `ControllerException`: the base off the grid.
    BaseOffGrid,
    /// The path handler threw `InvalidPath`: no pose of the plan ahead on the grid.
    PlanOffGrid,
}

/// One step as the reference ran it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub at_ns: i64,
    /// The base's pose as the scenario gives it.
    pub pose: [f64; 3],
    pub speed: [f64; 3],
    /// The index in the plan of the pruned plan's first pose, and its count of poses.
    pub pruned: Option<(usize, usize)>,
    pub outcome: Outcome,
    pub goal_reached: Option<bool>,
    pub progress: Option<bool>,
    /// The command, linear x, linear y and angular z.
    pub twist: Option<[f64; 3]>,
}

/// What the controller server's plugins run on in a pure pursuit scenario: its cost grid,
/// its footprint and the parameters of each plugin.
pub struct Scene {
    pub grid: Grid,
    /// Every cell's cost, row by row from the first cell.
    pub costs: Vec<u8>,
    pub track_unknown_space: bool,
    pub footprint: Vec<[f64; 2]>,
    pub controller_frequency: f64,
    pub controller: ControllerParameters,
    pub goal_checker: GoalCheckerParameters,
    pub progress_checker: ProgressCheckerParameters,
    pub path_handler: PathHandlerParameters,
}

/// A pure pursuit scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub scene: Scene,
    /// The footprint's radii as Nav2's layered cost map takes them.
    pub inscribed_radius: f64,
    pub circumscribed_radius: f64,
    pub plan: Vec<[f64; 3]>,
    pub speed_limits: Vec<SpeedLimit>,
    pub steps: Vec<Step>,
}

impl Cases {
    /// Every pure pursuit scenario under `scenarios/`, in the order of their names, each
    /// paired with its reference output.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::PurePursuit)
            .into_iter()
            .map(|name| {
                let scenario = read_scenario(&name);
                let reference = read_reference(&name);
                pair(name, scenario, reference)
            })
            .collect()
    }
}

/// What a pure pursuit scenario follows: its scene, its plan, its speed limits and its
/// steps.
struct Follow {
    scene: Scene,
    plan: Vec<[f64; 3]>,
    speed_limits: Vec<SpeedLimit>,
    steps: Vec<StepInput>,
}

/// The scene, the plan, the speed limits and the steps of `scenario`.
fn follow_of(scenario: Scenario) -> Follow {
    let Scenario {
        kind: ThisKind::PurePursuit,
        grid,
        costs,
        track_unknown_space,
        footprint,
        controller_frequency,
        controller,
        goal_checker,
        progress_checker,
        path_handler,
        plan,
        speed_limits,
        steps,
    } = scenario;
    let scene = Scene {
        grid: grid.grid(),
        costs: costs.costs().into_iter().flatten().collect(),
        track_unknown_space,
        footprint,
        controller_frequency,
        controller,
        goal_checker,
        progress_checker,
        path_handler,
    };
    Follow {
        scene,
        plan: plan.path(),
        speed_limits,
        steps,
    }
}

/// The scene and the plan of the pure pursuit scenario `name`, which a controller server
/// scenario names as the scene of its follow; the speed limits and the steps of `name`
/// belong to its own follow.
pub(crate) fn read_scene(name: &str) -> (Scene, Vec<[f64; 3]>) {
    let Follow { scene, plan, .. } = follow_of(read_scenario(name));
    (scene, plan)
}

/// The steps `steps` of the scenario `name`, each with the record the reference gives it,
/// `steps_read` in the same order.
pub(crate) fn paired_steps(
    name: &str,
    steps: &[StepInput],
    steps_read: Vec<StepRead>,
) -> Vec<Step> {
    assert_eq!(
        steps_read.len(),
        steps.len(),
        "{name}: the reference ran every step"
    );
    steps
        .iter()
        .zip(steps_read)
        .enumerate()
        .map(|(index, (input, read))| {
            let what = format!("{name} step {index}");
            let pruned = match read.pruned.as_slice() {
                &[first, count] => Some((first, count)),
                [] => None,
                other => {
                    panic!("{what}: a pruned plan is its first index and count, not {other:?}")
                }
            };
            let twist = match (read.outcome, read.twist.as_slice()) {
                (Outcome::Command, &[x, y, z]) => Some([x, y, z]),
                (Outcome::Command, other) => panic!("{what}: a command of {other:?}"),
                (_, []) => None,
                (outcome, other) => {
                    panic!("{what}: an outcome {outcome:?} with a command {other:?}")
                }
            };
            Step {
                at_ns: input.at_ns,
                pose: input.pose,
                speed: input.speed,
                pruned,
                outcome: read.outcome,
                goal_reached: read.goal_reached,
                progress: read.progress,
                twist,
            }
        })
        .collect()
}

fn pair(name: String, scenario: Scenario, reference: Reference) -> Cases {
    let Follow {
        scene,
        plan,
        speed_limits,
        steps,
    } = follow_of(scenario);
    assert!(
        speed_limits
            .iter()
            .all(|limit| limit.before_step < steps.len()),
        "{name}: each speed limit comes before a step"
    );
    let Reference {
        kind: ThisKind::PurePursuit,
        inscribed_radius,
        circumscribed_radius,
        steps: steps_read,
    } = reference;
    let steps = paired_steps(&name, &steps, steps_read);
    Cases {
        name,
        scene,
        inscribed_radius,
        circumscribed_radius,
        plan,
        speed_limits,
        steps,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "smac_2d", "grid": {"size_x": 1, "size_y": 1,
            "resolution": 1.0, "origin": [0.0, 0.0]}, "costs": [[0]]}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn every_pure_pursuit_scenario_pairs_with_its_reference() {
        let scenarios = Cases::load_all();
        assert!(
            !scenarios.is_empty(),
            "scenarios/ holds a pure pursuit scenario"
        );
        for cases in scenarios {
            assert!(
                cases
                    .steps
                    .iter()
                    .any(|step| step.outcome == Outcome::Command),
                "{} gives a command",
                cases.name
            );
            assert_eq!(
                cases.scene.costs.len(),
                cases.scene.grid.size_x as usize * cases.scene.grid.size_y as usize,
                "{} holds a cost a cell",
                cases.name
            );
        }
    }
}
