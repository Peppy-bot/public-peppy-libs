//! Controller server. The reference is the cycle of Nav2's controller server (nav2_controller
//! 1.5.2 `ControllerServer::computeControl`) with the rule that ends a follow, transliterated
//! in the reference program over the pure pursuit reference's plugins: on the scene a
//! scenario names, a pure pursuit scenario's cost grid, footprint and plugin parameters, it
//! follows the scene's plan or the scenario's own from the follow's start, takes each step
//! at its own time with the base's pose and speed, and ends the follow at a goal reached,
//! at a failed progress check, and at a step with no valid command, at once with a failure
//! tolerance of 0 and once none has been valid for longer than a tolerance above 0. It gives
//! each step's record, as the pure pursuit reference gives it, up to the step that ends the
//! follow, and how the follow ends.

use crate::pure_pursuit::{Scene, Step, StepInput, StepRead, paired_steps, read_scene};
use crate::{Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a controller server scenario and of its reference output, which refuses
/// every other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "controller_server")]
    ControllerServer,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    /// The pure pursuit scenario whose cost grid, footprint, plugin parameters and plan the
    /// follow runs on, by its file name under `scenarios/`, without `.json`.
    scene: String,
    /// The plan the follow follows in place of its scene's, each pose x and y in meters and
    /// a heading in radians. Null follows the scene's plan; the field is required.
    #[serde(deserialize_with = "Option::deserialize")]
    plan: Option<Vec<[f64; 3]>>,
    /// The controller server's `failure_tolerance`, in seconds.
    failure_tolerance: f64,
    /// When the follow starts, in nanoseconds.
    start_ns: i64,
    steps: Vec<StepInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    /// One record a step of the scenario, in its order.
    steps: Vec<StepRead>,
    ends: Ends,
}

/// How a follow ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ends {
    /// The goal checker found the goal reached.
    Reached,
    /// The server threw `FailedToMakeProgress`: the progress checker's verdict.
    FailedToMakeProgress,
    /// The server threw `NoValidControl`: no valid command with a failure tolerance of 0.
    NoValidControl,
    /// The server threw `PatienceExceeded`: no valid command for longer than the failure
    /// tolerance.
    PatienceExceeded,
    /// The scenario's steps ran out with the follow going on.
    Steps,
}

/// A controller server scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub scene: Scene,
    /// The plan the follow follows: the scenario's own, or its scene's.
    pub plan: Vec<[f64; 3]>,
    pub failure_tolerance: f64,
    pub start_ns: i64,
    /// Each step as the reference ran it, the last one the step that ends the follow unless
    /// the steps ran out.
    pub steps: Vec<Step>,
    pub ends: Ends,
}

impl Cases {
    /// Every controller server scenario under `scenarios/`, in the order of their names,
    /// each paired with its scene and its reference output.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::ControllerServer)
            .into_iter()
            .map(|name| {
                let scenario = read_scenario(&name);
                let reference = read_reference(&name);
                pair(name, scenario, reference)
            })
            .collect()
    }
}

fn pair(name: String, scenario: Scenario, reference: Reference) -> Cases {
    let Scenario {
        kind: ThisKind::ControllerServer,
        scene,
        plan,
        failure_tolerance,
        start_ns,
        steps,
    } = scenario;
    let Reference {
        kind: ThisKind::ControllerServer,
        steps: steps_read,
        ends,
    } = reference;
    let (scene, scene_plan) = read_scene(&scene);
    Cases {
        steps: paired_steps(&name, &steps, steps_read),
        name,
        scene,
        plan: plan.unwrap_or(scene_plan),
        failure_tolerance,
        start_ns,
        ends,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pure_pursuit::Outcome;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "pure_pursuit", "scene": "pure_pursuit_open_floor",
            "plan": null, "failure_tolerance": 0.0, "start_ns": 0, "steps": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn a_scenario_names_its_plan_or_null() {
        let text = r#"{"kind": "controller_server", "scene": "pure_pursuit_open_floor",
            "failure_tolerance": 0.0, "start_ns": 0, "steps": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    // The last step's record holds what ends the follow: the goal reached, a failed
    // progress check, or no command. A follow whose steps run out ends at a step with
    // neither the goal reached nor a failed progress check.
    #[test]
    fn every_controller_server_scenario_pairs_with_its_reference() {
        let scenarios = Cases::load_all();
        assert!(
            !scenarios.is_empty(),
            "scenarios/ holds a controller server scenario"
        );
        for cases in scenarios {
            let last = cases
                .steps
                .last()
                .unwrap_or_else(|| panic!("{} holds a step", cases.name));
            let ended_as_recorded = match cases.ends {
                Ends::Reached => last.outcome == Outcome::GoalReached,
                Ends::FailedToMakeProgress => last.progress == Some(false),
                Ends::NoValidControl | Ends::PatienceExceeded => {
                    last.outcome == Outcome::NoValidControl
                }
                Ends::Steps => last.outcome != Outcome::GoalReached && last.progress != Some(false),
            };
            assert!(
                ended_as_recorded,
                "{}: the follow ends {:?} at a step that records {last:?}",
                cases.name, cases.ends
            );
        }
    }
}
