//! Path through poses. The reference is the loop of Nav2's planner server that plans
//! through poses (nav2_planner 1.5.2 `PlannerServer::computePlanThroughPoses`),
//! transliterated in the reference program over the Smac 2D reference's planners. On each
//! scenario's cost grid, it plans each start and goals leg by leg, the first leg from the
//! start and each later one from the last pose of the path so far, and joins the legs, once
//! with Smac's smoother off and once smoothed at the scenario's iteration bound. It gives
//! the joined path's poses, or the failure that ended the plan with the leg it ended at, or
//! that the plan has no goal.

use crate::smac_2d::{PlannerParameters, SmootherParameters};
use crate::{Grid, Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a path through poses scenario and of its reference output, which refuses
/// every other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "path_through_poses")]
    PathThroughPoses,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    grid: Grid,
    /// One row of cells a member, from the first row.
    costs: Vec<Vec<u8>>,
    footprint: Vec<[f64; 2]>,
    planner: PlannerParameters,
    smoother: SmootherParameters,
    plans: Vec<PlanInput>,
}

/// A start and the goals a plan passes through, in their order, each x and y in meters and
/// a heading in radians.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanInput {
    start: [f64; 3],
    goals: Vec<[f64; 3]>,
}

/// The reference output: one plan a start and goals of the scenario, in its order.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    plans: Vec<PlanRead>,
}

/// The plan of each planner.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanRead {
    raw: Planned,
    smoothed: Planned,
}

/// How a plan through poses ended: with the joined path, or with the exception that the
/// planner threw at a leg, the place of the leg's goal among the goals, from 0, or with the
/// server's refusal of a plan of no goal.
#[derive(Debug, PartialEq, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case", deny_unknown_fields)]
pub enum Planned {
    /// The poses of the joined path, each x, y and the heading its quaternion reads back.
    Path { poses: Vec<[f64; 3]> },
    /// Smac threw `StartOccupied` at the leg.
    StartOccupied { leg: usize },
    /// Smac threw `GoalOccupied` at the leg.
    GoalOccupied { leg: usize },
    /// Smac threw `NoValidPathCouldBeFound` at the leg.
    NoValidPath { leg: usize },
    /// The server threw `NoViapointsGiven`.
    NoViapointsGiven,
}

/// One plan: its start and goals as the scenario gives them, and how it ended with the
/// smoother off and smoothed.
pub struct Plan {
    pub start: [f64; 3],
    pub goals: Vec<[f64; 3]>,
    pub raw: Planned,
    pub smoothed: Planned,
}

/// A path through poses scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub grid: Grid,
    /// Every cell's cost, row by row from the first cell.
    pub costs: Vec<u8>,
    pub footprint: Vec<[f64; 2]>,
    pub planner: PlannerParameters,
    pub smoother: SmootherParameters,
    pub plans: Vec<Plan>,
}

impl Cases {
    /// Every path through poses scenario under `scenarios/`, in the order of their names,
    /// each paired with its reference output.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::PathThroughPoses)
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
        kind: ThisKind::PathThroughPoses,
        grid,
        costs,
        footprint,
        planner,
        smoother,
        plans,
    } = scenario;
    let Reference {
        kind: ThisKind::PathThroughPoses,
        plans: plans_read,
    } = reference;
    assert_eq!(
        plans.len(),
        plans_read.len(),
        "{name}: the reference planned every start and goals"
    );
    let plans = plans
        .into_iter()
        .zip(plans_read)
        .map(|(input, read)| Plan {
            start: input.start,
            goals: input.goals,
            raw: read.raw,
            smoothed: read.smoothed,
        })
        .collect();
    Cases {
        name,
        grid,
        costs: costs.into_iter().flatten().collect(),
        footprint,
        planner,
        smoother,
        plans,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "smac_2d", "grid": {"size_x": 1, "size_y": 1,
            "resolution": 1.0, "origin": [0.0, 0.0]}, "costs": [[0]], "footprint": [],
            "planner": {}, "smoother": {}, "plans": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn a_failure_holds_its_leg_and_a_path_its_poses() {
        let read = |text: &str| serde_json::from_str::<Planned>(text);
        assert_eq!(
            read(r#"{"outcome": "goal_occupied", "leg": 1}"#).expect("a failure reads"),
            Planned::GoalOccupied { leg: 1 }
        );
        assert_eq!(
            read(r#"{"outcome": "path", "poses": [[0.5, 1.0, 0.0]]}"#).expect("a path reads"),
            Planned::Path {
                poses: vec![[0.5, 1.0, 0.0]]
            }
        );
        assert!(read(r#"{"outcome": "path", "leg": 1}"#).is_err());
        assert!(read(r#"{"outcome": "goal_occupied", "poses": []}"#).is_err());
    }

    #[test]
    fn every_path_through_poses_scenario_pairs_with_its_reference() {
        let scenarios = Cases::load_all();
        assert!(
            !scenarios.is_empty(),
            "scenarios/ holds a path through poses scenario"
        );
        for cases in scenarios {
            assert!(!cases.plans.is_empty(), "{} holds a plan", cases.name);
            assert_eq!(
                cases.costs.len(),
                cases.grid.size_x as usize * cases.grid.size_y as usize,
                "{} holds a cost a cell",
                cases.name
            );
        }
    }
}
