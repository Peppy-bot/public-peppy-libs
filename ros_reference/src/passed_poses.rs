//! Passed poses. The reference is Nav2's RemovePassedGoals node (nav2_behavior_tree 1.5.2),
//! loaded from its packaged library and ticked in a tree of that one node: at each tick of
//! a scenario, with the base's pose in tf, it drops the goals the base has passed from the
//! goals the tick before left, and gives the number of goals it leaves, the last of the
//! scenario's goals.

use crate::{Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a passed poses scenario and of its reference output, which refuses every
/// other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "passed_poses")]
    PassedPoses,
}

/// The node's radius, in meters, the goals in their order, and the base's pose at each
/// tick, each pose x and y in meters and a heading in radians, in one frame.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    radius: f64,
    goals: Vec<[f64; 3]>,
    ticks: Vec<[f64; 3]>,
}

/// The reference output: the number of goals left after each tick of the scenario, in its
/// order.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    remaining: Vec<usize>,
}

/// One tick: the base's pose as the scenario gives it, and the number of goals the node
/// leaves, the last of the scenario's goals.
pub struct Tick {
    pub base: [f64; 3],
    pub remaining: usize,
}

/// A passed poses scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub radius: f64,
    pub goals: Vec<[f64; 3]>,
    pub ticks: Vec<Tick>,
}

impl Cases {
    /// Every passed poses scenario under `scenarios/`, in the order of their names, each
    /// paired with its reference output.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::PassedPoses)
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
        kind: ThisKind::PassedPoses,
        radius,
        goals,
        ticks,
    } = scenario;
    let Reference {
        kind: ThisKind::PassedPoses,
        remaining,
    } = reference;
    assert_eq!(
        ticks.len(),
        remaining.len(),
        "{name}: the reference ran every tick"
    );
    let ticks = ticks
        .into_iter()
        .zip(remaining)
        .map(|(base, remaining)| Tick { base, remaining })
        .collect();
    Cases {
        name,
        radius,
        goals,
        ticks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "smac_2d", "radius": 0.5, "goals": [], "ticks": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    // A tick leaves at least one goal and no more than the tick before left.
    #[test]
    fn every_passed_poses_scenario_pairs_with_its_reference() {
        let scenarios = Cases::load_all();
        assert!(
            !scenarios.is_empty(),
            "scenarios/ holds a passed poses scenario"
        );
        for cases in scenarios {
            assert!(!cases.ticks.is_empty(), "{} holds a tick", cases.name);
            let left = cases.ticks.iter().map(|tick| tick.remaining);
            let before = std::iter::once(cases.goals.len()).chain(left.clone());
            assert!(
                left.zip(before)
                    .all(|(left, before)| 1 <= left && left <= before),
                "{}: each tick leaves a goal, of those the tick before left",
                cases.name
            );
        }
    }
}
