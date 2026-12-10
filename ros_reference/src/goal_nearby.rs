//! Goal nearby. The reference is the branch of Nav2's default trees that decides whether a
//! navigation keeps its path, its nodes of nav2_behavior_tree 1.5.2 loaded from their
//! packaged libraries: at each tick of a scenario, with the base's pose in tf and the tick's
//! path on the blackboard, a path other than the tick before's as a new plan of the planner,
//! IsGoalNearby is ticked in a tree of that one node, and TruncatePathLocal, at the trees'
//! values, in a tree of its own; ValidatePath's search of the truncated path for the pose
//! nearest the base (`IsPathValidService::findClosestPointIndex` of nav2_planner 1.5.2) is
//! transliterated in the reference program. It gives, for each tick, whether IsGoalNearby
//! finds the goal near, the index of the pose it found, the index where the truncated path
//! starts and the index where ValidatePath's check starts, each in the tick's path.

use crate::{Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a goal nearby scenario and of its reference output, which refuses every
/// other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "goal_nearby")]
    GoalNearby,
}

/// IsGoalNearby's proximity_threshold and max_robot_pose_search_dist, in meters, the paths,
/// each pose x and y in meters and a heading in radians, and the ticks, in one frame.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    proximity_threshold: f64,
    max_robot_pose_search_dist: f64,
    paths: Vec<Vec<[f64; 3]>>,
    ticks: Vec<TickInput>,
}

/// A tick: the index of its path among the scenario's, and the base's pose.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TickInput {
    path: usize,
    base: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    /// One record a tick of the scenario, in its order.
    ticks: Vec<TickRead>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TickRead {
    nearby: bool,
    closest: usize,
    local: usize,
    checked: usize,
}

/// One tick as the reference ran it.
pub struct Tick {
    /// The index of the tick's path among the scenario's.
    pub path: usize,
    pub base: [f64; 3],
    /// Whether IsGoalNearby found the goal near.
    pub nearby: bool,
    /// The index of the pose IsGoalNearby found, from which its next tick searches.
    pub closest: usize,
    /// The index where TruncatePathLocal's path starts.
    pub local: usize,
    /// The index where ValidatePath's check starts.
    pub checked: usize,
}

/// A goal nearby scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub proximity_threshold: f64,
    pub max_robot_pose_search_dist: f64,
    pub paths: Vec<Vec<[f64; 3]>>,
    pub ticks: Vec<Tick>,
}

impl Cases {
    /// Every goal nearby scenario under `scenarios/`, in the order of their names, each
    /// paired with its reference output.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::GoalNearby)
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
        kind: ThisKind::GoalNearby,
        proximity_threshold,
        max_robot_pose_search_dist,
        paths,
        ticks,
    } = scenario;
    let Reference {
        kind: ThisKind::GoalNearby,
        ticks: read,
    } = reference;
    assert_eq!(
        ticks.len(),
        read.len(),
        "{name}: the reference ran every tick"
    );
    let ticks = ticks
        .into_iter()
        .zip(read)
        .map(|(input, read)| Tick {
            path: input.path,
            base: input.base,
            nearby: read.nearby,
            closest: read.closest,
            local: read.local,
            checked: read.checked,
        })
        .collect();
    Cases {
        name,
        proximity_threshold,
        max_robot_pose_search_dist,
        paths,
        ticks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "passed_poses", "proximity_threshold": 4.0,
            "max_robot_pose_search_dist": 1.5, "paths": [], "ticks": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    // Each tick names a path of the scenario, and each index lies on that path, the check
    // starting no earlier than the truncated path.
    #[test]
    fn every_goal_nearby_scenario_pairs_with_its_reference() {
        let scenarios = Cases::load_all();
        assert!(
            !scenarios.is_empty(),
            "scenarios/ holds a goal nearby scenario"
        );
        for cases in scenarios {
            assert!(!cases.ticks.is_empty(), "{} holds a tick", cases.name);
            for (index, tick) in cases.ticks.iter().enumerate() {
                let poses = cases.paths.get(tick.path).map_or(0, Vec::len);
                assert!(
                    tick.closest < poses && tick.local <= tick.checked && tick.checked < poses,
                    "{} tick {index}: indices on the tick's path",
                    cases.name
                );
            }
        }
    }
}
