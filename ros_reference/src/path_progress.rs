//! Path progress. The reference is the distance left along a navigation's path that Nav2's
//! navigators give in their feedback (`NavigateThroughPosesNavigator::onLoop` of
//! nav2_bt_navigator 1.5.2), transliterated in the reference program over the packaged
//! functions of nav2_util 1.5.2 that it calls, with the navigator's search window, for one
//! navigation from its start: at each tick of a scenario, the tick's path, or none, and the
//! base's pose. It gives, for each tick, the index of the segment the distance runs from,
//! and the distance, or none where the navigator gives none.

use crate::path_through_poses::GivenOrPlanned;
use crate::{Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a path progress scenario and of its reference output, which refuses every
/// other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "path_progress")]
    PathProgress,
}

/// The navigator's search_window, in meters, the paths, each pose x and y in meters and a
/// heading in radians, each given or named by `planned_by`, and the ticks, in one frame.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    search_window: f64,
    paths: Vec<GivenOrPlanned<Vec<[f64; 3]>>>,
    ticks: Vec<TickInput>,
}

/// A tick: the index of its path among the scenario's, or null for a tick with no path,
/// and the base's pose.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TickInput {
    #[serde(deserialize_with = "Option::deserialize")]
    path: Option<usize>,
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
    start_index: usize,
    #[serde(deserialize_with = "Option::deserialize")]
    distance_remaining: Option<f64>,
}

/// One tick as the reference ran it.
pub struct Tick {
    /// The index of the tick's path among the scenario's, none for a tick with no path.
    pub path: Option<usize>,
    pub base: [f64; 3],
    /// The index of the segment the distance runs from, which the next tick searches from.
    pub start_index: usize,
    /// The distance left along the path, in meters, none where the navigator gives none.
    pub distance_remaining: Option<f64>,
}

/// A path progress scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub search_window: f64,
    pub paths: Vec<Vec<[f64; 3]>>,
    pub ticks: Vec<Tick>,
}

impl Cases {
    /// Every path progress scenario under `scenarios/`, in the order of their names, each
    /// paired with its reference output.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::PathProgress)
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
        kind: ThisKind::PathProgress,
        search_window,
        paths,
        ticks,
    } = scenario;
    let Reference {
        kind: ThisKind::PathProgress,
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
            start_index: read.start_index,
            distance_remaining: read.distance_remaining,
        })
        .collect();
    Cases {
        name,
        search_window,
        paths: paths.into_iter().map(GivenOrPlanned::path).collect(),
        ticks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "goal_nearby", "search_window": 2.0, "paths": [], "ticks": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn a_tick_names_its_path_or_null() {
        let text = r#"{"kind": "path_progress", "search_window": 2.0, "paths": [],
            "ticks": [{"base": [0.0, 0.0, 0.0]}]}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    // A tick with a path gives a distance from a segment of it, and a tick with none gives
    // none.
    #[test]
    fn every_path_progress_scenario_pairs_with_its_reference() {
        let scenarios = Cases::load_all();
        assert!(
            !scenarios.is_empty(),
            "scenarios/ holds a path progress scenario"
        );
        for cases in scenarios {
            assert!(!cases.ticks.is_empty(), "{} holds a tick", cases.name);
            for (index, tick) in cases.ticks.iter().enumerate() {
                let path = tick.path.map(|path| cases.paths[path].len());
                let consistent = match (path, tick.distance_remaining) {
                    (Some(poses), Some(distance)) => tick.start_index < poses && distance >= 0.0,
                    (None, None) => true,
                    _ => false,
                };
                assert!(
                    consistent,
                    "{} tick {index}: the record of its path",
                    cases.name
                );
            }
        }
    }
}
