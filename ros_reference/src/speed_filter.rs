//! Speed filter. The reference is Nav2's speed filter (nav2_costmap_2d 1.5.2) with absolute
//! limits: for each case of a scenario, configured with the case's parameters, on the
//! scenario's mask, it runs the case's updates in order, each a new path, one of the
//! scenario's paths named by its index, or none, the base's pose and its measured speed, and
//! gives the filter's limit after each update.

use crate::{Kind, OccupancyMask, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a speed filter scenario and of its reference output, which refuses every
/// other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "speed_filter")]
    SpeedFilter,
}

/// The filter's parameters, by Nav2's names.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilterParameters {
    pub enabled: bool,
    pub filter_info_topic: String,
    pub transform_tolerance: f64,
    pub speed_limit_topic: String,
    pub enable_path_lookahead: bool,
    pub max_decel: f64,
    pub min_lookahead: f64,
    pub max_lookahead: f64,
    pub path_topic: String,
    pub odom_topic: String,
}

/// An update as the scenario gives it, its path named by the path's index among the
/// scenario's.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateInput {
    /// Null for no new path; the field is required.
    #[serde(deserialize_with = "Option::deserialize")]
    path: Option<usize>,
    pose: [f64; 3],
    speed: f64,
}

/// An update: the path the filter takes before it, poses x, y and a yaw, or none, the
/// base's pose, x, y and a yaw, and its measured speed in m/s.
#[derive(Debug, Clone, PartialEq)]
pub struct Update {
    pub path: Option<Vec<[f64; 3]>>,
    pub pose: [f64; 3],
    pub speed: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseInput {
    filter: FilterParameters,
    /// The absolute limit's base and multiplier, in single precision, as the filter's info
    /// message holds them.
    base: f64,
    multiplier: f64,
    updates: Vec<UpdateInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    /// The speed mask: -1 for unknown, 0 for no limit and 1 to 100 for a limit.
    mask: OccupancyMask,
    /// The paths the cases' updates send, each poses x, y and a yaw.
    paths: Vec<Vec<[f64; 3]>>,
    cases: Vec<CaseInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseRead {
    limits: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    /// One record a case of the scenario, in its order.
    cases: Vec<CaseRead>,
}

/// A case: the filter's parameters, the limit's base and multiplier, and each update with
/// the limit the filter gave after it, in m/s, 0 for no limit.
pub struct Case {
    pub filter: FilterParameters,
    pub base: f64,
    pub multiplier: f64,
    pub updates: Vec<(Update, f64)>,
}

/// A speed filter scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub mask: OccupancyMask,
    pub cases: Vec<Case>,
}

impl Cases {
    /// Every speed filter scenario under `scenarios/`, in the order of their names, each
    /// paired with its reference output, a limit an update.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::SpeedFilter)
            .into_iter()
            .map(|name| {
                let Scenario {
                    kind: ThisKind::SpeedFilter,
                    mask,
                    paths,
                    cases,
                } = read_scenario(&name);
                let Reference {
                    kind: ThisKind::SpeedFilter,
                    cases: cases_read,
                } = read_reference(&name);
                assert_eq!(
                    cases.len(),
                    cases_read.len(),
                    "{name}: the reference ran every case"
                );
                let cases = cases
                    .into_iter()
                    .zip(cases_read)
                    .enumerate()
                    .map(|(index, (input, read))| {
                        assert_eq!(
                            input.updates.len(),
                            read.limits.len(),
                            "{name} case {index}: the reference gave a limit an update"
                        );
                        let updates = input
                            .updates
                            .into_iter()
                            .map(|update| update_of(&name, index, &paths, update))
                            .zip(read.limits)
                            .collect();
                        Case {
                            filter: input.filter,
                            base: input.base,
                            multiplier: input.multiplier,
                            updates,
                        }
                    })
                    .collect();
                Cases { name, mask, cases }
            })
            .collect()
    }
}

/// The update of `input`, an update of case `index` of scenario `name`, with the path of
/// `paths` it names.
fn update_of(name: &str, index: usize, paths: &[Vec<[f64; 3]>], input: UpdateInput) -> Update {
    let path = input.path.map(|path| {
        paths
            .get(path)
            .unwrap_or_else(|| panic!("{name} case {index}: no path {path}"))
            .clone()
    });
    Update {
        path,
        pose: input.pose,
        speed: input.speed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "keepout_filter", "mask": {"grid": {"size_x": 1,
            "size_y": 1, "resolution": 1.0, "origin": [0.0, 0.0]}, "values": [[0]]},
            "paths": [], "cases": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn every_speed_filter_scenario_pairs_with_its_reference() {
        let all = Cases::load_all();
        assert!(!all.is_empty(), "scenarios/ holds a speed filter scenario");
        for cases in all {
            assert!(!cases.cases.is_empty(), "{} holds a case", cases.name);
        }
    }
}
