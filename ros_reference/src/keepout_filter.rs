//! Keepout filter. The reference is Nav2's keepout filter (nav2_costmap_2d 1.5.2): for each
//! case of a scenario, configured with the case's parameters, it filters the scenario's
//! cost grid with the mask the case names, in the grid's frame or in a frame the case
//! places the grid's in, over the case's window, the base at the case's pose, and gives
//! whether it found the base on a lethal mask cell and the costs after the filter.

use crate::{Grid, Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a keepout filter scenario and of its reference output, which refuses every
/// other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "keepout_filter")]
    KeepoutFilter,
}

/// The filter's parameters, by Nav2's names.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilterParameters {
    pub enabled: bool,
    pub filter_info_topic: String,
    pub transform_tolerance: f64,
    pub override_lethal_cost: bool,
    pub lethal_override_cost: i64,
}

/// A mask: an occupancy grid, its cell side in single precision, and its values, one row
/// of cells a member from the first row, -1 for unknown and 0 to 100 for the rest.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskInput {
    pub grid: Grid,
    pub values: Vec<Vec<i8>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseInput {
    filter: FilterParameters,
    /// The index of the case's mask among the scenario's.
    mask: usize,
    /// The grid's frame placed in the mask's, x, y and a yaw; null for the mask in the
    /// grid's frame, and the field is required.
    #[serde(deserialize_with = "Option::deserialize")]
    mask_from_grid: Option<[f64; 3]>,
    /// The cells the filter runs over, `[min_i, min_j, max_i, max_j]`, each maximum
    /// excluded.
    window: [u32; 4],
    /// The base's pose in the grid's frame, x, y and a yaw.
    base: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    grid: Grid,
    /// One row of cells a member, from the first row.
    costs: Vec<Vec<u8>>,
    masks: Vec<MaskInput>,
    cases: Vec<CaseInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseRead {
    pose_lethal: bool,
    costs: Vec<Vec<u8>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    /// One record a case of the scenario, in its order.
    cases: Vec<CaseRead>,
}

/// A case: the filter's parameters, its mask and where it lies, its window and the base,
/// and what the filter gave.
pub struct Case {
    pub filter: FilterParameters,
    pub mask: MaskInput,
    pub mask_from_grid: Option<[f64; 3]>,
    pub window: [u32; 4],
    pub base: [f64; 3],
    /// Whether the filter found the base on a lethal mask cell.
    pub pose_lethal: bool,
    /// Every cell's cost after the filter, row by row from the first cell.
    pub filtered: Vec<u8>,
}

/// A keepout filter scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub grid: Grid,
    /// Every cell's cost before the filter, row by row from the first cell.
    pub costs: Vec<u8>,
    pub cases: Vec<Case>,
}

impl Cases {
    /// Every keepout filter scenario under `scenarios/`, in the order of their names, each
    /// paired with its reference output, a record a case.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::KeepoutFilter)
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
        kind: ThisKind::KeepoutFilter,
        grid,
        costs,
        masks,
        cases,
    } = scenario;
    let Reference {
        kind: ThisKind::KeepoutFilter,
        cases: cases_read,
    } = reference;
    assert_eq!(
        cases.len(),
        cases_read.len(),
        "{name}: the reference filtered every case"
    );
    let cases = cases
        .into_iter()
        .zip(cases_read)
        .enumerate()
        .map(|(index, (input, read))| {
            assert_eq!(
                read.costs.len(),
                costs.len(),
                "{name} case {index}: the filtered grid holds every row"
            );
            let mask = masks
                .get(input.mask)
                .unwrap_or_else(|| panic!("{name} case {index}: no mask {}", input.mask))
                .clone();
            Case {
                filter: input.filter,
                mask,
                mask_from_grid: input.mask_from_grid,
                window: input.window,
                base: input.base,
                pose_lethal: read.pose_lethal,
                filtered: read.costs.into_iter().flatten().collect(),
            }
        })
        .collect();
    Cases {
        name,
        grid,
        costs: costs.into_iter().flatten().collect(),
        cases,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "inflation", "grid": {"size_x": 1, "size_y": 1,
            "resolution": 1.0, "origin": [0.0, 0.0]}, "costs": [[0]], "masks": [],
            "cases": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn every_keepout_filter_scenario_pairs_with_its_reference() {
        let all = Cases::load_all();
        assert!(
            !all.is_empty(),
            "scenarios/ holds a keepout filter scenario"
        );
        for cases in all {
            assert!(!cases.cases.is_empty(), "{} holds a case", cases.name);
            for case in &cases.cases {
                assert_eq!(case.filtered.len(), cases.costs.len(), "{}", cases.name);
            }
        }
    }
}
