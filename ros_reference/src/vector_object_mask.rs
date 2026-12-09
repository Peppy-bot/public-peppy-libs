//! Vector object mask. The reference is Nav2's vector object server (nav2_map_server
//! 1.5.2): for each case of a scenario, it draws the case's polygons, filled, in their
//! order, with their values, on a map of the case's resolution and default value with the
//! case's overlay, the map grown to the polygons' bounds, and gives the map's size,
//! resolution in single precision, origin and values.

use crate::{Grid, Kind, read_reference, read_scenario, scenario_names};
use serde::Deserialize;

/// The `kind` of a vector object mask scenario and of its reference output, which refuses
/// every other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "vector_object_mask")]
    VectorObjectMask,
}

/// How the server puts a polygon's value on a cell, by its parameter `overlay_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Overlay {
    /// `OVERLAY_SEQ`: the polygon's value replaces the cell's.
    Seq,
    /// `OVERLAY_MAX`: the greater of the two.
    Max,
    /// `OVERLAY_MIN`: the lesser known value.
    Min,
}

/// A polygon the server draws: its value, -1 for unknown and 0 to 100 for the rest, and
/// its points, x and y in meters, in the map's frame.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Polygon {
    pub value: i8,
    pub points: Vec<[f64; 2]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseInput {
    resolution: f64,
    default_value: i8,
    overlay: Overlay,
    polygons: Vec<Polygon>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    cases: Vec<CaseInput>,
}

/// The map the server drew: its size, its resolution as the map holds it, in single
/// precision, its origin, and its values, one row of cells a member from the first row.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MaskRead {
    grid: Grid,
    values: Vec<Vec<i8>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    /// One map a case of the scenario, in its order.
    masks: Vec<MaskRead>,
}

/// A case: what the server drew on, and the map it drew.
pub struct Case {
    pub resolution: f64,
    pub default_value: i8,
    pub overlay: Overlay,
    pub polygons: Vec<Polygon>,
    /// The map's size, resolution and origin.
    pub grid: Grid,
    /// Every cell's value, row by row from the first cell.
    pub values: Vec<i8>,
}

/// A vector object mask scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub cases: Vec<Case>,
}

impl Cases {
    /// Every vector object mask scenario under `scenarios/`, in the order of their names,
    /// each paired with its reference output, a map a case.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::VectorObjectMask)
            .into_iter()
            .map(|name| {
                let Scenario {
                    kind: ThisKind::VectorObjectMask,
                    cases,
                } = read_scenario(&name);
                let Reference {
                    kind: ThisKind::VectorObjectMask,
                    masks,
                } = read_reference(&name);
                assert_eq!(
                    cases.len(),
                    masks.len(),
                    "{name}: the server drew a map a case"
                );
                let cases = cases
                    .into_iter()
                    .zip(masks)
                    .enumerate()
                    .map(|(index, (input, read))| {
                        assert_eq!(
                            read.values.len(),
                            read.grid.size_y as usize,
                            "{name} case {index}: the map holds a row of values a row of cells"
                        );
                        let values: Vec<i8> = read.values.into_iter().flatten().collect();
                        assert_eq!(
                            values.len(),
                            read.grid.size_x as usize * read.grid.size_y as usize,
                            "{name} case {index}: the map holds a value a cell"
                        );
                        Case {
                            resolution: input.resolution,
                            default_value: input.default_value,
                            overlay: input.overlay,
                            polygons: input.polygons,
                            grid: read.grid,
                            values,
                        }
                    })
                    .collect();
                Cases { name, cases }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "inflation", "cases": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn every_vector_object_mask_scenario_pairs_with_its_reference() {
        let all = Cases::load_all();
        assert!(
            !all.is_empty(),
            "scenarios/ holds a vector object mask scenario"
        );
        for cases in all {
            assert!(!cases.cases.is_empty(), "{} holds a case", cases.name);
            for case in &cases.cases {
                assert_eq!(
                    f64::from(case.resolution as f32),
                    case.grid.resolution,
                    "{}: the map holds the case's resolution in single precision",
                    cases.name
                );
            }
        }
    }
}
