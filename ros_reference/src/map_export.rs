//! Map export. The reference is Nav2's map saver: it writes each occupancy grid of a
//! scenario as a trinary map (`nav2_map_server::saveMapToFile`), and gives the bytes of
//! the image and the text of the description it wrote, and the grid that map_server's
//! loader (`nav2_map_server::loadMapFromYaml`) reads back from them: its size, resolution
//! and origin, and the SHA-256 digest of its cells ([`cells_digest`]), which stands for
//! cells that repeat the scenario's.

use crate::{Kind, read_reference, read_scenario, scenario_names, sha256_hex};
use serde::Deserialize;

/// The `kind` of a map export scenario and of its reference output, which refuses every
/// other kind.
#[derive(Deserialize)]
enum ThisKind {
    #[serde(rename = "map_export")]
    MapExport,
}

/// An occupancy grid as a map's message holds it: its size in cells, the side of a cell
/// (m) in single precision, the corner of its first cell and its heading, `[x, y, yaw]`
/// (m, rad), and each cell row by row from the first, -1 for unknown and 0 to 100.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
    pub resolution: f32,
    pub origin: [f64; 3],
    pub cells: Vec<i8>,
}

/// The map saver's thresholds and the grids it writes.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenario {
    kind: ThisKind,
    free_thresh: f64,
    occupied_thresh: f64,
    grids: Vec<Grid>,
}

/// The files the map saver wrote for a grid, and the grid the loader read back from them.
#[derive(Debug, Clone, PartialEq)]
pub struct Export {
    /// The bytes of the image (`map.pgm`).
    pub image: Vec<u8>,
    /// The text of the description (`map.yaml`).
    pub description: String,
    pub loaded: Loaded,
}

/// The files the map saver wrote for a grid, as the reference output records them.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    image: Vec<u8>,
    description: String,
}

/// The grid map_server's loader read from a map's files: its size in cells, the side of a
/// cell (m) in single precision and the corner of its first cell and its heading,
/// `[x, y, yaw]` (m, rad), as the description gives them, and the digest of its cells.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Loaded {
    pub width: u32,
    pub height: u32,
    pub resolution: f64,
    pub origin: [f64; 3],
    /// [`cells_digest`] of the loaded cells.
    pub cells_sha256: String,
}

/// The SHA-256 digest of `cells`, each a byte, row by row from the first cell, in
/// lowercase hexadecimal: the digest the reference gives the cells the loader read.
pub fn cells_digest(cells: &[i8]) -> String {
    let bytes: Vec<u8> = cells.iter().map(|&cell| cell.cast_unsigned()).collect();
    sha256_hex(&bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    kind: ThisKind,
    /// The files of each grid, in the grids' order.
    maps: Vec<Saved>,
    /// The grid the loader read from each grid's files, in the grids' order.
    loaded: Vec<Loaded>,
}

/// A map export scenario paired with its reference output.
pub struct Cases {
    /// The scenario's file name under `scenarios/`, without `.json`.
    pub name: String,
    pub free_thresh: f64,
    pub occupied_thresh: f64,
    /// Each grid with what the map saver wrote for it, in order.
    pub maps: Vec<(Grid, Export)>,
}

impl Cases {
    /// Every map export scenario under `scenarios/`, in the order of their names, each
    /// paired with its reference output, a map a grid.
    pub fn load_all() -> Vec<Self> {
        scenario_names(Kind::MapExport)
            .into_iter()
            .map(|name| {
                let Scenario {
                    kind: ThisKind::MapExport,
                    free_thresh,
                    occupied_thresh,
                    grids,
                } = read_scenario(&name);
                let Reference {
                    kind: ThisKind::MapExport,
                    maps,
                    loaded,
                } = read_reference(&name);
                assert_eq!(
                    grids.len(),
                    maps.len(),
                    "{name}: the map saver wrote every grid"
                );
                assert_eq!(
                    grids.len(),
                    loaded.len(),
                    "{name}: the loader read every map"
                );
                let exports =
                    maps.into_iter()
                        .zip(loaded)
                        .map(|(Saved { image, description }, loaded)| Export {
                            image,
                            description,
                            loaded,
                        });
                Cases {
                    name,
                    free_thresh,
                    occupied_thresh,
                    maps: grids.into_iter().zip(exports).collect(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The digest of no cells is SHA-256's of no bytes, and a cell of -1 is the byte 0xff.
    #[test]
    fn the_cells_digest_is_sha256_of_a_byte_a_cell() {
        assert_eq!(
            cells_digest(&[]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(cells_digest(&[-1, 0, 100]), sha256_hex(&[0xff, 0x00, 0x64]));
    }

    #[test]
    fn a_scenario_of_another_kind_is_refused() {
        let text = r#"{"kind": "occupancy", "free_thresh": 0.25, "occupied_thresh": 0.65,
                       "grids": []}"#;
        assert!(serde_json::from_str::<Scenario>(text).is_err());
    }

    #[test]
    fn every_map_export_scenario_pairs_with_its_reference() {
        let all = Cases::load_all();
        assert!(!all.is_empty(), "scenarios/ holds a map export scenario");
        for cases in all {
            assert!(!cases.maps.is_empty(), "{} holds a grid", cases.name);
            for (grid, export) in &cases.maps {
                assert_eq!(
                    (export.loaded.width, export.loaded.height),
                    (grid.width, grid.height),
                    "{}: the loader read a grid of the saved grid's size",
                    cases.name
                );
            }
        }
    }
}
