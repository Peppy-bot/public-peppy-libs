//! Parity with Nav2 1.5.2's map saver and map server. For each grid of the map export
//! scenarios, `OccupancyGrid::map_saver_files` gives the bytes of the image and the text of
//! the description that `nav2_map_server::saveMapToFile` wrote as a trinary map, byte for
//! byte, and the grid that map_server's loader (`loadMapFromYaml`) reads back from those
//! files holds the saved grid's cells, cell for cell, and lies where the saved grid lies
//! within the description's three decimals. The map saver writes text and whole pixels, and
//! the loader reads them, with no arithmetic that rounds by architecture, so the test
//! compares on every architecture.

use mapping_core::{CellState, OccupancyGrid};
use ros_reference::map_export::{Cases, Grid, cells_digest};

/// The image file that the reference's description names.
const IMAGE_FILE: &str = "map.pgm";
/// How far the description's three decimals put a number from the one it rounds.
const DESCRIPTION_ROUNDING: f64 = 5e-4;

fn occupancy_grid(name: &str, grid: &Grid) -> OccupancyGrid {
    let [x, y, yaw] = grid.origin;
    assert_eq!(yaw, 0.0, "{name}: a map's grid lies along its map frame");
    let cells = grid
        .cells
        .iter()
        .map(|&cell| match cell {
            -1 => CellState::Unknown,
            0 => CellState::Free,
            100 => CellState::Occupied,
            other => panic!("{name}: a map's grid holds no cell {other}"),
        })
        .collect();
    OccupancyGrid::from_cells(
        grid.width,
        grid.height,
        f64::from(grid.resolution),
        [x, y],
        cells,
    )
    .unwrap_or_else(|e| panic!("{name}: {e}"))
}

#[test]
fn each_grid_exports_as_the_map_saver_writes_it() {
    let all = Cases::load_all();
    assert!(!all.is_empty(), "the harness holds a map export scenario");
    for cases in all {
        assert_eq!(
            (cases.free_thresh, cases.occupied_thresh),
            (0.25, 0.65),
            "{}: the map saver's thresholds when its caller sets none",
            cases.name
        );
        for (index, (grid, export)) in cases.maps.iter().enumerate() {
            let files = occupancy_grid(&cases.name, grid).map_saver_files(IMAGE_FILE);
            assert_eq!(
                files.description, export.description,
                "{} grid {index}: the description",
                cases.name
            );
            assert_eq!(
                files.image, export.image,
                "{} grid {index}: the image",
                cases.name
            );
        }
    }
}

// The loader reads back each saved grid's cells, a cell for each of the scenario's, and its
// size; its resolution and origin are the saved grid's to the description's three decimals.
#[test]
fn each_saved_map_loads_back_as_its_grid() {
    let all = Cases::load_all();
    assert!(!all.is_empty(), "the harness holds a map export scenario");
    for cases in all {
        for (index, (grid, export)) in cases.maps.iter().enumerate() {
            let what = format!("{} grid {index}", cases.name);
            let saved = occupancy_grid(&cases.name, grid);
            let cells: Vec<i8> = (0..saved.height())
                .flat_map(|y| (0..saved.width()).map(move |x| (x, y)))
                .map(|(x, y)| saved.cell(x, y).expect("a cell of the grid").occupancy())
                .collect();
            assert_eq!(
                cells, grid.cells,
                "{what}: the saved grid holds the scenario's cells"
            );
            let loaded = &export.loaded;
            assert_eq!(
                loaded.cells_sha256,
                cells_digest(&cells),
                "{what}: the loader read the saved grid's cells"
            );
            assert_eq!(
                (loaded.width, loaded.height),
                (saved.width(), saved.height()),
                "{what}: the loaded size"
            );
            let [x, y] = saved.origin();
            let placed = [
                (loaded.resolution, saved.resolution()),
                (loaded.origin[0], x),
                (loaded.origin[1], y),
                (loaded.origin[2], 0.0),
            ];
            for (read, held) in placed {
                assert!(
                    (read - held).abs() <= DESCRIPTION_ROUNDING,
                    "{what}: the loader read {read} for {held}"
                );
            }
        }
    }
}
