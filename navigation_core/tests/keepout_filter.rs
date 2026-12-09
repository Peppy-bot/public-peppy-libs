//! The keepout filter on drawn grids and masks: a cell takes its mask cell's cost where that
//! cost is known and above the cell's, or the cell is unknown, and keeps its cost elsewhere,
//! so the filter never lowers a known cost and leaves the cells of unknown mask cells and
//! those off the mask alone, with the mask in the grid's frame or placed in another; cells
//! outside the window keep their costs; a mask in the grid's frame reads as the same mask
//! placed at the identity; while the override holds and the base stands on a lethal mask
//! cell, each raised cell takes `lethal_override_cost`; and a mask coarser than the grid
//! raises only the cells from the one holding its first cell's center, as Nav2 clips its
//! window.

mod common;

use common::finite::positive;
use common::masks::occupancy_masks;
use common::properties::grids;
use frame_tree::{Transform, UnitQuaternion};
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::filters::keepout::{
    CellWindow, KeepoutFilter, KeepoutParams, MaskFrame, NonObstacleCost, NotAWindow, mask_cost,
};
use navigation_core::grid::{CostGrid, FREE, GridGeometry, LETHAL, UNKNOWN};
use navigation_core::mask::{Mask, OccupancyValue};

/// Nav2 bringup's `lethal_override_cost` (nav2_bringup/params/nav2_params.yaml:258).
const BRINGUP_OVERRIDE_COST: i64 = 200;

fn filter(override_lethal_cost: bool) -> KeepoutFilter {
    KeepoutFilter::new(KeepoutParams {
        override_lethal_cost,
        lethal_override_cost: NonObstacleCost::parse(BRINGUP_OVERRIDE_COST).unwrap(),
    })
}

/// A mask on the lattice of `grid`'s cells: its cell side, its origin -4 to 4 cells from the
/// grid's, and 1 to 10 cells a side.
#[hegel::composite]
fn aligned_masks(tc: &TestCase, grid: GridGeometry) -> Mask<OccupancyValue> {
    let [size_x, size_y]: [u32; 2] = tc.draw(gs::arrays(gs::integers().min_value(1).max_value(10)));
    let offset: [i32; 2] = tc.draw(gs::arrays(gs::integers::<i32>().min_value(-4).max_value(4)));
    let side = grid.resolution_m();
    let origin = [0, 1].map(|axis| grid.origin()[axis] + f64::from(offset[axis]) * side);
    let geometry = GridGeometry::new(size_x, size_y, positive(side), origin).expect("a mask");
    tc.draw(occupancy_masks(geometry))
}

/// A window of `geometry`'s cells, with its ends: from `min` up to `max`.
#[hegel::composite]
fn windows(tc: &TestCase, geometry: GridGeometry) -> (CellWindow, [u32; 2], [u32; 2]) {
    let size = [geometry.size_x(), geometry.size_y()];
    let min = size.map(|cells| tc.draw(gs::integers().min_value(0).max_value(cells)));
    let max = [0, 1].map(|axis| tc.draw(gs::integers().min_value(min[axis]).max_value(size[axis])));
    let window = CellWindow::new(&geometry, min, max).expect("a window of the grid");
    (window, min, max)
}

/// A placement of a grid's frame in a mask's: a turn and a shift within 3 m.
#[hegel::composite]
fn placements(tc: &TestCase) -> Transform {
    let [x, y]: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-3.0).max_value(3.0)));
    let yaw = tc.draw(gs::floats().min_value(-3.2).max_value(3.2));
    Transform::new([x, y, 0.0], UnitQuaternion::from_yaw(yaw).unwrap()).unwrap()
}

/// A point within 10 m of the origin.
#[hegel::composite]
fn positions(tc: &TestCase) -> [f64; 2] {
    tc.draw(gs::arrays(gs::floats().min_value(-10.0).max_value(10.0)))
}

/// The mask's cost under each cell's center of `grid`, the center carried into the mask's
/// frame by `mask_from_grid`; none off the mask.
fn mask_costs_under(
    grid: &CostGrid,
    mask: &Mask<OccupancyValue>,
    mask_from_grid: &Transform,
) -> Vec<Option<u8>> {
    let geometry = grid.geometry();
    geometry
        .cells()
        .map(|cell| {
            let [x, y] = geometry.center_of(cell);
            let [mx, my, _] = mask_from_grid.apply([x, y, 0.0]);
            mask.value_at([mx, my]).map(mask_cost)
        })
        .collect()
}

// Without the override, on the whole grid with the mask placed anywhere: each cell whose
// mask cost is known takes it when it is higher or the cell is unknown, so no known cost
// falls; every other cell, under an unknown mask cell or off the mask, keeps its cost.
#[hegel::test(test_cases = 300)]
fn the_filter_raises_cells_to_their_mask_cost_and_lowers_none(tc: TestCase) {
    let before = tc.draw(grids(10));
    let mask = tc.draw(aligned_masks(before.geometry()));
    let mask_from_grid = tc.draw(placements());
    let mut grid = before.clone();
    filter(false).process(
        &mut grid,
        CellWindow::whole(&before.geometry()),
        &mask,
        &MaskFrame::Other { mask_from_grid },
        tc.draw(positions()),
    );
    let under = mask_costs_under(&before, &mask, &mask_from_grid);
    for ((&old, &new), cost) in before.costs().iter().zip(grid.costs()).zip(under) {
        match cost {
            Some(cost) if cost != UNKNOWN && (cost > old || old == UNKNOWN) => {
                assert_eq!(new, cost)
            }
            _ => assert_eq!(new, old),
        }
        if old != UNKNOWN {
            assert!(new >= old, "{old} fell to {new}");
        }
    }
}

// A mask in the grid's frame reads as the same mask placed at the identity, over any
// window, and the cells outside the window keep their costs.
#[hegel::test(test_cases = 300)]
fn a_mask_in_the_grids_frame_reads_as_one_placed_at_the_identity(tc: TestCase) {
    let before = tc.draw(grids(10));
    let geometry = before.geometry();
    let mask = tc.draw(aligned_masks(geometry));
    let (window, min, max) = tc.draw(windows(geometry));
    let position = tc.draw(positions());
    let override_lethal_cost = tc.draw(gs::booleans());
    let filtered = |frame: MaskFrame| {
        let mut grid = before.clone();
        filter(override_lethal_cost).process(&mut grid, window, &mask, &frame, position);
        grid
    };
    let same_frame = filtered(MaskFrame::Grid);
    let placed = filtered(MaskFrame::Other {
        mask_from_grid: Transform::IDENTITY,
    });
    assert_eq!(same_frame, placed);
    for cell in geometry.cells() {
        let inside = (min[0]..max[0]).contains(&cell.x()) && (min[1]..max[1]).contains(&cell.y());
        if !inside {
            assert_eq!(
                same_frame.cost(cell),
                before.cost(cell),
                "{cell:?} outside the window"
            );
        }
    }
}

// While the override holds and the base stands on an occupied mask cell, every cell the
// mask raises takes the override cost, below lethal, and the others keep theirs.
#[hegel::test(test_cases = 300)]
fn with_the_base_in_a_zone_the_override_cost_replaces_each_raised_cost(tc: TestCase) {
    let before = tc.draw(grids(10));
    let geometry = before.geometry();
    let mut mask = tc.draw(aligned_masks(geometry));
    let base_cell = mask.geometry().cells().next().expect("a cell");
    let values: Vec<OccupancyValue> = mask
        .values()
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            if index == 0 {
                OccupancyValue::OCCUPIED
            } else {
                value
            }
        })
        .collect();
    mask = Mask::from_values(mask.geometry(), values).unwrap();
    let base = mask.geometry().center_of(base_cell);
    let keepout = filter(true);
    assert!(keepout.is_pose_lethal(&mask, &MaskFrame::Grid, base));
    let mut overridden = before.clone();
    keepout.process(
        &mut overridden,
        CellWindow::whole(&geometry),
        &mask,
        &MaskFrame::Grid,
        base,
    );
    let mut plain = before.clone();
    filter(false).process(
        &mut plain,
        CellWindow::whole(&geometry),
        &mask,
        &MaskFrame::Grid,
        base,
    );
    for ((&old, &raised), &new) in before
        .costs()
        .iter()
        .zip(plain.costs())
        .zip(overridden.costs())
    {
        let expected = if raised != old {
            BRINGUP_OVERRIDE_COST as u8
        } else {
            old
        };
        assert_eq!(new, expected);
    }
}

fn occupancy(value: i8) -> OccupancyValue {
    OccupancyValue::parse(value).unwrap()
}

/// A row of four cells of 1 m from the origin.
fn row_of_four() -> GridGeometry {
    GridGeometry::new(4, 1, positive(1.0), [0.0, 0.0]).unwrap()
}

// The pose test: with the override, a base on an occupied mask cell is in a zone; on a cell
// of 99, cost 251, on an unknown cell or off the mask it is not; without the override no
// base is.
#[test]
fn the_base_is_in_a_zone_on_a_lethal_mask_cell_with_the_override() {
    let mask = Mask::from_values(
        row_of_four(),
        vec![occupancy(100), occupancy(99), occupancy(-1), occupancy(0)],
    )
    .unwrap();
    let with = filter(true);
    assert!(with.is_pose_lethal(&mask, &MaskFrame::Grid, [0.5, 0.5]));
    for outside in [[1.5, 0.5], [2.5, 0.5], [3.5, 0.5], [4.5, 0.5], [-0.5, 0.5]] {
        assert!(
            !with.is_pose_lethal(&mask, &MaskFrame::Grid, outside),
            "{outside:?}"
        );
    }
    assert!(!filter(false).is_pose_lethal(&mask, &MaskFrame::Grid, [0.5, 0.5]));
    // The base at x 2.5 of the grid's frame stands at x 0.5 of a mask placed 2 m back.
    let back = MaskFrame::Other {
        mask_from_grid: Transform::new([-2.0, 0.0, 0.0], UnitQuaternion::IDENTITY).unwrap(),
    };
    assert!(with.is_pose_lethal(&mask, &back, [2.5, 0.5]));
}

// A mask turned a quarter turn: the grid's cell at (0.5, 1.5) lies at (1.5, -0.5) of a mask
// frame turned by -90 degrees, which a mask from y = -1 holds in its second cell.
#[test]
fn a_mask_in_another_frame_reads_each_center_where_it_lies_there() {
    let grid_geometry = GridGeometry::new(2, 2, positive(1.0), [0.0, 0.0]).unwrap();
    let mask_geometry = GridGeometry::new(2, 1, positive(1.0), [0.0, -1.0]).unwrap();
    let mask = Mask::from_values(mask_geometry, vec![occupancy(-1), occupancy(100)]).unwrap();
    let turned = Transform::new(
        [0.0, 0.0, 0.0],
        UnitQuaternion::from_yaw(-std::f64::consts::FRAC_PI_2).unwrap(),
    )
    .unwrap();
    let mut grid = CostGrid::filled(grid_geometry, FREE);
    filter(false).process(
        &mut grid,
        CellWindow::whole(&grid_geometry),
        &mask,
        &MaskFrame::Other {
            mask_from_grid: turned,
        },
        [5.0, 5.0],
    );
    assert_eq!(grid.costs(), [FREE, FREE, LETHAL, FREE]);
}

// A mask of 1 m cells over a grid of 25 cm cells, both from the origin: Nav2 clips its
// window to the grid cell that holds the center of the mask's first cell, (0.5, 0.5), so
// the grid's first two columns and rows, which lie on the mask's first cell, keep their
// costs.
#[test]
fn a_coarse_mask_in_the_grids_frame_raises_cells_from_its_first_cells_center() {
    let grid_geometry = GridGeometry::new(4, 4, positive(0.25), [0.0, 0.0]).unwrap();
    let mask_geometry = GridGeometry::new(1, 1, positive(1.0), [0.0, 0.0]).unwrap();
    let mask = Mask::filled(mask_geometry, OccupancyValue::OCCUPIED);
    let mut grid = CostGrid::filled(grid_geometry, FREE);
    filter(false).process(
        &mut grid,
        CellWindow::whole(&grid_geometry),
        &mask,
        &MaskFrame::Grid,
        [5.0, 5.0],
    );
    let raised: Vec<[u32; 2]> = grid_geometry
        .cells()
        .filter(|&cell| grid.cost(cell) == LETHAL)
        .map(|cell| [cell.x(), cell.y()])
        .collect();
    assert_eq!(raised, [[2, 2], [3, 2], [2, 3], [3, 3]]);
}

#[test]
fn a_window_lies_within_its_grid() {
    let geometry = row_of_four();
    assert!(CellWindow::new(&geometry, [1, 0], [3, 1]).is_ok());
    assert!(CellWindow::new(&geometry, [2, 0], [2, 1]).is_ok());
    for (min, max) in [([3, 0], [2, 1]), ([0, 0], [5, 1]), ([0, 0], [4, 2])] {
        assert_eq!(
            CellWindow::new(&geometry, min, max),
            Err(NotAWindow {
                min,
                max,
                size: [4, 1]
            })
        );
    }
}
