//! Nav2 1.5.2's keepout filter (nav2_costmap_2d
//! plugins/costmap_filters/keepout_filter.cpp), which runs over a cost grid
//! after every layer, inflation included (src/layered_costmap.cpp:203-250).
//!
//! [`KeepoutFilter::process`] is `KeepoutFilter::process` (:247-398) over a
//! window of the grid's cells: each cell's center placed in the mask's frame
//! takes the cost of the mask's cell under it (`CostmapFilter::getMaskCost`,
//! plugins/costmap_filters/costmap_filter.cpp:193-209) when that cost is
//! known and above the cell's, or the cell is unknown (:382-392). With the
//! mask in the grid's frame, the window is first clipped to the mask's cells
//! (:291-342); with the mask in another frame, each center is carried into the
//! mask's by the grid's frame placed in the mask's, tf2's transform of a point
//! (:274-276, :366-373). While `override_lethal_cost` holds and the base's
//! position lies on a mask cell of cost 253 or 254, a cell the mask raises
//! takes `lethal_override_cost` instead (:387-388), so a base in a zone can
//! plan out of it: the pose test of `KeepoutFilter::updateBounds` (:202-224),
//! with the base's position carried into the mask's frame as
//! `CostmapFilter::transformPose` carries it (costmap_filter.cpp:150-183).
//! The test runs at each call from the position given; Nav2's skip of the
//! test in the update that takes a new mask (:186-199) belongs to its message
//! handling.

use frame_tree::Transform;

use crate::grid::{CostGrid, GridGeometry, INSCRIBED, LETHAL, MAX_NON_OBSTACLE, UNKNOWN};
use crate::mask::{Mask, OccupancyValue};

/// A cost a cell of no obstacle holds: from 0 to [`MAX_NON_OBSTACLE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct NonObstacleCost(u8);

/// A number that is no cost of a cell free of obstacles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "lethal_override_cost {0} is no cost of a cell free of obstacles: give a cost from 0 to {max}",
    max = MAX_NON_OBSTACLE
)]
pub struct NotNonObstacleCost(pub i64);

impl NonObstacleCost {
    pub fn parse(value: i64) -> Result<Self, NotNonObstacleCost> {
        u8::try_from(value)
            .ok()
            .filter(|&cost| cost <= MAX_NON_OBSTACLE)
            .map(Self)
            .ok_or(NotNonObstacleCost(value))
    }

    pub fn get(self) -> u8 {
        self.0
    }
}

/// The filter's settings, by Nav2's names (:82-89).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeepoutParams {
    /// Whether the cells the mask raises take `lethal_override_cost` while
    /// the base stands on a lethal mask cell (`override_lethal_cost`).
    pub override_lethal_cost: bool,
    /// The cost those cells take (`lethal_override_cost`).
    pub lethal_override_cost: NonObstacleCost,
}

/// Where the mask lies against the cost grid.
#[derive(Debug, Clone, Copy)]
pub enum MaskFrame {
    /// The mask is in the grid's frame.
    Grid,
    /// The mask is in another frame: the grid's frame placed in the mask's,
    /// `lookupTransform(mask_frame, global_frame)`.
    Other { mask_from_grid: Transform },
}

impl MaskFrame {
    /// `point` of the grid's frame in the mask's: tf2's transform of the
    /// point at height 0.
    fn to_mask(self, point: [f64; 2]) -> [f64; 2] {
        match self {
            Self::Grid => point,
            Self::Other { mask_from_grid } => {
                let [x, y, _] = mask_from_grid.apply([point[0], point[1], 0.0]);
                [x, y]
            }
        }
    }
}

/// A window of a grid's cells: the columns from `min[0]` up to `max[0]` and
/// the rows from `min[1]` up to `max[1]`, each end excluded, as Nav2's
/// layers update `(min_i, min_j)..(max_i, max_j)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellWindow {
    min: [u32; 2],
    max: [u32; 2],
}

/// Bounds that make no window of a grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "the window from {min:?} to {max:?} is no window of a grid of {size:?} cells: give each \
     minimum at most its maximum, and each maximum at most the grid's cells on its axis"
)]
pub struct NotAWindow {
    pub min: [u32; 2],
    pub max: [u32; 2],
    pub size: [u32; 2],
}

impl CellWindow {
    /// Every cell of `geometry`.
    pub fn whole(geometry: &GridGeometry) -> Self {
        Self {
            min: [0, 0],
            max: [geometry.size_x(), geometry.size_y()],
        }
    }

    /// The cells of `geometry` from `min` up to `max`, each end excluded.
    pub fn new(geometry: &GridGeometry, min: [u32; 2], max: [u32; 2]) -> Result<Self, NotAWindow> {
        let size = [geometry.size_x(), geometry.size_y()];
        if (0..2).any(|axis| min[axis] > max[axis] || max[axis] > size[axis]) {
            return Err(NotAWindow { min, max, size });
        }
        Ok(Self { min, max })
    }
}

/// `CostmapFilter::getMaskCost` (costmap_filter.cpp:193-209): an unknown
/// value is [`UNKNOWN`], and any other one's cost is its share of 100 times
/// [`LETHAL`], rounded half away from zero.
pub fn mask_cost(value: OccupancyValue) -> u8 {
    if value == OccupancyValue::UNKNOWN {
        return UNKNOWN;
    }
    (f64::from(value.get()) * f64::from(LETHAL) / 100.0).round() as u8
}

/// The keepout filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeepoutFilter {
    params: KeepoutParams,
}

impl KeepoutFilter {
    pub fn new(params: KeepoutParams) -> Self {
        Self { params }
    }

    /// The pose test of `updateBounds` (:202-224): with
    /// `override_lethal_cost`, whether the base at `position`, in the grid's
    /// frame, lies on a mask cell of cost [`INSCRIBED`] or [`LETHAL`];
    /// without it, false.
    pub fn is_pose_lethal(
        &self,
        mask: &Mask<OccupancyValue>,
        frame: &MaskFrame,
        position: [f64; 2],
    ) -> bool {
        self.params.override_lethal_cost
            && mask
                .value_at(frame.to_mask(position))
                .is_some_and(|value| matches!(mask_cost(value), INSCRIBED | LETHAL))
    }

    /// `process` (:247-398) on `window` of `grid`, with `mask` placed by
    /// `frame` and the base at `position` in the grid's frame.
    pub fn process(
        &self,
        grid: &mut CostGrid,
        window: CellWindow,
        mask: &Mask<OccupancyValue>,
        frame: &MaskFrame,
        position: [f64; 2],
    ) {
        let pose_lethal = self.is_pose_lethal(mask, frame, position);
        let geometry = grid.geometry();
        let Some([min_x, min_y, max_x, max_y]) = master_window(&geometry, window, mask, frame)
        else {
            return;
        };
        for i in min_x..max_x {
            for j in min_y..max_y {
                let cell = geometry.cell(i, j).expect("a cell within the window");
                let index = geometry.index(cell);
                let old = grid.costs()[index];
                let Some(value) = mask.value_at(frame.to_mask(geometry.center_of(cell))) else {
                    continue;
                };
                let cost = mask_cost(value);
                if cost == UNKNOWN {
                    continue;
                }
                if cost > old || old == UNKNOWN {
                    grid.costs_mut()[index] = if pose_lethal {
                        self.params.lethal_override_cost.get()
                    } else {
                        cost
                    };
                }
            }
        }
    }
}

/// The grid cells `process` runs over, `[min_x, min_y, max_x, max_y]`, each
/// maximum excluded; none where the mask, in the grid's frame, lies off the
/// window. With the mask in another frame, the window. With the mask in the
/// grid's frame, the window clipped to the grid cells that hold the centers of
/// the mask's first cell and of the cell past its last (:291-342): each corner
/// is `worldToMapNoBounds`, the offset from the grid's origin over the grid's
/// resolution truncated towards zero, and the far corner adds the mask's width
/// and height times its resolution, each product in single precision as an
/// occupancy grid's `uint32` size times its `float` resolution runs.
fn master_window(
    geometry: &GridGeometry,
    window: CellWindow,
    mask: &Mask<OccupancyValue>,
    frame: &MaskFrame,
) -> Option<[u32; 4]> {
    let [min_i, min_j] = window.min.map(i64::from);
    let [max_i, max_j] = window.max.map(i64::from);
    if let MaskFrame::Other { .. } = frame {
        return Some([window.min[0], window.min[1], window.max[0], window.max[1]]);
    }
    let mask_geometry = mask.geometry();
    let [origin_x, origin_y] = mask_geometry.origin();
    let resolution = mask_geometry.resolution_m();
    let half_cell_size = 0.5 * resolution;
    let no_bounds_cell = |wx: f64, wy: f64| {
        let [grid_x, grid_y] = geometry.origin();
        let to_cell = |offset: f64| i64::from((offset / geometry.resolution_m()) as i32);
        [to_cell(wx - grid_x), to_cell(wy - grid_y)]
    };
    let [first_x, first_y] = no_bounds_cell(origin_x + half_cell_size, origin_y + half_cell_size);
    if first_x >= max_i || first_y >= max_j {
        return None;
    }
    let span = |cells: u32| f64::from(cells as f32 * resolution as f32);
    let [last_x, last_y] = no_bounds_cell(
        origin_x + span(mask_geometry.size_x()) + half_cell_size,
        origin_y + span(mask_geometry.size_y()) + half_cell_size,
    );
    if last_x <= min_i || last_y <= min_j {
        return None;
    }
    let clipped = [
        first_x.max(min_i),
        first_y.max(min_j),
        last_x.min(max_i),
        last_y.min(max_j),
    ];
    Some(clipped.map(|bound| u32::try_from(bound).expect("a bound within the window")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mask_value_costs_its_share_of_lethal() {
        let cost = |value: i8| mask_cost(OccupancyValue::parse(value).expect("a value"));
        assert_eq!(cost(-1), UNKNOWN);
        assert_eq!(cost(0), 0);
        assert_eq!(cost(100), LETHAL);
        // 99 * 254 / 100 = 251.46 and 50 * 254 / 100 = 127; 1 * 254 / 100 = 2.54.
        assert_eq!(cost(99), 251);
        assert_eq!(cost(50), 127);
        assert_eq!(cost(1), 3);
    }

    #[test]
    fn a_lethal_override_cost_is_a_cost_free_of_obstacles() {
        assert_eq!(NonObstacleCost::parse(0).map(NonObstacleCost::get), Ok(0));
        assert_eq!(
            NonObstacleCost::parse(252).map(NonObstacleCost::get),
            Ok(252)
        );
        for refused in [-1, 253, 255, 300] {
            assert_eq!(
                NonObstacleCost::parse(refused),
                Err(NotNonObstacleCost(refused))
            );
        }
        let text = NonObstacleCost::parse(253).unwrap_err().to_string();
        assert!(text.contains("from 0 to 252"), "{text}");
    }
}
