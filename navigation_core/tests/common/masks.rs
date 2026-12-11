//! The Hegel generators of the mask and filter suites: polygons on a grid's cells, masks of
//! drawn values, and the ray rule a cell's center is judged inside a polygon by; the masks of
//! the parity scenarios; and the values and the row of cells the mask and filter suites
//! build their masks of.

use super::clouds::geometry_of;
use super::finite::positive;
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::grid::GridGeometry;
use navigation_core::mask::{Mask, OccupancyValue, SpeedMaskValue};
use navigation_core::zones::ZonePolygon;
use ros_reference::OccupancyMask;

/// The occupancy grid's value `value`, from -1 to 100.
pub fn occupancy(value: i8) -> OccupancyValue {
    OccupancyValue::parse(value).expect("an occupancy grid's value, from -1 to 100")
}

/// A speed mask's limit of `m_s`, in m/s.
pub fn limit(m_s: f64) -> SpeedMaskValue {
    SpeedMaskValue::Limit(positive(m_s))
}

/// A row of four cells of 1 m from the origin.
pub fn row_of_four() -> GridGeometry {
    GridGeometry::new(4, 1, positive(1.0), [0.0, 0.0]).unwrap()
}

/// Whether `point` lies inside the polygon of `points`: a ray from it along +X crosses the
/// polygon's edges an odd number of times, an edge counted when the point's y lies at or
/// below one end and above the other, at the crossing's x past the point's.
pub fn inside_by_ray(points: &[[f64; 2]], [px, py]: [f64; 2]) -> bool {
    let count = points.len();
    (0..count)
        .map(|j| (points[(j + count - 1) % count], points[j]))
        .filter(|(a, b)| (py <= a[1]) == (py > b[1]))
        .filter(|(a, b)| a[0] + (py - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) > px)
        .count()
        % 2
        == 1
}

/// A polygon of 3 to `max_points` points, each anywhere on `geometry`'s cells, short of the
/// far edges.
#[hegel::composite]
pub fn polygons_on(tc: &TestCase, geometry: GridGeometry, max_points: usize) -> ZonePolygon {
    let [origin_x, origin_y] = geometry.origin();
    let extent = |cells: u32| f64::from(cells) * geometry.resolution_m();
    // The far edge belongs to no cell, so a point stops a thousandth of a cell short of it.
    let short = 1e-3 * geometry.resolution_m();
    let width = extent(geometry.size_x()) - short;
    let height = extent(geometry.size_y()) - short;
    let shares: Vec<[f64; 2]> = tc.draw(
        gs::vecs(gs::arrays(gs::floats().min_value(0.0).max_value(1.0)))
            .min_size(3)
            .max_size(max_points),
    );
    let points: Vec<[f64; 2]> = shares
        .iter()
        .map(|[u, v]| [origin_x + u * width, origin_y + v * height])
        .collect();
    ZonePolygon::parse(&points).expect("three finite points or more")
}

/// An occupancy grid's value: unknown, free, occupied, or one between.
#[hegel::composite]
pub fn occupancy_values(tc: &TestCase) -> OccupancyValue {
    let value = match tc.draw(gs::integers::<u8>().min_value(0).max_value(3)) {
        0 => -1,
        1 => 0,
        2 => 100,
        _ => tc.draw(gs::integers::<i8>().min_value(1).max_value(99)),
    };
    occupancy(value)
}

/// A mask over `geometry` of a value of [`occupancy_values`] a cell.
#[hegel::composite]
pub fn occupancy_masks(tc: &TestCase, geometry: GridGeometry) -> Mask<OccupancyValue> {
    let cells = geometry.cell_count();
    let values = tc.draw(gs::vecs(occupancy_values()).min_size(cells).max_size(cells));
    Mask::from_values(geometry, values).expect("a value a cell")
}

/// The mask of a scenario's occupancy grid.
pub fn occupancy_mask(mask: &OccupancyMask) -> Mask<OccupancyValue> {
    let values = mask
        .values
        .iter()
        .flatten()
        .map(|&value| occupancy(value))
        .collect();
    Mask::from_values(geometry_of(&mask.grid), values).expect("a value a cell")
}
