//! Masks: a value a cell over a grid's cells, with polygons drawn on them as
//! Nav2 1.5.2's vector object server draws its shapes on its map
//! (nav2_map_server/src/vo_server/vector_object_shapes.cpp). [`Mask::put_fill`]
//! is `Shape::putFill` (:52-118) for a polygon: the cells whose centers lie
//! inside it, as nav2_util's `isPointInsidePolygon` judges a point
//! (include/nav2_util/geometry_utils.hpp:200-230), found row by row from the
//! row's spans inside the polygon (`Polygon::getRowSpans`, :344-371) within the
//! polygon's bounding cells (`Polygon::getBoundaries`, :324-337), and each run
//! of them overlaid by `Shape::processRun` (:120-145) as
//! `vector_object_utils.hpp`'s `OverlayType` names (:49-54). A polygon whose
//! bounding box reaches off the cells draws nothing, as `putFill` refuses it
//! (:58-63). The arithmetic runs in Nav2's order in double precision, where
//! Nav2 holds a polygon's points in single precision and subtracts two of them
//! in it (nav2_msgs/msg/PolygonObject.msg:3, vector_object_shapes.cpp:352-355).
//!
//! A mask's cells are a [`GridGeometry`]'s: a point's cell is nav2_util's
//! `worldToMap` of an occupancy grid (include/nav2_util/occ_grid_utils.hpp:56-75)
//! and a cell's center its `mapToWorld` (:86-95), each in
//! [`GridGeometry::cell_of`]'s and [`GridGeometry::center_of`]'s arithmetic.
//!
//! [`keepout_mask`] and [`speed_mask`] draw a map's zones in their order, each
//! over the one before (`OVERLAY_SEQ`, the server's default,
//! vector_object_server.cpp:152-154): a keepout mask is [`OccupancyValue::OCCUPIED`]
//! in a keepout zone and [`OccupancyValue::UNKNOWN`] elsewhere, and a speed mask
//! the zone's speed in a speed zone and no limit elsewhere.

use control_core::positive_finite::PositiveFinite;

use crate::footprint::is_point_inside_polygon;
use crate::grid::{Cell, GridGeometry};
use crate::zones::{Zone, ZoneKind, ZonePolygon};

/// A cell's value of an occupancy grid, from -1 to 100: unknown at -1, free
/// at 0, occupied at 100 (nav2_util/occ_grid_values.hpp:44-46).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OccupancyValue(i8);

/// A number that is no occupancy grid's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{0} is no occupancy grid's value: give -1 (unknown) or a value from 0 (free) to 100")]
pub struct NotOccupancyValue(pub i8);

impl OccupancyValue {
    pub const UNKNOWN: Self = Self(-1);
    pub const FREE: Self = Self(0);
    pub const OCCUPIED: Self = Self(100);

    pub fn parse(value: i8) -> Result<Self, NotOccupancyValue> {
        (-1..=100)
            .contains(&value)
            .then_some(Self(value))
            .ok_or(NotOccupancyValue(value))
    }

    pub fn get(self) -> i8 {
        self.0
    }
}

/// A cell's value of a speed mask, as Nav2's speed filter reads its mask's
/// cell (plugins/costmap_filters/speed_filter.cpp:271-309): unknown, which
/// changes no limit, no limit, or a limit in m/s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeedMaskValue {
    Unknown,
    NoLimit,
    Limit(PositiveFinite),
}

/// How a polygon's value goes onto the cells it covers
/// (vector_object_utils.hpp:49-54, `Shape::processRun`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Overlay {
    /// The polygon's value replaces the cell's (`OVERLAY_SEQ`).
    Sequence,
    /// The greater of the two (`OVERLAY_MAX`).
    Max,
    /// The lesser of the two, a known value over an unknown one, and an
    /// unknown polygon changing nothing (`OVERLAY_MIN`).
    Min,
}

/// A value a cell over a grid's cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Mask<T> {
    geometry: GridGeometry,
    values: Vec<T>,
}

/// A zone whose polygon reaches off the mask's cells, which draws nothing.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error(
    "the zone {name:?} reaches off the grid of the map's cells: give zone points that lie on the \
     map"
)]
pub struct ZoneOffMask {
    pub name: String,
}

/// Values that fill no mask of a geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "{values} values fill no mask of {size_x} by {size_y} cells: give one value a cell, row by \
     row from the first"
)]
pub struct ValueCount {
    pub values: usize,
    pub size_x: u32,
    pub size_y: u32,
}

impl<T: Copy> Mask<T> {
    /// The mask over `geometry` with every cell at `value`.
    pub fn filled(geometry: GridGeometry, value: T) -> Self {
        Self {
            geometry,
            values: vec![value; geometry.cell_count()],
        }
    }

    /// The mask over `geometry` of `values`, one a cell, row by row from the
    /// first cell, as an occupancy grid holds its data.
    pub fn from_values(geometry: GridGeometry, values: Vec<T>) -> Result<Self, ValueCount> {
        if values.len() != geometry.cell_count() {
            return Err(ValueCount {
                values: values.len(),
                size_x: geometry.size_x(),
                size_y: geometry.size_y(),
            });
        }
        Ok(Self { geometry, values })
    }

    pub fn geometry(&self) -> GridGeometry {
        self.geometry
    }

    /// Every cell's value, row by row from the first cell.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// The value of `cell`, a cell of the mask's geometry.
    pub fn value(&self, cell: Cell) -> T {
        self.values[self.geometry.index(cell)]
    }

    /// The value of the cell holding `point`, when the mask holds it
    /// (`worldToMap`).
    pub fn value_at(&self, point: [f64; 2]) -> Option<T> {
        self.geometry.cell_of(point).map(|cell| self.value(cell))
    }

    /// `Shape::putFill` (:52-118): `process_run` over each run of a row's
    /// cells whose centers lie inside `polygon`; false, with no cell
    /// touched, when the polygon's bounding box reaches off the cells.
    fn put_fill_runs(
        &mut self,
        polygon: &ZonePolygon,
        mut process_run: impl FnMut(&mut [T]),
    ) -> bool {
        let points = polygon.points();
        let [min_x, min_y, max_x, max_y] = boundaries(points);
        let geometry = self.geometry;
        let (Some(first), Some(last)) = (
            geometry.cell_of([min_x, min_y]),
            geometry.cell_of([max_x, max_y]),
        ) else {
            return false;
        };
        let (mx1, mx2) = (i64::from(first.x()), i64::from(last.x()));
        let origin_x = geometry.origin()[0];
        let resolution = geometry.resolution_m();
        let row_length = geometry.size_x() as usize;
        for my in first.y()..=last.y() {
            let center = |mx: i64| {
                let cell = u32::try_from(mx)
                    .ok()
                    .and_then(|mx| geometry.cell(mx, my))
                    .expect("a column within the polygon's bounding cells");
                geometry.center_of(cell)
            };
            let center_x = |mx: i64| center(mx)[0];
            let inside = |mx: i64| {
                let [wx, wy] = center(mx);
                is_point_inside_polygon(wx, wy, points)
            };
            let row_y = center(mx1)[1];
            let row_start = my as usize * row_length;
            for (x_begin, x_end) in row_spans(points, row_y) {
                // The first and the last column whose center lies in
                // [x_begin, x_end), by ceil and floor, then a step either way
                // where a center lies on a span's end (:80-103).
                let mut lo = ((x_begin - origin_x) / resolution - 0.5)
                    .ceil()
                    .clamp(mx1 as f64, mx2 as f64) as i64;
                let mut hi = ((x_end - origin_x) / resolution - 0.5)
                    .floor()
                    .clamp(mx1 as f64, mx2 as f64) as i64;
                while lo > mx1 && center_x(lo - 1) >= x_begin {
                    lo -= 1;
                }
                while lo <= mx2 && center_x(lo) < x_begin {
                    lo += 1;
                }
                while hi < mx2 && center_x(hi + 1) < x_end {
                    hi += 1;
                }
                while hi >= mx1 && center_x(hi) >= x_end {
                    hi -= 1;
                }
                // The run's ends trimmed by the test of a center (:105-111).
                while lo <= hi && !inside(lo) {
                    lo += 1;
                }
                while hi >= lo && !inside(hi) {
                    hi -= 1;
                }
                if lo <= hi {
                    process_run(
                        &mut self.values[row_start + lo as usize..=row_start + hi as usize],
                    );
                }
            }
        }
        true
    }
}

impl Mask<OccupancyValue> {
    /// `Shape::putFill` of `polygon` with `value` by `overlay`: false, with no
    /// cell touched, when the polygon's bounding box reaches off the cells.
    pub fn put_fill(
        &mut self,
        polygon: &ZonePolygon,
        value: OccupancyValue,
        overlay: Overlay,
    ) -> bool {
        self.put_fill_runs(polygon, |run| process_run(run, value, overlay))
    }
}

/// `Shape::processRun` (:120-145): `value` onto each cell of `run` by
/// `overlay`.
fn process_run(run: &mut [OccupancyValue], value: OccupancyValue, overlay: Overlay) {
    match overlay {
        Overlay::Sequence => run.fill(value),
        Overlay::Max => run.iter_mut().for_each(|cell| *cell = (*cell).max(value)),
        Overlay::Min => {
            if value == OccupancyValue::UNKNOWN {
                return;
            }
            for cell in run {
                if *cell == OccupancyValue::UNKNOWN || value < *cell {
                    *cell = value;
                }
            }
        }
    }
}

/// `Polygon::getBoundaries` (:324-337): the least and the greatest x and y
/// of `points`, `[min_x, min_y, max_x, max_y]`.
fn boundaries(points: &[[f64; 2]]) -> [f64; 4] {
    points.iter().fold(
        [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
        |[min_x, min_y, max_x, max_y], &[x, y]| {
            [min_x.min(x), min_y.min(y), max_x.max(x), max_y.max(y)]
        },
    )
}

/// `Polygon::getRowSpans` (:344-371): the spans `[x_begin, x_end)` of the
/// line at `py` inside the polygon of `points`. Each edge the line crosses,
/// by `isPointInsidePolygon`'s rule and arithmetic, gives the x of its
/// crossing; sorted, a crossing begins a span when an odd count of crossings
/// lies after it, and an odd count in all opens a span from the lowest double.
fn row_spans(points: &[[f64; 2]], py: f64) -> Vec<(f64, f64)> {
    let count = points.len();
    let mut crossings: Vec<f64> = (0..count)
        .map(|j| (points[(j + count - 1) % count], points[j]))
        .filter(|(a, b)| (py <= a[1]) == (py > b[1]))
        .map(|(a, b)| a[0] + (py - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        .collect();
    crossings.sort_by(f64::total_cmp);
    let count = crossings.len();
    let leading = (count % 2 == 1).then(|| (f64::MIN, crossings[0]));
    leading
        .into_iter()
        .chain(
            (1..count)
                .filter(|k| (count - k) % 2 == 1)
                .map(|k| (crossings[k - 1], crossings[k])),
        )
        .collect()
}

/// The keepout mask of `zones` over `geometry`: [`OccupancyValue::OCCUPIED`]
/// on the cells of each keepout zone, drawn in their order, and
/// [`OccupancyValue::UNKNOWN`] elsewhere. A keepout zone that reaches off the
/// cells is refused.
pub fn keepout_mask(
    geometry: GridGeometry,
    zones: &[Zone],
) -> Result<Mask<OccupancyValue>, ZoneOffMask> {
    let mut mask = Mask::filled(geometry, OccupancyValue::UNKNOWN);
    for zone in zones.iter().filter(|zone| zone.kind == ZoneKind::Keepout) {
        if !mask.put_fill(&zone.polygon, OccupancyValue::OCCUPIED, Overlay::Sequence) {
            return Err(ZoneOffMask {
                name: zone.name.clone(),
            });
        }
    }
    Ok(mask)
}

/// The speed mask of `zones` over `geometry`: the zone's speed on the cells of
/// each speed zone, drawn in their order, each over the one before, and
/// [`SpeedMaskValue::NoLimit`] elsewhere. A speed zone that reaches off the
/// cells is refused.
pub fn speed_mask(
    geometry: GridGeometry,
    zones: &[Zone],
) -> Result<Mask<SpeedMaskValue>, ZoneOffMask> {
    let mut mask = Mask::filled(geometry, SpeedMaskValue::NoLimit);
    for zone in zones {
        let ZoneKind::Speed { max_speed_m_s } = zone.kind else {
            continue;
        };
        let limit = SpeedMaskValue::Limit(max_speed_m_s);
        if !mask.put_fill_runs(&zone.polygon, |run| run.fill(limit)) {
            return Err(ZoneOffMask {
                name: zone.name.clone(),
            });
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The spans of a square at a row through it, and of a row on its top
    // edge, which the edge rule counts in, and on its bottom edge, which it
    // counts out; a bow tie gives two spans.
    #[test]
    fn a_row_crosses_a_polygon_in_spans() {
        let square = [[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]];
        assert_eq!(row_spans(&square, 1.5), [(1.0, 3.0)]);
        assert_eq!(row_spans(&square, 2.0), [(1.0, 3.0)]);
        assert_eq!(row_spans(&square, 1.0), []);
        assert_eq!(row_spans(&square, 0.5), []);
        let bow_tie = [[0.0, 0.0], [4.0, 2.0], [4.0, 0.0], [0.0, 2.0]];
        assert_eq!(row_spans(&bow_tie, 0.5), [(0.0, 1.0), (3.0, 4.0)]);
    }

    #[test]
    fn the_boundaries_hold_every_point() {
        assert_eq!(
            boundaries(&[[1.0, -2.0], [-0.5, 3.0], [2.0, 0.0]]),
            [-0.5, -2.0, 2.0, 3.0]
        );
    }

    #[test]
    fn an_occupancy_value_lies_from_minus_one_to_one_hundred() {
        for value in [-1, 0, 57, 100] {
            assert_eq!(
                OccupancyValue::parse(value).map(OccupancyValue::get),
                Ok(value)
            );
        }
        for value in [-2, 101, i8::MIN, i8::MAX] {
            assert_eq!(OccupancyValue::parse(value), Err(NotOccupancyValue(value)));
        }
    }
}
