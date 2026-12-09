//! Polygons drawn on masks: the cells a polygon fills are exactly those whose centers the
//! ray rule puts inside it, on lattices of any cell size and origin; each overlay puts the
//! polygon's value on those cells by its rule and leaves every other cell; a polygon that
//! reaches off the cells draws nothing; and a map's keepout and speed masks draw their own
//! kind of zone, each zone over the ones before it, refusing a zone off the cells by its
//! name.

mod common;

use common::finite::positive;
use common::masks::{inside_by_ray, occupancy_masks, occupancy_values, polygons_on};
use control_core::positive_finite::PositiveFinite;
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::grid::GridGeometry;
use navigation_core::mask::{
    Mask, OccupancyValue, Overlay, SpeedMaskValue, ValueCount, ZoneOffMask, keepout_mask,
    speed_mask,
};
use navigation_core::zones::{Zone, ZoneKind, ZonePolygon};

/// The cell sides of the drawn lattices, in meters: 5 cm, which no binary fraction holds,
/// among them.
const CELL_SIDES: [f64; 3] = [0.05, 0.1, 0.25];

/// A lattice of 1 to 24 cells a side, of a side of [`CELL_SIDES`], its origin anywhere
/// within 3 m of 0.
#[hegel::composite]
fn lattices(tc: &TestCase) -> GridGeometry {
    let [size_x, size_y]: [u32; 2] = tc.draw(gs::arrays(gs::integers().min_value(1).max_value(24)));
    let side = tc.draw(gs::sampled_from(&CELL_SIDES));
    let origin: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-3.0).max_value(3.0)));
    GridGeometry::new(size_x, size_y, positive(side), origin).expect("a small lattice")
}

/// Whether each cell's center of `geometry` lies inside `polygon` by the ray rule, row by row.
fn centers_inside(geometry: GridGeometry, polygon: &ZonePolygon) -> Vec<bool> {
    geometry
        .cells()
        .map(|cell| inside_by_ray(polygon.points(), geometry.center_of(cell)))
        .collect()
}

fn value(value: i8) -> OccupancyValue {
    OccupancyValue::parse(value).expect("an occupancy value")
}

/// What `overlay` makes of a cell of `old` under a polygon of `new`
/// (vector_object_utils.hpp:63-83).
fn overlaid(old: OccupancyValue, new: OccupancyValue, overlay: Overlay) -> OccupancyValue {
    match overlay {
        Overlay::Sequence => new,
        Overlay::Max => old.max(new),
        Overlay::Min if new == OccupancyValue::UNKNOWN => old,
        Overlay::Min if old == OccupancyValue::UNKNOWN => new,
        Overlay::Min => old.min(new),
    }
}

// The cells a polygon fills are those whose centers lie inside it by the ray rule, the
// polygon of any shape, its edges crossing or not, on any lattice; each takes the polygon's
// value by the overlay, and every other cell keeps its value.
#[hegel::test(test_cases = 300)]
fn a_polygon_fills_the_cells_whose_centers_lie_inside_it(tc: TestCase) {
    let geometry = tc.draw(lattices());
    let polygon = tc.draw(polygons_on(geometry, 8));
    let before = tc.draw(occupancy_masks(geometry));
    let new = tc.draw(occupancy_values());
    let overlay = tc.draw(gs::sampled_from(&[
        Overlay::Sequence,
        Overlay::Max,
        Overlay::Min,
    ]));
    let mut mask = before.clone();
    assert!(
        mask.put_fill(&polygon, new, overlay),
        "the polygon lies on the cells"
    );
    let expected: Vec<OccupancyValue> = before
        .values()
        .iter()
        .zip(centers_inside(geometry, &polygon))
        .map(|(&old, inside)| {
            if inside {
                overlaid(old, new, overlay)
            } else {
                old
            }
        })
        .collect();
    assert_eq!(mask.values(), expected, "{:?}", polygon.points());
}

// A square of a cell's side on cell centers: a center on its left or top edge lies inside,
// one on its right or bottom edge outside, so it fills one cell; a triangle fills the cells
// under its slope.
#[test]
fn a_center_on_a_polygons_left_or_top_edge_lies_inside() {
    let geometry = GridGeometry::new(4, 3, positive(0.25), [0.0, 0.0]).unwrap();
    let mut mask = Mask::filled(geometry, OccupancyValue::FREE);
    let square = ZonePolygon::parse(&[
        [0.375, 0.375],
        [0.625, 0.375],
        [0.625, 0.625],
        [0.375, 0.625],
    ])
    .unwrap();
    assert!(mask.put_fill(&square, OccupancyValue::OCCUPIED, Overlay::Sequence));
    let filled: Vec<usize> = (0..12)
        .filter(|&i| mask.values()[i] == OccupancyValue::OCCUPIED)
        .collect();
    assert_eq!(filled, [9]);
    let mut mask = Mask::filled(geometry, OccupancyValue::FREE);
    let triangle = ZonePolygon::parse(&[[0.0, 0.0], [0.99, 0.0], [0.0, 0.74]]).unwrap();
    assert!(mask.put_fill(&triangle, value(40), Overlay::Sequence));
    let rows: Vec<Vec<i8>> = mask
        .values()
        .chunks(4)
        .map(|row| row.iter().map(|value| value.get()).collect())
        .collect();
    assert_eq!(
        rows,
        [vec![40, 40, 40, 0], vec![40, 40, 0, 0], vec![40, 0, 0, 0]]
    );
}

// A polygon whose bounding box reaches past a far edge, or before the origin, draws nothing.
#[test]
fn a_polygon_that_reaches_off_the_cells_draws_nothing() {
    let geometry = GridGeometry::new(4, 4, positive(0.25), [0.0, 0.0]).unwrap();
    for points in [
        [[0.1, 0.1], [1.0, 0.1], [0.1, 0.9]],
        [[-0.01, 0.1], [0.9, 0.1], [0.1, 0.9]],
        [[0.1, 0.1], [0.9, 0.1], [0.1, 1.2]],
    ] {
        let mut mask = Mask::filled(geometry, OccupancyValue::UNKNOWN);
        let polygon = ZonePolygon::parse(&points).unwrap();
        assert!(!mask.put_fill(&polygon, OccupancyValue::OCCUPIED, Overlay::Sequence));
        assert!(
            mask.values()
                .iter()
                .all(|&value| value == OccupancyValue::UNKNOWN)
        );
    }
}

#[test]
fn a_mask_wants_a_value_a_cell() {
    let geometry = GridGeometry::new(3, 2, positive(0.5), [0.0, 0.0]).unwrap();
    assert_eq!(
        Mask::from_values(geometry, vec![OccupancyValue::FREE; 5]),
        Err(ValueCount {
            values: 5,
            size_x: 3,
            size_y: 2
        })
    );
    let mask = Mask::from_values(geometry, (0..6).map(|v| value(v * 10)).collect()).unwrap();
    assert_eq!(mask.value_at([1.2, 0.7]), Some(value(50)));
    assert_eq!(mask.value_at([1.5, 0.7]), None);
    assert_eq!(mask.value_at([-0.1, 0.7]), None);
}

fn zone(name: &str, kind: ZoneKind, points: &[[f64; 2]]) -> Zone {
    Zone {
        name: name.into(),
        kind,
        polygon: ZonePolygon::parse(points).unwrap(),
    }
}

fn speed(max_speed_m_s: f64) -> ZoneKind {
    ZoneKind::Speed {
        max_speed_m_s: positive(max_speed_m_s),
    }
}

fn limit(max_speed_m_s: f64) -> SpeedMaskValue {
    SpeedMaskValue::Limit(PositiveFinite::parse(max_speed_m_s).unwrap())
}

/// Two rectangles over the cells of a 4 by 1 row of 1 m cells: the first over cells 0 to 2,
/// the second over cells 2 and 3.
const FIRST: [[f64; 2]; 4] = [[0.0, 0.0], [3.0, 0.0], [3.0, 0.99], [0.0, 0.99]];
const SECOND: [[f64; 2]; 4] = [[2.0, 0.0], [3.99, 0.0], [3.99, 0.99], [2.0, 0.99]];

fn row_of_four() -> GridGeometry {
    GridGeometry::new(4, 1, positive(1.0), [0.0, 0.0]).unwrap()
}

// A keepout mask is occupied in its keepout zones and unknown elsewhere, a speed zone
// drawing nothing on it; a speed mask holds each speed zone's speed, the later zone over the
// earlier where they overlap, no limit elsewhere, a keepout zone drawing nothing on it.
#[test]
fn a_maps_masks_draw_their_zones_in_order() {
    let zones = [
        zone("slow", speed(0.3), &FIRST),
        zone("stairs", ZoneKind::Keepout, &SECOND),
        zone("slower", speed(0.1), &SECOND),
    ];
    let keepout = keepout_mask(row_of_four(), &zones).unwrap();
    let unknown = OccupancyValue::UNKNOWN;
    let occupied = OccupancyValue::OCCUPIED;
    assert_eq!(keepout.values(), [unknown, unknown, occupied, occupied]);
    let speeds = speed_mask(row_of_four(), &zones).unwrap();
    assert_eq!(
        speeds.values(),
        [limit(0.3), limit(0.3), limit(0.1), limit(0.1)]
    );
    let reordered = [zones[2].clone(), zones[0].clone()];
    let speeds = speed_mask(row_of_four(), &reordered).unwrap();
    assert_eq!(
        speeds.values(),
        [limit(0.3), limit(0.3), limit(0.3), limit(0.1)]
    );
    assert_eq!(
        speed_mask(row_of_four(), &[]).unwrap().values(),
        [SpeedMaskValue::NoLimit; 4]
    );
}

#[test]
fn a_zone_off_the_cells_is_refused_by_its_name() {
    let off = [[0.0, 0.0], [4.0, 0.0], [4.0, 0.5]];
    let zones = [
        zone("dock", speed(0.2), &FIRST),
        zone("hall", ZoneKind::Keepout, &off),
    ];
    assert_eq!(
        keepout_mask(row_of_four(), &zones),
        Err(ZoneOffMask {
            name: "hall".into()
        })
    );
    let zones = [zone("dock", speed(0.2), &off)];
    let refused = speed_mask(row_of_four(), &zones).unwrap_err();
    assert_eq!(refused.name, "dock");
    assert!(refused.to_string().contains("lie on the map"), "{refused}");
}
