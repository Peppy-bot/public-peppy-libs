//! The speed filter on drawn masks and paths: without a lookahead the limit is the mask
//! cell's under the base, released on a cell of no limit and kept on an unknown cell or off
//! the mask; with one, the limit is the least of the base's cell and of the path's poses
//! from the segment nearest the base within the stopping distance along the path, none
//! when no cell there limits; a limit ahead other than the base's holds the distance at the
//! next call; and a new path starts the search for the nearest segment over.

mod common;

use common::finite::positive;
use common::paths::{along_x, lattice_paths, there_and_back};
use common::poses::planar;
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::filters::speed::{PathLookahead, SpeedFilter};
use navigation_core::grid::GridGeometry;
use navigation_core::mask::{Mask, SpeedMaskValue};

/// SpeedFilter's defaults (speed_filter.cpp:75-82).
const MAX_DECEL: f64 = -0.5;
const MIN_LOOKAHEAD: f64 = 0.3;
const MAX_LOOKAHEAD: f64 = 5.0;

fn lookahead() -> PathLookahead {
    PathLookahead::parse(MAX_DECEL, MIN_LOOKAHEAD, MAX_LOOKAHEAD).unwrap()
}

fn limit(m_s: f64) -> SpeedMaskValue {
    SpeedMaskValue::Limit(positive(m_s))
}

fn limited(m_s: f64) -> Option<PositiveFinite> {
    Some(positive(m_s))
}

/// A row of 1 m cells along +X from x = -0.5, each of `values`.
fn row(values: Vec<SpeedMaskValue>) -> Mask<SpeedMaskValue> {
    row_of(1.0, values)
}

/// A row of cells of `side` m along +X, the first centered on the origin, each of `values`.
fn row_of(side: f64, values: Vec<SpeedMaskValue>) -> Mask<SpeedMaskValue> {
    let geometry = GridGeometry::new(
        values.len() as u32,
        1,
        positive(side),
        [-side / 2.0, -side / 2.0],
    )
    .unwrap();
    Mask::from_values(geometry, values).unwrap()
}

/// The lattice of the drawn paths: 9 by 9 cells of 0.25 m about the origin, the paths'
/// poses on the cell corners within 4 steps of it.
fn lattice() -> GridGeometry {
    GridGeometry::new(9, 9, positive(0.25), [-1.125, -1.125]).unwrap()
}

/// A value of a speed mask's cell: unknown, no limit, or a limit of 0.1 to 1 m/s.
#[hegel::composite]
fn speed_values(tc: &TestCase) -> SpeedMaskValue {
    match tc.draw(gs::integers::<u8>().min_value(0).max_value(3)) {
        0 => SpeedMaskValue::Unknown,
        1 => SpeedMaskValue::NoLimit,
        _ => limit(tc.draw(gs::floats().min_value(0.1).max_value(1.0))),
    }
}

/// The limit a cell's value gives: none for no limit, nothing for unknown or off the mask,
/// as an option of an option.
fn read(mask: &Mask<SpeedMaskValue>, pose: PlanarPose) -> Option<Option<f64>> {
    match mask.value_at([pose.x(), pose.y()])? {
        SpeedMaskValue::Unknown => None,
        SpeedMaskValue::NoLimit => Some(None),
        SpeedMaskValue::Limit(limit) => Some(Some(limit.get())),
    }
}

/// The index of the segment of `path` nearest `point`, the first of equally near ones;
/// 0 for a path of one pose.
fn nearest_segment(path: &[PlanarPose], point: [f64; 2]) -> usize {
    let distance = |start: PlanarPose, end: PlanarPose| {
        let [dx, dy] = [end.x() - start.x(), end.y() - start.y()];
        let length_sq = dx * dx + dy * dy;
        if length_sq <= 1e-9 {
            return (point[0] - start.x()).hypot(point[1] - start.y());
        }
        let t = (((point[0] - start.x()) * dx + (point[1] - start.y()) * dy) / length_sq)
            .clamp(0.0, 1.0);
        (point[0] - (start.x() + t * dx)).hypot(point[1] - (start.y() + t * dy))
    };
    path.windows(2)
        .enumerate()
        .fold((0, f64::MAX), |(nearest, least), (index, segment)| {
            let here = distance(segment[0], segment[1]);
            if here < least {
                (index, here)
            } else {
                (nearest, least)
            }
        })
        .0
}

// A fresh filter with a lookahead, on a drawn mask and path, gives the least limit of the
// base's cell and of the path's poses from the segment nearest the base while the distance
// along the path before them lies within the stopping distance at the base's speed; none
// when no cell there limits; and no change when the base's cell is unknown or off the mask.
#[hegel::test(test_cases = 300)]
fn the_lookahead_limit_is_the_least_within_the_stopping_distance(tc: TestCase) {
    let geometry = lattice();
    let cells = geometry.cell_count();
    let values = tc.draw(gs::vecs(speed_values()).min_size(cells).max_size(cells));
    let mask = Mask::from_values(geometry, values).unwrap();
    let path = tc.draw(lattice_paths(8, 4));
    let base = tc.draw(common::paths::lattice_poses(5));
    let speed_m_s = tc.draw(gs::floats().min_value(-2.0).max_value(2.0));
    let mut filter = SpeedFilter::new(Some(lookahead()));
    filter.take_path(path.clone());
    let given = filter.process(&mask, base, speed_m_s);
    let Some(at_base) = read(&mask, base) else {
        assert_eq!(given, None, "a fresh filter keeps no limit");
        return;
    };
    let reach =
        (speed_m_s * speed_m_s / (2.0 * MAX_DECEL.abs())).clamp(MIN_LOOKAHEAD, MAX_LOOKAHEAD);
    let start = nearest_segment(&path, [base.x(), base.y()]);
    let mut along = 0.0;
    let mut ahead = Vec::new();
    for (index, pose) in path.iter().enumerate().skip(start) {
        if along > reach {
            break;
        }
        ahead.push(*pose);
        if let Some(next) = path.get(index + 1) {
            along += pose.distance_to(*next);
        }
    }
    let least = ahead
        .iter()
        .filter_map(|&pose| read(&mask, pose).flatten())
        .chain(at_base)
        .min_by(f64::total_cmp);
    assert_eq!(given.map(PositiveFinite::get), least);
}

// Without a lookahead the limit is the base's cell's: a limit, no limit, and on an unknown
// cell or off the mask the limit before it.
#[test]
fn the_limit_is_the_base_cells_and_is_kept_where_the_cell_tells_none() {
    let mask = row(vec![
        limit(0.3),
        SpeedMaskValue::Unknown,
        SpeedMaskValue::NoLimit,
    ]);
    let mut filter = SpeedFilter::new(None);
    assert_eq!(filter.speed_limit(), None);
    assert_eq!(
        filter.process(&mask, planar(0.0, 0.0, 0.0), 0.5),
        limited(0.3)
    );
    assert_eq!(
        filter.process(&mask, planar(1.0, 0.0, 0.0), 0.5),
        limited(0.3)
    );
    assert_eq!(
        filter.process(&mask, planar(5.0, 0.0, 0.0), 0.5),
        limited(0.3)
    );
    assert_eq!(filter.speed_limit(), limited(0.3));
    assert_eq!(filter.process(&mask, planar(2.0, 0.0, 0.0), 0.5), None);
    // A filter with a lookahead and no path reads the base's cell alone.
    let mut filter = SpeedFilter::new(Some(lookahead()));
    let ahead = row(vec![SpeedMaskValue::NoLimit, limit(0.2)]);
    assert_eq!(filter.process(&ahead, planar(0.0, 0.0, 0.0), 1.0), None);
}

// The base at x = 0 moving at 1 m/s stops within 1 m, which reaches the poses up to x = 1:
// a limit from x = 1.5 lies beyond it, and one from x = 0.5 within it. That limit differs
// from the base's none, so the 1 m distance is held, and at the next call, the base at
// rest, whose stopping distance is the 0.3 m minimum, the lookahead still reaches it. On
// the limit's cell the limit ahead is the base's, and the hold is released: with the search
// started over, the base at rest at x = 0 looks 0.3 m ahead and finds no limit.
#[test]
fn a_limit_ahead_holds_the_lookahead_distance() {
    let path = along_x(&[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]);
    let far = row(vec![
        SpeedMaskValue::NoLimit,
        SpeedMaskValue::NoLimit,
        limit(0.2),
        SpeedMaskValue::NoLimit,
    ]);
    let mut filter = SpeedFilter::new(Some(lookahead()));
    filter.take_path(path.clone());
    assert_eq!(filter.process(&far, planar(0.0, 0.0, 0.0), 1.0), None);
    let near = row(vec![
        SpeedMaskValue::NoLimit,
        limit(0.2),
        SpeedMaskValue::NoLimit,
        SpeedMaskValue::NoLimit,
    ]);
    let mut filter = SpeedFilter::new(Some(lookahead()));
    filter.take_path(path.clone());
    assert_eq!(
        filter.process(&near, planar(0.0, 0.0, 0.0), 1.0),
        limited(0.2)
    );
    assert_eq!(
        filter.process(&near, planar(0.0, 0.0, 0.0), 0.0),
        limited(0.2)
    );
    assert_eq!(
        filter.process(&near, planar(1.0, 0.0, 0.0), 0.0),
        limited(0.2)
    );
    filter.take_path(path.clone());
    assert_eq!(filter.process(&near, planar(0.0, 0.0, 0.0), 0.0), None);
    // A fresh filter at rest looks 0.3 m ahead and finds no limit.
    let mut resting = SpeedFilter::new(Some(lookahead()));
    resting.take_path(path);
    assert_eq!(resting.process(&near, planar(0.0, 0.0, 0.0), 0.0), None);
}

// The base at x = 0 moving at 1 m/s looks 1 m ahead: the pose at x = 1, 1 m along the path,
// lies within the lookahead and its limit holds; the pose at x = 1.5 lies past it, and its
// lower limit does not.
#[test]
fn a_pose_exactly_the_lookahead_along_the_path_is_read() {
    let mask = row_of(
        0.5,
        vec![
            SpeedMaskValue::NoLimit,
            SpeedMaskValue::NoLimit,
            limit(0.2),
            limit(0.1),
        ],
    );
    let mut filter = SpeedFilter::new(Some(lookahead()));
    filter.take_path(along_x(&[0.0, 0.5, 1.0, 1.5]));
    assert_eq!(
        filter.process(&mask, planar(0.0, 0.0, 0.0), 1.0),
        limited(0.2)
    );
}

// On a path out to x = 2 and back, the search for the segment nearest the base starts at
// the one found before: once the base was found near the far end, at x = 0.1 the nearest
// segment ahead is on the way back, past the limit at x = 1.2. A new path starts the search
// at its first segment, on the way out, and the limit is ahead again.
#[test]
fn a_new_path_starts_the_search_for_the_nearest_segment_over() {
    let path = there_and_back(2.0, 0.1);
    let mask = row(vec![
        SpeedMaskValue::NoLimit,
        limit(0.25),
        SpeedMaskValue::NoLimit,
    ]);
    let fast = 3.0;
    let mut filter = SpeedFilter::new(Some(lookahead()));
    filter.take_path(path.clone());
    assert_eq!(
        filter.process(&mask, planar(0.1, 0.0, 0.0), fast),
        limited(0.25)
    );
    filter.process(&mask, planar(1.9, 0.0, 0.0), fast);
    assert_eq!(filter.process(&mask, planar(0.1, 0.0, 0.0), fast), None);
    filter.take_path(path);
    assert_eq!(
        filter.process(&mask, planar(0.1, 0.0, 0.0), fast),
        limited(0.25)
    );
}
