//! A mobile base's footprint: the outline it covers about its center, in
//! meters in the base's frame, as base_state:v1's describe_base gives it.
//!
//! An outline is three or more points, each once, counterclockwise, whose
//! edges, the last closing back to the first, do not cross one another, and
//! which encloses the base's center, the frame's origin, off its edges.
//! [`Footprint::parse`] holds a footprint to that rule, and
//! [`Footprint::points`] gives its points back as parsed, the points
//! describe_base carries.
//!
//! [`Footprint::holds`] tells whether a body's outline on the floor, the
//! convex hull of its points rounded by a radius, lies within the footprint,
//! and [`PartsWithinFootprint`] is base_state's parts_within_footprint as a
//! base reads it at each base_states: true on a robot with no limb, and on a
//! robot with limbs the flag their readout records at the time of the joints
//! it judged ([`StampedFlags`]). [`is_point_inside_polygon`] is nav2_util's
//! ray cast.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::non_negative_finite::NonNegativeFinite;
use crate::sync::lock_ignoring_poison;
use crate::time::elapsed_ns;

/// The outline a base covers about its center, in meters in the base's frame:
/// three or more points, counterclockwise, as the module states.
#[derive(Debug, Clone, PartialEq)]
pub struct Footprint {
    points: Vec<[f64; 2]>,
}

/// Why points make no footprint.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FootprintError {
    #[error("a footprint of {0} points is no polygon: give at least 3 points")]
    TooFew(usize),
    #[error(
        "footprint point {index}, {point:?}, is not a point: give finite coordinates in meters"
    )]
    NotFinite { index: usize, point: [f64; 2] },
    #[error("footprint points {first} and {second} are one point: give each point once")]
    RepeatedPoint { first: usize, second: usize },
    #[error(
        "the footprint's edges from point {first} and from point {second} cross: give an \
         outline that does not cross itself"
    )]
    Crossing { first: usize, second: usize },
    #[error(
        "the footprint's points run clockwise or enclose no area: give them counterclockwise \
         about the base's center"
    )]
    NotCounterclockwise,
    #[error(
        "the footprint leaves the base's center, the robot frame's origin, out or on its \
         outline: give an outline around the origin"
    )]
    CenterOutside,
}

impl Footprint {
    /// The footprint of `points`, in meters in the base's frame.
    pub fn parse(points: &[[f64; 2]]) -> Result<Self, FootprintError> {
        check_outline(points)?;
        Ok(Self {
            points: points.to_vec(),
        })
    }

    /// The outline's points, counterclockwise, as parsed.
    pub fn points(&self) -> &[[f64; 2]] {
        &self.points
    }

    /// Whether the outline on the floor of a body, the convex hull of
    /// `points` in the base's frame rounded by `radius`, lies within the
    /// footprint: every point inside the outline, by
    /// [`is_point_inside_polygon`], and every edge of the outline clear of
    /// the hull's sides, with no point in common, and at least `radius` from
    /// the hull. With every point inside, the outline, one closed curve,
    /// enters the hull only across a side of it. On a concave outline, an
    /// edge that crosses the hull between two points inside it leaves the
    /// body unheld at any radius. A body of no points is held.
    pub fn holds(&self, points: &[[f64; 2]], radius: NonNegativeFinite) -> bool {
        let inside = |point: &[f64; 2]| is_point_inside_polygon(point[0], point[1], &self.points);
        if !points.iter().all(inside) {
            return false;
        }
        let hull = convex_hull(points);
        closed_edges(&self.points).all(|edge| {
            !closed_edges(&hull).any(|side| segments_meet(edge, side))
                && distance_apart(edge, &hull) >= radius.get()
        })
    }
}

/// base_state's parts_within_footprint, as a base reads it at the timestamp
/// of each base_states.
#[derive(Clone, Debug)]
pub enum PartsWithinFootprint {
    /// A robot with no limb, whose parts all stand within its footprint.
    NoLimbs,
    /// A robot with limbs, whose readout records the flag at the time of the
    /// joints it judged.
    Limbs(StampedFlags),
}

impl PartsWithinFootprint {
    /// Whether every part of the robot stands within its footprint at
    /// `timestamp_ns`: always on a robot with no limb, and on one with limbs
    /// the flag [`StampedFlags::at`] reads.
    pub fn at(&self, timestamp_ns: i64) -> bool {
        match self {
            Self::NoLimbs => true,
            Self::Limbs(flags) => flags.at(timestamp_ns),
        }
    }
}

/// The flags the readout of a robot's limbs records, each stamped with the
/// time of the joints it judged (ns), kept over a span from the newest
/// recorded: shared by the readout that records them and the base that reads
/// them. Clones share the flags.
#[derive(Clone, Debug)]
pub struct StampedFlags {
    flags: Arc<Mutex<VecDeque<(i64, bool)>>>,
    span_ns: i64,
}

impl StampedFlags {
    /// Flags kept over `span` from the newest recorded, none recorded yet.
    pub fn new(span: Duration) -> Self {
        Self {
            flags: Arc::default(),
            span_ns: i64::try_from(span.as_nanos()).unwrap_or(i64::MAX),
        }
    }

    /// Record `within`, the flag of the joints measured at `stamp_ns`. The
    /// flags stamped more than the span before it, or after it, go.
    pub fn record(&self, stamp_ns: i64, within: bool) {
        let mut flags = lock_ignoring_poison(&self.flags);
        flags.retain(|&(stamp, _)| self.in_span(stamp, stamp_ns));
        flags.push_back((stamp_ns, within));
    }

    /// The newest flag stamped at or before `timestamp_ns` and at most the
    /// span before it, or false with none.
    pub fn at(&self, timestamp_ns: i64) -> bool {
        lock_ignoring_poison(&self.flags)
            .iter()
            .rev()
            .find(|&&(stamp, _)| self.in_span(stamp, timestamp_ns))
            .is_some_and(|&(_, within)| within)
    }

    /// Whether a flag stamped `stamp_ns` stands at or before `at_ns` and at
    /// most the span before it.
    fn in_span(&self, stamp_ns: i64, at_ns: i64) -> bool {
        (0..=self.span_ns).contains(&elapsed_ns(stamp_ns, at_ns))
    }
}

/// nav2_util's `isPointInsidePolygon` (include/nav2_util/geometry_utils.hpp):
/// whether a ray from (`px`, `py`) along +X crosses the polygon's edges an
/// odd number of times, so a polygon of no points holds no point. Inlined
/// into its callers, so each runs it at its own optimization level:
/// base_navigator's dev profile builds navigation_core, whose grid loops call
/// it per cell, at 3.
#[inline]
pub fn is_point_inside_polygon(px: f64, py: f64, polygon: &[[f64; 2]]) -> bool {
    let Some(last) = polygon.len().checked_sub(1) else {
        return false;
    };
    let mut inside = false;
    let mut i = last;
    for j in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[j]);
        if (py <= a[1]) == (py > b[1]) {
            let x_inter = a[0] + (py - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if x_inter > px {
                inside = !inside;
            }
        }
        i = j;
    }
    inside
}

/// Each edge of the closed outline `points`, from each point to the next,
/// the last back to the first: one edge from a lone point to itself.
fn closed_edges(points: &[[f64; 2]]) -> impl Iterator<Item = ([f64; 2], [f64; 2])> + '_ {
    points
        .iter()
        .copied()
        .zip(points.iter().copied().cycle().skip(1))
}

/// The convex hull of `points`, counterclockwise, by Andrew's monotone
/// chain: each corner once and no point between two corners, so one point
/// for points that are all one, and two for points on one line. A coordinate
/// of -0.0 is 0.0 to it ([`unsigned_zero`]).
fn convex_hull(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut sorted: Vec<[f64; 2]> = points
        .iter()
        .map(|point| point.map(unsigned_zero))
        .collect();
    sorted.sort_by(|p, q| p[0].total_cmp(&q[0]).then(p[1].total_cmp(&q[1])));
    sorted.dedup();
    if sorted.len() < 3 {
        return sorted;
    }
    let lower = half_hull(sorted.iter().copied());
    let upper = half_hull(sorted.iter().rev().copied());
    [lower, upper].concat()
}

/// `coordinate` with -0.0 as 0.0: `total_cmp`, the hull's sort, orders -0.0
/// before 0.0, and the monotone chain takes the points of one x as one run
/// ordered by y.
fn unsigned_zero(coordinate: f64) -> f64 {
    if coordinate == 0.0 { 0.0 } else { coordinate }
}

/// The half of a convex hull that `sorted`, points in the order of one
/// sweep across them, turns left along, from the first point up to the last
/// one, which the other half starts from.
fn half_hull(sorted: impl Iterator<Item = [f64; 2]>) -> Vec<[f64; 2]> {
    let mut half: Vec<[f64; 2]> = Vec::new();
    for point in sorted {
        while let [.., before, last] = half[..]
            && turn(before, last, point) <= 0.0
        {
            half.pop();
        }
        half.push(point);
    }
    half.pop();
    half
}

/// The distance between `edge` and the convex hull `hull`, which lie apart:
/// the least distance between an end of the edge and a side of the hull, or
/// a corner of the hull and the edge, which is where two convex sets apart
/// come closest.
fn distance_apart((a, b): ([f64; 2], [f64; 2]), hull: &[[f64; 2]]) -> f64 {
    closed_edges(hull)
        .flat_map(|side| [distance_to_segment(a, side), distance_to_segment(b, side)])
        .chain(
            hull.iter()
                .map(|&corner| distance_to_segment(corner, (a, b))),
        )
        .fold(f64::INFINITY, f64::min)
}

/// The distance from `point` to the segment from `a` to `b`, which may be
/// one point.
fn distance_to_segment(point: [f64; 2], (a, b): ([f64; 2], [f64; 2])) -> f64 {
    let (along_x, along_y) = (b[0] - a[0], b[1] - a[1]);
    let length_sq = along_x * along_x + along_y * along_y;
    let t = if length_sq == 0.0 {
        0.0
    } else {
        (((point[0] - a[0]) * along_x + (point[1] - a[1]) * along_y) / length_sq).clamp(0.0, 1.0)
    };
    (point[0] - (a[0] + t * along_x)).hypot(point[1] - (a[1] + t * along_y))
}

/// Checks that `points` make a footprint: three or more finite points, each
/// once, counterclockwise, an outline that does not cross itself and
/// encloses the origin off its edges.
fn check_outline(points: &[[f64; 2]]) -> Result<(), FootprintError> {
    if points.len() < 3 {
        return Err(FootprintError::TooFew(points.len()));
    }
    if let Some((index, &point)) = points
        .iter()
        .enumerate()
        .find(|(_, point)| !point.iter().all(|c| c.is_finite()))
    {
        return Err(FootprintError::NotFinite { index, point });
    }
    let n = points.len();
    let pairs = || (0..n).flat_map(move |first| (first + 1..n).map(move |second| (first, second)));
    if let Some((first, second)) = pairs().find(|&(a, b)| points[a] == points[b]) {
        return Err(FootprintError::RepeatedPoint { first, second });
    }
    let edge = |i: usize| (points[i], points[(i + 1) % n]);
    if let Some((first, second)) = pairs().find(|&(a, b)| edges_cross(edge(a), edge(b), n, a, b)) {
        return Err(FootprintError::Crossing { first, second });
    }
    let twice_area: f64 = (0..n)
        .map(|i| {
            let (a, b) = edge(i);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum();
    if twice_area <= 0.0 {
        return Err(FootprintError::NotCounterclockwise);
    }
    if !encloses_origin(points) {
        return Err(FootprintError::CenterOutside);
    }
    Ok(())
}

/// Twice the signed area of the triangle `a`, `b`, `c`: above 0 when `c` lies
/// left of the line from `a` to `b`.
fn turn(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Whether `p`, on the line through `a` and `b`, lies on the segment between
/// them.
fn within(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    a[0].min(b[0]) <= p[0]
        && p[0] <= a[0].max(b[0])
        && a[1].min(b[1]) <= p[1]
        && p[1] <= a[1].max(b[1])
}

/// Whether two edges of an outline of `n` points, from points `i` and `j`,
/// `i` before `j`, meet anywhere but at the vertex two neighboring edges
/// share.
fn edges_cross(
    (a, b): ([f64; 2], [f64; 2]),
    (c, d): ([f64; 2], [f64; 2]),
    n: usize,
    i: usize,
    j: usize,
) -> bool {
    let neighbors = j == i + 1 || (i == 0 && j == n - 1);
    if neighbors {
        // The shared vertex is b == c, or d == a for the closing edge: the
        // edges overlap when they run back along one line.
        let (before, shared, after) = if j == i + 1 { (a, b, d) } else { (c, a, b) };
        return turn(before, shared, after) == 0.0
            && (within(before, shared, after) || within(shared, after, before));
    }
    segments_meet((a, b), (c, d))
}

/// Whether the segments from `a` to `b` and from `c` to `d`, either of which
/// may be one point, have a point in common.
fn segments_meet((a, b): ([f64; 2], [f64; 2]), (c, d): ([f64; 2], [f64; 2])) -> bool {
    let (t1, t2) = (turn(c, d, a), turn(c, d, b));
    let (t3, t4) = (turn(a, b, c), turn(a, b, d));
    if t1 * t2 < 0.0 && t3 * t4 < 0.0 {
        return true;
    }
    (t1 == 0.0 && within(c, d, a))
        || (t2 == 0.0 && within(c, d, b))
        || (t3 == 0.0 && within(a, b, c))
        || (t4 == 0.0 && within(a, b, d))
}

/// Whether the origin lies inside the outline `points`, off every edge: off
/// the edges, the ray cast ([`is_point_inside_polygon`]) judges it.
fn encloses_origin(points: &[[f64; 2]]) -> bool {
    let on_an_edge = closed_edges(points)
        .any(|(a, b)| turn(a, b, [0.0, 0.0]) == 0.0 && within(a, b, [0.0, 0.0]));
    !on_an_edge && is_point_inside_polygon(0.0, 0.0, points)
}

#[cfg(test)]
mod tests {
    use super::*;

    use hegel::TestCase;
    use hegel::generators as gs;

    const SQUARE: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];

    /// The square with a notch cut into its top edge, down to y = 0.25
    /// between x = -0.25 and x = 0.25.
    const NOTCHED: [[f64; 2]; 8] = [
        [-1.0, -1.0],
        [1.0, -1.0],
        [1.0, 1.0],
        [0.25, 1.0],
        [0.25, 0.25],
        [-0.25, 0.25],
        [-0.25, 1.0],
        [-1.0, 1.0],
    ];

    fn radius(value: f64) -> NonNegativeFinite {
        NonNegativeFinite::parse(value).expect("a radius of at least 0")
    }

    // A point inside the square is inside, one beyond an edge is not, and
    // on the edges the ray rule takes the left and upper edges in.
    #[test]
    fn a_point_is_inside_by_the_ray_rule() {
        assert!(is_point_inside_polygon(0.0, 0.0, &SQUARE));
        assert!(!is_point_inside_polygon(1.5, 0.0, &SQUARE));
        assert!(!is_point_inside_polygon(0.0, 1.5, &SQUARE));
        assert!(is_point_inside_polygon(-1.0, 0.0, &SQUARE));
        assert!(!is_point_inside_polygon(1.0, 0.0, &SQUARE));
        assert!(is_point_inside_polygon(0.0, 1.0, &SQUARE));
        assert!(!is_point_inside_polygon(0.0, -1.0, &SQUARE));
    }

    // A polygon of no points has no edge for the ray to cross, so no point is
    // inside it, as nav2_util's loop over no edges answers.
    #[test]
    fn no_point_is_inside_a_polygon_of_no_points() {
        assert!(!is_point_inside_polygon(0.0, 0.0, &[]));
    }

    // The hull takes -0.0 and 0.0 as one coordinate: a body with a point at
    // x = -0.0 keeps the corner (0, -0.95) the 0.1 radius carries past the
    // square's bottom edge, as the same body at x = 0.0 does.
    #[test]
    fn a_body_with_a_negative_zero_coordinate_is_judged_as_with_zero() {
        let square = Footprint::parse(&SQUARE).expect("a square");
        let body_at = |zero: f64| [[zero, 0.0], [0.0, -0.95], [0.0, 0.5], [0.5, 0.0]];
        assert!(!square.holds(&body_at(0.0), radius(0.1)));
        assert!(!square.holds(&body_at(-0.0), radius(0.1)));
    }

    // On a convex footprint a body is held while its rounded hull stays
    // inside: up to touching an edge at its radius, and not past it.
    #[test]
    fn a_convex_footprint_holds_a_rounded_body_up_to_its_edges() {
        let square = Footprint::parse(&SQUARE).expect("a square");
        let body = [[0.25, -0.25], [0.5, 0.0], [0.25, 0.25]];
        assert!(square.holds(&body, radius(0.0)));
        assert!(square.holds(&body, radius(0.5)), "the body touches x = 1");
        assert!(!square.holds(&body, radius(0.5000001)));
        assert!(!square.holds(&[[0.0, 0.0], [1.5, 0.0]], radius(0.0)));
        assert!(
            !square.holds(&[[-1.0, 0.0]], radius(0.0)),
            "a point on an edge the ray rule takes in meets the edge"
        );
        assert!(square.holds(&[], radius(0.5)), "no points");
        // A sliver along the diagonal: a turn about one of its sides rounds
        // the square's corner (1, 1) onto that side.
        let sliver = [
            [0.0, 0.0],
            [2.7638205745654984e-53, 2.7638205745654984e-53],
            [1.1591269220898192e-69, 0.0],
        ];
        assert!(square.holds(&sliver, radius(0.0)));
    }

    // On a concave footprint, a body whose every point lies inside is held
    // only while no edge of the notch enters its hull, at a radius of 0 too.
    #[test]
    fn a_notched_footprint_holds_no_body_its_notch_cuts() {
        let notched = Footprint::parse(&NOTCHED).expect("a notched square");
        let across_the_notch = [[-0.5, 0.5], [0.5, 0.5]];
        assert!(
            across_the_notch
                .iter()
                .all(|p| is_point_inside_polygon(p[0], p[1], &NOTCHED)),
            "both points lie inside"
        );
        assert!(!notched.holds(&across_the_notch, radius(0.0)));
        let under_the_notch = [[-0.5, 0.0], [0.5, 0.0], [0.5, -0.5], [-0.5, -0.5]];
        assert!(notched.holds(&under_the_notch, radius(0.0)));
        assert!(
            notched.holds(&under_the_notch, radius(0.25)),
            "the notch's floor stands 0.25 above"
        );
        assert!(!notched.holds(&under_the_notch, radius(0.2500001)));
        let beside_the_notch = [[-0.5, 0.75], [-0.5, -0.5]];
        assert!(notched.holds(&beside_the_notch, radius(0.125)));
        assert!(
            !notched.holds(&beside_the_notch, radius(0.375)),
            "the notch's side stands 0.25 away"
        );
    }

    // On the square, a rounded hull lies inside exactly while each point
    // stands at least the radius inside every side; a body within `TOL` of
    // that bound is left out, where rounding decides it.
    #[hegel::test]
    fn a_square_holds_a_body_exactly_while_it_stays_the_radius_inside(tc: TestCase) {
        const TOL: f64 = 1e-9;
        let square = Footprint::parse(&SQUARE).expect("a square");
        let count: usize = tc.draw(gs::integers().min_value(1).max_value(6));
        let body: Vec<[f64; 2]> = (0..count)
            .map(|_| {
                let coordinate = || gs::floats().min_value(-1.5).max_value(1.5);
                [tc.draw(coordinate()), tc.draw(coordinate())]
            })
            .collect();
        let r: f64 = tc.draw(gs::floats().min_value(0.0).max_value(1.0));
        let margin = body
            .iter()
            .map(|p| 1.0 - r - p[0].abs().max(p[1].abs()))
            .fold(f64::INFINITY, f64::min);
        if margin.abs() <= TOL {
            return;
        }
        assert_eq!(
            square.holds(&body, radius(r)),
            margin > 0.0,
            "{body:?} at {r}"
        );
    }

    // The flags of a robot's limbs read the newest flag at or before the time
    // asked, within the span; none, false; a robot with no limb, true.
    #[test]
    fn the_parts_flag_is_the_newest_recorded_at_or_before_the_time_within_the_span() {
        const SPAN_NS: i64 = 500_000_000;
        let flags = StampedFlags::new(Duration::from_nanos(SPAN_NS.unsigned_abs()));
        let parts = PartsWithinFootprint::Limbs(flags.clone());
        assert!(!parts.at(1_000), "no flag recorded yet");
        flags.record(1_000, true);
        flags.record(2_000, false);
        assert!(!parts.at(999), "no flag at or before the time");
        assert!(parts.at(1_000));
        assert!(parts.at(1_999));
        assert!(!parts.at(2_000));
        flags.record(3_000, true);
        assert!(parts.at(3_000 + SPAN_NS));
        assert!(!parts.at(3_001 + SPAN_NS), "the newest is past the span");
        flags.record(2_500, false);
        assert!(
            !parts.at(3_000),
            "a flag stamped before the newest drops the newer ones"
        );
        flags.record(2_500 + 2 * SPAN_NS, true);
        assert!(
            !parts.at(2_500),
            "the flags more than the span before the newest go"
        );
        flags.record(i64::MIN, true);
        assert!(!parts.at(i64::MAX), "a stamp the whole range before");
        assert!(PartsWithinFootprint::NoLimbs.at(i64::MIN));
    }

    // A footprint holds each point once, does not cross itself, and encloses
    // the base's center off its outline; a concave outline around its center
    // is one.
    #[test]
    fn a_footprint_wants_a_simple_outline_around_its_center() {
        assert_eq!(
            Footprint::parse(&[[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [0.2, -0.2]]),
            Err(FootprintError::RepeatedPoint {
                first: 1,
                second: 3
            })
        );
        // A bow tie: its second edge crosses its fourth.
        assert_eq!(
            Footprint::parse(&[[-0.2, -0.2], [0.2, 0.2], [0.2, -0.2], [-0.2, 0.2]]),
            Err(FootprintError::Crossing {
                first: 0,
                second: 2
            })
        );
        // A spike runs back along its own edge.
        assert!(matches!(
            Footprint::parse(&[
                [-0.2, -0.2],
                [0.4, -0.2],
                [0.2, -0.2],
                [0.2, 0.2],
                [-0.2, 0.2]
            ]),
            Err(FootprintError::Crossing { .. })
        ));
        assert_eq!(
            Footprint::parse(&[[0.1, -0.1], [0.5, -0.1], [0.5, 0.1], [0.1, 0.1]]),
            Err(FootprintError::CenterOutside)
        );
        assert_eq!(
            Footprint::parse(&[[0.0, -0.1], [0.5, -0.1], [0.5, 0.1], [0.0, 0.1]]),
            Err(FootprintError::CenterOutside)
        );
        let parsed = Footprint::parse(&NOTCHED).expect("a notched square around its center");
        assert_eq!(parsed.points(), NOTCHED);
    }

    #[test]
    fn a_footprint_wants_three_finite_points_counterclockwise() {
        assert_eq!(
            Footprint::parse(&[[0.0, 0.0], [1.0, 0.0]]),
            Err(FootprintError::TooFew(2))
        );
        assert_eq!(
            Footprint::parse(&[[0.0, 0.0], [1.0, f64::INFINITY], [0.0, 1.0]]),
            Err(FootprintError::NotFinite {
                index: 1,
                point: [1.0, f64::INFINITY]
            })
        );
        assert_eq!(
            Footprint::parse(&[[-0.2, 0.3], [0.4, 0.3], [0.4, -0.3], [-0.2, -0.3]]),
            Err(FootprintError::NotCounterclockwise)
        );
    }
}
