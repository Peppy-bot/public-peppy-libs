//! A path's geometry as nav2_util measures it: the item of least value, the
//! last of equally low ones; the end of the stretch within a distance along a
//! path, a pose at exactly the distance inside it; a path's length from a
//! pose; and a point's distance to a segment, clamped to its ends.

mod common;

use common::paths::{along_x, lattice_paths, lattice_poses};
use common::poses::planar;
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::path_geometry::{
    calculate_path_length, distance_to_path_segment, first_after_integrated_distance, min_by,
};

/// The largest rounding error of a distance the properties allow, in meters.
const ROUNDING_M: f64 = 1e-12;

#[test]
fn the_least_of_no_item_is_none() {
    assert_eq!(min_by(&[] as &[f64], |&value| value), None);
}

// Of equally low values, the last is the least, as min_by compares with <=.
#[test]
fn the_least_is_the_last_of_equally_low_values() {
    assert_eq!(min_by(&[3.0, 1.0, 2.0, 1.0, 4.0], |&value| value), Some(3));
    assert_eq!(min_by(&[1.0, 2.0], |&value| value), Some(0));
    assert_eq!(min_by(&[5.0], |&value| value), Some(0));
}

// For drawn values: the least lies at or below every value, and every value
// after it lies above it.
#[hegel::test]
fn the_least_lies_below_every_value_after_it(tc: TestCase) {
    let values: Vec<i32> = tc.draw(
        gs::vecs(gs::integers::<i32>().min_value(-3).max_value(3))
            .min_size(1)
            .max_size(12),
    );
    let least = min_by(&values, |&value| f64::from(value)).expect("a value");
    assert!(values.iter().all(|&value| values[least] <= value));
    assert!(
        values[least + 1..]
            .iter()
            .all(|&value| value > values[least])
    );
}

// The stretch ends at the first pose whose distance along the path exceeds
// the limit; a pose at exactly the limit lies inside it.
#[test]
fn the_stretch_ends_at_the_first_pose_past_the_limit() {
    let path = along_x(&[0.0, 0.5, 1.0, 1.5]);
    assert_eq!(first_after_integrated_distance(&path, 0.75), 2);
    assert_eq!(first_after_integrated_distance(&path, 1.0), 3);
    assert_eq!(first_after_integrated_distance(&path, 0.0), 1);
    assert_eq!(first_after_integrated_distance(&path, 1.5), 4);
    assert_eq!(first_after_integrated_distance(&path[..1], 0.0), 1);
    assert_eq!(first_after_integrated_distance(&path[..0], 0.0), 0);
}

// Poses at one place add no distance: at a limit of 0 the stretch runs on
// through them.
#[test]
fn poses_at_one_place_lie_inside_a_stretch_of_no_length() {
    let path = along_x(&[1.0, 1.0, 1.0, 2.0]);
    assert_eq!(first_after_integrated_distance(&path, 0.0), 3);
    assert_eq!(first_after_integrated_distance(path.iter().rev(), 0.0), 1);
}

// For drawn paths and limits: each pose before the end lies within the limit
// along the path, and the end, short of the path's count, lies past it.
#[hegel::test]
fn the_stretch_holds_the_poses_within_its_limit(tc: TestCase) {
    let path = tc.draw(lattice_paths(8, 8));
    let limit = tc.draw(gs::floats().min_value(0.0).max_value(6.0));
    let end = first_after_integrated_distance(&path, limit);
    assert!((1..=path.len()).contains(&end));
    let along = |index: usize| calculate_path_length(&path[..=index], 0);
    assert!(along(end - 1) <= limit, "{} past {limit}", along(end - 1));
    assert!(end == path.len() || along(end) > limit);
}

// A path's length adds its steps from the pose given; from its last pose on,
// and past it, it has none.
#[test]
fn a_path_is_as_long_as_its_steps_from_a_pose() {
    let path = [
        planar(0.0, 0.0, 0.0),
        planar(3.0, 4.0, 0.0),
        planar(3.0, 5.0, 0.0),
    ];
    assert_eq!(calculate_path_length(&path, 0), 6.0);
    assert_eq!(calculate_path_length(&path, 1), 1.0);
    assert_eq!(calculate_path_length(&path, 2), 0.0);
    assert_eq!(calculate_path_length(&path, 7), 0.0);
    assert_eq!(calculate_path_length(&[], 0), 0.0);
}

// For drawn paths: the length from a pose is never shorter than the straight
// distance from it to the last pose.
#[hegel::test]
fn a_path_from_a_pose_is_at_least_the_straight_distance_to_its_end(tc: TestCase) {
    let path = tc.draw(lattice_paths(8, 8));
    let from = tc.draw(
        gs::integers::<usize>()
            .min_value(0)
            .max_value(path.len() - 1),
    );
    let straight = path[from].distance_to(*path.last().expect("a pose"));
    assert!(calculate_path_length(&path, from) + ROUNDING_M >= straight);
}

// A point beside a segment lies at its distance from the line; past an end,
// at its distance from that end; a segment of no length is its start.
#[test]
fn a_points_distance_to_a_segment_is_clamped_to_its_ends() {
    let (start, end) = (planar(0.0, 0.0, 0.0), planar(2.0, 0.0, 0.0));
    assert_eq!(distance_to_path_segment([1.0, 0.75], start, end), 0.75);
    assert_eq!(distance_to_path_segment([3.0, 0.0], start, end), 1.0);
    assert_eq!(distance_to_path_segment([-3.0, -4.0], start, end), 5.0);
    let dot = planar(1.0, 1.0, 0.0);
    assert_eq!(distance_to_path_segment([4.0, 5.0], dot, dot), 5.0);
}

// A segment of 1e-9 m² squared length counts as its start; a longer one does not.
#[test]
fn a_segment_at_the_short_length_counts_as_its_start() {
    let start = planar(0.0, 0.0, 0.0);
    let short = planar(1e-9_f64.sqrt() * 0.999, 0.0, 0.0);
    assert_eq!(distance_to_path_segment([1.0, 0.0], start, short), 1.0);
    let longer = planar(1e-4, 0.0, 0.0);
    assert!(distance_to_path_segment([1.0, 0.0], start, longer) < 1.0);
}

// For drawn points and segments: the distance to the segment is at most the
// distance to either end.
#[hegel::test]
fn a_segment_lies_no_farther_than_its_ends(tc: TestCase) {
    let point = tc.draw(lattice_poses(8));
    let start = tc.draw(lattice_poses(8));
    let end = tc.draw(lattice_poses(8));
    let distance = distance_to_path_segment([point.x(), point.y()], start, end);
    assert!(distance <= point.distance_to(start) + ROUNDING_M);
    assert!(distance <= point.distance_to(end) + ROUNDING_M);
}
