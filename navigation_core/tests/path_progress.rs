//! The distance left along a navigation's path, as Nav2's navigators give it
//! in their feedback: the segment nearest the base, searched forward from the
//! one found before within the search window, the first of equally near ones,
//! and the path's length from that segment's first pose. A path with another
//! count of poses and the same last position, or another last position,
//! starts the search over; a path of no pose gives no distance and keeps the
//! search where it was.

mod common;

use common::finite::non_negative;
use common::paths::{along_x, lattice_paths, lattice_poses, there_and_back};
use common::poses::planar;
use control_core::planar_pose::PlanarPose;
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::path_geometry::{calculate_path_length, distance_to_path_segment};
use navigation_core::path_progress::PathProgress;

/// The navigators' search_window (nav2_bt_navigator
/// src/navigators/navigate_through_poses.cpp:49).
const SEARCH_WINDOW_M: f64 = 2.0;

fn progress() -> PathProgress {
    PathProgress::new(non_negative(SEARCH_WINDOW_M))
}

fn at(x: f64, y: f64) -> PlanarPose {
    planar(x, y, 0.0)
}

#[test]
fn a_path_of_no_pose_gives_no_distance() {
    assert_eq!(progress().distance_remaining(&[], at(0.0, 0.0)), None);
}

#[test]
fn a_path_of_one_pose_has_none_left() {
    let mut feedback = progress();
    assert_eq!(
        feedback.distance_remaining(&along_x(&[2.0]), at(0.0, 0.0)),
        Some(0.0)
    );
    assert_eq!(feedback.start_index(), 0);
}

// The distance runs from the first pose of the segment nearest the base, the
// base's own distance to it left out.
#[test]
fn the_distance_runs_from_the_nearest_segments_first_pose() {
    let mut feedback = progress();
    let path = along_x(&[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(feedback.distance_remaining(&path, at(1.5, 0.2)), Some(2.0));
    assert_eq!(feedback.start_index(), 1);
}

// Of two segments equally near, the first is the nearest.
#[test]
fn the_first_of_equally_near_segments_is_the_nearest() {
    let mut feedback = progress();
    let path = along_x(&[0.0, 1.0, 2.0]);
    assert_eq!(feedback.distance_remaining(&path, at(1.0, 0.5)), Some(2.0));
    assert_eq!(feedback.start_index(), 0);
}

// The search takes the segments whose distance along the path from the start
// is at most the window, and moves with the segment found.
#[test]
fn the_search_reaches_the_window_along_the_path() {
    let path = along_x(&[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]);
    let mut feedback = PathProgress::new(non_negative(1.0));
    assert_eq!(feedback.distance_remaining(&path, at(3.75, 0.0)), Some(3.0));
    assert_eq!(feedback.start_index(), 2);
    assert_eq!(feedback.distance_remaining(&path, at(3.75, 0.0)), Some(2.0));
    assert_eq!(feedback.start_index(), 4);
    let mut window_of_none = PathProgress::new(non_negative(0.0));
    assert_eq!(
        window_of_none.distance_remaining(&path, at(3.75, 0.0)),
        Some(4.0)
    );
    assert_eq!(window_of_none.start_index(), 0);
}

// A base that goes back keeps the segment found, so on a path out 1.5 m and
// back, with the window short of the way back, a base that turns back 0.31 m
// out and drives back to the start reads the path left from where it turned.
#[test]
fn a_base_that_turns_back_keeps_the_segment_where_it_turned() {
    let path = there_and_back(1.5, 0.05);
    let mut feedback = progress();
    let left_at = |feedback: &mut PathProgress, x: f64| {
        feedback
            .distance_remaining(&path, at(x, 0.0))
            .expect("a path")
    };
    for x in [0.0, 0.11, 0.21, 0.31] {
        left_at(&mut feedback, x);
    }
    assert_eq!(feedback.start_index(), 6);
    let turned = calculate_path_length(&path, 6);
    for x in [0.21, 0.11, 0.0] {
        assert_eq!(left_at(&mut feedback, x), turned);
    }
    assert!((turned - 2.7).abs() < 1e-9, "{turned}");
}

// A path of the same count of poses and the same last position keeps the
// segment found; another count with the same last position, or another last
// position, starts the search at the first segment.
#[test]
fn a_new_count_or_a_new_end_starts_the_search_over() {
    let path = along_x(&[0.0, 1.0, 2.0, 3.0]);
    let base = at(0.0, 0.0);
    let start_after = |next: &[PlanarPose]| {
        let mut feedback = progress();
        feedback.distance_remaining(&path, at(2.5, 0.0));
        assert_eq!(feedback.start_index(), 2);
        feedback.distance_remaining(next, base);
        feedback.start_index()
    };
    assert_eq!(start_after(&along_x(&[0.0, 1.0, 2.2, 3.0])), 2);
    assert_eq!(start_after(&along_x(&[0.0, 0.5, 1.0, 2.0, 3.0])), 0);
    assert_eq!(start_after(&along_x(&[0.0, 1.0, 2.0, 4.0])), 0);
}

// A step with no path leaves the search where it was: the next path, the
// same as before, goes on from the segment found.
#[test]
fn no_path_keeps_the_search() {
    let path = along_x(&[0.0, 1.0, 2.0, 3.0]);
    let mut feedback = progress();
    feedback.distance_remaining(&path, at(2.5, 0.0));
    assert_eq!(feedback.distance_remaining(&[], at(0.0, 0.0)), None);
    assert_eq!(feedback.distance_remaining(&path, at(0.0, 0.0)), Some(1.0));
    assert_eq!(feedback.start_index(), 2);
}

// For a drawn path and drawn bases on it: the segment found never goes back,
// the distance is the path's length from it, and each segment from the one
// before up to it lies farther from the base, as the first of equally near
// segments is found.
#[hegel::test]
fn on_one_path_the_search_goes_forward(tc: TestCase) {
    let path = tc.draw(lattice_paths(10, 6));
    let window = tc.draw(gs::floats().min_value(0.0).max_value(4.0));
    let bases: Vec<PlanarPose> = tc.draw(gs::vecs(lattice_poses(6)).min_size(1).max_size(6));
    let mut feedback = PathProgress::new(non_negative(window));
    let mut before = 0;
    for base in bases {
        let left = feedback.distance_remaining(&path, base).expect("a pose");
        let found = feedback.start_index();
        assert!(path.len() == 1 || (before..path.len() - 1).contains(&found));
        assert!(path.len() > 1 || found == 0);
        assert_eq!(left, calculate_path_length(&path, found));
        let to_segment = |index: usize| {
            distance_to_path_segment([base.x(), base.y()], path[index], path[index + 1])
        };
        assert!((before..found).all(|index| to_segment(index) > to_segment(found)));
        before = found;
    }
}
