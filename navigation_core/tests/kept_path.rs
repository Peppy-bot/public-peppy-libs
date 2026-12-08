//! Whether a navigation keeps its path, as the branch of Nav2's default trees
//! decides it. IsGoalNearby measures the path left from the pose nearest the
//! base, searched forward within a distance along the path from the pose its
//! tick before found, the last of equally near poses, and finds the goal near
//! below the threshold. TruncatePathLocal searches the whole path, the last
//! of equally near poses, and cuts the path to start there; ValidatePath
//! checks it from its pose nearest the base, the first of equally near ones.

mod common;

use common::finite::non_negative;
use common::paths::{along_x, lattice_paths, lattice_poses, line, there_and_back};
use common::poses::planar;
use control_core::planar_pose::PlanarPose;
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::kept_path::{
    GoalNearby, GoalNearbyParams, checked_poses, closest_point_index, truncate_local,
};
use navigation_core::path_geometry::{calculate_path_length, first_after_integrated_distance};
use navigation_core::path_handler::EmptyPlan;

/// The poses' spacing of the paths below, in meters, as a planner's grid
/// spaces them.
const SPACING: f64 = 0.05;

/// The trees' IsGoalNearby: proximity_threshold 4.0 and
/// max_robot_pose_search_dist 1.5 (nav2_bt_navigator behavior_trees
/// navigate_through_poses_w_replanning_and_recovery.xml:22).
fn trees(poses: Vec<PlanarPose>) -> GoalNearby {
    nearby(poses, 4.0, 1.5)
}

fn nearby(poses: Vec<PlanarPose>, threshold_m: f64, search_m: f64) -> GoalNearby {
    let params = GoalNearbyParams {
        proximity_threshold_m: non_negative(threshold_m),
        max_robot_pose_search_dist_m: non_negative(search_m),
    };
    GoalNearby::new(poses, params).expect("a pose")
}

fn at_x(x: f64) -> PlanarPose {
    planar(x, 0.0, 0.0)
}

#[test]
fn a_plan_of_no_pose_is_refused() {
    let params = GoalNearbyParams {
        proximity_threshold_m: non_negative(4.0),
        max_robot_pose_search_dist_m: non_negative(1.5),
    };
    assert_eq!(GoalNearby::new(Vec::new(), params), Err(EmptyPlan));
}

// The goal is near once the path left from the pose found is shorter than the
// threshold, and not at exactly the threshold.
#[test]
fn the_goal_is_near_below_the_threshold() {
    let mut goal = nearby(along_x(&[0.0, 1.0, 2.0, 3.0]), 2.0, 10.0);
    assert!(!goal.tick(at_x(1.0)));
    assert_eq!(goal.closest_index(), 1);
    assert!(goal.tick(at_x(1.6)));
    assert_eq!(goal.closest_index(), 2);
}

// The search reaches the poses up to the first past its distance along the
// path, so a base beside the path's end still finds a pose near its start.
#[test]
fn the_search_reaches_its_distance_along_the_path() {
    let mut goal = nearby(line(41, SPACING), 4.0, 0.52);
    assert!(goal.tick(at_x(2.0)));
    assert_eq!(goal.closest_index(), 10);
    assert!(goal.tick(at_x(2.0)));
    assert_eq!(goal.closest_index(), 20);
}

// The search runs forward from the pose found before: a base that goes back
// keeps the pose found.
#[test]
fn the_search_never_goes_back() {
    let mut goal = trees(line(41, SPACING));
    goal.tick(at_x(1.0));
    assert_eq!(goal.closest_index(), 20);
    goal.tick(at_x(0.2));
    assert_eq!(goal.closest_index(), 20);
}

// On a path out 1.5 m and back, a base 0.5 m out stands on a pose of the way
// there and on its twin of the way back, 2.0 m further along: with the trees'
// search of 1.5 m the search finds the pose of the way there, and with a
// search that reaches the twin it finds the twin, the later of two equally
// near poses.
#[test]
fn on_a_path_that_comes_back_the_search_keeps_to_its_distance() {
    let path = there_and_back(1.5, SPACING);
    let mut tree = trees(path.clone());
    tree.tick(at_x(0.5));
    assert_eq!(tree.closest_index(), 10);
    let mut far = nearby(path, 4.0, 2.62);
    far.tick(at_x(0.5));
    assert_eq!(far.closest_index(), 50);
}

// For drawn paths and bases: each tick finds a pose at or after the one
// before, within the search's stretch from it, and no pose of that stretch
// after the one found is as near the base; the goal is near exactly when the
// path from it is shorter than the threshold.
#[hegel::test]
fn each_tick_finds_the_last_nearest_pose_of_its_stretch(tc: TestCase) {
    let path = tc.draw(lattice_paths(10, 6));
    let threshold_m = tc.draw(gs::floats().min_value(0.0).max_value(8.0));
    let search_m = tc.draw(gs::floats().min_value(0.0).max_value(4.0));
    let bases: Vec<PlanarPose> = tc.draw(gs::vecs(lattice_poses(6)).min_size(1).max_size(5));
    let mut goal = nearby(path.clone(), threshold_m, search_m);
    for base in bases {
        let before = goal.closest_index();
        let near = goal.tick(base);
        let found = goal.closest_index();
        let end = before + first_after_integrated_distance(&path[before..], search_m);
        assert!(
            (before..end).contains(&found),
            "{found} outside {before}..{end}"
        );
        let distance = |index: usize| base.distance_to(path[index]);
        assert!((before..end).all(|index| distance(index) >= distance(found)));
        assert!((found + 1..end).all(|index| distance(index) > distance(found)));
        assert_eq!(near, calculate_path_length(&path, found) < threshold_m);
    }
}

// TruncatePathLocal searches the whole path and takes the last of equally
// near poses: on the way out and back, a base 0.5 m out takes the twin on
// the way back, and the truncated path runs from it to the end.
#[test]
fn the_local_path_starts_at_the_last_nearest_pose_of_the_whole_path() {
    let path = there_and_back(1.5, SPACING);
    assert_eq!(truncate_local(&path, at_x(0.5)), 50..61);
    assert_eq!(truncate_local(&path, at_x(1.5)), 30..61);
    assert_eq!(truncate_local(&line(5, SPACING), at_x(-1.0)), 0..5);
}

// The poses right before the one found at the same place, which lie at no
// distance along the path from it, start the local path.
#[test]
fn the_local_path_starts_with_the_poses_at_the_place_of_the_one_found() {
    let path = along_x(&[0.0, 1.0, 1.0, 1.0, 2.0]);
    assert_eq!(truncate_local(&path, at_x(1.1)), 1..5);
    assert_eq!(truncate_local(&along_x(&[1.0, 1.0, 2.0]), at_x(0.0)), 0..3);
}

#[test]
fn a_path_of_no_pose_has_no_local_path() {
    assert_eq!(truncate_local(&[], at_x(0.0)), 0..0);
}

// ValidatePath takes the first of equally near poses, by distances rounded to
// single precision, and a pose nearer later on.
#[test]
fn validate_path_takes_the_first_of_equally_near_poses() {
    let path = along_x(&[0.0, 2.0, 1.0, 1.0]);
    assert_eq!(closest_point_index(&path, at_x(1.0)), 2);
    assert_eq!(closest_point_index(&path, at_x(1.5)), 1);
    let apart_in_double = along_x(&[1.0, 1.0 + 1e-12]);
    assert_eq!(closest_point_index(&apart_in_double, at_x(2.0)), 0);
    assert_eq!(closest_point_index(&[], at_x(0.0)), 0);
}

// The checked poses run from the local path's pose nearest the base to the
// path's end: on the way out and back, the way back from the twin.
#[test]
fn validate_path_checks_the_way_back_from_the_twin() {
    let path = there_and_back(1.5, SPACING);
    assert_eq!(checked_poses(&path, at_x(0.5)), &path[50..]);
    let doubled = along_x(&[0.0, 1.0, 1.0, 2.0]);
    assert_eq!(checked_poses(&doubled, at_x(1.0)), &doubled[1..]);
}

// For drawn paths and bases: the local path ends at the path's end, starts at
// a pose as near the base as any, after which none is as near, and the poses
// it holds before that one lie at its place.
#[hegel::test]
fn the_local_path_starts_at_the_last_nearest_pose(tc: TestCase) {
    let path = tc.draw(lattice_paths(10, 6));
    let base = tc.draw(lattice_poses(6));
    let local = truncate_local(&path, base);
    assert_eq!(local.end, path.len());
    let distance = |pose: &PlanarPose| base.distance_to(*pose);
    let found = (local.start..local.end)
        .rfind(|&index| path[index] == path[local.start])
        .expect("the local path holds a pose");
    assert!(
        path.iter()
            .all(|pose| distance(pose) >= distance(&path[found]))
    );
    assert!(
        path[found + 1..]
            .iter()
            .all(|pose| distance(pose) > distance(&path[found]))
    );
    assert!(local.start == 0 || path[local.start - 1] != path[found]);
}
