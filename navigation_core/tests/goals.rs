//! The goals of a plan: a list of no pose is refused, and the goals a base has
//! passed leave as Nav2's RemovePassedGoals drops them: from the first, while
//! more than one is left and the first lies within the radius, a goal at the
//! radius among them.

mod common;

use common::finite::non_negative;
use common::paths::{REACH, poses};
use common::poses::planar;
use control_core::planar_pose::PlanarPose;
use hegel::TestCase;
use hegel::generators as gs;
use navigation_core::goals::{Goals, NoGoals};

/// The goals at `points` along x, in their order.
fn along_x(points: &[f64]) -> Goals {
    Goals::new(points.iter().map(|&x| planar(x, 0.0, 0.0)).collect()).expect("at least one goal")
}

fn origin() -> PlanarPose {
    planar(0.0, 0.0, 0.0)
}

#[test]
fn no_goal_is_refused() {
    assert_eq!(Goals::<PlanarPose>::new(Vec::new()), Err(NoGoals));
}

// A step maps the goals in their order, and the first goal a step refuses
// gives its error.
#[test]
fn a_step_maps_the_goals_in_their_order() {
    let named = Goals::new(vec!["first", "second", "third"]).expect("three goals");
    let lengths = named.clone().map(str::len);
    assert_eq!(lengths.clone().into_poses(), vec![5, 6, 5]);
    assert_eq!(lengths.clone().try_map(Ok::<usize, ()>), Ok(lengths));
    let refused = named.try_map(|name| match name {
        "first" => Ok(name),
        other => Err(other),
    });
    assert_eq!(refused, Err("second"));
}

#[test]
fn the_first_goal_within_the_radius_leaves() {
    let mut goals = along_x(&[0.5, 3.0]);
    assert_eq!(goals.remove_passed(origin(), non_negative(0.75)), 1);
    assert_eq!(goals, along_x(&[3.0]));
}

// Nav2 ends its loop only at a goal farther than the radius.
#[test]
fn a_goal_at_the_radius_leaves() {
    let mut goals = along_x(&[0.5, 3.0]);
    assert_eq!(goals.remove_passed(origin(), non_negative(0.5)), 1);
    assert_eq!(goals, along_x(&[3.0]));
    let mut past = along_x(&[0.5_f64.next_up(), 3.0]);
    assert_eq!(past.remove_passed(origin(), non_negative(0.5)), 0);
}

#[test]
fn the_last_goal_stays_within_the_radius() {
    let mut two = along_x(&[0.25, 0.5]);
    assert_eq!(two.remove_passed(origin(), non_negative(1.0)), 1);
    assert_eq!(two, along_x(&[0.5]));
    let mut one = Goals::one(planar(0.25, 0.0, 0.0));
    assert_eq!(one.remove_passed(origin(), non_negative(1.0)), 0);
    assert_eq!(one.last(), planar(0.25, 0.0, 0.0));
}

// A goal within the radius after one beyond it stays.
#[test]
fn the_drop_ends_at_the_first_goal_beyond_the_radius() {
    let mut goals = along_x(&[0.25, 5.0, 0.5, 9.0]);
    assert_eq!(goals.remove_passed(origin(), non_negative(1.0)), 1);
    assert_eq!(goals, along_x(&[5.0, 0.5, 9.0]));
}

// For drawn goals, a drawn base and a drawn radius: the goals left are the
// last of the goals before, at least one is left, the first left lies
// farther than the radius unless it is the only one, and a second call
// removes none.
#[hegel::test]
fn the_passed_goals_leave_from_the_first(tc: TestCase) {
    let before: Vec<PlanarPose> = tc.draw(gs::vecs(poses()).min_size(1).max_size(6));
    let base = tc.draw(poses());
    let radius = non_negative(tc.draw(gs::floats().min_value(0.0).max_value(2.0 * REACH)));
    let mut goals = Goals::new(before.clone()).expect("at least one goal");
    let removed = goals.remove_passed(base, radius);
    assert_eq!(goals.poses(), &before[removed..]);
    assert!(
        before[..removed]
            .iter()
            .all(|goal| goal.distance_to(base) <= radius.get()),
        "a goal beyond the radius left"
    );
    assert!(removed < before.len(), "the last goal stays");
    let first = goals.poses()[0];
    assert!(
        goals.poses().len() == 1 || first.distance_to(base) > radius.get(),
        "{first:?} lies within {} m of {base:?} and is not the last",
        radius.get()
    );
    assert_eq!(goals.remove_passed(base, radius), 0);
}
