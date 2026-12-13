//! A follow cycle by cycle: a free plan gets a command ahead and is reached
//! at its end, in its own frame placed in the grid's; a goal reached at the
//! cycle its progress time runs out completes the follow; a failure tolerance
//! of 0 fails the follow at its first cycle with no valid command, a
//! tolerance above 0 lasts through its time and fails past it, and a valid
//! command starts that time over; a new plan is followed from its own
//! poses, an empty one is refused, and the progress check runs on across the
//! plans; and a plan or a base off the grid ends the follow with the path
//! handler's or the controller's error. A follow's speed limit holds across its plans
//! until none restores the full speed.

mod common;

use std::f64::consts::FRAC_PI_2;

use common::controllers::{
    free_grid, goal_checker, inflation, moving, origin, params, path_handler, straight, with_block,
};
use common::finite::{non_negative, positive};
use common::poses::planar;
use control_core::planar_pose::PlanarPose;
use control_core::twist::PlanarTwist;
use navigation_core::controller::ControlError;
use navigation_core::controller_server::{Follow, FollowError, FollowParams, Followed};
use navigation_core::grid::{CostGrid, LETHAL};
use navigation_core::path_handler::{EmptyPlan, PruneError};
use navigation_core::progress_checker::ProgressCheckerParams;

/// The time of a cycle after `seconds` on the follow's clock, in nanoseconds, rounded to the
/// nearest, so that 0.3 s is 300000000 ns where control_core's `nanoseconds` truncates it.
fn at_s(seconds: f64) -> i64 {
    (seconds * 1e9).round() as i64
}

/// A follow's settings with a failure tolerance of `failure_tolerance_s`: progress is 0.5 m
/// within 10 s.
fn follow_params(failure_tolerance_s: f64) -> FollowParams {
    FollowParams {
        controller: params(),
        path_handler: path_handler(),
        goal_checker: goal_checker(),
        progress_checker: ProgressCheckerParams {
            required_movement_m: non_negative(0.5),
            movement_time_allowance_s: non_negative(10.0),
        },
        failure_tolerance_s: non_negative(failure_tolerance_s),
    }
}

/// The follow of `plan` from time 0.
fn follow(plan: Vec<PlanarPose>, failure_tolerance_s: f64) -> Follow {
    Follow::new(plan, follow_params(failure_tolerance_s), &inflation(), 0).expect("a plan")
}

/// A grid with a lethal block across the plan within the look-ahead's reach of the origin.
fn blocked() -> CostGrid {
    with_block(&free_grid(), [0.3, -0.5], [0.5, 0.5], LETHAL)
}

/// A cycle of `follow` at `seconds` for a base at the origin moving ahead on `grid`.
fn cycle(follow: &mut Follow, grid: &CostGrid, seconds: f64) -> Result<Followed, FollowError> {
    follow.step(
        origin(),
        moving(0.5, 0.0),
        grid,
        at_s(seconds),
        PlanarPose::IDENTITY,
    )
}

#[test]
fn an_empty_plan_is_refused() {
    assert_eq!(
        Follow::new(Vec::new(), follow_params(0.0), &inflation(), 0).err(),
        Some(EmptyPlan)
    );
}

#[test]
fn a_free_path_is_followed_ahead_and_reached_at_its_end() {
    let free = free_grid();
    let mut follow = follow(straight(1.0), 0.0);
    let first = follow
        .step(origin(), PlanarTwist::ZERO, &free, 0, PlanarPose::IDENTITY)
        .expect("a cycle");
    assert!(
        matches!(first, Followed::Command(command) if command.linear_x() > 0.0),
        "{first:?}"
    );
    assert_eq!(
        follow.step(
            planar(0.97, 0.0, 0.05),
            PlanarTwist::ZERO,
            &free,
            at_s(0.05),
            PlanarPose::IDENTITY
        ),
        Ok(Followed::Reached)
    );
}

// A plan in a frame that stands in the grid's turned a quarter turn is followed where it
// lies in the grid's frame: ahead along the grid's y, and reached at its end placed there.
#[test]
fn a_path_in_another_frame_is_followed_where_it_lies_in_the_grids_frame() {
    let free = free_grid();
    let mut follow = follow(straight(1.0), 0.0);
    let grid_from_plan = planar(0.0, 0.0, FRAC_PI_2);
    let first = follow
        .step(
            planar(0.0, 0.0, FRAC_PI_2),
            PlanarTwist::ZERO,
            &free,
            0,
            grid_from_plan,
        )
        .expect("a cycle");
    assert!(
        matches!(first, Followed::Command(command)
            if command.linear_x() > 0.0 && command.angular_z().abs() < 0.1),
        "{first:?}"
    );
    assert_eq!(
        follow.step(
            planar(0.0, 0.97, FRAC_PI_2 + 0.05),
            PlanarTwist::ZERO,
            &free,
            at_s(0.05),
            grid_from_plan
        ),
        Ok(Followed::Reached)
    );
}

// A base that stands within the goal's tolerances at a cycle later than its progress time,
// less than the required movement from where it started, has reached its goal: the goal is
// judged before the progress. The same cycle short of the goal finds no progress.
#[test]
fn a_goal_reached_at_the_step_its_progress_runs_out_completes() {
    let free = free_grid();
    let late = at_s(10.05);
    let mut reaching = follow(straight(0.3), 0.0);
    assert!(matches!(
        reaching.step(origin(), PlanarTwist::ZERO, &free, 0, PlanarPose::IDENTITY),
        Ok(Followed::Command(_))
    ));
    assert_eq!(
        reaching.step(
            planar(0.2, 0.0, 0.0),
            PlanarTwist::ZERO,
            &free,
            late,
            PlanarPose::IDENTITY
        ),
        Ok(Followed::Reached)
    );
    let mut standing = follow(straight(0.3), 0.0);
    assert!(matches!(
        standing.step(origin(), PlanarTwist::ZERO, &free, 0, PlanarPose::IDENTITY),
        Ok(Followed::Command(_))
    ));
    assert!(matches!(
        standing.step(
            planar(0.02, 0.0, 0.0),
            PlanarTwist::ZERO,
            &free,
            late,
            PlanarPose::IDENTITY
        ),
        Err(FollowError::NoProgress(_))
    ));
}

#[test]
fn a_tolerance_of_zero_ends_the_follow_at_the_first_step_with_no_command() {
    let mut follow = follow(straight(3.0), 0.0);
    assert_eq!(
        cycle(&mut follow, &blocked(), 0.0),
        Err(FollowError::NoValidControl(ControlError::NoValidControl))
    );
}

// With a tolerance of 0.3 s, each cycle with no valid command through the one 0.3 s after the
// follow started has no command, and the next one fails the follow.
#[test]
fn a_follow_lasts_through_its_tolerance_and_ends_past_it() {
    let grid = blocked();
    let mut follow = follow(straight(3.0), 0.3);
    for seconds in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3] {
        assert_eq!(
            cycle(&mut follow, &grid, seconds),
            Ok(Followed::NoCommand),
            "at {seconds} s"
        );
    }
    assert_eq!(
        cycle(&mut follow, &grid, 0.35),
        Err(FollowError::PatienceExceeded {
            error: ControlError::NoValidControl,
            without_s: 0.35,
            tolerance_s: 0.3,
        })
    );
}

// A cycle with a valid command starts the tolerance's time over: 0.25 s after it a cycle with
// none has no command, and 0.35 s after it the follow fails.
#[test]
fn a_valid_command_starts_the_tolerance_over() {
    let (free, grid) = (free_grid(), blocked());
    let mut follow = follow(straight(3.0), 0.3);
    assert_eq!(cycle(&mut follow, &grid, 0.1), Ok(Followed::NoCommand));
    assert_eq!(cycle(&mut follow, &grid, 0.2), Ok(Followed::NoCommand));
    assert!(matches!(
        cycle(&mut follow, &free, 0.25),
        Ok(Followed::Command(_))
    ));
    assert_eq!(cycle(&mut follow, &grid, 0.5), Ok(Followed::NoCommand));
    assert_eq!(
        cycle(&mut follow, &grid, 0.6),
        Err(FollowError::PatienceExceeded {
            error: ControlError::NoValidControl,
            without_s: 0.35,
            tolerance_s: 0.3,
        })
    );
}

// After a new plan, a quarter turn to the left of the first, the command turns the base in
// place toward it.
#[test]
fn a_new_plan_is_followed_from_its_own_poses() {
    let free = free_grid();
    let mut follow = follow(straight(1.0), 0.0);
    let ahead = follow
        .step(origin(), PlanarTwist::ZERO, &free, 0, PlanarPose::IDENTITY)
        .expect("a cycle");
    assert!(
        matches!(ahead, Followed::Command(command) if command.linear_x() > 0.0),
        "{ahead:?}"
    );
    let to_the_left = straight(1.0)
        .into_iter()
        .map(|pose| planar(0.0, pose.x(), FRAC_PI_2))
        .collect();
    follow.take_plan(to_the_left).expect("a plan");
    let turning = follow
        .step(
            origin(),
            PlanarTwist::ZERO,
            &free,
            at_s(0.05),
            PlanarPose::IDENTITY,
        )
        .expect("a cycle");
    assert!(
        matches!(turning, Followed::Command(command)
            if command.linear_x() == 0.0 && command.angular_z() > 0.0),
        "{turning:?}"
    );
}

// A follow refuses an empty plan to take and keeps the plan it has.
#[test]
fn an_empty_plan_to_take_is_refused() {
    let free = free_grid();
    let mut follow = follow(straight(1.0), 0.0);
    assert_eq!(follow.take_plan(Vec::new()), Err(EmptyPlan));
    assert!(matches!(
        cycle(&mut follow, &free, 0.0),
        Ok(Followed::Command(_))
    ));
}

// The progress check runs on across the plans a follow takes, as the controller server resets
// its progress checker when a follow starts (controller_server.cpp:536-538): a base that stands still past the progress time fails
// the follow at the first cycle after it, a new plan taken between.
#[test]
fn the_progress_check_runs_on_across_the_plans() {
    let free = free_grid();
    let mut follow = follow(straight(3.0), 0.0);
    let still = |follow: &mut Follow, seconds: f64| {
        follow.step(
            origin(),
            PlanarTwist::ZERO,
            &free,
            at_s(seconds),
            PlanarPose::IDENTITY,
        )
    };
    assert!(matches!(still(&mut follow, 0.0), Ok(Followed::Command(_))));
    let to_the_left = straight(3.0)
        .into_iter()
        .map(|pose| planar(0.0, pose.x(), FRAC_PI_2))
        .collect();
    follow.take_plan(to_the_left).expect("a plan");
    assert!(matches!(still(&mut follow, 5.0), Ok(Followed::Command(_))));
    assert!(matches!(
        still(&mut follow, 10.05),
        Err(FollowError::NoProgress(_))
    ));
}

// A plan whose pose nearest the base lies off the grid ends the follow with the path handler's
// error, and a base off the grid with the controller's.
#[test]
fn a_plan_or_a_base_off_the_grid_ends_the_follow() {
    let free = free_grid();
    let far: Vec<PlanarPose> = straight(1.0)
        .into_iter()
        .map(|pose| planar(pose.x() + 20.0, 0.0, 0.0))
        .collect();
    let mut off_the_grid = follow(far, 0.0);
    assert_eq!(
        cycle(&mut off_the_grid, &free, 0.0),
        Err(FollowError::Prune(PruneError::OffGrid))
    );
    // The grid's west edge stands at x -6 m: the plan starts just inside it, the base just
    // behind it, so the handler finds the plan ahead and the controller finds no cost under
    // the base.
    let from_the_edge: Vec<PlanarPose> = straight(2.0)
        .into_iter()
        .map(|pose| planar(pose.x() - 5.95, 0.0, 0.0))
        .collect();
    let mut from_off_the_grid = follow(from_the_edge, 0.0);
    let behind_the_edge = planar(-6.1, 0.0, 0.0);
    assert_eq!(
        from_off_the_grid.step(
            behind_the_edge,
            PlanarTwist::ZERO,
            &free,
            0,
            PlanarPose::IDENTITY
        ),
        Err(FollowError::Controller(ControlError::BaseOffGrid))
    );
}

#[test]
fn a_follows_speed_limit_holds_across_its_plans_until_none_restores_it() {
    let free = free_grid();
    let mut follow = follow(straight(3.0), 0.0);
    let speed = |followed: Result<Followed, FollowError>| match followed {
        Ok(Followed::Command(command)) => command.linear_x(),
        other => panic!("no command: {other:?}"),
    };
    let full = speed(cycle(&mut follow, &free, 0.0));
    follow.set_speed_limit(Some(positive(0.2)));
    assert_eq!(speed(cycle(&mut follow, &free, 0.05)), 0.2);
    follow.take_plan(straight(3.0)).expect("a plan");
    assert_eq!(speed(cycle(&mut follow, &free, 0.1)), 0.2);
    follow.set_speed_limit(None);
    assert_eq!(speed(cycle(&mut follow, &free, 0.15)), full);
    assert!(full > 0.2, "{full}");
}
