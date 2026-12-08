//! The kept path against the branch of Nav2's default trees that keeps a path: IsGoalNearby
//! and TruncatePathLocal of nav2_behavior_tree 1.5.2, which the reference program loads from
//! their packaged libraries and ticks with the base's pose in tf, and ValidatePath's search
//! of the truncated path (nav2_planner 1.5.2 `IsPathValidService::findClosestPointIndex`),
//! which it transliterates. `GoalNearby` ports IsGoalNearby on one plan, its search start
//! kept from tick to tick and started over on a new plan; `truncate_local` ports
//! TruncatePathLocal at the trees' values; `closest_point_index` ports ValidatePath's
//! search, and `checked_poses` runs both. For the same paths, threshold, search distance
//! and base poses, a tick on a path other than the tick before's running on a new
//! `GoalNearby`, each tick finds the goal near where the node does, at the pose the node
//! found, and the truncated path and the check start at the reference's indices. Both sides
//! take a pose's distance as the hypotenuse of its offsets from the base, TruncatePathLocal
//! as the square root of their squares, and ValidatePath in single precision. The evidence:
//! every tick of every goal nearby scenario of the ROS reference harness.

mod common;

use common::finite::non_negative;
use common::poses::pose_of;
use control_core::planar_pose::PlanarPose;
use navigation_core::kept_path::{
    GoalNearby, GoalNearbyParams, checked_poses, closest_point_index, truncate_local,
};
use ros_reference::goal_nearby::Cases;

// Each tick finds the goal near where IsGoalNearby does, at the pose it found, and the
// truncated path and ValidatePath's check start where the reference's do.
#[test]
fn each_tick_keeps_the_path_as_the_trees_branch_does() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a goal nearby scenario"
    );
    for cases in &scenarios {
        let params = GoalNearbyParams {
            proximity_threshold_m: non_negative(cases.proximity_threshold),
            max_robot_pose_search_dist_m: non_negative(cases.max_robot_pose_search_dist),
        };
        let paths: Vec<Vec<PlanarPose>> = cases
            .paths
            .iter()
            .map(|path| path.iter().copied().map(pose_of).collect())
            .collect();
        let mut on_plan: Option<(usize, GoalNearby)> = None;
        for (index, tick) in cases.ticks.iter().enumerate() {
            let what = format!("{} tick {index}", cases.name);
            let path = &paths[tick.path];
            let base = pose_of(tick.base);
            if on_plan.as_ref().is_none_or(|(plan, _)| *plan != tick.path) {
                let nearby = GoalNearby::new(path.clone(), params).expect("a path of a pose");
                on_plan = Some((tick.path, nearby));
            }
            let (_, nearby) = on_plan.as_mut().expect("the tick's plan");
            assert_eq!(nearby.tick(base), tick.nearby, "{what}: the goal near");
            assert_eq!(
                nearby.closest_index(),
                tick.closest,
                "{what}: the pose found"
            );
            let local = truncate_local(path, base);
            assert_eq!(
                (local.start, local.end),
                (tick.local, path.len()),
                "{what}: the truncated path"
            );
            let checked = local.start + closest_point_index(&path[local], base);
            assert_eq!(checked, tick.checked, "{what}: ValidatePath's start");
            assert_eq!(
                checked_poses(path, base),
                &path[tick.checked..],
                "{what}: the poses checked"
            );
        }
    }
}
