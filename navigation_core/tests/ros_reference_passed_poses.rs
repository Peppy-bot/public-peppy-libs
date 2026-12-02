//! The passed goals against Nav2's RemovePassedGoals node (nav2_behavior_tree 1.5.2
//! `RemovePassedGoals::tick`), which the reference program loads from its packaged library
//! and ticks with the base's pose in tf: `Goals::remove_passed` ports the node's loop, in
//! which the first goal leaves while more than one is left and it lies within the radius of
//! the base. For the same goals, radius and base poses, each tick reading the goals the
//! tick before left, ours leaves after each tick as many goals as the node, and they are
//! the last of the scenario's goals, as the node's are. Both sides take a goal's distance as
//! the hypotenuse of its offsets from the base in x and y, so a goal at exactly the radius
//! leaves on both. The evidence: every tick of every passed poses scenario of the ROS
//! reference harness.

mod common;

use common::finite::non_negative;
use common::poses::pose_of;
use control_core::planar_pose::PlanarPose;
use navigation_core::goals::Goals;
use ros_reference::passed_poses::Cases;

// After each tick, ours holds as many goals as the node left, the last of the scenario's.
#[test]
fn each_tick_leaves_the_goals_remove_passed_goals_leaves() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a passed poses scenario"
    );
    for cases in &scenarios {
        let given: Vec<PlanarPose> = cases.goals.iter().copied().map(pose_of).collect();
        let radius = non_negative(cases.radius);
        let mut goals = Goals::new(given.clone()).expect("the scenario's goals");
        for (index, tick) in cases.ticks.iter().enumerate() {
            let what = format!("{} tick {index}", cases.name);
            goals.remove_passed(pose_of(tick.base), radius);
            assert_eq!(
                goals.poses().len(),
                tick.remaining,
                "{what}: the goals left"
            );
            assert_eq!(
                goals.poses(),
                &given[given.len() - tick.remaining..],
                "{what}: the goals left are the last of the scenario's"
            );
        }
    }
}
