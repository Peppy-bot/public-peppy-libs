//! The path's progress against the distance left that Nav2's navigators give in their
//! feedback (nav2_bt_navigator 1.5.2 `NavigateThroughPosesNavigator::onLoop`), which the
//! reference program transliterates over the packaged functions of nav2_util 1.5.2 it
//! calls: `PathProgress` ports the navigator's search start, kept from tick to tick and
//! started over on a path of another count of poses with the same last position or of
//! another last position, `distance_from_path`'s search within the window and the path's
//! length from the segment found. For the same paths, window and base poses, one
//! navigation from its start, each tick gives the reference's segment and its distance bit
//! for bit, and a tick with no path gives none and keeps the segment. Both sides measure a
//! segment's distance with geometry_utils' `distance_to_path_segment` in its order of
//! operations, and the distances run on amd64, whose bits the committed outputs hold. The
//! evidence: every tick of every path progress scenario of the ROS reference harness.
#![cfg(target_arch = "x86_64")]

mod common;

use common::finite::non_negative;
use common::poses::pose_of;
use control_core::planar_pose::PlanarPose;
use navigation_core::path_progress::PathProgress;
use ros_reference::path_progress::Cases;

// Each tick gives the navigator's segment and distance, and none with no path.
#[test]
fn each_tick_gives_the_navigators_distance() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a path progress scenario"
    );
    for cases in &scenarios {
        let paths: Vec<Vec<PlanarPose>> = cases
            .paths
            .iter()
            .map(|path| path.iter().copied().map(pose_of).collect())
            .collect();
        let mut progress = PathProgress::new(non_negative(cases.search_window));
        for (index, tick) in cases.ticks.iter().enumerate() {
            let what = format!("{} tick {index}", cases.name);
            let path = tick.path.map_or(&[][..], |path| &paths[path][..]);
            let distance = progress.distance_remaining(path, pose_of(tick.base));
            assert_eq!(
                distance.map(f64::to_bits),
                tick.distance_remaining.map(f64::to_bits),
                "{what}: the distance, ours {distance:?}, Nav2's {:?}",
                tick.distance_remaining
            );
            assert_eq!(
                progress.start_index(),
                tick.start_index,
                "{what}: the segment"
            );
        }
    }
}
