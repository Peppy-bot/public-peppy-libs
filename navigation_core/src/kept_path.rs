//! Whether a navigation keeps the path it has, as the last three steps of the
//! branch CheckIfNewPathNeeded of Nav2 1.5.2's default trees decide it
//! (nav2_bt_navigator behavior_trees
//! navigate_to_pose_w_replanning_and_recovery.xml:23-25 and
//! navigate_through_poses_w_replanning_and_recovery.xml:22-24): IsGoalNearby
//! on the path's length from the pose nearest the base, searched forward
//! within a distance along the path from the pose its tick before found
//! ([`GoalNearby`]); then TruncatePathLocal, which cuts the path to start at
//! the pose nearest the base, searched over the whole path
//! ([`truncate_local`]); and ValidatePath, which checks the truncated path from
//! its pose nearest the base ([`closest_point_index`]) to its end
//! ([`checked_poses`]).

use std::ops::Range;

use control_core::non_negative_finite::NonNegativeFinite;
use control_core::planar_pose::PlanarPose;

use crate::path_geometry::{calculate_path_length, first_after_integrated_distance, min_by};
use crate::path_handler::EmptyPlan;

/// The trees' TruncatePathLocal `distance_forward` of -1, which the node reads
/// as the largest double (nav2_behavior_tree
/// plugins/action/truncate_path_local_action.cpp:60-62; the through-poses
/// tree's :23 and the to-pose tree's :24).
const DISTANCE_FORWARD_M: f64 = f64::MAX;

/// The trees' TruncatePathLocal `distance_backward` (the through-poses tree's
/// :23 and the to-pose tree's :24).
const DISTANCE_BACKWARD_M: f64 = 0.0;

/// IsGoalNearby's settings, by Nav2's names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoalNearbyParams {
    /// The length (m) of the path left below which the goal is near
    /// (`proximity_threshold`).
    pub proximity_threshold_m: NonNegativeFinite,
    /// How far (m) along the path, from the pose the tick before found, the
    /// search for the pose nearest the base reaches
    /// (`max_robot_pose_search_dist`).
    pub max_robot_pose_search_dist_m: NonNegativeFinite,
}

/// IsGoalNearby (nav2_behavior_tree
/// plugins/condition/is_goal_nearby_condition.cpp:36-101) on one plan: the
/// plan's poses and the pose the next tick searches from.
#[derive(Debug, Clone, PartialEq)]
pub struct GoalNearby {
    params: GoalNearbyParams,
    poses: Vec<PlanarPose>,
    closest: usize,
}

impl GoalNearby {
    /// The node on the plan `poses`, its search from their first: the node
    /// starts its search over at a path that differs from its own (:55-58),
    /// and each plan of the planner differs by the time it carries
    /// (nav2_smac_planner smac_planner_2d_impl.hpp:262). A plan of no pose is
    /// refused, as the node fails each tick on one (:45-48).
    pub fn new(poses: Vec<PlanarPose>, params: GoalNearbyParams) -> Result<Self, EmptyPlan> {
        if poses.is_empty() {
            return Err(EmptyPlan);
        }
        Ok(Self {
            params,
            poses,
            closest: 0,
        })
    }

    /// One tick for a base at `base`, in the plan's frame (:79-100): of the
    /// poses from the one the tick before found up to the first past the
    /// search distance along the plan, the one nearest the base, the last of
    /// equally near ones, is found; the goal is near when the plan from it is
    /// shorter than the proximity threshold.
    pub fn tick(&mut self, base: PlanarPose) -> bool {
        let from = &self.poses[self.closest..];
        let bound =
            first_after_integrated_distance(from, self.params.max_robot_pose_search_dist_m.get());
        let nearest = min_by(&from[..bound], |pose| base.distance_to(*pose))
            .expect("the search holds the pose it starts from");
        self.closest += nearest;
        calculate_path_length(&self.poses, self.closest) < self.params.proximity_threshold_m.get()
    }

    /// The index of the plan's pose the newest tick found nearest the base,
    /// which the next tick searches from (`closest_pose_detection_begin_`),
    /// the plan's first before a tick.
    pub fn closest_index(&self) -> usize {
        self.closest
    }
}

/// TruncatePathLocal at the trees' values
/// (truncate_path_local_action.cpp:45-112), for a base at `base` in the
/// frame of `poses`: the range of `poses` its output path holds. The node's
/// search bound is infinite and its angular weight 0 (nav2_behavior_tree
/// include/nav2_behavior_tree/plugins/action/truncate_path_local_action.hpp:
/// 85-93), so it searches the whole path at each tick (:59, :65-68) for the
/// pose nearest the base, the last of equally near ones (:86-90). The output
/// runs from that pose, and the poses right before it at no distance along
/// the path from it (:100-103), to the first pose past the largest double
/// along the path from it (:96-98, :105-108). A path of no pose gives none
/// (:74-77).
pub fn truncate_local(poses: &[PlanarPose], base: PlanarPose) -> Range<usize> {
    let Some(current) = min_by(poses, |pose| pose_distance(base, *pose)) else {
        return 0..0;
    };
    let forward_end =
        current + first_after_integrated_distance(&poses[current..], DISTANCE_FORWARD_M);
    let backward =
        first_after_integrated_distance(poses[..=current].iter().rev(), DISTANCE_BACKWARD_M);
    current + 1 - backward..forward_end
}

/// `poseDistance` (truncate_path_local_action.cpp:141-157) of `path_pose`
/// from `base` at the angular weight of 0: the square root of the squared
/// offsets in x and y, to which the angular term adds 0.
fn pose_distance(base: PlanarPose, path_pose: PlanarPose) -> f64 {
    let dx = base.x() - path_pose.x();
    let dy = base.y() - path_pose.y();
    (dx * dx + dy * dy).sqrt()
}

/// ValidatePath's search for the pose nearest the base
/// (`IsPathValidService::findClosestPointIndex`, nav2_planner
/// include/nav2_planner/is_path_valid_service.hpp:149-167): the index of the
/// pose of `poses` nearest the base at `base`, each distance rounded to single
/// precision, the first of equally near ones (:161); 0 for no pose.
pub fn closest_point_index(poses: &[PlanarPose], base: PlanarPose) -> usize {
    let (closest, _) =
        poses
            .iter()
            .zip(0..)
            .fold((0, f32::MAX), |(closest, lowest), (pose, index)| {
                let distance = base.distance_to(*pose) as f32;
                if distance < lowest {
                    (index, distance)
                } else {
                    (closest, lowest)
                }
            });
    closest
}

/// The poses of the path `poses` that the trees' ValidatePath checks for a
/// base at `base` (the through-poses tree's :24 and the to-pose tree's :25;
/// is_path_valid_service.hpp:213 and :248-259, with no lookahead bound):
/// TruncatePathLocal's output ([`truncate_local`]) from its pose nearest the
/// base ([`closest_point_index`]) to its end.
pub fn checked_poses(poses: &[PlanarPose], base: PlanarPose) -> &[PlanarPose] {
    let local = &poses[truncate_local(poses, base)];
    &local[closest_point_index(local, base)..]
}
