//! The poses a plan passes through, ported from Nav2 1.5.2: the goals of
//! ComputePathThroughPoses as the planner server takes them
//! (nav2_planner/src/planner_server.cpp), and the poses a base has passed as
//! RemovePassedGoals drops them (nav2_behavior_tree/plugins/action/
//! remove_passed_goals_action.cpp).

use control_core::non_negative_finite::NonNegativeFinite;
use control_core::planar_pose::PlanarPose;

/// The poses a plan passes through, in their order, at least one: the goals
/// of Nav2's ComputePathThroughPoses, which refuses a list of none
/// (planner_server.cpp:388-390).
#[derive(Debug, Clone, PartialEq)]
pub struct Goals(Vec<PlanarPose>);

/// A list of no pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the goals hold no pose: give at least one pose")]
pub struct NoGoals;

impl Goals {
    /// The goals `poses`, in their order.
    pub fn new(poses: Vec<PlanarPose>) -> Result<Self, NoGoals> {
        if poses.is_empty() {
            return Err(NoGoals);
        }
        Ok(Self(poses))
    }

    /// The goals of one pose.
    pub fn one(pose: PlanarPose) -> Self {
        Self(vec![pose])
    }

    pub fn poses(&self) -> &[PlanarPose] {
        &self.0
    }

    /// The pose the plan ends at.
    pub fn last(&self) -> PlanarPose {
        *self.0.last().expect("goals hold at least one pose")
    }

    /// `RemovePassedGoals::tick` (remove_passed_goals_action.cpp:78-99) for a
    /// base at `base`, in the goals' frame: while more than one goal is left
    /// and the first lies within `radius_m` of the base, the first leaves.
    /// Gives the number of goals it removed.
    pub fn remove_passed(&mut self, base: PlanarPose, radius_m: NonNegativeFinite) -> usize {
        let before_last = &self.0[..self.0.len() - 1];
        let passed = before_last
            .iter()
            .take_while(|goal| goal.distance_to(base) <= radius_m.get())
            .count();
        self.0.drain(..passed);
        passed
    }
}
