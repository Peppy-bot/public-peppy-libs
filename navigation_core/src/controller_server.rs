//! A follow of a plan, cycle by cycle, as Nav2 1.5.2's controller server runs
//! one (nav2_controller/src/controller_server.cpp `computeControl`,
//! `transformedPlanAndGoal`, `isGoalReached`, `computeAndPublishVelocity`),
//! over this crate's ports of its plugins. A cycle runs in the server's
//! order: the path handler prunes the plan to the poses ahead of the base and
//! places them in the grid's frame, the goal checker judges whether the base
//! reached the goal, which ends the cycle, the progress checker judges the
//! base's progress, and regulated pure pursuit gives the command.
//!
//! A follow fails when the base makes no progress, and when the controller
//! gives no command that keeps the footprint off the obstacles
//! ([`ControlError::NoValidControl`]). With a `failure_tolerance` of 0 the
//! first cycle with no such command fails the follow. With a tolerance above
//! 0 a cycle with none gives [`Followed::NoCommand`], for which the caller
//! sends zero velocity as the server publishes it, until none has been valid
//! for longer than the tolerance since the follow started or since its newest
//! valid command; the follow then fails. A plan
//! the path handler cannot prune, and a base or a plan the controller cannot
//! follow, end the follow for another cause.
//!
//! Each plan the follow takes holds its own goal checker, as the server
//! resets its goal checker at each path (`setPlannerPath`), and the progress
//! checker runs on across the plans of one follow.
//!
//! Times are integer nanoseconds on the caller's clock. The tolerance is
//! compared in seconds, in double precision, as the server compares
//! `(now() - last_valid_cmd_time_).seconds()` with it. Nav2's tolerance of
//! -1, a follow that no count of cycles without a command ends, has no
//! counterpart: the tolerance here is 0 or more.

use control_core::non_negative_finite::NonNegativeFinite;
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use control_core::time::{elapsed_ns, seconds};
use control_core::twist::PlanarTwist;

use crate::controller::{ControlError, PurePursuit, PurePursuitParams};
use crate::goal_checker::GoalCheckerParams;
use crate::grid::CostGrid;
use crate::inflation::Inflation;
use crate::path_handler::{EmptyPlan, GlobalPlan, PathHandlerParams, PruneError};
use crate::progress_checker::{NoProgress, ProgressChecker, ProgressCheckerParams};

/// A follow's settings: the controller server's `failure_tolerance` beside
/// its plugins' settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollowParams {
    pub controller: PurePursuitParams,
    pub path_handler: PathHandlerParams,
    pub goal_checker: GoalCheckerParams,
    pub progress_checker: ProgressCheckerParams,
    /// How long, in seconds, the follow goes on with no valid command
    /// (`failure_tolerance`); 0 ends it at the first cycle with none.
    pub failure_tolerance_s: NonNegativeFinite,
}

/// What a cycle gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Followed {
    /// The goal checker finds the goal reached.
    Reached,
    /// The command for the base.
    Command(PlanarTwist),
    /// No valid command within the failure tolerance, for which the caller
    /// sends zero velocity as the server publishes it
    /// (controller_server.cpp:775-782).
    NoCommand,
}

/// Why a follow ends, by the error of Nav2's FollowPath that a cycle gives
/// (nav2_msgs action/FollowPath.action): TF_ERROR is the error of two of them,
/// [`FollowError::Prune`] and [`FollowError::Controller`].
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum FollowError {
    /// FAILED_TO_MAKE_PROGRESS (controller_server.cpp:746-750).
    #[error(transparent)]
    NoProgress(#[from] NoProgress),
    /// NO_VALID_CONTROL: no valid command with a tolerance of 0 (:773,
    /// :788-790).
    #[error("{0}")]
    NoValidControl(ControlError),
    /// PATIENCE_EXCEEDED: no valid command for longer than the tolerance
    /// (:783-787).
    #[error("{error}, for {without_s} s, longer than the failure tolerance of {tolerance_s} s")]
    PatienceExceeded {
        error: ControlError,
        without_s: f64,
        tolerance_s: f64,
    },
    /// INVALID_PATH or TF_ERROR: the path handler gives no plan ahead of the
    /// base (:727-730).
    #[error(transparent)]
    Prune(#[from] PruneError),
    /// The controller cannot follow from where the base or the plan stands:
    /// the base off the cost grid or the plan not carried into the base's
    /// frame, which Nav2's controller throws as `ControllerException` and
    /// `ControllerTFError` and FollowPath ends with UNKNOWN and TF_ERROR
    /// (:597-604, :645-652).
    #[error("{0}")]
    Controller(ControlError),
}

/// A follow: its controller, its plan with the plan's goal checker, its
/// progress checker, and the time of its newest valid command.
#[derive(Debug)]
pub struct Follow {
    controller: PurePursuit,
    plan: GlobalPlan,
    progress: ProgressChecker,
    path_handler: PathHandlerParams,
    goal_checker: GoalCheckerParams,
    failure_tolerance_s: f64,
    /// The start of the follow, or the cycle of its newest valid command
    /// (`last_valid_cmd_time_`).
    newest_valid_ns: i64,
}

impl Follow {
    /// `setPlannerPath`, the reset of the progress checker and the start of
    /// the tolerance (controller_server.cpp:535-540): the follow of `plan`,
    /// the planner's path in its own frame, from `now_ns`, on grids that
    /// `inflation` inflated.
    pub fn new(
        plan: Vec<PlanarPose>,
        params: FollowParams,
        inflation: &Inflation,
        now_ns: i64,
    ) -> Result<Self, EmptyPlan> {
        Ok(Self {
            controller: PurePursuit::new(params.controller, inflation),
            plan: GlobalPlan::new(plan, params.path_handler, params.goal_checker)?,
            progress: ProgressChecker::new(params.progress_checker),
            path_handler: params.path_handler,
            goal_checker: params.goal_checker,
            failure_tolerance_s: params.failure_tolerance_s.get(),
            newest_valid_ns: now_ns,
        })
    }

    /// `updateGlobalPath` (controller_server.cpp:858-922): follow `plan`
    /// from now on, with a goal checker that judges afresh.
    pub fn take_plan(&mut self, plan: Vec<PlanarPose>) -> Result<(), EmptyPlan> {
        self.plan = GlobalPlan::new(plan, self.path_handler, self.goal_checker)?;
        Ok(())
    }

    /// The controller's speed limit from the next cycle on, none for no
    /// limit ([`PurePursuit::set_speed_limit`]), as the server hands its
    /// controller each limit it takes (controller_server.cpp:987-993).
    pub fn set_speed_limit(&mut self, limit: Option<PositiveFinite>) {
        self.controller.set_speed_limit(limit);
    }

    /// The index, among the poses of the plan the follow follows, of the pose
    /// its newest cycle found nearest the base
    /// ([`GlobalPlan::closest_index`]).
    pub fn closest_index(&self) -> usize {
        self.plan.closest_index()
    }

    /// One cycle for a base at `pose` moving at `velocity` on `grid`, both in
    /// the grid's frame, at `now_ns`, the plan's frame placed in the grid's
    /// at `grid_from_plan`.
    pub fn step(
        &mut self,
        pose: PlanarPose,
        velocity: PlanarTwist,
        grid: &CostGrid,
        now_ns: i64,
        grid_from_plan: PlanarPose,
    ) -> Result<Followed, FollowError> {
        let pruned = self.plan.prune(pose, grid_from_plan, &grid.geometry())?;
        if self.plan.goal_checker().is_goal_reached(pose, &pruned) {
            return Ok(Followed::Reached);
        }
        self.progress.check(pose, now_ns)?;
        let computed =
            self.controller
                .compute(pose, velocity, self.plan.goal_checker(), &pruned, grid);
        match computed {
            Ok(command) => {
                self.newest_valid_ns = now_ns;
                Ok(Followed::Command(command))
            }
            Err(error @ ControlError::NoValidControl) => self.without_command(error, now_ns),
            Err(error @ (ControlError::BaseOffGrid | ControlError::PlanNotInBaseFrame)) => {
                Err(FollowError::Controller(error))
            }
        }
    }

    /// The server's patience with a cycle that has no valid command
    /// (controller_server.cpp:772-791).
    fn without_command(&self, error: ControlError, now_ns: i64) -> Result<Followed, FollowError> {
        if self.failure_tolerance_s == 0.0 {
            return Err(FollowError::NoValidControl(error));
        }
        let without_s = seconds(elapsed_ns(self.newest_valid_ns, now_ns));
        if without_s > self.failure_tolerance_s {
            return Err(FollowError::PatienceExceeded {
                error,
                without_s,
                tolerance_s: self.failure_tolerance_s,
            });
        }
        Ok(Followed::NoCommand)
    }
}
