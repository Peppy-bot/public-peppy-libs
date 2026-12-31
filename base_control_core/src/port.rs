//! The writer, action contexts and outputs each backbone supplies to its base.

use std::fmt::Display;
use std::time::SystemTime;

use control_core::drive_link::FollowState;
use control_core::planar_pose::PlanarPose;
use frame_tree::MovingMessage;
use robot_description::TransformsError;

use crate::config::MotionLimits;
use crate::failure::Failure;

/// The measurement shared by base_states and drive_states.
#[derive(Clone, Copy)]
pub struct BaseState {
    pub timestamp: SystemTime,
    pub odometry_start: SystemTime,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub mode: &'static str,
}

/// How a goal that comes to rest ends once the base rests.
#[derive(Clone, Debug)]
pub enum Ending {
    Completed,
    Cancelled(String),
}

/// How a goal ends: on its ending, or failed.
#[derive(Debug)]
pub enum Outcome {
    Ending(Ending),
    Failed(Failure),
}

/// Where the odometry places the robot frame in odom, and the time of its
/// newest measurement: the final pose of a goal.
#[derive(Clone, Copy, Debug)]
pub struct Located {
    pub pose: PlanarPose,
    pub timestamp: SystemTime,
}

/// The writer that sent a command. Hold the permit through the whole update.
pub trait WriterTurn: Clone + Send + Sync {
    fn is_active(&self) -> bool;
    fn try_apply(&self) -> Option<impl Sized>;
}

pub trait GoalContext: Send + Sync {
    type Error: Display;
    fn cancel_reason(&self) -> Option<String>;
    fn finish(
        &self,
        outcome: Outcome,
        located: Located,
        action_time_s: f64,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send;
}

pub trait MoveContext: GoalContext {
    fn publish_feedback(
        &self,
        distance_m: f64,
        angle_rad: f64,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send;
}

pub trait BasePort: Send {
    type Turn: WriterTurn;
    type Drive: GoalContext;
    type Move: MoveContext<Error = <Self::Drive as GoalContext>::Error>;

    fn now_ns() -> Option<i64>;

    /// A backbone with other moving parts refreshes their hold on the base
    /// before every limiter step, including steps catching up to a command.
    fn refresh_interlock(&self) {}

    fn wheels(
        &mut self,
        timestamp: SystemTime,
        positions: [f64; 2],
        rates: [f64; 2],
    ) -> impl Future<Output = ()> + Send;

    /// True when the robot's tree takes the transforms for goal placement.
    fn transforms(
        &mut self,
        message: Result<MovingMessage, TransformsError>,
    ) -> impl Future<Output = bool> + Send;

    fn base_states(&mut self, state: BaseState) -> impl Future<Output = ()> + Send;
    fn drive_states(
        &mut self,
        state: BaseState,
        limits: MotionLimits,
        follow: FollowState,
        motion_epoch: u64,
    ) -> impl Future<Output = ()> + Send;
}
