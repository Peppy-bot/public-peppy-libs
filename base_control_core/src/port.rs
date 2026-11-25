//! What the control loop sends through its node: each message of the base's streams, which the
//! node builds from its contracts' generated types and publishes ([`BasePort`]), and the end and
//! the feedback of each goal the node's action handlers accepted ([`GoalContext`],
//! [`MoveFeedback`]).

use std::future::Future;
use std::time::SystemTime;

use control_core::drive_link::FollowState;
use control_core::odometry::WheelSetpoint;
use frame_tree::MovingMessage;

use crate::config::MotionLimits;
use crate::control::Outcome;

/// Why a message of the base did not go out: the node did not build it from its generated
/// types, or did not publish it.
#[derive(Debug)]
pub enum PortError {
    Build(String),
    Publish(String),
}

/// base_states' mode: standing while the base rests by base_state's rule, moving otherwise.
#[derive(Clone, Copy, Debug)]
pub enum BaseMode {
    Standing,
    Moving,
}

impl BaseMode {
    /// The mode as base_state names it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standing => "standing",
            Self::Moving => "moving",
        }
    }
}

/// One base_states, as base_state carries it: when the wheels measured it, the
/// odometry_start_timestamp of its odometry, the robot frame (`child_frame`) in the odometry
/// frame (`frame`) where the odometry places it, the velocity the odometry measures in the
/// robot frame, the mode, and whether every part of the robot stands within its footprint.
#[derive(Clone, Copy, Debug)]
pub struct BaseState {
    pub timestamp: SystemTime,
    pub odometry_start: SystemTime,
    pub frame: &'static str,
    pub child_frame: &'static str,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub mode: BaseMode,
    pub parts_within_footprint: bool,
}

/// One drive_states, as drive_link carries it to the leader: the base's state as base_states
/// carries it, the base's limits as describe_base answers them, and its follow_state.
pub struct DriveState {
    pub state: BaseState,
    pub limits: MotionLimits,
    pub follow_state: FollowState,
}

/// How a goal ends, as its result carries it: its outcome, where the robot frame stands in odom
/// at its end, and how long the goal ran (s).
#[derive(Debug)]
pub struct GoalEnd {
    pub outcome: Outcome,
    pub final_pose: FinalPose,
    pub action_time_s: f64,
}

/// base_motion's final_pose: the robot frame in `frame`, odom, where the odometry places it at
/// the newest wheel measurement, measured at `timestamp`.
#[derive(Debug)]
pub struct FinalPose {
    pub frame: &'static str,
    pub timestamp: SystemTime,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// An accepted goal of base_motion, as the node's action handler holds it: the node wraps the
/// generated goal context of each action in one.
pub trait GoalContext: Send + Sync + 'static {
    /// The reason of the cancel the goal's caller sent, if it did.
    fn cancel_reason(&self) -> Option<String>;

    /// Ends the goal on `end`, or says why the end did not reach the goal's caller.
    fn end(&self, end: GoalEnd) -> impl Future<Output = Result<(), String>> + Send;
}

/// The feedback of an accepted move_base goal.
pub trait MoveFeedback {
    /// Sends how far (m) and how far a turn (rad) the base stands from the target, or says why
    /// it was not sent.
    fn publish_feedback(
        &self,
        distance_remaining_m: f64,
        angle_remaining_rad: f64,
    ) -> impl Future<Output = Result<(), String>> + Send;
}

/// Where the control loop sends what it publishes: the node implements it with the generated
/// publishers of its contracts, and wraps the generated goal context of drive_base in its
/// `DriveContext` and that of move_base in its `MoveContext`.
pub trait BasePort: Send + Sync + 'static {
    type DriveContext: GoalContext;
    type MoveContext: GoalContext + MoveFeedback;

    /// Sends `setpoint`, the wheel setpoint of the step at `timestamp`, on joint_link.
    fn send_wheel_setpoint(
        &self,
        timestamp: SystemTime,
        setpoint: WheelSetpoint,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Sends `state` on base_states.
    fn send_base_state(
        &self,
        state: BaseState,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Sends `state` to the leader on drive_link's drive_states.
    fn send_drive_state(
        &self,
        state: DriveState,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Sends `message` on transforms.
    fn send_transforms(
        &self,
        message: MovingMessage,
    ) -> impl Future<Output = Result<(), PortError>> + Send;
}
