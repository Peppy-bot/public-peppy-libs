//! The base the unit tests run on, of node_test_support's base parameters, which
//! the test rigs of the base's backbones run too: limits with their accelerations
//! apart from their decelerations, and a rest velocity apart from every limit along
//! x; and botshare_openarm_sim's axes.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use control_core::limiter::AxisLimitsParams;
use control_core::node_clock::NodeClock;
use control_core::odometry::WheelSetpoint;
use control_core::port::PortError;
use control_core::robot_tree::{Placer, RobotTree, mobile_robot_frame};
use frame_tree::{MovingMessage, Publisher, StaticMessage, TransformRecord};
pub use node_test_support::parameters::base::*;
use node_test_support::parameters::{CACHE_WINDOW_S, LOOKUP_TIMEOUT_S};

use crate::config::{BaseAxes, BaseParams, SlowestSpeeds};
use crate::failure::Failure;
use crate::move_control::MoveAxes;
use crate::port::{BasePort, BaseState, DriveState, FinalPose, GoalContext, MoveFeedback};

/// The words of a goal of another part that holds the base.
pub const HOLDER: &str = "a goal of another part holds the base: wait for it to end";

pub const AXES: BaseAxes = BaseAxes {
    linear: AxisLimitsParams {
        min_velocity: -MAX_LINEAR_SPEED_M_S,
        max_velocity: MAX_LINEAR_SPEED_M_S,
        max_acceleration: LINEAR_ACCELERATION_M_S2,
        max_deceleration: LINEAR_DECELERATION_M_S2,
        deadband: LINEAR_DEADBAND_M_S,
    },
    angular: AxisLimitsParams {
        min_velocity: -MAX_ANGULAR_SPEED_RAD_S,
        max_velocity: MAX_ANGULAR_SPEED_RAD_S,
        max_acceleration: ANGULAR_ACCELERATION_RAD_S2,
        max_deceleration: ANGULAR_DECELERATION_RAD_S2,
        deadband: ANGULAR_DEADBAND_RAD_S,
    },
};

/// `axes` as move_base plans and steers along them, floored at the rig's
/// slowest turn rate and drive speeds, under the rig's limiter.
pub fn move_axes(axes: &BaseAxes) -> MoveAxes {
    let slowest = SlowestSpeeds {
        turn_rate: MIN_TURN_RATE_RAD_S,
        forward: MIN_FORWARD_SPEED_M_S,
        backward: MIN_BACKWARD_SPEED_M_S,
    };
    axes.move_axes(slowest, 1.0 / SMOOTHING_FREQUENCY_HZ)
}

/// botshare_openarm_sim's limits (launchers-hub botshare/fragments/botshare_openarm_sim.json5),
/// whose floors lie above one step of the deceleration.
pub const PLATFORM_AXES: BaseAxes = BaseAxes {
    linear: AxisLimitsParams {
        min_velocity: -0.2,
        max_velocity: 0.2,
        max_acceleration: 1.0,
        max_deceleration: 2.5,
        deadband: 0.0,
    },
    angular: AxisLimitsParams {
        min_velocity: -0.5,
        max_velocity: 0.5,
        max_acceleration: 3.0,
        max_deceleration: 3.0,
        deadband: 0.0,
    },
};

/// botshare_openarm_sim's floors: Spin's min_rotational_vel and DriveOnHeading's
/// minimum_speed each way.
pub const PLATFORM_SLOWEST: SlowestSpeeds = SlowestSpeeds {
    turn_rate: 0.4,
    forward: 0.1,
    backward: 0.1,
};

/// [`PLATFORM_AXES`] as move_base plans and steers along them, floored as
/// botshare_openarm_sim floors them, under its limiter's rate, which is the rig's.
pub fn platform_move_axes() -> MoveAxes {
    PLATFORM_AXES.move_axes(PLATFORM_SLOWEST, 1.0 / SMOOTHING_FREQUENCY_HZ)
}

/// The rig's parameters with the limits of `axes` and the floors `slowest`.
pub fn params_with(axes: &BaseAxes, slowest: SlowestSpeeds) -> BaseParams {
    BaseParams {
        linear: axes.linear,
        angular: axes.angular,
        min_turn_rate_rad_s: slowest.turn_rate,
        min_forward_speed_m_s: slowest.forward,
        min_backward_speed_m_s: slowest.backward,
        ..params()
    }
}

/// The parameters of the base the tests run.
pub fn params() -> BaseParams {
    BaseParams {
        linear: AXES.linear,
        rest_velocity: REST_LINEAR_M_S,
        angular: AXES.angular,
        smoothing_frequency_hz: SMOOTHING_FREQUENCY_HZ,
        velocity_rolling_window_size: VELOCITY_ROLLING_WINDOW_SIZE,
        rotate_to_heading_min_angle_rad: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        min_turn_rate_rad_s: MIN_TURN_RATE_RAD_S,
        min_forward_speed_m_s: MIN_FORWARD_SPEED_M_S,
        min_backward_speed_m_s: MIN_BACKWARD_SPEED_M_S,
        stop_answer_timeout_s: STOP_ANSWER_TIMEOUT_S,
        cache_window_s: CACHE_WINDOW_S,
        lookup_timeout_s: LOOKUP_TIMEOUT_S,
    }
}

/// A placer in the robot frame on an empty robot's tree on the wall clock,
/// which places a value in the robot frame as it is given.
pub fn placer() -> Placer {
    placer_holding(Vec::new())
}

/// A placer in the robot frame on a robot's tree on the wall clock that holds `transforms`,
/// each static.
pub fn placer_holding(transforms: Vec<TransformRecord>) -> Placer {
    let tree =
        RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0");
    let initializer = Publisher {
        core_node: "core".to_owned(),
        instance_id: "initializer".to_owned(),
    };
    tree.take_static(&initializer, &StaticMessage { transforms })
        .expect("the static transforms");
    Placer::new(Arc::new(tree), mobile_robot_frame(), Duration::ZERO)
}

/// The node's clock at 1 s.
pub fn at_one_second() -> Result<i64, String> {
    Ok(1_000_000_000)
}

/// The goal context of a port or a loop that takes no goal.
pub enum NoGoal {}

impl GoalContext for NoGoal {
    fn cancel_reason(&self) -> Option<String> {
        match *self {}
    }

    async fn complete(&self, _: FinalPose, _: f64) -> Result<(), String> {
        match *self {}
    }

    async fn complete_cancelled(&self, _: String, _: FinalPose, _: f64) -> Result<(), String> {
        match *self {}
    }

    async fn fail(&self, _: Failure) -> Result<(), String> {
        match *self {}
    }
}

impl MoveFeedback for NoGoal {
    async fn publish_feedback(
        &self,
        _distance_remaining_m: f64,
        _angle_remaining_rad: f64,
    ) -> Result<(), String> {
        match *self {}
    }
}

/// A goal context that names its goal, and whose ends and feedback reach their caller.
pub struct Named(pub &'static str);

impl GoalContext for Named {
    fn cancel_reason(&self) -> Option<String> {
        None
    }

    async fn complete(&self, _: FinalPose, _: f64) -> Result<(), String> {
        Ok(())
    }

    async fn complete_cancelled(&self, _: String, _: FinalPose, _: f64) -> Result<(), String> {
        Ok(())
    }

    async fn fail(&self, _: Failure) -> Result<(), String> {
        Ok(())
    }
}

impl MoveFeedback for Named {
    async fn publish_feedback(&self, _: f64, _: f64) -> Result<(), String> {
        Ok(())
    }
}

/// A port whose messages reach no one, each goal's context named.
pub struct Unsent;

impl BasePort for Unsent {
    type DriveContext = Named;
    type MoveContext = Named;

    async fn send_wheel_setpoint(&self, _: SystemTime, _: WheelSetpoint) -> Result<(), PortError> {
        Ok(())
    }

    async fn send_base_state(&self, _: BaseState) -> Result<(), PortError> {
        Ok(())
    }

    async fn send_drive_state(&self, _: DriveState) -> Result<(), PortError> {
        Ok(())
    }

    async fn send_transforms(&self, _: MovingMessage) -> Result<(), PortError> {
        Ok(())
    }
}
