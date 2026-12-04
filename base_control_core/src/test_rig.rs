//! The base the unit tests run on, the one botshare_backbone's harness rig runs
//! (its tests/helpers/parameters.rs): limits with their accelerations apart from
//! their decelerations, and a rest velocity apart from every limit along x;
//! and botshare_openarm_sim's axes.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use control_core::node_clock::NodeClock;
use control_core::odometry::WheelSetpoint;
use control_core::port::PortError;
use control_core::robot_tree::{Placer, RobotTree};
use frame_tree::{MovingMessage, Publisher, StaticMessage, TransformRecord};

use crate::config::{AxisSpec, BaseAxes, BaseParams, SlowestSpeeds};
use crate::failure::Failure;
use crate::move_control::MoveAxes;
use crate::port::{BasePort, BaseState, DriveState, FinalPose, GoalContext, MoveFeedback};
use crate::transforms::robot_frame;

/// The words of a goal of another part that holds the base.
pub const HOLDER: &str = "a goal of another part holds the base: wait for it to end";

pub const MAX_LINEAR_SPEED_M_S: f64 = 0.5;
pub const MAX_ANGULAR_SPEED_RAD_S: f64 = 1.5;
/// The base's acceleration and deceleration limits, each pair apart, so a
/// ramp up tells itself from a ramp down: per step, 0.05 m/s up and 0.1 m/s
/// down, 0.15 rad/s up and 0.2 rad/s down.
pub const LINEAR_ACCELERATION_M_S2: f64 = 1.0;
pub const LINEAR_DECELERATION_M_S2: f64 = 2.0;
pub const ANGULAR_ACCELERATION_RAD_S2: f64 = 3.0;
pub const ANGULAR_DECELERATION_RAD_S2: f64 = 4.0;
pub const LINEAR_DEADBAND_M_S: f64 = 0.005;
pub const ANGULAR_DEADBAND_RAD_S: f64 = 0.01;
/// The rest velocity: botshare_openarm_sim's, botshare's measured odometry noise
/// floor (trans_stopped_velocity), below the slowest speed the tests drive
/// at, 0.1 m/s.
pub const REST_LINEAR_M_S: f64 = 0.02;
/// The limiter's rate: a step every 50 ms.
pub const SMOOTHING_FREQUENCY_HZ: f64 = 20.0;
/// Nav2's regulated pure pursuit's default `rotate_to_heading_min_angle`,
/// as the launcher gives it.
pub const ROTATE_TO_HEADING_MIN_ANGLE_RAD: f64 = 0.785;
/// The slowest turn rate and drive speeds a move commands, each above its
/// deadband and below one step of the deceleration, so the limiter stops each
/// within a step: a leg at its floor comes at most a step at it past its end,
/// 1.5 mrad of turn and 1 mm of drive, the finest tolerances a move takes, no
/// finer than the tests ask.
pub const MIN_TURN_RATE_RAD_S: f64 = 0.03;
pub const MIN_FORWARD_SPEED_M_S: f64 = 0.02;
pub const MIN_BACKWARD_SPEED_M_S: f64 = 0.02;
/// How long a stop waits for the control loop (s), as the launcher gives
/// it.
pub const STOP_ANSWER_TIMEOUT_S: f64 = 1.5;
/// How long the tests' tree keeps each moving transform (s).
pub const CACHE_WINDOW_S: f64 = 10.0;
/// How long a placement waits for the tests' tree (s).
pub const LOOKUP_TIMEOUT_S: f64 = 1.0;

pub const AXES: BaseAxes = BaseAxes {
    linear: AxisSpec {
        min_velocity: -MAX_LINEAR_SPEED_M_S,
        max_velocity: MAX_LINEAR_SPEED_M_S,
        max_acceleration: LINEAR_ACCELERATION_M_S2,
        max_deceleration: LINEAR_DECELERATION_M_S2,
        deadband: LINEAR_DEADBAND_M_S,
    },
    angular: AxisSpec {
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
pub const BOTSHARE_SIM_AXES: BaseAxes = BaseAxes {
    linear: AxisSpec {
        min_velocity: -0.2,
        max_velocity: 0.2,
        max_acceleration: 1.0,
        max_deceleration: 2.5,
        deadband: 0.0,
    },
    angular: AxisSpec {
        min_velocity: -0.5,
        max_velocity: 0.5,
        max_acceleration: 3.0,
        max_deceleration: 3.0,
        deadband: 0.0,
    },
};

/// botshare_openarm_sim's floors: Spin's min_rotational_vel and DriveOnHeading's
/// minimum_speed each way.
pub const BOTSHARE_SIM_SLOWEST: SlowestSpeeds = SlowestSpeeds {
    turn_rate: 0.4,
    forward: 0.1,
    backward: 0.1,
};

/// [`BOTSHARE_SIM_AXES`] as move_base plans and steers along them, floored as
/// botshare_openarm_sim floors them, under its limiter's rate, which is the rig's.
pub fn botshare_sim_move_axes() -> MoveAxes {
    BOTSHARE_SIM_AXES.move_axes(BOTSHARE_SIM_SLOWEST, 1.0 / SMOOTHING_FREQUENCY_HZ)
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
        velocity_rolling_window_size: 1,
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
    Placer::new(Arc::new(tree), robot_frame(), Duration::ZERO)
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
