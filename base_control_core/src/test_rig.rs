//! The base and the simulated writer turns in unit tests.

pub use crate::test_support::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use control_core::node_clock::NodeClock;
use control_core::robot_tree::{Placer, RobotTree};

use crate::config::{AxisSpec, BaseAxes, BaseParameters, Parameters, SlowestSpeeds};
use crate::move_control::MoveAxes;
use crate::port::WriterTurn;
use crate::transforms::robot_frame;

#[derive(Clone)]
pub struct Turn(Arc<AtomicBool>);

impl WriterTurn for Turn {
    fn is_active(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    fn try_apply(&self) -> Option<impl Sized> {
        self.is_active().then_some(())
    }
}

impl Turn {
    pub fn end(&self) {
        self.0.store(false, Ordering::Release);
    }
}

pub fn active_turn() -> Turn {
    Turn(Arc::new(AtomicBool::new(true)))
}

/// A placer in the robot frame on an empty robot's tree on the wall clock,
/// which places a value in the robot frame as it is given.
pub fn placer() -> Placer {
    let tree =
        RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0");
    Placer::new(Arc::new(tree), robot_frame(), Duration::ZERO)
}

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

/// botshare_sim's limits (launchers-hub botshare/fragments/botshare_sim.json5),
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

/// botshare_sim's floors: Spin's min_rotational_vel and DriveOnHeading's
/// minimum_speed each way.
pub const BOTSHARE_SIM_SLOWEST: SlowestSpeeds = SlowestSpeeds {
    turn_rate: 0.4,
    forward: 0.1,
    backward: 0.1,
};

/// [`BOTSHARE_SIM_AXES`] as move_base plans and steers along them, floored as
/// botshare_sim floors them, under its limiter's rate, which is the rig's.
pub fn botshare_sim_move_axes() -> MoveAxes {
    BOTSHARE_SIM_AXES.move_axes(BOTSHARE_SIM_SLOWEST, 1.0 / SMOOTHING_FREQUENCY_HZ)
}

pub fn params() -> Parameters {
    Parameters {
        axes: AXES,
        rest_velocity: REST_LINEAR_M_S,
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

pub fn params_with(axes: &BaseAxes, slowest: SlowestSpeeds) -> Parameters {
    Parameters {
        axes: *axes,
        min_turn_rate_rad_s: slowest.turn_rate,
        min_forward_speed_m_s: slowest.forward,
        min_backward_speed_m_s: slowest.backward,
        ..params()
    }
}

pub fn botshare_sim_parameters() -> BaseParameters {
    BaseParameters::parse(&Parameters {
        velocity_rolling_window_size: 10,
        lookup_timeout_s: 0.1,
        ..params_with(&BOTSHARE_SIM_AXES, BOTSHARE_SIM_SLOWEST)
    })
    .unwrap()
}
