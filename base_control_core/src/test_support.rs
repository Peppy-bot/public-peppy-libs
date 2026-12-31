//! Limits and timing of the base used in unit tests and the node harness.

use control_core::halt::{FeedEvent, HaltGate, HaltReading};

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
/// The rest velocity: botshare_sim's, botshare's measured odometry noise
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
/// How long the tests' tree keeps each moving transform (s): a stamp older
/// than this before the newest of its frame has no value.
pub const CACHE_WINDOW_S: f64 = 10.0;
/// How long a placement waits for the tests' tree (s): long enough for a
/// transform the test publishes before its goal to reach the tree.
pub const LOOKUP_TIMEOUT_S: f64 = 1.0;

/// A halt gate that read a listing of the fleet at revision 1, the stack
/// not halted: the base moves.
pub fn clear_gate() -> HaltGate {
    let gate = HaltGate::default();
    let _ = gate.follow(FeedEvent::Listing(HaltReading {
        revision: 1,
        halted_by: None,
    }));
    gate
}
