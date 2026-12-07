//! The launch parameters the tests run a backbone with, each named for the parameter it gives:
//! the base's, which base_control_core's unit tests and the test rigs of the base's backbones
//! read ([`base`]); the arms', which arm_control_core's unit tests and the test rigs of the arms'
//! backbones read ([`arms`]); and the two that every backbone takes at one value
//! ([`CACHE_WINDOW_S`], [`LOOKUP_TIMEOUT_S`]).

/// How long the tests' tree keeps each moving transform (s): a stamp older than this before the
/// newest of its frame has no value. The manifests' default.
pub const CACHE_WINDOW_S: f64 = 10.0;

/// How long a placement waits for the tests' tree (s): long enough for a transform the test
/// publishes before its goal to reach the tree.
pub const LOOKUP_TIMEOUT_S: f64 = 1.0;

/// The base's parameters: limits with their accelerations apart from their decelerations, and a
/// rest velocity apart from every limit along x.
pub mod base {
    /// linear_limits' max_velocity, and its min_velocity backward (m/s): above
    /// botshare_openarm_sim's 0.2, as the tests drive at speeds up to it and refuse a drive past
    /// it.
    pub const MAX_LINEAR_SPEED_M_S: f64 = 0.5;
    /// angular_limits' max_rate, and its min_rate the other way (rad/s): above
    /// botshare_openarm_sim's 0.5, as the tests turn at rates up to it, a turn floor of 1.5 rad/s
    /// among them.
    pub const MAX_ANGULAR_SPEED_RAD_S: f64 = 1.5;
    /// The base's acceleration and deceleration limits, each pair apart, so a ramp up tells
    /// itself from a ramp down: per 50 ms step, 0.05 m/s up and 0.1 m/s down, 0.15 rad/s up and
    /// 0.2 rad/s down.
    pub const LINEAR_ACCELERATION_M_S2: f64 = 1.0;
    pub const LINEAR_DECELERATION_M_S2: f64 = 2.0;
    pub const ANGULAR_ACCELERATION_RAD_S2: f64 = 3.0;
    pub const ANGULAR_DECELERATION_RAD_S2: f64 = 4.0;
    /// The deadbands of linear_limits (m/s) and of angular_limits (rad/s): above
    /// botshare_openarm_sim's 0, as the tests refuse a way whose fastest speed lies within its
    /// axis's deadband, where base_state's limiter executes a command as 0.
    pub const LINEAR_DEADBAND_M_S: f64 = 0.005;
    pub const ANGULAR_DEADBAND_RAD_S: f64 = 0.01;
    /// The rest velocity: botshare_openarm_sim's, botshare's measured odometry noise floor
    /// (trans_stopped_velocity), below the slowest speed the tests drive at, 0.1 m/s.
    pub const REST_LINEAR_M_S: f64 = 0.02;
    /// The limiter's rate: a step every 50 ms, botshare_openarm_sim's.
    pub const SMOOTHING_FREQUENCY_HZ: f64 = 20.0;
    /// The odometry's rolling window of one wheel state: the velocity of each base_states is
    /// that of its last step alone, which the tests read step by step.
    pub const VELOCITY_ROLLING_WINDOW_SIZE: u32 = 1;
    /// Nav2's regulated pure pursuit's default `rotate_to_heading_min_angle`, as
    /// botshare_openarm_sim gives it.
    pub const ROTATE_TO_HEADING_MIN_ANGLE_RAD: f64 = 0.785;
    /// The slowest turn rate and drive speeds a move commands, each above its deadband and below
    /// one step of the deceleration, so the limiter stops each within a step: a leg at its floor
    /// comes at most a step at it past its end, 1.5 mrad of turn and 1 mm of drive, the finest
    /// tolerances a move takes, no finer than the tests ask.
    pub const MIN_TURN_RATE_RAD_S: f64 = 0.03;
    pub const MIN_FORWARD_SPEED_M_S: f64 = 0.02;
    pub const MIN_BACKWARD_SPEED_M_S: f64 = 0.02;
    /// How long a stop waits for the base's control loop (s), as botshare_openarm_sim gives it.
    pub const STOP_ANSWER_TIMEOUT_S: f64 = 1.5;
}

/// The arms' parameters: joints-mode upstream, the launchers' collision band, the manifests'
/// joint velocity caps, and a permissive end-effector cap so streamed chases converge fast.
pub mod arms {
    /// The rate of the arms' and the lift's loop: a 20 ms cycle, its Nyquist 25 Hz above the
    /// 15 Hz cutoff of the velocity filter. Below the launchers' 100 Hz, as the tests of the loop
    /// count its ticks, the stamps of its readouts and the steps of its moves in 20 ms cycles.
    pub const CONTROL_RATE_HZ: u32 = 50;
    /// The declared rate of the arms' and grippers' followers, the launchers' value: four of its
    /// periods make the 40 ms stale limit.
    pub const FOLLOWER_STATE_RATE_HZ: u32 = 100;
    /// The joints of each arm: an OpenArm's seven.
    pub const JOINTS: usize = 7;
    /// Each joint's velocity cap (rad/s), in joint order: the manifests' defaults.
    pub const MAX_JOINT_VELOCITY_RAD_S: [f64; JOINTS] = [
        16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946,
    ];
    /// Each joint's acceleration cap (rad/s^2), in joint order: above the manifests' default,
    /// so a move a test plays takes few ticks.
    pub const MAX_JOINT_ACCELERATION_RAD_S2: [f64; JOINTS] = [5.0; JOINTS];
    /// The startup end-effector speed cap of a streamed chase (m/s).
    pub const MAX_STREAM_EE_VELOCITY_M_S: f64 = 2.0;
    /// The fastest a gripper's opening moves (fraction of its travel per s): the manifests'
    /// default.
    pub const MAX_GRIPPER_RATE_FRAC_S: f64 = 6.0;
    /// How far a joint may stand from a joint path's start (rad), the launchers' value.
    pub const START_TOLERANCE_RAD: f64 = 0.05;
    /// How long a stop waits for the coordination loop (s): a hang guard, which loops ticking at
    /// their rates never run out.
    pub const STOP_ANSWER_TIMEOUT_S: f64 = 5.0;
    /// The cutoff of the low-pass filter of the published velocities: the manifests' default.
    pub const VELOCITY_FILTER_CUTOFF_HZ: f64 = 15.0;
    /// The leader's command the arms follow, as the launchers give it.
    pub const UPSTREAM_MODE: &str = "joints";
    /// The governor's band (m), the launchers' values.
    pub const D_STOP_M: f64 = 0.005;
    pub const D_SAFE_M: f64 = 0.02;
    /// The self-collision governor runs, as the launchers run it.
    pub const COLLISION_GOVERNOR_ENABLED: bool = true;
}
