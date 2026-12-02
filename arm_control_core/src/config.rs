//! What a backbone runs its arms on: its parameters as the launcher gives
//! them ([`ArmParams`]), taken from a node's generated parameters by
//! [`arm_params!`](crate::arm_params), parsed once at setup ([`ArmLaunch`]),
//! before the robot's model is known. A launch with a value the arms cannot
//! run on is refused at setup, by parameter name ([`ConfigError`]).

use std::time::Duration;

use control_core::positive_finite::{NotPositiveFinite, PositiveFinite};
use control_core::time::{
    RateOutOfRange, SecondsParameterError, duration_parameter, period_from_hz, wait_parameter,
};
use srs_model::JointVec;

use crate::governor::{self, GovernorError};
use crate::liveness::{self, StaleLimitOutOfRange};
use crate::upstream::{UnknownUpstreamMode, UpstreamMode};

/// The fastest the coordination loop is driven. It paces the same CAN FD arms
/// as openarm_arm.
const MAX_RATE_HZ: u32 = 1_000;

/// A parameter the arms cannot run on.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("parameter control_rate_hz")]
    ControlRate(#[source] RateOutOfRange),

    #[error("parameter follower_state_rate_hz")]
    FollowerStateRate(#[source] StaleLimitOutOfRange),

    #[error("parameter max_stream_ee_velocity_m_s")]
    EeVelocity(#[source] NotPositiveFinite),

    #[error("parameter start_tolerance_rad")]
    StartTolerance(#[source] NotPositiveFinite),

    #[error(transparent)]
    Seconds(#[from] SecondsParameterError),

    #[error("parameter max_joint_velocity_rad_s_{joint}")]
    JointVelocityCap {
        joint: usize,
        #[source]
        source: NotPositiveFinite,
    },

    #[error("parameter max_joint_acceleration_rad_s2_{joint}")]
    JointAccelerationCap {
        joint: usize,
        #[source]
        source: NotPositiveFinite,
    },

    #[error(
        "velocity_filter_cutoff_hz ({cutoff_hz}) must be in \
         (0, Nyquist = control_rate_hz/2 = {nyquist_hz})"
    )]
    FilterCutoff { cutoff_hz: f64, nyquist_hz: f64 },

    #[error("the self-collision governor's settings")]
    GovernorSettings(#[source] GovernorError),

    #[error(transparent)]
    UpstreamMode(#[from] UnknownUpstreamMode),
}

/// The arms' parameters as the launcher gives them, each a plain value: the
/// per-joint caps of each kind in joint order, max_joint_velocity_rad_s_1
/// first.
#[derive(Debug)]
pub struct ArmParams {
    pub control_rate_hz: u32,
    pub follower_state_rate_hz: u32,
    pub max_joint_velocity_rad_s: JointVec,
    pub max_joint_acceleration_rad_s2: JointVec,
    pub max_stream_ee_velocity_m_s: f64,
    pub start_tolerance_rad: f64,
    pub stop_answer_timeout_s: f64,
    pub velocity_filter_cutoff_hz: f64,
    pub upstream_mode: String,
    pub d_stop_m: f64,
    pub d_safe_m: f64,
    pub max_gripper_rate_frac_s: f64,
    pub collision_governor_enabled: bool,
    pub cache_window_s: f64,
    pub lookup_timeout_s: f64,
}

/// The arms' parameters ([`ArmParams`]) of a node's generated parameters,
/// field for field.
///
/// Input: an expression of the node's generated `Parameters`, or of a
/// reference to them, as in `arm_control_core::arm_params!(params)`.
///
/// Gives: an [`ArmParams`], each field the parameter of the same name, and
/// each per-joint cap the array of its seven parameters in joint order,
/// `max_joint_velocity_rad_s_1` to `max_joint_velocity_rad_s_7` and
/// `max_joint_acceleration_rad_s2_1` to `max_joint_acceleration_rad_s2_7`.
///
/// Needs: in `Parameters`, a field of each of those names, of the type of the
/// field it fills.
#[macro_export]
macro_rules! arm_params {
    ($params:expr) => {{
        let params = &$params;
        $crate::config::ArmParams {
            control_rate_hz: params.control_rate_hz,
            follower_state_rate_hz: params.follower_state_rate_hz,
            max_joint_velocity_rad_s: [
                params.max_joint_velocity_rad_s_1,
                params.max_joint_velocity_rad_s_2,
                params.max_joint_velocity_rad_s_3,
                params.max_joint_velocity_rad_s_4,
                params.max_joint_velocity_rad_s_5,
                params.max_joint_velocity_rad_s_6,
                params.max_joint_velocity_rad_s_7,
            ],
            max_joint_acceleration_rad_s2: [
                params.max_joint_acceleration_rad_s2_1,
                params.max_joint_acceleration_rad_s2_2,
                params.max_joint_acceleration_rad_s2_3,
                params.max_joint_acceleration_rad_s2_4,
                params.max_joint_acceleration_rad_s2_5,
                params.max_joint_acceleration_rad_s2_6,
                params.max_joint_acceleration_rad_s2_7,
            ],
            max_stream_ee_velocity_m_s: params.max_stream_ee_velocity_m_s,
            start_tolerance_rad: params.start_tolerance_rad,
            stop_answer_timeout_s: params.stop_answer_timeout_s,
            velocity_filter_cutoff_hz: params.velocity_filter_cutoff_hz,
            upstream_mode: params.upstream_mode.clone(),
            d_stop_m: params.d_stop_m,
            d_safe_m: params.d_safe_m,
            max_gripper_rate_frac_s: params.max_gripper_rate_frac_s,
            collision_governor_enabled: params.collision_governor_enabled,
            cache_window_s: params.cache_window_s,
            lookup_timeout_s: params.lookup_timeout_s,
        }
    }};
}

/// The arms' parameters, parsed.
#[derive(Debug)]
pub struct ArmLaunch {
    /// One tick of the coordination loop.
    pub cycle_period: Duration,
    /// How long a follower may stay silent before its limb freezes.
    pub stale_limit: Duration,
    /// The rate the followers were launched to report at.
    pub follower_state_rate_hz: u32,
    pub(crate) max_joint_velocity_rad_s: JointVec,
    pub(crate) max_joint_acceleration_rad_s2: JointVec,
    pub(crate) max_stream_ee_velocity: PositiveFinite,
    pub(crate) start_tolerance: PositiveFinite,
    /// How long robot_stop's stop waits for the coordination loop.
    pub stop_answer_timeout: Duration,
    pub(crate) velocity_filter_cutoff_hz: f64,
    /// Which upstream kind the arms follow.
    pub upstream_mode: UpstreamMode,
    pub(crate) governor: governor::Settings,
    /// How long the robot's tree keeps each moving transform.
    pub cache_window: Duration,
    /// How long a placement waits for the robot's tree.
    pub lookup_timeout: Duration,
}

/// The per-joint caps of one kind, each a positive finite number, or the
/// refusal `refuse` builds naming the joint (counted from 1) and what was
/// wrong with its value.
fn joint_caps(
    caps: JointVec,
    refuse: impl Fn(usize, NotPositiveFinite) -> ConfigError,
) -> Result<JointVec, ConfigError> {
    for (joint, cap) in caps.iter().enumerate() {
        PositiveFinite::parse(*cap).map_err(|source| refuse(joint + 1, source))?;
    }
    Ok(caps)
}

impl ArmLaunch {
    /// Parses every parameter: a bad launch fails here, by name, before
    /// anything is built from the value.
    pub fn parse(params: &ArmParams) -> Result<Self, ConfigError> {
        let cycle_period = period_from_hz(params.control_rate_hz, MAX_RATE_HZ)
            .map_err(ConfigError::ControlRate)?;
        let stale_limit = liveness::stale_limit(params.follower_state_rate_hz, cycle_period)
            .map_err(ConfigError::FollowerStateRate)?;
        let max_joint_velocity_rad_s =
            joint_caps(params.max_joint_velocity_rad_s, |joint, source| {
                ConfigError::JointVelocityCap { joint, source }
            })?;
        let max_joint_acceleration_rad_s2 =
            joint_caps(params.max_joint_acceleration_rad_s2, |joint, source| {
                ConfigError::JointAccelerationCap { joint, source }
            })?;
        let max_stream_ee_velocity = PositiveFinite::parse(params.max_stream_ee_velocity_m_s)
            .map_err(ConfigError::EeVelocity)?;
        let start_tolerance = PositiveFinite::parse(params.start_tolerance_rad)
            .map_err(ConfigError::StartTolerance)?;
        let cache_window = duration_parameter("cache_window_s", params.cache_window_s)?;
        let lookup_timeout = wait_parameter("lookup_timeout_s", params.lookup_timeout_s)?;
        let stop_answer_timeout =
            duration_parameter("stop_answer_timeout_s", params.stop_answer_timeout_s)?;
        // The cutoff must sit below the control loop's Nyquist frequency, or
        // the low-pass does not attenuate (and above it is meaningless). A
        // hard bound at Nyquist; the node default sits well under it.
        let nyquist_hz = params.control_rate_hz as f64 / 2.0;
        if !(params.velocity_filter_cutoff_hz.is_finite()
            && params.velocity_filter_cutoff_hz > 0.0
            && params.velocity_filter_cutoff_hz < nyquist_hz)
        {
            return Err(ConfigError::FilterCutoff {
                cutoff_hz: params.velocity_filter_cutoff_hz,
                nyquist_hz,
            });
        }
        let governor = governor::Settings::parse(
            params.d_stop_m,
            params.d_safe_m,
            max_joint_velocity_rad_s
                .iter()
                .copied()
                .fold(0.0_f64, f64::max),
            max_stream_ee_velocity,
            params.max_gripper_rate_frac_s,
            params.collision_governor_enabled,
        )
        .map_err(ConfigError::GovernorSettings)?;
        Ok(Self {
            cycle_period,
            stale_limit,
            follower_state_rate_hz: params.follower_state_rate_hz,
            max_joint_velocity_rad_s,
            max_joint_acceleration_rad_s2,
            max_stream_ee_velocity,
            start_tolerance,
            stop_answer_timeout,
            velocity_filter_cutoff_hz: params.velocity_filter_cutoff_hz,
            upstream_mode: params.upstream_mode.parse::<UpstreamMode>()?,
            governor,
            cache_window,
            lookup_timeout,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::arm_params as params;

    /// The refusal of `params` as an operator reads it: the whole Display
    /// chain.
    fn refusal(params: &ArmParams) -> String {
        let refused = ArmLaunch::parse(params).expect_err("a value the arms cannot run on");
        let mut chain = vec![refused.to_string()];
        let mut cause = std::error::Error::source(&refused);
        while let Some(error) = cause {
            chain.push(error.to_string());
            cause = error.source();
        }
        chain.join(": ")
    }

    #[test]
    fn a_launch_parses_into_the_period_the_window_and_the_mode() {
        let launch = ArmLaunch::parse(&params()).expect("the test launch");
        assert_eq!(launch.cycle_period, Duration::from_millis(20));
        assert_eq!(launch.stale_limit, Duration::from_millis(80));
        assert_eq!(launch.upstream_mode, UpstreamMode::Joints);
        assert_eq!(launch.stop_answer_timeout, Duration::from_secs(5));
    }

    /// A change of the test launch that spoils one value.
    type Spoil = fn(&mut ArmParams);

    // Each value the arms cannot run on is refused naming its parameter.
    #[test]
    fn a_value_the_arms_cannot_run_on_is_refused_naming_its_parameter() {
        let cases: [(&str, Spoil); 10] = [
            ("control_rate_hz", |p| p.control_rate_hz = 0),
            ("follower_state_rate_hz", |p| p.follower_state_rate_hz = 0),
            ("max_joint_velocity_rad_s_4", |p| {
                p.max_joint_velocity_rad_s[3] = f64::NAN
            }),
            ("max_joint_acceleration_rad_s2_2", |p| {
                p.max_joint_acceleration_rad_s2[1] = 0.0
            }),
            ("max_stream_ee_velocity_m_s", |p| {
                p.max_stream_ee_velocity_m_s = f64::INFINITY
            }),
            ("start_tolerance_rad", |p| p.start_tolerance_rad = 0.0),
            ("stop_answer_timeout_s", |p| p.stop_answer_timeout_s = 0.0),
            ("velocity_filter_cutoff_hz", |p| {
                p.velocity_filter_cutoff_hz = 25.0
            }),
            ("d_stop_m", |p| p.d_stop_m = 0.05),
            ("telepathy", |p| p.upstream_mode = "telepathy".to_string()),
        ];
        for (named, spoil) in cases {
            let mut spoiled = params();
            spoil(&mut spoiled);
            let text = refusal(&spoiled);
            assert!(text.contains(named), "{named}: {text}");
        }
    }

    /// A stand-in of a node's generated parameters: the fields arm_params!
    /// reads.
    struct Parameters {
        control_rate_hz: u32,
        follower_state_rate_hz: u32,
        max_joint_velocity_rad_s_1: f64,
        max_joint_velocity_rad_s_2: f64,
        max_joint_velocity_rad_s_3: f64,
        max_joint_velocity_rad_s_4: f64,
        max_joint_velocity_rad_s_5: f64,
        max_joint_velocity_rad_s_6: f64,
        max_joint_velocity_rad_s_7: f64,
        max_joint_acceleration_rad_s2_1: f64,
        max_joint_acceleration_rad_s2_2: f64,
        max_joint_acceleration_rad_s2_3: f64,
        max_joint_acceleration_rad_s2_4: f64,
        max_joint_acceleration_rad_s2_5: f64,
        max_joint_acceleration_rad_s2_6: f64,
        max_joint_acceleration_rad_s2_7: f64,
        max_stream_ee_velocity_m_s: f64,
        start_tolerance_rad: f64,
        stop_answer_timeout_s: f64,
        velocity_filter_cutoff_hz: f64,
        upstream_mode: String,
        d_stop_m: f64,
        d_safe_m: f64,
        max_gripper_rate_frac_s: f64,
        collision_governor_enabled: bool,
        cache_window_s: f64,
        lookup_timeout_s: f64,
    }

    // Each parameter, of a value no other parameter of its type holds, lands
    // in the field of its name, and each joint's caps in its place in joint
    // order.
    #[test]
    fn each_generated_parameter_lands_in_the_field_of_its_name() {
        let given = Parameters {
            control_rate_hz: 1,
            follower_state_rate_hz: 2,
            max_joint_velocity_rad_s_1: 3.0,
            max_joint_velocity_rad_s_2: 4.0,
            max_joint_velocity_rad_s_3: 5.0,
            max_joint_velocity_rad_s_4: 6.0,
            max_joint_velocity_rad_s_5: 7.0,
            max_joint_velocity_rad_s_6: 8.0,
            max_joint_velocity_rad_s_7: 9.0,
            max_joint_acceleration_rad_s2_1: 10.0,
            max_joint_acceleration_rad_s2_2: 11.0,
            max_joint_acceleration_rad_s2_3: 12.0,
            max_joint_acceleration_rad_s2_4: 13.0,
            max_joint_acceleration_rad_s2_5: 14.0,
            max_joint_acceleration_rad_s2_6: 15.0,
            max_joint_acceleration_rad_s2_7: 16.0,
            max_stream_ee_velocity_m_s: 17.0,
            start_tolerance_rad: 18.0,
            stop_answer_timeout_s: 19.0,
            velocity_filter_cutoff_hz: 20.0,
            upstream_mode: "pose".to_string(),
            d_stop_m: 21.0,
            d_safe_m: 22.0,
            max_gripper_rate_frac_s: 23.0,
            collision_governor_enabled: true,
            cache_window_s: 24.0,
            lookup_timeout_s: 25.0,
        };
        let ArmParams {
            control_rate_hz,
            follower_state_rate_hz,
            max_joint_velocity_rad_s,
            max_joint_acceleration_rad_s2,
            max_stream_ee_velocity_m_s,
            start_tolerance_rad,
            stop_answer_timeout_s,
            velocity_filter_cutoff_hz,
            upstream_mode,
            d_stop_m,
            d_safe_m,
            max_gripper_rate_frac_s,
            collision_governor_enabled,
            cache_window_s,
            lookup_timeout_s,
        } = crate::arm_params!(given);
        assert_eq!([control_rate_hz, follower_state_rate_hz], [1, 2]);
        assert_eq!(
            max_joint_velocity_rad_s,
            [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
        assert_eq!(
            max_joint_acceleration_rad_s2,
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
        );
        assert_eq!(
            [
                max_stream_ee_velocity_m_s,
                start_tolerance_rad,
                stop_answer_timeout_s,
                velocity_filter_cutoff_hz,
                d_stop_m,
                d_safe_m,
                max_gripper_rate_frac_s,
                cache_window_s,
                lookup_timeout_s,
            ],
            [17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0]
        );
        assert_eq!(upstream_mode, "pose");
        assert!(collision_governor_enabled);
    }
}
