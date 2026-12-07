//! What the node runs on: its parameters as the launcher gives them
//! ([`BaseParams`]), taken from its generated parameters by
//! [`base_params!`](crate::base_params), parsed once at setup
//! ([`BaseParameters`]), the limits of the base's motion along x and of its
//! turn, linear_limits and angular_limits as describe_base answers them and
//! base_state's limiter holds every velocity to, the axes as move_base plans
//! and steers along them, each way floored at the node's slowest turn rate
//! and drive speeds (`MoveAxes`), the rest velocity, and the odometry's
//! window; and, once the robot's initializer names the robot's model, the
//! model's base ([`BaseModel`]) with them ([`BaseConfig`]): the wheel
//! geometry and the odometry it starts from, the rest bounds the geometry
//! gives the rest velocity ([`RestBounds`]), and the outline; and from the
//! limits and the rest bounds, linear_limits and angular_limits as
//! describe_base answers them and drive_states carries them
//! ([`MotionLimits`]). A launch with a value the node cannot run on is
//! refused at setup, by parameter name.

use std::num::NonZeroUsize;
use std::time::{Duration, SystemTime};

use control_core::drive_link;
use control_core::footprint::Footprint;
use control_core::limiter::{AxisLimits, AxisLimitsParams, Limiter, LimiterError, LimiterParams};
use control_core::non_negative_finite::{NonNegativeFinite, NotNonNegativeFinite};
use control_core::odometry::{Odometry, WheelGeometry};
use control_core::positive_finite::{NotPositiveFinite, PositiveFinite};
use control_core::time::{SecondsParameterError, duration_parameter, seconds, wait_parameter};

use crate::model::{BaseModel, BundledBase, ModelError};
use crate::move_control::{
    AxisProfile, MoveAxes, NAV2_GOAL_YAW_TOLERANCE_RAD, Way, finer_than, leg_floor, shown_finest,
    shown_largest,
};
use crate::transforms::JointTransforms;

/// A parameter the node cannot run on.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("parameter {name}")]
    NotPositive {
        name: &'static str,
        #[source]
        source: NotPositiveFinite,
    },
    /// A floor of move_base's turn or drive, `example` the Nav2 default of
    /// the same floor.
    #[error(
        "parameter {name}: move_base's turns and drives command at least their floor until they reach their end, so give {name} above 0, such as {example}"
    )]
    FloorNotPositive {
        name: &'static str,
        example: &'static str,
        #[source]
        source: NotPositiveFinite,
    },
    #[error("parameter {axis}.{limit}")]
    NotNonNegative {
        axis: &'static str,
        limit: &'static str,
        #[source]
        source: NotNonNegativeFinite,
    },
    #[error("parameter {name}")]
    Axis {
        name: &'static str,
        #[source]
        source: LimiterError,
    },
    #[error(
        "parameter linear_limits: move_base drives the base ahead, so give linear_limits a max_velocity above 0"
    )]
    NoForward,
    #[error(
        "parameter angular_limits: move_base turns the base the shorter way, so give angular_limits a min_rate below 0 and a max_rate above 0"
    )]
    OneWayTurn,
    /// A way move_base moves the base whose fastest speed, `speed` (a
    /// magnitude), lies above 0 and within its axis's `deadband`.
    #[error(
        "parameter {}: move_base's legs that way command at most {speed} in magnitude, which base_state's limiter executes as 0 within the deadband of {deadband}, so give {}",
        .way.parameter(),
        .way.taken(*.deadband)
    )]
    DeadWay {
        way: WayLimit,
        speed: f64,
        deadband: f64,
    },
    #[error("parameter smoothing_frequency_hz")]
    Smoothing(#[source] LimiterError),
    /// The overshoot bound of a turn at its floor, `overshoot` as a refusal
    /// shows it (`shown_finest`), past Nav2's default goal yaw tolerance
    /// (`NAV2_GOAL_YAW_TOLERANCE_RAD`), and `largest`, the fastest floor
    /// whose bound lies within it (`AxisProfile::fastest_floor_within`), as
    /// a refusal shows it (`shown_largest`): a min_turn_rate_rad_s of at
    /// most that, above the deadband, is taken. Each other way it names to
    /// shorten the bound, a step at the floor and the limiter's stop from it,
    /// shortens it under its condition.
    #[error(
        "parameter min_turn_rate_rad_s: a move_base turn at its floor comes to rest up to {overshoot} rad past its end at smoothing_frequency_hz, angular_limits and min_turn_rate_rad_s, past {most} rad, Nav2's default goal yaw tolerance, within which the base must come to rest, so give a min_turn_rate_rad_s of at most {largest}, or a smaller angular_limits deadband while min_turn_rate_rad_s lies below it, a higher smoothing_frequency_hz, or a larger angular_limits max_deceleration while the floor lies above one step of it",
        most = NAV2_GOAL_YAW_TOLERANCE_RAD
    )]
    TurnOvershootPastNav2GoalYaw { overshoot: f64, largest: f64 },
    /// `finest` and `least`, twice it, as a refusal shows them
    /// (`shown_finest`, `MoveAxes::least_aim`).
    #[error(
        "parameter rotate_to_heading_min_angle_rad: move_base's drive turns toward its target again past this bearing, and its turn toward the target comes to rest within {finest} rad of it at smoothing_frequency_hz, angular_limits and min_turn_rate_rad_s, so give rotate_to_heading_min_angle_rad of at least twice that, {least}, so the drive holds its bearing, got {angle}"
    )]
    AimBelowFinestYaw { angle: f64, finest: f64, least: f64 },
    #[error("parameter velocity_rolling_window_size must be at least 1")]
    EmptyWindow,
    #[error(transparent)]
    Seconds(#[from] SecondsParameterError),
}

/// A way move_base moves the base, by the limit of its fastest speed.
#[derive(Clone, Copy, Debug)]
pub enum WayLimit {
    /// Ahead: linear_limits' max_velocity.
    Ahead,
    /// Backward: linear_limits' min_velocity.
    Backward,
    /// Counterclockwise: angular_limits' max_rate.
    Counterclockwise,
    /// Clockwise: angular_limits' min_rate.
    Clockwise,
}

impl WayLimit {
    const ALL: [Self; 4] = [
        Self::Ahead,
        Self::Backward,
        Self::Counterclockwise,
        Self::Clockwise,
    ];

    /// The way's fastest speed (a magnitude) on `axes`, and its axis's
    /// deadband.
    fn speed_and_deadband(self, axes: &BaseAxes) -> (f64, f64) {
        let BaseAxes { linear, angular } = *axes;
        match self {
            Self::Ahead => (linear.max_velocity, linear.deadband),
            Self::Backward => (-linear.min_velocity, linear.deadband),
            Self::Counterclockwise => (angular.max_velocity, angular.deadband),
            Self::Clockwise => (-angular.min_velocity, angular.deadband),
        }
    }

    /// The parameter that sets the way's fastest speed.
    fn parameter(self) -> &'static str {
        match self {
            Self::Ahead => "linear_limits.max_velocity",
            Self::Backward => "linear_limits.min_velocity",
            Self::Counterclockwise => "angular_limits.max_rate",
            Self::Clockwise => "angular_limits.min_rate",
        }
    }

    /// What the node takes for the way's limit on an axis whose deadband is
    /// `deadband`.
    fn taken(self, deadband: f64) -> String {
        match self {
            Self::Ahead => format!("a max_velocity above {deadband}"),
            Self::Backward => format!(
                "a min_velocity below -{deadband}, or 0 for a base that does not drive backward"
            ),
            Self::Counterclockwise => format!("a max_rate above {deadband}"),
            Self::Clockwise => format!("a min_rate below -{deadband}"),
        }
    }
}

/// The limits of one axis of the base's motion, as describe_base answers them
/// (m/s and m/s^2 along x or y, rad/s and rad/s^2 for the turn): its range, its
/// acceleration, deceleration and deadband.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisSpec {
    pub min_velocity: f64,
    pub max_velocity: f64,
    pub max_acceleration: f64,
    pub max_deceleration: f64,
    pub deadband: f64,
}

impl AxisSpec {
    /// The axis a differential base does not move along, y: its range,
    /// acceleration, deceleration and deadband are 0.
    const STILL: AxisSpec = AxisSpec {
        min_velocity: 0.0,
        max_velocity: 0.0,
        max_acceleration: 0.0,
        max_deceleration: 0.0,
        deadband: 0.0,
    };

    /// The axis `name` as base_state's limiter takes it: control_core's
    /// limiter checks the range, the acceleration, the deceleration and the
    /// deadband.
    fn limits(&self, name: &'static str) -> Result<AxisLimits, ConfigError> {
        let non_negative = |limit, value| {
            NonNegativeFinite::parse(value).map_err(|source| ConfigError::NotNonNegative {
                axis: name,
                limit,
                source,
            })
        };
        AxisLimits::parse(AxisLimitsParams {
            min_velocity: self.min_velocity,
            max_velocity: self.max_velocity,
            max_acceleration: non_negative("max_acceleration", self.max_acceleration)?,
            max_deceleration: non_negative("max_deceleration", self.max_deceleration)?,
            deadband: non_negative("deadband", self.deadband)?,
        })
        .map_err(|source| ConfigError::Axis { name, source })
    }

    /// The fastest the axis moves each way, with its acceleration and
    /// deceleration, and the floor of each way from the node's slowest speed
    /// toward the axis's positive direction, `slowest_positive`, and toward
    /// its negative one, `slowest_negative`, and from the deadband: the
    /// profile move_base plans and steers a leg along it with.
    pub fn profile(&self, slowest_positive: f64, slowest_negative: f64) -> AxisProfile {
        let way = |speed: f64, slowest: f64| Way {
            speed,
            floor: leg_floor(slowest, self.deadband, speed),
        };
        AxisProfile {
            positive: way(self.max_velocity, slowest_positive),
            negative: way(-self.min_velocity, slowest_negative),
            acceleration: self.max_acceleration,
            deceleration: self.max_deceleration,
        }
    }
}

/// The slowest turn rate (rad/s) and drive speeds (m/s) move_base commands,
/// each a magnitude: the node's min_turn_rate_rad_s, min_forward_speed_m_s
/// and min_backward_speed_m_s.
#[derive(Debug)]
pub(crate) struct SlowestSpeeds {
    pub turn_rate: f64,
    pub forward: f64,
    pub backward: f64,
}

/// The axes a differential base moves along: ahead along x (`linear`) and
/// its turn about +z (`angular`). It stands still along y, every limit 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaseAxes {
    pub linear: AxisSpec,
    pub angular: AxisSpec,
}

impl BaseAxes {
    /// base_state's limiter of the base, stepping at `frequency_hz`: each
    /// axis within its limits, and to rest once the leader sends nothing for
    /// [`drive_link::WINDOW_NS`].
    pub(crate) fn limiter_settings(
        &self,
        frequency_hz: f64,
    ) -> Result<LimiterSettings, ConfigError> {
        let smoothing_frequency_hz =
            PositiveFinite::parse(frequency_hz).map_err(|source| ConfigError::NotPositive {
                name: "smoothing_frequency_hz",
                source,
            })?;
        let velocity_timeout_s = NonNegativeFinite::parse(seconds(drive_link::WINDOW_NS))
            .expect("drive_link's stream gap is a finite time of at least 0");
        LimiterSettings::parse(LimiterParams {
            linear_x: self.linear.limits("linear_limits")?,
            linear_y: AxisLimits::STILL,
            angular_z: self.angular.limits("angular_limits")?,
            smoothing_frequency_hz,
            velocity_timeout_s,
        })
        .map_err(ConfigError::Smoothing)
    }

    /// The axes as move_base plans and steers along them under base_state's
    /// limiter stepping every `dt` (s), each way floored at `slowest`.
    pub(crate) fn move_axes(&self, slowest: SlowestSpeeds, dt: f64) -> MoveAxes {
        MoveAxes::new(
            self.linear.profile(slowest.forward, slowest.backward),
            self.angular.profile(slowest.turn_rate, slowest.turn_rate),
            dt,
        )
    }
}

/// base_state's rest bounds of the base, as describe_base answers them: the
/// largest magnitude of the measured velocity along x (m/s) and of the
/// measured turn rate (rad/s) at which the base counts as at rest; along y,
/// which a differential base does not move along, 0.
#[derive(Debug)]
pub struct RestBounds {
    velocity: f64,
    rate: f64,
}

impl RestBounds {
    /// The rest bounds of a differential base on `wheels` whose wheels each
    /// measure at most `rest_velocity` (m/s) along the floor while the base
    /// stands. The odometry reads the velocity along x as the mean of the two
    /// wheel speeds and the turn rate from their difference, so a reading
    /// that keeps each wheel within ±`rest_velocity` gives a velocity within
    /// `rest_velocity` and a turn rate within the one of the two wheels at
    /// `rest_velocity` in opposite directions
    /// ([`WheelGeometry::turn_rate_at_opposite_wheel_speeds`]).
    fn of_wheels(rest_velocity: f64, wheels: &WheelGeometry) -> Self {
        Self {
            velocity: rest_velocity,
            rate: wheels.turn_rate_at_opposite_wheel_speeds(rest_velocity),
        }
    }

    /// The rest bound of each axis of base_states' velocity: x, y and the turn.
    pub fn bounds(&self) -> [f64; 3] {
        [self.velocity, 0.0, self.rate]
    }
}

/// The limits of the base's motion as describe_base answers them and
/// drive_states carries them: linear_limits and angular_limits.
pub struct MotionLimits {
    pub linear: LinearLimits,
    pub angular: AngularLimits,
}

/// linear_limits: each limit an x, y pair (m/s, m/s^2).
pub struct LinearLimits {
    pub min_velocity: [f64; 2],
    pub max_velocity: [f64; 2],
    pub max_acceleration: [f64; 2],
    pub max_deceleration: [f64; 2],
    pub deadband: [f64; 2],
    pub rest_velocity: [f64; 2],
}

/// angular_limits: the limits of the turn about +z (rad/s, rad/s^2).
pub struct AngularLimits {
    pub min_rate: f64,
    pub max_rate: f64,
    pub max_acceleration: f64,
    pub max_deceleration: f64,
    pub deadband: f64,
    pub rest_rate: f64,
}

/// `$limits`, a [`MotionLimits`](crate::config::MotionLimits), as the pair of the items
/// `$linear` and `$angular`, field for field: describe_base's response and drive_states'
/// message each generate items of their own.
#[doc(hidden)]
#[macro_export]
macro_rules! __motion_limits {
    ($limits:expr => $($linear:ident)::+, $($angular:ident)::+) => {{
        let $crate::config::MotionLimits { linear, angular } = $limits;
        (
            $($linear)::+ {
                min_velocity: linear.min_velocity,
                max_velocity: linear.max_velocity,
                max_acceleration: linear.max_acceleration,
                max_deceleration: linear.max_deceleration,
                deadband: linear.deadband,
                rest_velocity: linear.rest_velocity,
            },
            $($angular)::+ {
                min_rate: angular.min_rate,
                max_rate: angular.max_rate,
                max_acceleration: angular.max_acceleration,
                max_deceleration: angular.max_deceleration,
                deadband: angular.deadband,
                rest_rate: angular.rest_rate,
            },
        )
    }};
}

/// base_state's limiter of the base as the node's parameters set it, which
/// control_core's [`Limiter::parse`] took at setup, and the period of its
/// steps on the node's clock (ns).
#[derive(Clone, Debug)]
pub struct LimiterSettings {
    params: LimiterParams,
    period_ns: i64,
}

impl LimiterSettings {
    fn parse(params: LimiterParams) -> Result<Self, LimiterError> {
        let period_ns = Limiter::parse(params.clone())?.period_ns();
        Ok(Self { params, period_ns })
    }

    /// A limiter of these settings at rest, before its first step.
    pub fn start(&self) -> Limiter {
        Limiter::parse(self.params.clone()).expect("settings the limiter took at setup parse again")
    }
}

/// The node's parameters as the launcher gives them, each a plain value:
/// linear_limits along x, without its rest_velocity, and angular_limits, its
/// min_rate and max_rate the range of the turn, as describe_base answers them.
#[derive(Debug)]
pub struct BaseParams {
    pub linear: AxisSpec,
    /// linear_limits' rest_velocity (m/s).
    pub rest_velocity: f64,
    pub angular: AxisSpec,
    pub smoothing_frequency_hz: f64,
    pub velocity_rolling_window_size: u32,
    pub rotate_to_heading_min_angle_rad: f64,
    pub min_turn_rate_rad_s: f64,
    pub min_forward_speed_m_s: f64,
    pub min_backward_speed_m_s: f64,
    pub stop_answer_timeout_s: f64,
    pub cache_window_s: f64,
    pub lookup_timeout_s: f64,
}

/// Declares the base's parameters ([`BaseParams`]) of a node's generated
/// parameters, field for field.
///
/// Input: none, as in `base_control_core::base_params!();`.
///
/// Emits `pub(crate) fn base_params(params: &peppygen::Parameters) ->
/// BaseParams`: linear_limits along x as `linear`, its rest_velocity apart,
/// angular_limits as `angular`, its min_rate and max_rate the range of the
/// turn, and each other field the parameter of the same name.
///
/// Needs: in peppygen's `Parameters`, `linear_limits` with `min_velocity`,
/// `max_velocity`, `max_acceleration`, `max_deceleration`, `deadband` and
/// `rest_velocity`; `angular_limits` with `min_rate`, `max_rate`,
/// `max_acceleration`, `max_deceleration` and `deadband`; and a field of each
/// other name, each of the type of the field it fills; the node's dependency
/// `peppygen` under that name, as the path `::peppygen` names it where the
/// macro expands.
#[macro_export]
macro_rules! base_params {
    () => {
        /// `params`, the node's generated parameters, as base_control_core
        /// parses them: linear_limits along x with its rest_velocity apart, and
        /// angular_limits, its min_rate and max_rate the range of the turn.
        pub(crate) fn base_params(params: &::peppygen::Parameters) -> $crate::config::BaseParams {
            let (linear, angular) = (&params.linear_limits, &params.angular_limits);
            $crate::config::BaseParams {
                linear: $crate::config::AxisSpec {
                    min_velocity: linear.min_velocity,
                    max_velocity: linear.max_velocity,
                    max_acceleration: linear.max_acceleration,
                    max_deceleration: linear.max_deceleration,
                    deadband: linear.deadband,
                },
                rest_velocity: linear.rest_velocity,
                angular: $crate::config::AxisSpec {
                    min_velocity: angular.min_rate,
                    max_velocity: angular.max_rate,
                    max_acceleration: angular.max_acceleration,
                    max_deceleration: angular.max_deceleration,
                    deadband: angular.deadband,
                },
                smoothing_frequency_hz: params.smoothing_frequency_hz,
                velocity_rolling_window_size: params.velocity_rolling_window_size,
                rotate_to_heading_min_angle_rad: params.rotate_to_heading_min_angle_rad,
                min_turn_rate_rad_s: params.min_turn_rate_rad_s,
                min_forward_speed_m_s: params.min_forward_speed_m_s,
                min_backward_speed_m_s: params.min_backward_speed_m_s,
                stop_answer_timeout_s: params.stop_answer_timeout_s,
                cache_window_s: params.cache_window_s,
                lookup_timeout_s: params.lookup_timeout_s,
            }
        }
    };
}

/// The node's parameters, parsed.
#[derive(Debug)]
pub struct BaseParameters {
    pub axes: BaseAxes,
    /// The axes as move_base plans and steers along them, each way floored at
    /// the node's slowest turn rate and drive speeds.
    pub move_axes: MoveAxes,
    /// linear_limits' rest_velocity (m/s): the largest speed each wheel
    /// measures along the floor while the base stands.
    rest_velocity: f64,
    pub limiter: LimiterSettings,
    /// One step of base_state's limiter on the node's clock (ns).
    pub step_ns: i64,
    odometry_window: NonZeroUsize,
    rotate_to_heading_min_angle_rad: f64,
    stop_answer_timeout: Duration,
    /// How long the robot's tree keeps each moving transform.
    pub cache_window: Duration,
    /// How long a placement waits for the robot's tree.
    pub lookup_timeout: Duration,
}

/// Everything the node runs on: its parameters and its model's base.
#[derive(Debug)]
pub struct BaseConfig {
    /// The bundled model the base is built from.
    pub model: &'static robot_description::Model,
    pub axes: BaseAxes,
    /// The axes as move_base plans and steers along them.
    pub move_axes: MoveAxes,
    /// base_state's rest bounds, the turn rate's from the wheel geometry
    /// (`RestBounds::of_wheels`).
    pub rest: RestBounds,
    pub wheels: WheelGeometry,
    /// The odometry at the origin of the odometry frame, its rolling window
    /// parsed: the odometry every odometry frame begins from.
    pub odometry: Odometry,
    pub limiter: LimiterSettings,
    /// The outline's corners, counterclockwise from the front right one.
    pub footprint: Footprint,
    /// The wheel joints, whose transforms the node publishes, each started
    /// when the node started.
    pub joint_transforms: JointTransforms,
    /// One step of base_state's limiter on the node's clock (ns).
    pub step_ns: i64,
    /// The fastest a wheel turns (rad/s) within the base's limits, the
    /// fastest forward speed and turn rate together
    /// ([`WheelGeometry::fastest_wheel_rate`]).
    pub fastest_wheel_rate: f64,
    /// The largest bearing (rad) at which move_base's drive goes on toward
    /// its target, whatever the yaw tolerance.
    pub rotate_to_heading_min_angle_rad: f64,
    /// How long robot_stop's stop waits for the control loop.
    pub stop_answer_timeout: Duration,
}

impl BaseConfig {
    /// How far (rad) a moving wheel's measured angle may lie from its last
    /// setpoint for its next setpoint to start from that setpoint: the
    /// wheel's travel over one limiter step at the fastest wheel rate.
    pub(crate) fn anchor_bound_rad(&self) -> f64 {
        self.fastest_wheel_rate * seconds(self.step_ns)
    }

    /// The farthest (rad) a wheel turns between two measurements `dt_s`
    /// (s) apart: at the fastest wheel rate over that time, and over what it
    /// lags its setpoint at most, the anchor bound and one limiter step of
    /// travel.
    pub(crate) fn wheel_reach_rad(&self, dt_s: f64) -> f64 {
        self.fastest_wheel_rate * dt_s + 2.0 * self.anchor_bound_rad()
    }

    /// The base's limits along x, along y, every limit 0, and of its turn,
    /// each with its rest bound ([`RestBounds::bounds`]).
    pub fn motion_limits(&self) -> MotionLimits {
        let (x, y, turn) = (self.axes.linear, AxisSpec::STILL, self.axes.angular);
        let [rest_x, rest_y, rest_rate] = self.rest.bounds();
        MotionLimits {
            linear: LinearLimits {
                min_velocity: [x.min_velocity, y.min_velocity],
                max_velocity: [x.max_velocity, y.max_velocity],
                max_acceleration: [x.max_acceleration, y.max_acceleration],
                max_deceleration: [x.max_deceleration, y.max_deceleration],
                deadband: [x.deadband, y.deadband],
                rest_velocity: [rest_x, rest_y],
            },
            angular: AngularLimits {
                min_rate: turn.min_velocity,
                max_rate: turn.max_velocity,
                max_acceleration: turn.max_acceleration,
                max_deceleration: turn.max_deceleration,
                deadband: turn.deadband,
                rest_rate,
            },
        }
    }
}

/// Declares a node's handler of base_state's `describe_base` service.
///
/// Input: the generated module of the service, as the node has `use`d it, and the base's part
/// name, which describe_base answers:
///
/// ```text
/// base_control_core::describe_base_handler! {
///     describe_base: describe_base,
///     name: BASE_NAME,
/// }
/// ```
///
/// Emits `pub(crate) async fn serve_describe_base(runner: Arc<NodeRunner>, config:
/// Arc<BaseConfig>)`, which serves describe_base until the node stops: the base's name, its
/// measured odometry, its limits ([`BaseConfig::motion_limits`]) and its outline in the robot
/// frame, which holds at every time, each in its field.
///
/// Needs: in the service's module, the generated `handle_requests`, `Response`,
/// `ResponseLinearLimits`, `ResponseAngularLimits`, `ResponseFootprint` and
/// `ResponseFootprintPointsItem`; peppygen's `NodeRunner`, whose `cancellation_token()` stops
/// the node; the node's dependency `peppygen` under that name, as the path `::peppygen` names
/// it where the macro expands.
#[macro_export]
macro_rules! describe_base_handler {
    (
        describe_base: $describe:ident,
        name: $name:expr $(,)?
    ) => {
        /// Serve describe_base until the node stops: the base's name, its measured odometry, its
        /// limits and its outline in the robot frame, which holds at every time.
        pub(crate) async fn serve_describe_base(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            config: ::std::sync::Arc<$crate::config::BaseConfig>,
        ) {
            let token = runner.cancellation_token().clone();
            $crate::__private::control_core::serving::serve(
                "describe_base",
                token.cancelled(),
                || {
                    $describe::handle_requests(&runner, |_request| {
                        let (linear_limits, angular_limits) = $crate::__motion_limits!(
                            config.motion_limits() =>
                                $describe::ResponseLinearLimits,
                                $describe::ResponseAngularLimits
                        );
                        Ok($describe::Response::new(
                            $name.to_string(),
                            "measured".to_string(),
                            linear_limits,
                            angular_limits,
                            $describe::ResponseFootprint {
                                frame: $crate::__private::control_core::robot_tree::MOBILE_ROBOT_FRAME
                                    .to_owned(),
                                timestamp: None,
                                points: config
                                    .footprint
                                    .points()
                                    .iter()
                                    .map(|&[x, y]| $describe::ResponseFootprintPointsItem {
                                        position: [x, y, 0.0],
                                    })
                                    .collect(),
                            },
                        ))
                    })
                },
            )
            .await;
        }
    };
}

fn positive(name: &'static str, value: f64) -> Result<f64, ConfigError> {
    PositiveFinite::parse(value)
        .map(PositiveFinite::get)
        .map_err(|source| ConfigError::NotPositive { name, source })
}

/// Nav2 1.5.2's default floors (nav2_bringup params/nav2_params.yaml): Spin's
/// min_rotational_vel (:455), BackUp's minimum_speed (:439) and
/// DriveOnHeading's (:444).
const NAV2_TURN_FLOOR: &str = "Spin's min_rotational_vel in Nav2's defaults, 0.4";
const NAV2_BACKUP_FLOOR: &str = "BackUp's minimum_speed in Nav2's defaults, 0.1";
const NAV2_DRIVE_FLOOR: &str = "DriveOnHeading's minimum_speed in Nav2's defaults, 0.1";

/// A floor of move_base's turn or drive, `name`, above 0, as the Nav2
/// default `example` is.
fn floor(name: &'static str, value: f64, example: &'static str) -> Result<f64, ConfigError> {
    PositiveFinite::parse(value)
        .map(PositiveFinite::get)
        .map_err(|source| ConfigError::FloorNotPositive {
            name,
            example,
            source,
        })
}

impl BaseParameters {
    pub fn parse(params: &BaseParams) -> Result<Self, ConfigError> {
        let axes = BaseAxes {
            linear: params.linear,
            angular: params.angular,
        };
        let rest_velocity = positive("linear_limits.rest_velocity", params.rest_velocity)?;
        // What move_base asks of the axes comes first, so an axis of range 0
        // to 0 is told what range to give before the limiter judges its other
        // limits.
        if axes.linear.max_velocity <= 0.0 {
            return Err(ConfigError::NoForward);
        }
        if axes.angular.min_velocity >= 0.0 || axes.angular.max_velocity <= 0.0 {
            return Err(ConfigError::OneWayTurn);
        }
        let limiter = axes.limiter_settings(params.smoothing_frequency_hz)?;
        let dead_way = WayLimit::ALL.into_iter().find_map(|way| {
            let (speed, deadband) = way.speed_and_deadband(&axes);
            (speed > 0.0 && speed <= deadband).then_some(ConfigError::DeadWay {
                way,
                speed,
                deadband,
            })
        });
        if let Some(refused) = dead_way {
            return Err(refused);
        }
        let step_ns = limiter.period_ns;
        let odometry_window = NonZeroUsize::new(params.velocity_rolling_window_size as usize)
            .ok_or(ConfigError::EmptyWindow)?;
        let slowest = SlowestSpeeds {
            turn_rate: floor(
                "min_turn_rate_rad_s",
                params.min_turn_rate_rad_s,
                NAV2_TURN_FLOOR,
            )?,
            forward: floor(
                "min_forward_speed_m_s",
                params.min_forward_speed_m_s,
                NAV2_DRIVE_FLOOR,
            )?,
            backward: floor(
                "min_backward_speed_m_s",
                params.min_backward_speed_m_s,
                NAV2_BACKUP_FLOOR,
            )?,
        };
        let dt = seconds(step_ns);
        let move_axes = axes.move_axes(slowest, dt);
        let finest_yaw = move_axes.finest.yaw;
        if finest_yaw.is_nan() || finest_yaw > NAV2_GOAL_YAW_TOLERANCE_RAD {
            let largest = move_axes
                .angular
                .fastest_floor_within(NAV2_GOAL_YAW_TOLERANCE_RAD, dt);
            return Err(ConfigError::TurnOvershootPastNav2GoalYaw {
                overshoot: shown_finest(finest_yaw),
                largest: shown_largest(largest),
            });
        }
        let rotate_to_heading_min_angle_rad = positive(
            "rotate_to_heading_min_angle_rad",
            params.rotate_to_heading_min_angle_rad,
        )?;
        let least_aim = move_axes.least_aim();
        if finer_than(rotate_to_heading_min_angle_rad, least_aim) {
            return Err(ConfigError::AimBelowFinestYaw {
                angle: rotate_to_heading_min_angle_rad,
                finest: shown_finest(finest_yaw),
                least: shown_finest(least_aim),
            });
        }
        let stop_answer_timeout =
            duration_parameter("stop_answer_timeout_s", params.stop_answer_timeout_s)?;
        let cache_window = duration_parameter("cache_window_s", params.cache_window_s)?;
        let lookup_timeout = wait_parameter("lookup_timeout_s", params.lookup_timeout_s)?;
        Ok(Self {
            axes,
            move_axes,
            rest_velocity,
            limiter,
            step_ns,
            odometry_window,
            rotate_to_heading_min_angle_rad,
            stop_answer_timeout,
            cache_window,
            lookup_timeout,
        })
    }

    /// The node's configuration for a robot of `model`, the node started at
    /// `started` on the wall clock: these parameters with the model's base
    /// ([`BaseModel::of`]).
    pub fn configure(&self, model: &str, started: SystemTime) -> Result<BaseConfig, ModelError> {
        let BundledBase {
            model: bundled,
            base,
        } = BaseModel::of(model)?;
        let odometry = Odometry::new(base.wheels, self.odometry_window);
        let fastest = |axis: AxisSpec| axis.max_velocity.max(-axis.min_velocity);
        let fastest_wheel_rate = base
            .wheels
            .fastest_wheel_rate(fastest(self.axes.linear), fastest(self.axes.angular));
        Ok(BaseConfig {
            model: bundled,
            axes: self.axes,
            move_axes: self.move_axes,
            rest: RestBounds::of_wheels(self.rest_velocity, &base.wheels),
            wheels: base.wheels,
            odometry,
            limiter: self.limiter.clone(),
            footprint: base.footprint,
            joint_transforms: JointTransforms::new(base.description, base.wheel_joints, started),
            step_ns: self.step_ns,
            fastest_wheel_rate,
            rotate_to_heading_min_angle_rad: self.rotate_to_heading_min_angle_rad,
            stop_answer_timeout: self.stop_answer_timeout,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use control_core::odometry::WheelGeometry;

    use crate::test_support::{
        ANGULAR_DEADBAND_RAD_S, LINEAR_DEADBAND_M_S, PLATFORM_AXES, PLATFORM_SLOWEST,
        REST_LINEAR_M_S, SMOOTHING_FREQUENCY_HZ, params as parameters, params_with,
    };

    /// What spoils one parameter of a base the node takes.
    type Spoil = fn(&mut BaseParams);

    /// Asserts that every spoil of `spoiled` is refused as `refused` says.
    fn assert_refused(spoiled: &[(&str, Spoil)], refused: fn(&ConfigError, &str) -> bool) {
        for (field, spoil) in spoiled {
            let mut params = parameters();
            spoil(&mut params);
            match BaseParameters::parse(&params) {
                Err(error) => assert!(refused(&error, field), "{field}: {error:?}"),
                Ok(_) => panic!("{field} is taken"),
            }
        }
    }

    // The parameters with the bundled base's model: the limiter's step, the
    // axes, the rest velocity, the wheels and the outline of the model.
    #[test]
    fn a_base_of_well_formed_parameters_is_configured_for_the_bundled_base() {
        let parameters = BaseParameters::parse(&parameters()).expect("the parameters are taken");
        let config = parameters
            .configure("botshare_base", SystemTime::UNIX_EPOCH)
            .expect("the bundled base");
        assert_eq!(config.step_ns, 50_000_000);
        assert_eq!(config.move_axes.linear.positive.speed, 0.5);
        assert_eq!(config.rest.velocity, REST_LINEAR_M_S);
        assert_eq!(
            config.wheels,
            WheelGeometry::parse(0.4, 0.1, 0.1).expect("a wheel geometry")
        );
        assert_eq!(config.footprint.points().len(), 4);
        let refused = parameters
            .configure("so101", SystemTime::UNIX_EPOCH)
            .expect_err("an arm");
        assert!(
            refused
                .to_string()
                .starts_with("model so101 is no differential base this node drives: "),
            "{refused}"
        );
    }

    // base_state's rest bound of the turn rate is the turn of the two wheels each
    // at the rest velocity, twice rest_velocity over the wheel separation: 0.1
    // rad/s for the bundled base's 0.4 m track at 0.02 m/s.
    #[test]
    fn the_rest_rate_is_the_turn_of_both_wheels_at_the_rest_velocity() {
        let mut params = parameters();
        params.rest_velocity = 0.02;
        let rest = BaseParameters::parse(&params)
            .expect("the parameters are taken")
            .configure("botshare_base", SystemTime::UNIX_EPOCH)
            .expect("the bundled base")
            .rest;
        assert_eq!(rest.velocity, 0.02);
        assert!((rest.rate - 0.1).abs() < 1e-15, "{rest:?}");
        assert_eq!(rest.bounds(), [0.02, 0.0, rest.rate]);
    }

    #[test]
    fn a_positive_number_not_above_zero_is_refused_by_name() {
        assert_refused(
            &[
                ("linear_limits.rest_velocity", |p| p.rest_velocity = 0.0),
                ("linear_limits.rest_velocity", |p| p.rest_velocity = -0.1),
                ("rotate_to_heading_min_angle_rad", |p| {
                    p.rotate_to_heading_min_angle_rad = 0.0
                }),
            ],
            |error, field| matches!(error, ConfigError::NotPositive { name, .. } if *name == field),
        );
    }

    // move_base's turns and drives command at least their floor until they reach
    // their end: a floor of 0 or below, or not finite, is refused by name, the
    // message giving Nav2's default of the same floor, BackUp's for the drive
    // backward.
    #[test]
    fn a_floor_not_above_zero_is_refused_by_name() {
        assert_refused(
            &[
                ("min_turn_rate_rad_s", |p| p.min_turn_rate_rad_s = 0.0),
                ("min_turn_rate_rad_s", |p| p.min_turn_rate_rad_s = f64::NAN),
                ("min_forward_speed_m_s", |p| p.min_forward_speed_m_s = 0.0),
                ("min_forward_speed_m_s", |p| {
                    p.min_forward_speed_m_s = f64::INFINITY
                }),
                ("min_backward_speed_m_s", |p| p.min_backward_speed_m_s = 0.0),
                ("min_backward_speed_m_s", |p| {
                    p.min_backward_speed_m_s = -0.1
                }),
            ],
            |error, field| matches!(error, ConfigError::FloorNotPositive { name, .. } if *name == field),
        );
        let refusal = |spoil: Spoil| {
            let mut params = parameters();
            spoil(&mut params);
            BaseParameters::parse(&params)
                .expect_err("a floor of 0")
                .to_string()
        };
        assert_eq!(
            refusal(|p| p.min_turn_rate_rad_s = 0.0),
            "parameter min_turn_rate_rad_s: move_base's turns and drives command at least their \
             floor until they reach their end, so give min_turn_rate_rad_s above 0, such as Spin's \
             min_rotational_vel in Nav2's defaults, 0.4"
        );
        assert!(
            refusal(|p| p.min_forward_speed_m_s = 0.0)
                .ends_with("such as DriveOnHeading's minimum_speed in Nav2's defaults, 0.1")
        );
        assert!(
            refusal(|p| p.min_backward_speed_m_s = 0.0)
                .ends_with("such as BackUp's minimum_speed in Nav2's defaults, 0.1")
        );
    }

    // Each floor is the node's slowest speed of its way, raised to just above the
    // deadband and held to the way's speed; the finest yaw tolerance is a step at
    // the floor and the stop from it: at the rig's 0.03 rad/s, below the 0.2
    // rad/s step of its deceleration, 1.5 mrad.
    #[test]
    fn the_move_axes_are_floored_at_the_slowest_speeds() {
        let mut params = parameters();
        params.min_backward_speed_m_s = 0.8;
        let axes = BaseParameters::parse(&params)
            .expect("the parameters are taken")
            .move_axes;
        assert_eq!(
            (axes.linear.positive.floor, axes.linear.negative.floor),
            (0.02, 0.5)
        );
        assert_eq!(
            (axes.angular.positive.floor, axes.angular.negative.floor),
            (0.03, 0.03)
        );
        assert!((axes.finest.yaw - 0.0015).abs() < 1e-15, "{axes:?}");
    }

    // move_base's drive turns toward its target again past
    // rotate_to_heading_min_angle_rad, and its turn toward the target comes to
    // rest within the finest yaw tolerance of it, so an angle below twice the
    // finest yaw is refused, naming both: at the rig's 0.03 rad/s, 1.5 mrad and 3
    // mrad. At a floor of 0.4 rad/s the rig's turn steps 0.02 rad and stops from
    // it in a step at 0.2 rad/s, 0.01 rad, whose sums land the finest a few units
    // in the last place above 0.03 rad: 0.06 rad is taken, and an angle past the
    // slack below it is refused, naming it. At botshare_openarm_sim's limits and floors,
    // a finest yaw of 0.0375 rad, the launcher's 0.785 rad and 0.075 rad are
    // taken, and an angle past the slack below 0.075 rad is refused.
    #[test]
    fn a_rotate_to_heading_angle_below_twice_the_finest_yaw_is_refused() {
        let refusal = |min_turn_rate: f64, angle: f64| {
            let mut params = parameters();
            params.min_turn_rate_rad_s = min_turn_rate;
            params.rotate_to_heading_min_angle_rad = angle;
            BaseParameters::parse(&params).map(|taken| taken.rotate_to_heading_min_angle_rad)
        };
        let refused = refusal(0.03, 0.001).expect_err("below twice the finest yaw");
        assert!(
            matches!(refused, ConfigError::AimBelowFinestYaw { angle, .. } if angle == 0.001),
            "{refused:?}"
        );
        let message = |finest: &str, least: &str, angle: &str| {
            format!(
                "parameter rotate_to_heading_min_angle_rad: move_base's drive turns toward its \
                 target again past this bearing, and its turn toward the target comes to rest within \
                 {finest} rad of it at smoothing_frequency_hz, angular_limits and \
                 min_turn_rate_rad_s, so give rotate_to_heading_min_angle_rad of at least twice \
                 that, {least}, so the drive holds its bearing, got {angle}"
            )
        };
        assert_eq!(refused.to_string(), message("0.0015", "0.003", "0.001"));
        assert_eq!(refusal(0.4, 0.06).expect("twice the finest yaw"), 0.06);
        assert_eq!(
            refusal(0.4, 0.059_999_999_9)
                .expect_err("past the slack")
                .to_string(),
            message("0.03", "0.06", "0.0599999999")
        );
        let platform = |angle: f64| {
            BaseParameters::parse(&BaseParams {
                rotate_to_heading_min_angle_rad: angle,
                ..params_with(&PLATFORM_AXES, PLATFORM_SLOWEST)
            })
            .map(|taken| taken.rotate_to_heading_min_angle_rad)
        };
        assert_eq!(platform(0.785).expect("the launcher's"), 0.785);
        assert_eq!(platform(0.075).expect("twice the finest yaw"), 0.075);
        assert_eq!(
            platform(0.074_999_999_9)
                .expect_err("past the slack")
                .to_string(),
            message("0.0375", "0.075", "0.0749999999")
        );
    }

    // A turn at its floor that comes to rest past its end by more than 0.25 rad,
    // Nav2's default goal yaw tolerance (nav2_controller/plugins/
    // simple_goal_checker.cpp:55), is refused. On a deceleration of two floors a
    // step the turn stops from its floor within the step, so it comes to rest a
    // step at the floor past its end: a floor whose step is 0.24999975 rad is
    // taken, its finest yaw that step, and one whose step is 0.25000025 rad is
    // refused.
    #[test]
    fn a_turn_overshoot_past_nav2s_goal_yaw_tolerance_is_refused() {
        let dt = 1.0 / SMOOTHING_FREQUENCY_HZ;
        let stepping = |step: f64| {
            let floor = step / dt;
            let mut params = parameters();
            params.min_turn_rate_rad_s = floor;
            params.angular.min_velocity = -2.0 * floor;
            params.angular.max_velocity = 2.0 * floor;
            params.angular.max_deceleration = 2.0 * floor / dt;
            params.rotate_to_heading_min_angle_rad = PI;
            BaseParameters::parse(&params).map(|taken| taken.move_axes.finest.yaw)
        };
        let taken = stepping(0.249_999_75).expect("just within 0.25 rad");
        assert!((taken - 0.249_999_75).abs() < 1e-15, "{taken}");
        let refused = stepping(0.250_000_25).expect_err("just past 0.25 rad");
        assert!(
            matches!(refused, ConfigError::TurnOvershootPastNav2GoalYaw { .. }),
            "{refused:?}"
        );
    }

    // The refusal of a turn floor past Nav2's default goal yaw tolerance gives
    // the fastest floor whose overshoot bound lies within it, to type in its
    // place, and names each other way to shorten the bound. On the rig's turn,
    // slowed by 0.2 rad/s a step, a floor of 1.5 rad/s steps 0.075 rad and stops
    // in 0.245 rad, 0.32 rad. The fastest floor within 0.25 rad, 1.3142857 rad/s,
    // shows as 1.31428571, which is taken.
    #[test]
    fn a_turn_floor_past_nav2s_goal_yaw_tolerance_is_refused_naming_the_fastest_taken() {
        let turning_at = |min_turn_rate: f64| {
            let mut params = parameters();
            params.min_turn_rate_rad_s = min_turn_rate;
            BaseParameters::parse(&params)
        };
        assert_eq!(
            turning_at(1.5).expect_err("past 0.25 rad").to_string(),
            "parameter min_turn_rate_rad_s: a move_base turn at its floor comes to rest up to 0.32 \
             rad past its end at smoothing_frequency_hz, angular_limits and min_turn_rate_rad_s, past \
             0.25 rad, Nav2's default goal yaw tolerance, within which the base must come to rest, so \
             give a min_turn_rate_rad_s of at most 1.31428571, or a smaller angular_limits deadband \
             while min_turn_rate_rad_s lies below it, a higher smoothing_frequency_hz, or a larger \
             angular_limits max_deceleration while the floor lies above one step of it"
        );
        assert!(turning_at(1.314_285_71).is_ok());
    }

    // A leg along a way whose fastest speed lies above 0 and within its axis's
    // deadband commands at most that speed, which base_state's limiter executes
    // as 0: each such way is refused by the parameter that sets its speed, a
    // speed of the deadband itself among them, and the message says what to
    // give.
    #[test]
    fn a_way_whose_speed_lies_within_its_deadband_is_refused_by_name() {
        assert_refused(
            &[
                ("linear_limits.max_velocity", |p| {
                    p.linear.max_velocity = 0.004
                }),
                ("linear_limits.max_velocity", |p| {
                    p.linear.max_velocity = LINEAR_DEADBAND_M_S
                }),
                ("linear_limits.min_velocity", |p| {
                    p.linear.min_velocity = -0.004
                }),
                ("angular_limits.max_rate", |p| {
                    p.angular.max_velocity = ANGULAR_DEADBAND_RAD_S
                }),
                ("angular_limits.min_rate", |p| {
                    p.angular.min_velocity = -0.005
                }),
            ],
            |error, field| matches!(error, ConfigError::DeadWay { way, .. } if way.parameter() == field),
        );
        let mut slow_back = parameters();
        slow_back.linear.min_velocity = -0.004;
        assert_eq!(
            BaseParameters::parse(&slow_back)
                .expect_err("a drive backward within the deadband")
                .to_string(),
            "parameter linear_limits.min_velocity: move_base's legs that way command at most 0.004 \
             in magnitude, which base_state's limiter executes as 0 within the deadband of 0.005, so \
             give a min_velocity below -0.005, or 0 for a base that does not drive backward"
        );
        let mut slow_clockwise = parameters();
        slow_clockwise.angular.min_velocity = -0.005;
        assert!(
            BaseParameters::parse(&slow_clockwise)
                .expect_err("a turn clockwise within the deadband")
                .to_string()
                .ends_with("so give a min_rate below -0.01"),
        );
    }

    // A stop timeout below 0, too small for a timer to hold, or past what one
    // holds is refused naming the parameter, then why.
    #[test]
    fn a_stop_answer_timeout_no_timer_holds_is_refused() {
        for seconds in [-1.0, 1e-10, 1e300] {
            let mut params = parameters();
            params.stop_answer_timeout_s = seconds;
            let refused = BaseParameters::parse(&params).expect_err("no timer holds it");
            assert_eq!(refused.to_string(), "parameter stop_answer_timeout_s");
            assert!(
                std::error::Error::source(&refused)
                    .is_some_and(|why| why.to_string().contains(&format!("{seconds:e}"))
                        || why.to_string().contains(&seconds.to_string())),
                "{refused:?}"
            );
        }
    }

    #[test]
    fn an_axis_that_describe_base_does_not_allow_is_refused_by_name() {
        assert_refused(
            &[
                ("linear_limits", |p| p.linear.min_velocity = 0.1),
                ("linear_limits", |p| p.linear.max_acceleration = 0.0),
                ("angular_limits", |p| p.angular.deadband = 1.5),
            ],
            |error, field| matches!(error, ConfigError::Axis { name, .. } if *name == field),
        );
        assert_refused(
            &[
                ("angular_limits.max_deceleration", |p| {
                    p.angular.max_deceleration = -1.0
                }),
                ("linear_limits.deadband", |p| p.linear.deadband = -0.01),
                ("angular_limits.max_acceleration", |p| {
                    p.angular.max_acceleration = f64::NAN
                }),
            ],
            |error, field| {
                matches!(error, ConfigError::NotNonNegative { axis, limit, .. }
                    if format!("{axis}.{limit}") == field)
            },
        );
    }

    // move_base drives a base ahead and turns it the shorter way: a base that
    // cannot drive ahead, or turns one way alone, is refused, a range of 0 to 0
    // with the rig's other limits among them, before the limiter judges those
    // limits; a base that cannot drive backward is taken, its profile's backward
    // speed 0.
    #[test]
    fn a_base_that_cannot_drive_ahead_or_turn_both_ways_is_refused() {
        assert_refused(
            &[
                ("linear_limits", |p| {
                    p.linear.min_velocity = -0.5;
                    p.linear.max_velocity = 0.0;
                }),
                ("linear_limits", |p| {
                    p.linear.min_velocity = 0.0;
                    p.linear.max_velocity = 0.0;
                }),
            ],
            |error, _| matches!(error, ConfigError::NoForward),
        );
        assert_refused(
            &[
                ("angular_limits", |p| p.angular.min_velocity = 0.0),
                ("angular_limits", |p| {
                    p.angular.min_velocity = -1.5;
                    p.angular.max_velocity = 0.0;
                }),
                ("angular_limits", |p| {
                    p.angular.min_velocity = 0.0;
                    p.angular.max_velocity = 0.0;
                }),
            ],
            |error, _| matches!(error, ConfigError::OneWayTurn),
        );
        let mut ahead_only = parameters();
        ahead_only.linear.min_velocity = 0.0;
        let taken = BaseParameters::parse(&ahead_only).expect("a base that drives ahead alone");
        let profile = taken.move_axes.linear;
        assert_eq!((profile.positive.speed, profile.negative.speed), (0.5, 0.0));
    }

    // The limiter steps at a whole number of hertz from 20 to 1000 whose period
    // is a whole number of milliseconds; the step is that period.
    #[test]
    fn a_limiter_frequency_without_a_period_of_whole_milliseconds_is_refused() {
        assert_refused(
            &[
                ("smoothing_frequency_hz", |p| {
                    p.smoothing_frequency_hz = 19.9
                }),
                ("smoothing_frequency_hz", |p| {
                    p.smoothing_frequency_hz = 30.0
                }),
                ("smoothing_frequency_hz", |p| {
                    p.smoothing_frequency_hz = 1_000.1
                }),
            ],
            |error, _| {
                matches!(
                    error,
                    ConfigError::Smoothing(LimiterError::Frequency(hz))
                        if [19.9, 30.0, 1_000.1].contains(hz)
                )
            },
        );
        assert_refused(
            &[("smoothing_frequency_hz", |p| p.smoothing_frequency_hz = 0.0)],
            |error, field| matches!(error, ConfigError::NotPositive { name, .. } if *name == field),
        );
        for (frequency_hz, step_ns) in [(20.0, 50_000_000), (1_000.0, 1_000_000)] {
            let mut params = parameters();
            params.smoothing_frequency_hz = frequency_hz;
            let taken = BaseParameters::parse(&params).expect("a frequency the limiter steps at");
            assert_eq!(taken.step_ns, step_ns, "{frequency_hz} Hz");
        }
    }

    #[test]
    fn an_empty_window_is_refused() {
        assert_refused(
            &[("velocity_rolling_window_size", |p| {
                p.velocity_rolling_window_size = 0
            })],
            |error, _| matches!(error, ConfigError::EmptyWindow),
        );
    }
}
