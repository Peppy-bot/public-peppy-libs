//! move_base on a differential base: the turn toward the target, the drive
//! to it and the turn to the target yaw, planned against describe_base's limits,
//! then steered each step on the base's odometry through base_state's
//! limiter.
//!
//! The plan times each leg as the fastest move from rest to rest under the
//! axis's speed, acceleration and deceleration limits. A longer requested
//! duration scales each leg's speed by the fastest duration over the
//! requested one, and the planned end lies at the requested duration.
//!
//! A turn commands Nav2 1.5.2's Spin rate (nav2_behaviors plugins/spin.cpp,
//! `Spin::onCycleUpdate`, lines 124-125): the speed from which the
//! deceleration stops it on its angle, at most the leg's speed, and at least
//! the node's `min_turn_rate_rad_s`, Spin's min_rotational_vel, within the
//! axis's speed the way it turns. The drive commands Nav2 1.5.2's
//! DriveOnHeading velocity (nav2_behaviors include/nav2_behaviors/plugins/
//! drive_on_heading.hpp, `DriveOnHeading::onCycleUpdate`, lines 142-164):
//! angular 0, the leg's speed reached from the limiter's velocity by at most
//! acceleration x dt and deceleration x dt a step, at most the speed from
//! which the deceleration stops the base on the distance that remains along
//! the heading, and at least the node's `min_forward_speed_m_s` ahead and
//! `min_backward_speed_m_s` backward, DriveOnHeading's and BackUp's
//! minimum_speed, within the axis's speed that way. The drive ramps from the
//! limiter's velocity, where DriveOnHeading ramps from its own last command,
//! `last_vel_` (drive_on_heading.hpp:142, :175). That speed is
//! [`AxisProfile::stopping_speed`], Spin's and DriveOnHeading's
//! sqrt(2 x deceleration x remaining) taken on the limiter's steps. Each
//! floor is at least just above the axis's deadband, below which base_state's
//! limiter executes the axis as 0 ([`leg_floor`]).
//!
//! A leg ends on its measured progress, as Spin and DriveOnHeading end. A
//! turn ends once less than [`TURN_END_RAD`] of it remains on the odometry,
//! a turn past its angle included (spin.cpp:118-122), and a drive once the
//! odometry has covered its distance along the heading, its target 0 or less
//! ahead along the way it drives (drive_on_heading.hpp:131-134). The leg then
//! commands 0 on its axis, as Spin and DriveOnHeading stop the robot
//! (spin.cpp:120, drive_on_heading.hpp:132), and base_state's limiter brings
//! the base to rest at the deceleration. A leg on its stopping speed stops on
//! its end, and a leg at its floor passes its end by at most the step it
//! measured past it and the limiter's stop from the floor
//! ([`AxisProfile::overshoot_bound`]). A leg that ends with the base outside
//! the tolerances starts again from where the base stands. move_base refuses
//! a tolerance finer than the overshoot bound of its axis, and a yaw
//! tolerance finer than [`TURN_END_RAD`] ([`MoveAxes`]).
//!
//! Each leg runs to its end, and a leg on the other axis starts once the
//! last has come to 0. The drive starts when its target lies ahead, and the
//! base turns toward the target otherwise. The drive holds its aim: once the
//! target's bearing leaves the yaw tolerance, held to at least twice the
//! finest yaw and at most the node's `rotate_to_heading_min_angle_rad`
//! ([`MoveAxes::aim`]), the base turns toward the target again and drives
//! on. A base that drives backward backs up to a target that lies behind it
//! past the drive's overshoot bound.

use std::f64::consts::PI;

use control_core::chase::rate_limited;
use control_core::limiter::AxisLimitsParams;
use control_core::planar_pose::PlanarPose;
use control_core::twist::PlanarTwist;
use frame_tree::arithmetic::normalize_angle;

use crate::rest::Stillness;

/// How far above its deadband a floored command stands, as a share of the
/// deadband: past the rounding of the limiter's sums, which can land a
/// command of exactly the deadband just below it. Each step's sum rounds by
/// at most half a unit in the last place of the axis's speed, 2^-53 of it,
/// and the error of a ramp grows by that at most each step, so this margin
/// covers 1e-6 x 2^53 (about 9e9) steps' roundings times the deadband over
/// the speed: for a deadband a thousandth of the speed, nine million steps,
/// two and a half hours of ramping at the limiter's fastest rate, 1 kHz.
const ABOVE_DEADBAND: f64 = 1e-6;

/// The slowest speed (a magnitude) a leg commands toward a way whose fastest
/// speed is `fastest`: `slowest`, the node's minimum that way, at least just
/// above the axis's `deadband` and at most `fastest`, as Spin clamps its rate
/// between min_rotational_vel and max_rotational_vel (spin.cpp:125).
pub(crate) fn leg_floor(slowest: f64, deadband: f64, fastest: f64) -> f64 {
    slowest.max(deadband * (1.0 + ABOVE_DEADBAND)).min(fastest)
}

/// One way an axis moves: the speed of a leg that way and its floor, the
/// slowest speed such a leg commands while it runs ([`leg_floor`]), each a
/// magnitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    pub speed: f64,
    pub floor: f64,
}

/// The limits of one axis of the base that move_base plans and steers
/// under: the way toward the axis's positive direction (ahead, or
/// counterclockwise) and the way toward its negative one, and its
/// acceleration and deceleration, each above 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisProfile {
    pub positive: Way,
    pub negative: Way,
    pub acceleration: f64,
    pub deceleration: f64,
}

impl AxisProfile {
    /// The profile of `axis` that move_base plans and steers a leg along: the
    /// fastest it moves each way, with its acceleration and deceleration, and
    /// the floor of each way from the node's slowest speed toward the axis's
    /// positive direction, `slowest_positive`, and toward its negative one,
    /// `slowest_negative`, and from the deadband.
    pub(crate) fn of(
        axis: &AxisLimitsParams,
        slowest_positive: f64,
        slowest_negative: f64,
    ) -> Self {
        let way = |speed: f64, slowest: f64| Way {
            speed,
            floor: leg_floor(slowest, axis.deadband, speed),
        };
        Self {
            positive: way(axis.max_velocity, slowest_positive),
            negative: way(-axis.min_velocity, slowest_negative),
            acceleration: axis.max_acceleration,
            deceleration: axis.max_deceleration,
        }
    }

    /// The way toward the axis's positive direction when `positive`, and
    /// toward its negative one otherwise.
    fn way(&self, positive: bool) -> Way {
        if positive {
            self.positive
        } else {
            self.negative
        }
    }

    /// This profile with each way's speed times `scale`, its floors kept.
    fn scaled(&self, scale: f64) -> Self {
        let scaled = |way: Way| Way {
            speed: way.speed * scale,
            ..way
        };
        Self {
            positive: scaled(self.positive),
            negative: scaled(self.negative),
            ..*self
        }
    }

    /// The duration (s) of the fastest move over `distance` from rest to
    /// rest, toward the axis's negative direction when negative: a ramp up,
    /// a cruise at that way's speed when the distance allows one, and a
    /// ramp down.
    fn travel_time(&self, distance: f64) -> f64 {
        let Self {
            acceleration,
            deceleration,
            ..
        } = *self;
        let speed = self.way(distance >= 0.0).speed;
        let distance = distance.abs();
        if distance == 0.0 {
            return 0.0;
        }
        let ramps = speed * speed / (2.0 * acceleration) + speed * speed / (2.0 * deceleration);
        if distance >= ramps {
            return speed / acceleration + speed / deceleration + (distance - ramps) / speed;
        }
        let peak =
            (2.0 * distance * acceleration * deceleration / (acceleration + deceleration)).sqrt();
        peak / acceleration + peak / deceleration
    }

    /// The distance the axis covers, signed as `speed`, while base_state's
    /// limiter brings `speed` to rest, slowing it by one step of the
    /// deceleration, `a` = deceleration x `dt`, at each step of `dt` (s): a
    /// step at each of the magnitudes |speed| - a, |speed| - 2a, ... above 0.
    /// The limiter executes a step below the axis's deadband as 0, so the
    /// base covers at most this.
    fn stopping_distance(&self, speed: f64, dt: f64) -> f64 {
        let step = self.deceleration * dt;
        let magnitude = speed.abs();
        let steps = ((magnitude / step).ceil() - 1.0).max(0.0);
        speed.signum() * dt * steps * (magnitude - step * (steps + 1.0) / 2.0)
    }

    /// How far past its end a leg along the axis comes to rest at most, over
    /// steps of `dt` (s): one step at its way's floor and base_state's
    /// limiter's stop from the floor, the longer of each way the axis moves.
    /// A leg commands its stopping speed, or its floor where that is faster,
    /// and the limiter follows that command down a step of the deceleration
    /// at a time: on its stopping speed a leg stops on its end, and at its
    /// floor it passes its end by at most the step it measured past it and
    /// the stop ([`AxisProfile::stopping_distance`]).
    fn overshoot_bound(&self, dt: f64) -> f64 {
        [self.positive, self.negative]
            .into_iter()
            .filter(|way| way.speed > 0.0)
            .map(|way| way.floor * dt + self.stopping_distance(way.floor, dt))
            .fold(0.0, f64::max)
    }

    /// The fastest floor (a magnitude) whose overshoot bound over steps of
    /// `dt` (s) is at most `bound` ([`AxisProfile::overshoot_bound`]): a step
    /// at a floor f and the limiter's stop from it cover the speeds f, f - a,
    /// ... above 0 a step each, the distance from which the stopping speed
    /// stops the axis ([`AxisProfile::stopping_speed`]).
    pub(crate) fn fastest_floor_within(&self, bound: f64, dt: f64) -> f64 {
        self.stopping_speed(bound, dt)
    }

    /// The speed (a magnitude) from which base_state's limiter, slowing the
    /// axis by one step of the deceleration, `a` = deceleration x `dt`, at
    /// each step of `dt` (s), covers exactly `remaining`: the first of the
    /// speeds f + n a, ..., f + a, f, with 0 < f <= a, that cover it a step
    /// each. On the next step what remains takes the speed one `a` lower, so
    /// the limiter follows it and the axis stops on the end: Spin's and
    /// DriveOnHeading's sqrt(2 x deceleration x remaining), taken on the
    /// limiter's steps.
    fn stopping_speed(&self, remaining: f64, dt: f64) -> f64 {
        let step = self.deceleration * dt;
        // What remains in steps of `a` covered over one `dt`: the speeds n a,
        // ..., a cover n (n + 1) / 2 of them.
        let steps = remaining / (step * dt);
        let triangle = |n: f64| n * (n + 1.0) / 2.0;
        let mut n = (((1.0 + 8.0 * steps).sqrt() - 1.0) / 2.0).floor();
        while n > 0.0 && triangle(n) >= steps {
            n -= 1.0;
        }
        while triangle(n + 1.0) < steps {
            n += 1.0;
        }
        let last = step * (steps - triangle(n)) / (n + 1.0);
        last + n * step
    }

    /// Spin's rate (rad/s), signed, of a turn going `turning` with
    /// `remaining` (rad) of it left, over a step of `dt` (s).
    fn turn_rate(&self, turning: Turning, remaining: f64, dt: f64) -> f64 {
        let way = self.way(turning == Turning::Counterclockwise);
        let rate = self.stopping_speed(remaining, dt).min(way.speed);
        turning.sign() * rate.max(way.floor)
    }

    /// DriveOnHeading's velocity (m/s), signed, toward a target `ahead` (m)
    /// along the heading, behind the base when negative, base_state's
    /// limiter at `speed` (m/s), over a step of `dt` (s).
    fn drive_velocity(&self, ahead: f64, speed: f64, dt: f64) -> f64 {
        let forward = ahead >= 0.0;
        let way = self.way(forward);
        let direction = drive_direction(ahead);
        let (lowest, highest) = if forward {
            (
                speed - self.deceleration * dt,
                speed + self.acceleration * dt,
            )
        } else {
            (
                speed - self.acceleration * dt,
                speed + self.deceleration * dt,
            )
        };
        let ramped = (direction * way.speed).clamp(lowest, highest);
        let to_stop = self.stopping_speed(ahead.abs(), dt);
        let capped = if to_stop < ramped.abs() {
            direction * to_stop
        } else {
            ramped
        };
        if capped.abs() < way.floor {
            direction * way.floor
        } else {
            capped
        }
    }
}

/// The direction a drive toward a target `ahead` (m) along the heading goes:
/// 1 ahead, -1 back toward a target behind the base.
fn drive_direction(ahead: f64) -> f64 {
    if ahead >= 0.0 { 1.0 } else { -1.0 }
}

/// What remains of a turn (rad) below which it ends: Spin's
/// (spin.cpp:118-122). A move's yaw tolerance is at least this, exactly
/// ([`MoveAxes::finer_yaw`]), so a heading outside it leaves its turn more
/// than this.
const TURN_END_RAD: f64 = 1e-6;

/// How far below the finest a value lies, as a share of the finest, and is
/// still taken: past the rounding of the sums that give the finest, which
/// lands botshare_openarm_sim's 5 mm at 0.005000000000000001.
const FINEST_SLACK: f64 = 1e-9;
/// The significant digits a refusal shows the finest with.
const SHOWN_DIGITS: i32 = 9;
/// Nav2 1.5.2's default goal yaw tolerance (rad), the most the finest yaw
/// of a base the node takes reaches ([`MoveAxes`]): SimpleGoalChecker's
/// yaw_goal_tolerance (nav2_controller/plugins/simple_goal_checker.cpp:55,
/// :91; nav2_bringup/params/nav2_params.yaml:122). A turn at its floor that
/// passes its end by more than this can leave the heading outside Nav2's
/// default goal.
pub(crate) const NAV2_GOAL_YAW_TOLERANCE_RAD: f64 = 0.25;

/// Whether `value` is finer than `finest`: below it by more than
/// [`FINEST_SLACK`] of it.
pub(crate) fn finer_than(value: f64, finest: f64) -> bool {
    value < finest - finest * FINEST_SLACK
}

/// Whether `value` lies past `bound`: above it by more than [`FINEST_SLACK`]
/// of it, past the rounding of the sums that give the bound and of those
/// that land within it.
fn lies_past(value: f64, bound: f64) -> bool {
    value > bound + bound * FINEST_SLACK
}

/// `finest` as a refusal shows it: rounded up to [`SHOWN_DIGITS`]
/// significant digits from half [`FINEST_SLACK`] below it, a value no finer
/// than `finest` ([`finer_than`]), the other half of the slack covering the
/// rounding of the scaling ([`shown_rounded`]).
pub(crate) fn shown_finest(finest: f64) -> f64 {
    shown_rounded(finest, f64::ceil)
}

/// `largest` as a refusal shows it: rounded down to [`SHOWN_DIGITS`]
/// significant digits from half [`FINEST_SLACK`] below it, a value below
/// `largest` by more than the rounding of the sums that give it
/// ([`shown_rounded`]).
pub(crate) fn shown_largest(largest: f64) -> f64 {
    shown_rounded(largest, f64::floor)
}

/// `value` at [`SHOWN_DIGITS`] significant digits, `round` taking half
/// [`FINEST_SLACK`] below it to a whole number of the last digit's units. A
/// value of 0, or one whose scale or rounding is not finite, shows as
/// itself.
fn shown_rounded(value: f64, round: fn(f64) -> f64) -> f64 {
    if value == 0.0 {
        return value;
    }
    let from = value - value * FINEST_SLACK / 2.0;
    let scale = 10f64.powi(SHOWN_DIGITS - 1 - from.log10().floor() as i32);
    let shown = round(from * scale) / scale;
    if scale.is_finite() && shown.is_finite() {
        shown
    } else {
        value
    }
}

/// The axes move_base plans and steers along, and the finest tolerances a
/// move along them takes: the overshoot bound of each axis
/// ([`AxisProfile::overshoot_bound`]), the yaw's at least [`TURN_END_RAD`],
/// within which no turn runs.
///
/// Proved: each leg runs and moves the base until its measured end, since it
/// commands at least its floor, above its deadband. A leg that starts at
/// rest, or from the end of another leg, passes its end by at most its axis's
/// bound, a turn also ending less than [`TURN_END_RAD`] short of it. A leg
/// the limiter starts faster, as on a move admitted the moment a leader's
/// stream ends while the base still rolls, passes it farther, and the leg
/// after it starts from where the base stands. A base at rest outside its
/// tolerances always has a leg that runs. Within the position tolerance, a
/// heading outside the yaw tolerance leaves more than [`TURN_END_RAD`] of its
/// turn. Outside it, the drive runs toward
/// a target ahead within its aim, at least twice the finest yaw
/// ([`MoveAxes::aim`]); a target ahead past the aim lies at a bearing past
/// the finest yaw, and a target with no part ahead at a bearing of at least
/// π/2, and the turn toward it runs, or, on a base that drives backward, the
/// drive backs up to a target behind the base past the drive's overshoot
/// bound ([`DriveSteering`]). A turn toward the target ends with the target
/// within the finest yaw of the heading, so within half the aim and ahead of
/// the base: the drive starts, and it holds its bearing until it grows by at
/// least the finest yaw. A drive comes to rest within its overshoot bound
/// past its end, so no drive reverses after its own end, and the base turns
/// toward a target it passed abeam.
///
/// Measured: a turn toward the target and the drive close to about P /
/// cos(Y) of the target, P the finest position tolerance and Y the finest
/// yaw, since the drive goes straight at a bearing of up to Y. While Y is at
/// most 0.25 rad, the most the node takes ([`NAV2_GOAL_YAW_TOLERANCE_RAD`]),
/// P / cos(Y) is at most 1.032 P. The properties of the unit tests draw
/// limits, deadbands, floors and moves over the domain the node takes, up to
/// that yaw, and each move settles.
#[derive(Clone, Copy, Debug)]
pub struct MoveAxes {
    pub linear: AxisProfile,
    pub angular: AxisProfile,
    pub finest: Tolerances,
}

impl MoveAxes {
    /// The least aim of the drive (rad): twice the finest yaw. A turn toward
    /// the target comes to rest within the finest yaw of it, so the drive
    /// starts with at least the finest yaw of bearing to spare.
    pub(crate) fn least_aim(&self) -> f64 {
        2.0 * self.finest.yaw
    }

    /// The drive's aim (rad), the largest bearing at which it goes on toward
    /// its target: the yaw tolerance `yaw_tolerance`, at least
    /// [`MoveAxes::least_aim`] and at most `rotate_to_heading_min_angle`, as
    /// Nav2's regulated pure pursuit turns in place toward its path past its
    /// rotate_to_heading_min_angle.
    fn aim(&self, yaw_tolerance: f64, rotate_to_heading_min_angle: f64) -> f64 {
        yaw_tolerance
            .max(self.least_aim())
            .min(rotate_to_heading_min_angle)
    }

    /// How a move's drive holds its target with a yaw tolerance of
    /// `yaw_tolerance` (rad) and the node's `rotate_to_heading_min_angle`
    /// (rad): its aim ([`MoveAxes::aim`]), and its overshoot bound, the
    /// finest position tolerance.
    pub(crate) fn steering(
        &self,
        yaw_tolerance: f64,
        rotate_to_heading_min_angle: f64,
    ) -> DriveSteering {
        DriveSteering {
            aim: self.aim(yaw_tolerance, rotate_to_heading_min_angle),
            overshoot: self.finest.position,
        }
    }

    /// Whether a position tolerance of `position` (m) is finer than the
    /// finest ([`finer_than`]).
    pub(crate) fn finer_position(&self, position: f64) -> bool {
        finer_than(position, self.finest.position)
    }

    /// The finest position tolerance as a refusal shows it
    /// ([`shown_finest`]).
    pub(crate) fn shown_finest_position(&self) -> f64 {
        shown_finest(self.finest.position)
    }

    /// Whether a yaw tolerance of `yaw` (rad) is finer than the finest:
    /// below it by more than [`FINEST_SLACK`] of it, past the rounding of the
    /// overshoot bound ([`finer_than`]), or below [`TURN_END_RAD`] at all,
    /// within which no turn runs.
    pub(crate) fn finer_yaw(&self, yaw: f64) -> bool {
        finer_than(yaw, self.finest.yaw) || yaw < TURN_END_RAD
    }

    /// The finest yaw tolerance as a refusal shows it ([`shown_finest`]).
    pub(crate) fn shown_finest_yaw(&self) -> f64 {
        shown_finest(self.finest.yaw)
    }

    /// The axes `linear` and `angular` under base_state's limiter stepping
    /// every `dt` (s).
    pub fn new(linear: AxisProfile, angular: AxisProfile, dt: f64) -> Self {
        Self {
            linear,
            angular,
            finest: Tolerances {
                position: linear.overshoot_bound(dt),
                yaw: angular.overshoot_bound(dt).max(TURN_END_RAD),
            },
        }
    }
}

/// How a move's drive holds its target ([`MoveAxes::steering`]): its aim
/// (rad), the largest bearing at which it goes on toward the target, and its
/// overshoot bound (m), the most it comes to rest past its end, past which a
/// target behind the base is backed up to.
#[derive(Debug, PartialEq)]
pub struct DriveSteering {
    pub aim: f64,
    pub overshoot: f64,
}

/// How close a move has to come: the robot frame's origin within
/// `position` (m) of the target's, its heading within `yaw` (rad).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    pub position: f64,
    pub yaw: f64,
}

/// The planned motion of a move: the limits each leg runs under, the speed
/// of each scaled to the requested duration, and how long the motion takes
/// (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovePlan {
    pub linear: AxisProfile,
    pub angular: AxisProfile,
    pub duration_s: f64,
}

/// The legs of a move from the goal's frame's origin to `target`: the turn
/// toward it, the drive ahead to it and the turn to its yaw (rad, m, rad),
/// each turn the shorter way, clockwise when negative. A target within
/// `position_tolerance` of the origin is a turn in place.
fn legs(target: PlanarPose, position_tolerance: f64) -> [f64; 3] {
    let distance = target.x().hypot(target.y());
    if distance <= position_tolerance {
        return [0.0, 0.0, normalize_angle(target.yaw())];
    }
    let bearing = target.y().atan2(target.x());
    [bearing, distance, normalize_angle(target.yaw() - bearing)]
}

/// Plan the move to `target` under the base's linear and angular limits,
/// each leg at the speed of the way it goes, taking `requested_s` (s),
/// floored at the fastest the limits allow.
pub(crate) fn plan_move(
    target: PlanarPose,
    position_tolerance: f64,
    linear: AxisProfile,
    angular: AxisProfile,
    requested_s: f64,
) -> MovePlan {
    let [turn_toward, drive, turn_to_yaw] = legs(target, position_tolerance);
    let fastest = angular.travel_time(turn_toward)
        + linear.travel_time(drive)
        + angular.travel_time(turn_to_yaw);
    let duration_s = requested_s.max(fastest);
    let scale = if fastest > 0.0 {
        fastest / duration_s
    } else {
        1.0
    };
    MovePlan {
        linear: linear.scaled(scale),
        angular: angular.scaled(scale),
        duration_s,
    }
}

/// The way a turn goes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Turning {
    Counterclockwise,
    Clockwise,
}

impl Turning {
    /// The way that turns through `angle` (rad), counterclockwise when
    /// positive.
    fn through(angle: f64) -> Self {
        if angle >= 0.0 {
            Self::Counterclockwise
        } else {
            Self::Clockwise
        }
    }

    fn sign(self) -> f64 {
        match self {
            Self::Counterclockwise => 1.0,
            Self::Clockwise => -1.0,
        }
    }

    /// What remains (rad) of a turn going this way with `error` (rad) to
    /// turn through: negative once the turn passes its angle.
    fn remaining(self, error: f64) -> f64 {
        self.sign() * error
    }
}

/// The leg a move is on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Leg {
    TurnToward(Turning),
    Drive,
    TurnToYaw(Turning),
    /// Within both tolerances of the target: the move commands rest.
    Arrived,
}

/// Where the target stands from a pose of the robot frame.
#[derive(Debug)]
struct Offset {
    /// From the robot frame's origin to the target's (m).
    distance: f64,
    /// The angle from the heading to the target's origin (rad).
    bearing: f64,
    /// How far ahead along the heading the target's origin stands (m),
    /// behind when negative.
    ahead: f64,
    /// The shorter angle from the heading to the target yaw (rad).
    yaw: f64,
}

impl Offset {
    fn of(target: PlanarPose, pose: PlanarPose) -> Self {
        let (dx, dy) = (target.x() - pose.x(), target.y() - pose.y());
        let [ahead, _] = pose.apply_inverse([target.x(), target.y()]);
        Self {
            distance: pose.distance_to(target),
            bearing: normalize_angle(dy.atan2(dx) - pose.yaw()),
            ahead,
            yaw: pose.yaw_to(target),
        }
    }
}

/// The steering of one move, in the goal's frame.
#[derive(Debug)]
pub(crate) struct MoveController {
    target: PlanarPose,
    plan: MovePlan,
    tolerances: Tolerances,
    /// How the drive holds its target ([`MoveAxes::steering`]).
    steering: DriveSteering,
    /// The leg of the last command, none before the first.
    leg: Option<Leg>,
}

impl MoveController {
    pub fn new(
        target: PlanarPose,
        plan: MovePlan,
        tolerances: Tolerances,
        steering: DriveSteering,
    ) -> Self {
        Self {
            target,
            plan,
            tolerances,
            steering,
            leg: None,
        }
    }

    /// The distance (m) and the magnitude of the shorter angle (rad) from
    /// `pose` to the target.
    pub fn remaining(&self, pose: PlanarPose) -> (f64, f64) {
        (
            pose.distance_to(self.target),
            pose.yaw_to(self.target).abs(),
        )
    }

    /// Why the move has not completed by the end of its settle timeout, with
    /// the robot frame at `pose`, the base commanded `command`, measured at
    /// `measured` and standing as `stillness` says, and what to do: each
    /// tolerance the base stands past, with its value, then by how the base
    /// stands. A base that has not come to rest needs a longer
    /// settle_timeout_s, or looser tolerances where it stands past them; one
    /// held while move_base drives it, a clear way; one at the start or the
    /// end of a leg, a longer settle_timeout_s; and one at rest, looser
    /// tolerances. Each value to send is the least that takes
    /// where the base stands ([`shown_finest`]). A base at rest within both
    /// tolerances at the end of its settle has completed instead.
    pub fn unsettled(
        &self,
        pose: PlanarPose,
        command: PlanarTwist,
        measured: PlanarTwist,
        stillness: Stillness,
    ) -> String {
        let (distance, yaw) = self.remaining(pose);
        let missed: Vec<(&str, f64, f64)> = [
            (
                "settle_position_tolerance_m",
                self.tolerances.position,
                distance,
            ),
            ("settle_orientation_tolerance_rad", self.tolerances.yaw, yaw),
        ]
        .into_iter()
        .filter(|(_, tolerance, value)| value > tolerance)
        .collect();
        debug_assert!(
            stillness != Stillness::AtRest || !missed.is_empty(),
            "a move at rest within both tolerances at the end of its settle completes"
        );
        let bounds = if missed.is_empty() {
            "within both tolerances".to_string()
        } else {
            missed
                .iter()
                .map(|(name, tolerance, _)| format!("past {name} {tolerance:.3}"))
                .collect::<Vec<_>>()
                .join(" and ")
        };
        let looser = missed
            .iter()
            .map(|(name, _, value)| format!("a {name} of at least {}", shown_finest(*value)))
            .collect::<Vec<_>>()
            .join(" and ");
        let motion = match stillness {
            Stillness::Moving if missed.is_empty() => format!(
                "while the base has not come to rest, measuring {:.3} m/s along x and {:.3} \
                 rad/s: send a longer settle_timeout_s",
                measured.linear_x(),
                measured.angular_z()
            ),
            Stillness::Moving => format!(
                "while the base has not come to rest, measuring {:.3} m/s along x and {:.3} \
                 rad/s: send a longer settle_timeout_s, or {looser}",
                measured.linear_x(),
                measured.angular_z()
            ),
            Stillness::Held => format!(
                "and the base rests while move_base drives it at {:.3} m/s along x and {:.3} \
                 rad/s, so something holds it, such as an obstacle: clear its way and send the \
                 move again",
                command.linear_x(),
                command.angular_z()
            ),
            Stillness::BetweenLegs => format!(
                "and the base rests at the start or the end of a leg of move_base, its command \
                 {:.3} m/s along x and {:.3} rad/s: send a longer settle_timeout_s",
                command.linear_x(),
                command.angular_z()
            ),
            Stillness::AtRest => format!("with the base at rest: send {looser}"),
        };
        format!(
            "the base stands {distance:.3} m and {yaw:.3} rad from the target at the end of its \
             settle timeout, {bounds}, {motion}"
        )
    }

    /// Whether `pose` stands within both tolerances of the target.
    pub(crate) fn within_tolerances(&self, pose: PlanarPose) -> bool {
        let (distance, yaw) = self.remaining(pose);
        distance <= self.tolerances.position && yaw <= self.tolerances.yaw
    }

    /// Spin's rate (rad/s) of a turn going `turning` toward `angle` (rad)
    /// from the heading, over a step of `dt` (s): none once less than
    /// [`TURN_END_RAD`] of it remains, past its angle included, as Spin ends
    /// (spin.cpp:118-122).
    fn turn(&self, turning: Turning, angle: f64, dt: f64) -> Option<f64> {
        let remaining = turning.remaining(angle);
        (remaining >= TURN_END_RAD).then(|| self.plan.angular.turn_rate(turning, remaining, dt))
    }

    /// DriveOnHeading's velocity (m/s) toward a target `ahead` (m) along the
    /// heading, behind the base when negative, base_state's limiter at
    /// `speed` (m/s), over a step of `dt` (s): none once the drive has
    /// covered its distance, its target 0 or less ahead along the way it
    /// drives, as DriveOnHeading ends (drive_on_heading.hpp:131-134). The
    /// drive goes the way the limiter moves the base, and toward the target
    /// from rest.
    fn drive(&self, ahead: f64, speed: f64, dt: f64) -> Option<f64> {
        let direction = if speed == 0.0 {
            drive_direction(ahead)
        } else {
            speed.signum()
        };
        (direction * ahead > 0.0).then(|| self.plan.linear.drive_velocity(ahead, speed, dt))
    }

    /// The leg the base is on with the target at `offset`, base_state's
    /// limiter at `velocity`, over a step of `dt` (s), and the leg's command
    /// along its axis: m/s along x on the drive and rad/s about z on a turn,
    /// 0 on a leg that ended and on arrival. A drive runs to its end
    /// ([`MoveController::drive`]), the target ahead, while its bearing lies
    /// within the aim. A turn toward the target passes its end by at most the
    /// finest yaw, and the aim is at least twice that, so the drive starts
    /// on a bearing it holds ([`MoveAxes::aim`]). Within the position
    /// tolerance: the turn to the yaw, which starts while the heading lies
    /// outside the yaw tolerance and runs to its end. Outside it: the turn
    /// toward the target, which runs to its end, and the drive, which starts
    /// when it runs with the target ahead and goes on while its bearing lies
    /// within the same bound, while it runs and while the limiter brings its
    /// speed to 0 after its end. On a base that drives backward, the drive
    /// goes on with its rear toward a target that lies behind the base past
    /// the drive's overshoot bound ([`DriveSteering`]), beyond the rounding of
    /// the sums that land a drive within it ([`lies_past`]). Each drive comes
    /// to rest within that bound past its end, so no drive reverses after its
    /// own end, and a base that passed its target farther, as one that
    /// started rolling or whose odometry lags, backs up to it. A base the
    /// limiter still moves along x after an arrival, or before the move's
    /// first leg, as on a move admitted while it rolls, is on its drive: the
    /// limiter brings that motion to 0 and the base backs up to a target it
    /// rolled past.
    fn next_leg(&self, offset: Offset, velocity: PlanarTwist, dt: f64) -> (Leg, f64) {
        let (tolerances, aim) = (self.tolerances, self.steering.aim);
        let turn = |leg: fn(Turning) -> Leg, turning: Turning, angle: f64| {
            self.turn(turning, angle, dt)
                .map(|command| (leg(turning), command))
        };
        let started_turn = |leg: fn(Turning) -> Leg, angle: f64| {
            let turning = Turning::through(angle);
            turn(leg, turning, angle).unwrap_or((leg(turning), 0.0))
        };
        let drive = self
            .drive(offset.ahead, velocity.linear_x(), dt)
            .map(|command| (Leg::Drive, command));
        let on_drive = match self.leg {
            Some(Leg::Drive) => true,
            Some(Leg::Arrived) | None => velocity.linear_x() != 0.0,
            Some(Leg::TurnToward(_) | Leg::TurnToYaw(_)) => false,
        };
        let aimed_ahead = offset.ahead > 0.0 && offset.bearing.abs() <= aim;
        if on_drive
            && aimed_ahead
            && let Some(driving) = drive
        {
            return driving;
        }
        if offset.distance <= tolerances.position {
            if let Some(Leg::TurnToYaw(turning)) = self.leg
                && let Some(kept) = turn(Leg::TurnToYaw, turning, offset.yaw)
            {
                return kept;
            }
            if offset.yaw.abs() <= tolerances.yaw {
                return (Leg::Arrived, 0.0);
            }
            return started_turn(Leg::TurnToYaw, offset.yaw);
        }
        if let Some(Leg::TurnToward(turning)) = self.leg
            && let Some(kept) = turn(Leg::TurnToward, turning, offset.bearing)
        {
            return kept;
        }
        let steering = if offset.ahead >= 0.0 {
            offset.bearing
        } else {
            normalize_angle(offset.bearing + PI)
        };
        let backs_up = self.plan.linear.negative.speed > 0.0
            && lies_past(-offset.ahead, self.steering.overshoot);
        let drives_that_way = offset.ahead >= 0.0 || backs_up;
        if on_drive && steering.abs() <= aim && drives_that_way {
            if let Some(driving) = drive {
                return driving;
            }
            if velocity.linear_x() != 0.0 {
                return (Leg::Drive, 0.0);
            }
        }
        if aimed_ahead && let Some(driving) = drive {
            return driving;
        }
        started_turn(Leg::TurnToward, offset.bearing)
    }

    /// The velocity to command at `pose`, base_state's limiter at `velocity`,
    /// over a step of `dt` (s): zero on arrival, `pose` within both
    /// tolerances with no leg running on to its end ([`MoveController::next_leg`]),
    /// and on the axis of a leg that ended. A leg on one axis
    /// starts once the limiter's velocity on the other has come to 0, the
    /// other brought down by its deceleration over each step meanwhile, so
    /// each leg runs on one axis through base_state's limiter, which scales
    /// the axes together.
    pub fn command(&mut self, pose: PlanarPose, velocity: PlanarTwist, dt: f64) -> PlanarTwist {
        let (leg, along) = self.next_leg(Offset::of(self.target, pose), velocity, dt);
        let (speed, rate) = (velocity.linear_x(), velocity.angular_z());
        let (linear_x, angular_z) = match leg {
            Leg::Drive => (along, 0.0),
            Leg::TurnToward(_) | Leg::TurnToYaw(_) => (0.0, along),
            Leg::Arrived => (0.0, 0.0),
        };
        let MovePlan {
            linear, angular, ..
        } = self.plan;
        let wound_down =
            |last: f64, axis: AxisProfile| rate_limited(last, 0.0, axis.deceleration, dt);
        let (linear_x, angular_z) = if angular_z != 0.0 && speed != 0.0 {
            (wound_down(speed, linear), 0.0)
        } else if linear_x != 0.0 && rate != 0.0 {
            (0.0, wound_down(rate, angular))
        } else {
            (linear_x, angular_z)
        };
        self.leg = Some(leg);
        PlanarTwist::new(linear_x, 0.0, angular_z).expect("a command of finite poses")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use control_core::limiter::Limiter;
    use control_core::time::nanoseconds;
    use hegel::TestCase;
    use hegel::generators as gs;
    use node_test_support::parameters::base::{
        MIN_BACKWARD_SPEED_M_S, MIN_FORWARD_SPEED_M_S, MIN_TURN_RATE_RAD_S,
        ROTATE_TO_HEADING_MIN_ANGLE_RAD,
    };

    use crate::config::{BaseAxes, BaseParameters, BaseParams, SlowestSpeeds};
    use crate::test_support::{AXES, move_axes, params, params_with, platform_move_axes};

    /// The profiles the tests of planning and steering run on: faster than botshare's, each
    /// axis's acceleration apart from its deceleration, so a ramp up tells itself from a ramp
    /// down, and floored at the rig's slowest speeds.
    const LINEAR: AxisProfile = AxisProfile {
        positive: Way {
            speed: 0.5,
            floor: 0.02,
        },
        negative: Way {
            speed: 0.5,
            floor: 0.02,
        },
        acceleration: 1.0,
        deceleration: 2.0,
    };
    const ANGULAR: AxisProfile = AxisProfile {
        positive: Way {
            speed: 1.5,
            floor: 0.03,
        },
        negative: Way {
            speed: 1.5,
            floor: 0.03,
        },
        acceleration: 3.0,
        deceleration: 4.0,
    };

    const TOLERANCES: Tolerances = Tolerances {
        position: 0.02,
        yaw: 0.03,
    };
    /// The velocity limiter's rate (Hz) and its step (s, ns).
    const FREQUENCY_HZ: f64 = 20.0;
    const DT: f64 = 0.05;
    const STEP_NS: i64 = 50_000_000;
    /// How long after its planned end, and after the legs its drive's aim adds, a
    /// move through the limiter comes to rest within its tolerances at the latest
    /// (s) ([`LimitedRun::start`]).
    const TAIL_S: f64 = 10.0;

    fn pose(x: f64, y: f64, yaw: f64) -> PlanarPose {
        PlanarPose::new(x, y, yaw).expect("a finite pose")
    }

    /// The steering of the move to `target` along `plan` within `tolerances`, its
    /// drive steered as on the rig ([`MoveAxes::steering`]).
    fn rig_controller(
        target: PlanarPose,
        plan: MovePlan,
        tolerances: Tolerances,
    ) -> MoveController {
        let steering = move_axes(&AXES).steering(tolerances.yaw, ROTATE_TO_HEADING_MIN_ANGLE_RAD);
        MoveController::new(target, plan, tolerances, steering)
    }

    /// The steering of the fastest move to `target` within [`TOLERANCES`].
    fn fastest_move_to(target: PlanarPose) -> MoveController {
        let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 0.0);
        rig_controller(target, plan, TOLERANCES)
    }

    /// The command of `controller` at `pose` on a base whose limiter reached
    /// `velocity`, the last command, at once; `velocity` takes the command.
    fn command_reached(
        controller: &mut MoveController,
        pose: PlanarPose,
        velocity: &mut PlanarTwist,
    ) -> PlanarTwist {
        *velocity = controller.command(pose, *velocity, DT);
        *velocity
    }

    // The rig's axes give the profiles of their speeds, accelerations and
    // decelerations, each way floored at the rig's slowest speed of that way.
    #[test]
    fn the_profiles_are_those_of_the_axes() {
        let axes = move_axes(&AXES);
        let profile = |limits: AxisLimitsParams, floors: [f64; 2]| AxisProfile {
            positive: Way {
                speed: limits.max_velocity,
                floor: floors[0],
            },
            negative: Way {
                speed: -limits.min_velocity,
                floor: floors[1],
            },
            acceleration: limits.max_acceleration,
            deceleration: limits.max_deceleration,
        };
        assert_eq!(
            axes.linear,
            profile(AXES.linear, [MIN_FORWARD_SPEED_M_S, MIN_BACKWARD_SPEED_M_S])
        );
        assert_eq!(
            axes.angular,
            profile(AXES.angular, [MIN_TURN_RATE_RAD_S, MIN_TURN_RATE_RAD_S])
        );
    }

    // A floor is the node's slowest speed, raised to just above the deadband and
    // held to the way's speed, as Spin clamps its rate (spin.cpp:125).
    #[test]
    fn a_floor_is_the_slowest_speed_above_the_deadband_within_the_ways_speed() {
        assert_eq!(leg_floor(0.4, 0.0, 0.5), 0.4);
        assert_eq!(leg_floor(0.001, 0.01, 1.5), 0.01 * (1.0 + ABOVE_DEADBAND));
        assert_eq!(leg_floor(0.6, 0.0, 0.5), 0.5);
        assert_eq!(leg_floor(0.1, 0.0, 0.0), 0.0);
        let slow_back = AxisProfile::of(
            &AxisLimitsParams {
                min_velocity: -0.05,
                ..AXES.linear
            },
            0.1,
            0.1,
        );
        assert_eq!(
            (slow_back.positive.floor, slow_back.negative.floor),
            (0.1, 0.05)
        );
    }

    // At 3 rad/s^2 over steps of 0.05 s the limiter slows a turn by 0.15 rad/s a
    // step: from 0.4 rad/s it turns at 0.25 and 0.10 rad/s, 0.0175 rad; from
    // 0.3 rad/s at 0.15 rad/s, 0.0075 rad; from 0.15 rad/s it stops in the step.
    #[test]
    fn a_stopping_distance_is_the_limiters_steps_to_rest() {
        let angular = platform_move_axes().angular;
        let close = |speed: f64, distance: f64| {
            let stopping = angular.stopping_distance(speed, DT);
            assert!((stopping - distance).abs() < 1e-15, "{speed}: {stopping}");
        };
        close(0.4, 0.0175);
        close(0.3, 0.0075);
        close(0.15, 0.0);
        close(0.0, 0.0);
        close(-0.4, -0.0175);
    }

    // A turn runs while at least Spin's 1e-6 rad of it remains, and ends once
    // less remains or it passed its angle (spin.cpp:118-122).
    #[test]
    fn a_turn_ends_once_less_than_spins_end_remains() {
        let controller = fastest_move_to(pose(0.0, 0.0, 0.5));
        let runs = |turning: Turning, angle: f64| controller.turn(turning, angle, DT).is_some();
        assert!(runs(Turning::Counterclockwise, TURN_END_RAD));
        assert!(!runs(Turning::Counterclockwise, 0.999 * TURN_END_RAD));
        assert!(!runs(Turning::Counterclockwise, -0.01));
        assert!(runs(Turning::Clockwise, -TURN_END_RAD));
        assert!(!runs(Turning::Clockwise, 0.01));
    }

    // A drive runs while its target lies ahead along the way it drives, and ends
    // once the target lies 0 or less ahead that way (drive_on_heading.hpp:131-134):
    // the way the limiter moves the base, and toward the target from rest.
    #[test]
    fn a_drive_ends_once_its_target_lies_0_or_less_ahead_along_its_way() {
        let controller = fastest_move_to(pose(1.0, 0.0, 0.0));
        let runs = |ahead: f64, speed: f64| controller.drive(ahead, speed, DT).is_some();
        assert!(
            runs(1e-9, 0.0) && runs(-1e-9, 0.0) && !runs(0.0, 0.0),
            "from rest"
        );
        assert!(
            runs(1e-9, 0.1) && !runs(0.0, 0.1) && !runs(-0.01, 0.1),
            "ahead"
        );
        assert!(
            runs(-1e-9, -0.1) && !runs(0.0, -0.1) && !runs(0.01, -0.1),
            "backward"
        );
    }

    // At botshare_openarm_sim's limits and 20 Hz a turn at its 0.4 rad/s floor turns
    // 0.02 rad a step and stops from it in 0.0175 rad, at 0.25 and 0.10 rad/s,
    // and a drive at its 0.1 m/s floor drives 5 mm a step and stops within the
    // step, below the 0.125 m/s step of the deceleration: the finest tolerances,
    // which their sums land a few units in the last place above 0.0375 rad and
    // 5 mm. The rig's floors, 0.03 rad/s and 0.02 m/s, lie below a step of its
    // decelerations: 1.5 mrad and 1 mm. Each decimal is no finer than its finest
    // and shows it, and a value past the slack below it is finer.
    #[test]
    fn the_finest_tolerances_are_a_step_at_the_floor_and_the_stop_from_it() {
        let taken = |finest: Tolerances, position: f64, yaw: f64| {
            for (finest, decimal) in [(finest.position, position), (finest.yaw, yaw)] {
                assert!(!finer_than(decimal, finest), "{decimal} of {finest}");
                assert!(
                    finer_than(decimal * (1.0 - 2.0 * FINEST_SLACK), finest),
                    "past the slack of {finest}"
                );
                assert_eq!(shown_finest(finest), decimal, "{finest}");
            }
        };
        taken(platform_move_axes().finest, 0.005, 0.0375);
        taken(move_axes(&AXES).finest, 0.001, 0.0015);
    }

    // A drive comes to rest at most its overshoot bound, the finest position
    // tolerance, past its end, and the sums of its steps can land it a few units
    // in the last place past the bound. At a position tolerance exactly at the
    // finest, a target behind the base by a millionth of a millionth more than
    // the bound lies within the drive's own overshoot, and the base turns toward
    // it; one behind by a hundredth more than the bound lies past it, and the
    // base, once its drive has come to rest, backs up to it.
    #[test]
    fn a_drive_backs_up_only_to_a_target_past_its_own_overshoot() {
        let finest = move_axes(&AXES).finest.position;
        let tolerances = Tolerances {
            position: finest,
            yaw: PI,
        };
        let backs_up = |past: f64| {
            backs_up_after_passing(
                tolerances,
                ROTATE_TO_HEADING_MIN_ANGLE_RAD,
                pose(-0.01, 0.0, 0.0),
                pose(past, 0.0, 0.0),
            )
        };
        assert!(!backs_up(finest * (1.0 + 1e-12)), "its own overshoot");
        assert!(backs_up(finest * 1.01), "past its own overshoot");
    }

    // A drive backs up to a target past its own overshoot bound, 1 mm on the
    // rig, however coarse the move's position tolerance: within 5 cm and an aim
    // of a half turn, a target the drive passed by 1 cm and lies 6 cm abeam of,
    // 6.08 cm away and so outside the tolerance, is backed up to.
    #[test]
    fn a_drive_backs_up_past_its_overshoot_within_a_coarser_tolerance() {
        let coarse = Tolerances {
            position: 0.05,
            yaw: PI,
        };
        assert!(backs_up_after_passing(
            coarse,
            PI,
            pose(-0.1, -0.06, 0.0),
            pose(0.01, -0.06, 0.0)
        ));
    }

    /// Whether the rig's base backs up within a few commands once it stands at
    /// `passed`, its limiter carrying the drive the move started at `start`, on
    /// a move to the goal frame's origin within `tolerances` and
    /// `rotate_to_heading_min_angle` (rad).
    fn backs_up_after_passing(
        tolerances: Tolerances,
        rotate_to_heading_min_angle: f64,
        start: PlanarPose,
        passed: PlanarPose,
    ) -> bool {
        let axes = move_axes(&AXES);
        let target = PlanarPose::IDENTITY;
        let plan = plan_move(target, tolerances.position, axes.linear, axes.angular, 0.0);
        let steering = axes.steering(tolerances.yaw, rotate_to_heading_min_angle);
        let mut controller = MoveController::new(target, plan, tolerances, steering);
        let mut velocity = PlanarTwist::ZERO;
        command_reached(&mut controller, start, &mut velocity);
        (0..4)
            .map(|_| command_reached(&mut controller, passed, &mut velocity))
            .any(|command| command.linear_x() < 0.0)
    }

    // The drive's aim is the yaw tolerance, at least twice the finest yaw and at
    // most the rotate-to-heading angle: on botshare_openarm_sim, whose finest yaw is
    // 0.0375 rad, a yaw tolerance at the finest aims within 0.075 rad, a wider
    // one within itself, and a free heading within the launcher's 0.785 rad.
    #[test]
    fn the_drives_aim_is_the_yaw_tolerance_at_least_twice_the_finest_yaw() {
        let axes = platform_move_axes();
        assert_eq!(shown_finest(axes.least_aim()), 0.075);
        let aim = |yaw_tolerance: f64| axes.aim(yaw_tolerance, ROTATE_TO_HEADING_MIN_ANGLE_RAD);
        assert_eq!(aim(axes.finest.yaw), axes.least_aim());
        assert_eq!(aim(0.2), 0.2);
        assert_eq!(aim(PI), ROTATE_TO_HEADING_MIN_ANGLE_RAD);
    }

    // A finest shows rounded up to 9 significant digits from half the slack below
    // it, a value no finer than it: 1.2345678941 shows as 1.23456790, above it,
    // where its nearest 9 digits lie past the slack. 0, and a finest whose scale
    // or rounding is not finite, show as themselves.
    #[test]
    fn a_finest_shows_as_nine_digits_no_finer_than_it() {
        let finest = 1.234_567_894_1;
        assert!(finer_than(1.234_567_89, finest));
        assert_eq!(shown_finest(finest), 1.234_567_9);
        assert!(!finer_than(shown_finest(finest), finest));
        assert_eq!(shown_finest(0.0), 0.0);
        assert_eq!(shown_finest(5e-324), 5e-324, "a scale past f64's range");
        assert!(shown_finest(f64::NAN).is_nan());
    }

    #[test]
    fn a_long_move_cruises_between_its_ramps() {
        // 0.5 s up over 0.125 m, 0.25 s down over 0.0625 m, the rest at 0.5 m/s.
        let time = LINEAR.travel_time(2.0);
        assert!((time - (0.5 + 0.25 + (2.0 - 0.1875) / 0.5)).abs() < 1e-12);
    }

    #[test]
    fn a_short_move_peaks_below_the_speed() {
        let distance = 0.06;
        let peak = (2.0 * distance * 1.0 * 2.0 / 3.0_f64).sqrt();
        assert!(peak < LINEAR.positive.speed);
        assert!((LINEAR.travel_time(distance) - (peak + peak / 2.0)).abs() < 1e-12);
    }

    #[test]
    fn a_plan_is_floored_at_the_fastest_the_limits_allow() {
        let target = pose(1.0, 0.5, PI / 2.0);
        let fastest = plan_move(target, 0.02, LINEAR, ANGULAR, 0.0);
        assert_eq!(fastest.linear, LINEAR);
        let slower = plan_move(target, 0.02, LINEAR, ANGULAR, 3.0 * fastest.duration_s);
        assert!((slower.duration_s - 3.0 * fastest.duration_s).abs() < 1e-12);
        assert!((slower.linear.positive.speed - LINEAR.positive.speed / 3.0).abs() < 1e-12);
        assert!((slower.linear.negative.speed - LINEAR.negative.speed / 3.0).abs() < 1e-12);
        assert!((slower.angular.positive.speed - ANGULAR.positive.speed / 3.0).abs() < 1e-12);
        assert_eq!(
            (slower.linear.acceleration, slower.linear.deceleration),
            (LINEAR.acceleration, LINEAR.deceleration)
        );
        assert_eq!(
            (slower.linear.positive.floor, slower.angular.negative.floor),
            (LINEAR.positive.floor, ANGULAR.negative.floor)
        );
    }

    // Each leg goes at the speed of its way: on a base that drives ahead at
    // 0.5 m/s and backward at 0.05 m/s, a target 5 m ahead is driven to at
    // 0.5 m/s, and a drive of 5 m backward takes the backward speed.
    #[test]
    fn each_leg_goes_at_the_speed_of_its_way() {
        let slow_back = AxisProfile {
            negative: Way {
                speed: 0.05,
                ..LINEAR.negative
            },
            ..LINEAR
        };
        let plan = plan_move(pose(5.0, 0.0, 0.0), 0.02, slow_back, ANGULAR, 0.0);
        assert!(
            (plan.duration_s - LINEAR.travel_time(5.0)).abs() < 1e-12,
            "{plan:?}"
        );
        let backward = slow_back.travel_time(-5.0);
        let at_back_speed = AxisProfile {
            positive: Way {
                speed: 0.05,
                ..LINEAR.positive
            },
            ..LINEAR
        };
        assert!((backward - at_back_speed.travel_time(5.0)).abs() < 1e-12);
        assert!(backward > 90.0, "{backward} s");
    }

    // A base that cannot drive backward turns toward a target it drove past,
    // and commands no backward speed. One that drives backward backs up to a
    // target that lies behind it past the drive's overshoot bound, once the
    // limiter has brought the drive ahead to rest.
    #[test]
    fn a_base_that_cannot_drive_backward_turns_toward_a_target_it_passed() {
        let ahead_only = AxisProfile {
            negative: Way {
                speed: 0.0,
                ..LINEAR.negative
            },
            ..LINEAR
        };
        let target = pose(1.0, 0.0, 0.0);
        let plan = plan_move(target, TOLERANCES.position, ahead_only, ANGULAR, 0.0);
        let mut controller = rig_controller(target, plan, TOLERANCES);
        let mut velocity = PlanarTwist::ZERO;
        let driving = command_reached(&mut controller, pose(0.0, 0.0, 0.0), &mut velocity);
        assert!(driving.linear_x() > 0.0, "{driving:?}");
        let past = command_reached(&mut controller, pose(1.1, 0.0, 0.0), &mut velocity);
        assert!(past.linear_x() >= 0.0, "{past:?}");
        assert!(
            matches!(controller.leg, Some(Leg::TurnToward(_))),
            "{:?}",
            controller.leg
        );
        let mut reversing = fastest_move_to(target);
        let mut velocity = PlanarTwist::ZERO;
        command_reached(&mut reversing, pose(0.0, 0.0, 0.0), &mut velocity);
        let passed = pose(1.1, 0.0, 0.0);
        let stopping = command_reached(&mut reversing, passed, &mut velocity);
        assert_eq!(
            (reversing.leg, stopping),
            (Some(Leg::Drive), PlanarTwist::ZERO)
        );
        let backing = command_reached(&mut reversing, passed, &mut velocity);
        assert!(
            backing.linear_x() < 0.0,
            "a base that reverses backs up: {backing:?}"
        );
    }

    #[test]
    fn a_target_within_the_position_tolerance_is_a_turn_in_place() {
        assert_eq!(legs(pose(0.01, 0.0, 1.0), 0.02), [0.0, 0.0, 1.0]);
    }

    // On steps of 0.05 s at 4 rad/s^2 the limiter slows a turn by 0.2 rad/s a
    // step: 0.2 rad/s covers 0.01 rad in one step, 0.1 rad/s 0.005 rad, and
    // 0.8, 0.6, 0.4 and 0.2 rad/s 0.1 rad.
    #[test]
    fn a_stopping_speed_stops_on_the_end_on_the_limiters_steps() {
        assert!((ANGULAR.stopping_speed(0.01, DT) - 0.2).abs() < 1e-12);
        assert!((ANGULAR.stopping_speed(0.005, DT) - 0.1).abs() < 1e-12);
        assert!((ANGULAR.stopping_speed(0.1, DT) - 0.8).abs() < 1e-12);
    }

    // An axis that takes the stopping speed of what remains each step, through
    // the limiter's deceleration of deceleration x dt a step, ends on the end:
    // each step's stopping speed lies within one step of the deceleration below
    // the last, so the limiter follows it, and the last step covers what
    // remained.
    #[hegel::test]
    fn an_axis_on_its_stopping_speed_stops_on_the_end(tc: TestCase) {
        let start: f64 = tc.draw(gs::floats().min_value(1e-6).max_value(5.0));
        let step = LINEAR.deceleration * DT;
        let mut remaining = start;
        let mut speed = LINEAR.stopping_speed(remaining, DT);
        for _ in 0..100_000 {
            let command = LINEAR.stopping_speed(remaining, DT);
            assert!(
                command >= speed - step * (1.0 + 1e-9),
                "{command} after {speed}"
            );
            speed = command;
            remaining -= speed * DT;
            if remaining <= 1e-12 * start {
                break;
            }
        }
        assert!(
            remaining.abs() <= 1e-9 * start,
            "{remaining} of {start} left"
        );
    }

    // Spin (spin.cpp:124-125, 130): vel = sqrt(2 x rotational_acc_lim x
    // remaining_yaw), clamped to [min_rotational_vel, max_rotational_vel],
    // signed as the commanded turn; here the stopping speed on the limiter's
    // steps, the leg's speed and the axis's floor.
    #[test]
    fn the_turn_rate_is_nav2_spins() {
        assert_eq!(ANGULAR.turn_rate(Turning::Counterclockwise, 0.5, DT), 1.5);
        assert!((ANGULAR.turn_rate(Turning::Clockwise, 0.1, DT) + 0.8).abs() < 1e-12);
        // 1 urad over the step is 20 urad/s, below the 30 mrad/s floor.
        assert_eq!(
            ANGULAR.turn_rate(Turning::Clockwise, 1e-6, DT),
            -ANGULAR.negative.floor
        );
    }

    // DriveOnHeading (drive_on_heading.hpp:142-164), dt = 1 / cycle_frequency:
    // command_speed clamped to the last command plus or minus the acceleration
    // and deceleration over dt, capped by the stopping speed, floored at
    // minimum_speed; here the leg's speed from the limiter's velocity, the
    // stopping speed on the limiter's steps and the axis's floor.
    #[test]
    fn the_drive_velocity_is_nav2_drive_on_headings() {
        // From rest 2 m ahead: up by 1 x 0.05.
        assert_eq!(LINEAR.drive_velocity(2.0, 0.0, DT), 0.05);
        // At the speed 4 cm ahead: 0.35, 0.25, 0.15 and 0.05 m/s a step cover
        // 4 cm.
        assert!((LINEAR.drive_velocity(0.04, 0.5, DT) - 0.35).abs() < 1e-12);
        // Past the speed, as after a scaled plan: down by 2 x 0.05.
        let slow = LINEAR.scaled(0.2);
        assert!((slow.drive_velocity(2.0, 0.5, DT) - 0.4).abs() < 1e-15);
        // From rest 1 m behind: back by 1 x 0.05.
        assert_eq!(LINEAR.drive_velocity(-1.0, 0.0, DT), -0.05);
        // Driving ahead at 0.3 m/s with the target 1 m behind: down by the
        // acceleration toward the reverse, 0.3 - 1 x 0.05.
        assert!((LINEAR.drive_velocity(-1.0, 0.3, DT) - 0.25).abs() < 1e-15);
        // At 0.3 m/s 4 mm ahead: the whole of it in one step, 0.08 m/s.
        assert!((LINEAR.drive_velocity(0.004, 0.3, DT) - 0.08).abs() < 1e-15);
        // 10 nm ahead: 0.2 um/s over the step, below the 20 mm/s floor.
        assert_eq!(LINEAR.drive_velocity(1e-8, 0.0, DT), LINEAR.positive.floor);
    }

    #[test]
    fn a_target_behind_is_turned_toward_before_the_drive() {
        let mut controller = fastest_move_to(pose(-1.0, 0.0, 0.0));
        let first = controller.command(PlanarPose::IDENTITY, PlanarTwist::ZERO, DT);
        assert_eq!(first.linear_x(), 0.0);
        assert_eq!(first.angular_z(), 1.5);
    }

    #[test]
    fn a_target_ahead_within_the_yaw_tolerance_of_the_heading_is_driven_to_at_once() {
        // A bearing of 25 mrad, within the 30 mrad tolerance.
        let mut controller = fastest_move_to(pose(2.0, 0.05, 0.0));
        let first = controller.command(PlanarPose::IDENTITY, PlanarTwist::ZERO, DT);
        assert_eq!((first.linear_x(), first.angular_z()), (0.05, 0.0));
    }

    #[test]
    fn a_drive_whose_bearing_leaves_the_yaw_tolerance_turns_toward_the_target_again() {
        let mut controller = fastest_move_to(pose(2.0, 0.0, 0.0));
        let mut velocity = PlanarTwist::ZERO;
        command_reached(&mut controller, PlanarPose::IDENTITY, &mut velocity);
        // 1 m on, slipped 2 cm to the left: a bearing of 20 mrad, within the
        // 30 mrad tolerance, and the drive goes on, at 0.1 m/s.
        let aimed = command_reached(&mut controller, pose(1.0, 0.02, 0.0), &mut velocity);
        assert_eq!((aimed.linear_x(), aimed.angular_z()), (0.1, 0.0));
        // 4 cm to the left: the drive comes down by 2 m/s^2 over the step, to
        // 0, and the base then turns clockwise toward the target.
        let off = pose(1.0, 0.04, 0.0);
        assert_eq!(
            command_reached(&mut controller, off, &mut velocity),
            PlanarTwist::ZERO
        );
        let turning = command_reached(&mut controller, off, &mut velocity);
        assert_eq!(turning.linear_x(), 0.0);
        assert!(turning.angular_z() < 0.0);
        // The turn runs until the heading points at the target; its rate then
        // comes down to 0 by 4 rad/s^2 over each step, and the drive goes on.
        let bearing = (-0.04f64).atan2(1.0);
        let short = command_reached(
            &mut controller,
            pose(1.0, 0.04, bearing / 2.0),
            &mut velocity,
        );
        assert!(short.angular_z() < 0.0);
        let aimed_again = pose(1.0, 0.04, bearing - 1e-5);
        let mut last = short;
        let resumed = loop {
            let command = command_reached(&mut controller, aimed_again, &mut velocity);
            if command.linear_x() != 0.0 {
                break command;
            }
            assert!(
                command.angular_z().abs() <= (last.angular_z().abs() - 0.2).max(0.0) + 1e-12,
                "{command:?} after {last:?}"
            );
            last = command;
        };
        assert_eq!(resumed.angular_z(), 0.0);
        assert!(resumed.linear_x() > 0.0);
    }

    #[test]
    fn a_drive_runs_to_its_end_within_the_position_tolerance() {
        let mut controller = fastest_move_to(pose(1.0, 0.0, 0.5));
        let mut velocity = PlanarTwist::ZERO;
        command_reached(&mut controller, PlanarPose::IDENTITY, &mut velocity);
        // 1 cm short, within the 2 cm tolerance: the drive goes on to the
        // target before the turn to its yaw.
        let near = command_reached(&mut controller, pose(0.99, 0.0, 0.0), &mut velocity);
        assert!(near.linear_x() > 0.0);
    }

    #[test]
    fn a_drive_with_its_heading_free_turns_toward_a_target_past_the_rotate_to_heading_angle() {
        let free = Tolerances {
            position: 0.02,
            yaw: PI,
        };
        let target = pose(1.0, 0.0, 0.0);
        let plan = plan_move(target, free.position, LINEAR, ANGULAR, 0.0);
        let mut controller = rig_controller(target, plan, free);
        let mut velocity = PlanarTwist::ZERO;
        let first = command_reached(&mut controller, PlanarPose::IDENTITY, &mut velocity);
        assert!(first.linear_x() > 0.0);
        // Turned 0.78 rad off the target, within 0.785 rad: the drive goes on.
        let within = command_reached(&mut controller, pose(0.0, 0.0, 0.78), &mut velocity);
        assert_eq!(within.angular_z(), 0.0);
        assert!(within.linear_x() > 0.0);
        // 0.79 rad off: the drive comes down to 0, and the base turns toward the
        // target.
        let past = pose(0.0, 0.0, 0.79);
        assert_eq!(
            command_reached(&mut controller, past, &mut velocity),
            PlanarTwist::ZERO
        );
        let turning = command_reached(&mut controller, past, &mut velocity);
        assert_eq!(turning.linear_x(), 0.0);
        assert!(turning.angular_z() < 0.0);
    }

    #[test]
    fn the_turn_to_the_yaw_runs_past_the_yaw_tolerance_to_its_end() {
        let target = pose(0.0, 0.0, 0.5);
        let mut controller = fastest_move_to(target);
        let at_rest = PlanarTwist::ZERO;
        assert!(
            controller
                .command(PlanarPose::IDENTITY, at_rest, DT)
                .angular_z()
                > 0.0
        );
        // 10 mrad short of the yaw at rest, within the 30 mrad tolerance: still
        // turning.
        let near = controller.command(pose(0.0, 0.0, 0.49), at_rest, DT);
        assert!(near.angular_z() > 0.0);
        // 1 mrad past it: the turn ends.
        assert_eq!(
            controller.command(pose(0.0, 0.0, 0.501), near, DT),
            PlanarTwist::ZERO
        );
        // Within the yaw tolerance the base stays.
        assert_eq!(
            controller.command(pose(0.0, 0.0, 0.52), at_rest, DT),
            PlanarTwist::ZERO
        );
        // Past it, it turns back.
        assert!(
            controller
                .command(pose(0.0, 0.0, 0.54), at_rest, DT)
                .angular_z()
                < 0.0
        );
    }

    #[test]
    fn a_heading_left_free_reaches_the_position_alone() {
        let free = Tolerances {
            position: 0.02,
            yaw: PI,
        };
        let target = pose(1.0, 0.0, 2.0);
        let plan = plan_move(target, free.position, LINEAR, ANGULAR, 0.0);
        let mut controller = rig_controller(target, plan, free);
        assert_eq!(
            controller.command(pose(0.99, 0.0, 0.0), PlanarTwist::ZERO, DT),
            PlanarTwist::ZERO
        );
        assert!(controller.within_tolerances(pose(0.99, 0.0, 0.0)));
    }

    #[test]
    fn a_slow_plan_commands_the_floor() {
        // 0.1 m in 60 s peaks at about 3.3 mm/s, below the 20 mm/s floor.
        let target = pose(0.1, 0.0, 0.0);
        let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 60.0);
        let mut controller = rig_controller(target, plan, TOLERANCES);
        assert_eq!(
            controller.command(PlanarPose::IDENTITY, PlanarTwist::ZERO, DT),
            PlanarTwist::new(LINEAR.positive.floor, 0.0, 0.0).unwrap()
        );
    }

    // Every command of a drive keeps the leg's scaled speed and grows from the
    // last by at most the acceleration over the step, or stands at the floor.
    #[test]
    fn a_drive_keeps_its_scaled_speed_and_the_acceleration() {
        let target = pose(2.0, 0.0, 0.0);
        let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 20.0);
        let mut controller = rig_controller(target, plan, TOLERANCES);
        let dt = 0.02;
        let mut pose = PlanarPose::IDENTITY;
        let mut last = 0.0;
        for _ in 0..2000 {
            let velocity = PlanarTwist::new(last, 0.0, 0.0).expect("a finite command");
            let command = controller.command(pose, velocity, dt).linear_x();
            assert!(command <= plan.linear.positive.speed + 1e-12, "{command}");
            assert!(
                command - last <= LINEAR.acceleration * dt + 1e-12
                    || command == LINEAR.positive.floor,
                "from {last} to {command}"
            );
            last = command;
            pose = self::pose(pose.x() + command * dt, pose.y(), pose.yaw());
        }
    }

    /// `pose` moved by `velocity` for `dt` (s): the turn, then the drive along
    /// the new heading, each axis standing still at a speed below its part of
    /// `stuck_below`, [along x, of the turn].
    fn moved(
        pose: PlanarPose,
        velocity: PlanarTwist,
        stuck_below: [f64; 2],
        dt: f64,
    ) -> PlanarPose {
        let moving = |value: f64, below: f64| if value.abs() < below { 0.0 } else { value };
        let linear = moving(velocity.linear_x(), stuck_below[0]);
        let yaw = pose.yaw() + moving(velocity.angular_z(), stuck_below[1]) * dt;
        self::pose(
            pose.x() + linear * dt * yaw.cos(),
            pose.y() + linear * dt * yaw.sin(),
            normalize_angle(yaw),
        )
    }

    /// A move the tests run through the limiter: to `target` within
    /// `tolerances`, asked for `duration_s`, its drive turning toward the target
    /// again past `rotate_to_heading_min_angle` (rad).
    #[derive(Clone, Copy, Debug)]
    struct LimitedMove {
        target: PlanarPose,
        duration_s: f64,
        tolerances: Tolerances,
        rotate_to_heading_min_angle: f64,
    }

    /// How a run through the limiter falls short of resting within its
    /// tolerances, and where the base stands then.
    #[derive(Debug)]
    enum Unsettled {
        /// Outside the tolerances, executing 0 on both axes, for more steps in a
        /// row than its axes spend below their deadbands ([`idle_steps`]).
        Idle(PlanarPose),
        /// Outside the tolerances, or moving, at the run's horizon.
        Late(PlanarPose),
    }

    /// `run` planned and steered along `move_axes` through the limiter of
    /// `axes`, a step of [`DT`] at a time, on a base that executes what the
    /// limiter gives and stands still below `stuck_below` ([`moved`]), up to its
    /// horizon of `steps` steps.
    struct LimitedRun {
        controller: MoveController,
        limiter: Limiter,
        planned_s: f64,
        steps: i64,
        idle_steps: u32,
        stuck_below: [f64; 2],
        pose: PlanarPose,
        now_ns: i64,
    }

    /// The slowest floor of the ways `axis` moves.
    fn slowest_floor(axis: AxisProfile) -> f64 {
        [axis.positive, axis.negative]
            .into_iter()
            .filter(|way| way.speed > 0.0)
            .map(|way| way.floor)
            .fold(f64::INFINITY, f64::min)
    }

    /// The most steps in a row a base on `axes` executes 0 on both axes between
    /// legs: the ramp of each axis from rest up to its deadband, the tail of each
    /// stop below it, and the steps a leg ends and the next starts on.
    fn idle_steps(axes: &BaseAxes) -> u32 {
        let below_deadband = |spec: AxisLimitsParams| {
            let steps = |rate: f64| (spec.deadband / (rate * DT)).ceil() as u32;
            steps(spec.max_acceleration) + steps(spec.max_deceleration)
        };
        below_deadband(axes.linear) + below_deadband(axes.angular) + 2
    }

    impl LimitedRun {
        /// The run of `run`, its drive steered as the node steers it
        /// ([`MoveAxes::steering`]), its horizon TAIL_S past its planned end and the
        /// time the slowest floor of each axis takes over the legs the drive's
        /// aim adds past the plan: a half turn toward the target, a half turn back
        /// to its yaw, and the target's distance.
        fn start(
            axes: &BaseAxes,
            move_axes: &MoveAxes,
            stuck_below: [f64; 2],
            run: LimitedMove,
        ) -> Self {
            let plan = plan_move(
                run.target,
                run.tolerances.position,
                move_axes.linear,
                move_axes.angular,
                run.duration_s,
            );
            let distance = run.target.x().hypot(run.target.y());
            let after_end_s = TAIL_S
                + 2.0 * PI / slowest_floor(move_axes.angular)
                + distance / slowest_floor(move_axes.linear);
            let steering = move_axes.steering(run.tolerances.yaw, run.rotate_to_heading_min_angle);
            Self {
                controller: MoveController::new(run.target, plan, run.tolerances, steering),
                limiter: axes
                    .limiter_settings(FREQUENCY_HZ)
                    .expect("the test's axes")
                    .start(),
                planned_s: plan.duration_s,
                steps: ((plan.duration_s + after_end_s) / DT).ceil() as i64,
                idle_steps: idle_steps(axes),
                stuck_below,
                pose: PlanarPose::IDENTITY,
                now_ns: 0,
            }
        }

        /// This run with the base rolling ahead at `speed` (m/s) as the move
        /// starts, as on a move admitted the moment a leader's stream ends: the
        /// limiter held at `speed` over two seconds of steps before the start,
        /// longer than its ramp to `speed` takes, the base where it stands.
        fn rolling(mut self, speed: f64) -> Self {
            let roll = PlanarTwist::new(speed, 0.0, 0.0).expect("a finite speed");
            for step in -40..=0 {
                let now_ns = step * STEP_NS;
                self.limiter.take_setpoint(roll, now_ns);
                self.limiter.tick(now_ns);
            }
            assert_eq!(self.limiter.last_velocity(), roll, "the limiter at {speed}");
            self
        }

        /// Whether the run has not yet reached its horizon.
        fn before_horizon(&self) -> bool {
            self.now_ns < self.steps * STEP_NS
        }

        /// One step: the move's command at the pose, the limiter at the velocity
        /// of its last step, and the base moved by what the limiter executes past
        /// its deadband, which this gives.
        fn step(&mut self) -> PlanarTwist {
            self.now_ns += STEP_NS;
            let command = self
                .controller
                .command(self.pose, self.limiter.last_velocity(), DT);
            self.limiter.take_setpoint(command, self.now_ns);
            let executed = self.limiter.tick(self.now_ns).unwrap_or(PlanarTwist::ZERO);
            self.pose = moved(self.pose, executed, self.stuck_below, DT);
            executed
        }

        /// Whether, at or after the planned end, the base rests within both
        /// tolerances.
        fn settled(&self) -> bool {
            self.now_ns >= nanoseconds(self.planned_s)
                && self.limiter.last_velocity() == PlanarTwist::ZERO
                && self.controller.within_tolerances(self.pose)
        }

        /// Steps the run until, at or after the planned end, the base rests
        /// within both tolerances: unsettled once it stands outside them
        /// executing 0 on both axes for more than its idle steps in a row, or at
        /// the horizon.
        fn settle(mut self) -> Result<(), Unsettled> {
            let mut idle = 0;
            while self.before_horizon() {
                let executed = self.step();
                let outside = !self.controller.within_tolerances(self.pose);
                idle = if outside && executed == PlanarTwist::ZERO {
                    idle + 1
                } else {
                    0
                };
                if idle > self.idle_steps {
                    return Err(Unsettled::Idle(self.pose));
                }
                if self.settled() {
                    return Ok(());
                }
            }
            Err(Unsettled::Late(self.pose))
        }

        /// The farthest pose the base reaches the way it first moves along the
        /// axis `along` of a velocity: the pose before the step at which the
        /// limiter's velocity along it comes to 0 or turns the other way, as it
        /// does once the leg ends, whether the base comes to rest or the next leg
        /// turns it back. None when it does not move along the axis by the
        /// horizon.
        fn farthest(mut self, along: fn(PlanarTwist) -> f64) -> Option<PlanarPose> {
            let mut way = None;
            while self.before_horizon() {
                let before = self.pose;
                let executed = along(self.step());
                way = way.or((executed != 0.0).then_some(executed.signum()));
                if way.is_some_and(|way| way * along(self.limiter.last_velocity()) <= 0.0) {
                    return Some(before);
                }
            }
            None
        }
    }

    /// Asserts that `run` through the limiter of `axes` comes to rest within its
    /// tolerances ([`LimitedRun::settle`]).
    fn assert_settles(
        axes: &BaseAxes,
        move_axes: &MoveAxes,
        stuck_below: [f64; 2],
        run: LimitedMove,
    ) {
        let moving = format!("{run:?} on {axes:?}, stuck below {stuck_below:?},");
        match LimitedRun::start(axes, move_axes, stuck_below, run).settle() {
            Ok(()) => {}
            Err(Unsettled::Idle(pose)) => {
                panic!("{moving} stands still at {pose:?} outside its tolerances")
            }
            Err(Unsettled::Late(pose)) => panic!("{moving} stands at {pose:?} at its horizon"),
        }
    }

    /// The rig's axes, with their deadbands or none, as the launcher's simulated
    /// base gives.
    fn any_rig_axes(tc: &TestCase) -> BaseAxes {
        match tc.draw(gs::booleans()) {
            true => AXES,
            false => BaseAxes {
                linear: AxisLimitsParams {
                    deadband: 0.0,
                    ..AXES.linear
                },
                angular: AxisLimitsParams {
                    deadband: 0.0,
                    ..AXES.angular
                },
            },
        }
    }

    /// A target within `reach` (m) along x and y of the robot frame, at any
    /// heading.
    fn target_within(tc: &TestCase, reach: f64) -> PlanarPose {
        pose(
            tc.draw(gs::floats().min_value(-reach).max_value(reach)),
            tc.draw(gs::floats().min_value(-reach).max_value(reach)),
            tc.draw(gs::floats().min_value(-PI).max_value(PI)),
        )
    }

    /// A move along `move_axes`: its tolerances from the finest the axes take up
    /// to 5 cm, or twice the finest, and past a half turn, its target within 3 m
    /// or within four position tolerances of the robot frame, any duration up to
    /// 60 s, and a rotate-to-heading angle from the least the node takes, twice
    /// the finest yaw, up to a half turn.
    fn drawn_move(tc: &TestCase, move_axes: &MoveAxes) -> LimitedMove {
        let finest = move_axes.finest;
        let tolerances = Tolerances {
            position: tc.draw(
                gs::floats()
                    .min_value(finest.position)
                    .max_value(0.05_f64.max(2.0 * finest.position)),
            ),
            yaw: tc.draw(gs::floats().min_value(finest.yaw).max_value(3.5)),
        };
        let reach = match tc.draw(gs::booleans()) {
            true => 3.0,
            false => 4.0 * tolerances.position,
        };
        LimitedMove {
            target: target_within(tc, reach),
            duration_s: tc.draw(gs::floats().min_value(0.0).max_value(60.0)),
            tolerances,
            rotate_to_heading_min_angle: tc
                .draw(gs::floats().min_value(move_axes.least_aim()).max_value(PI)),
        }
    }

    /// A deadband of `spec`: a whole number of steps of its acceleration or
    /// deceleration up to four, on which the limiter's ramp lands, or any up to
    /// four steps of its acceleration.
    fn drawn_deadband(tc: &TestCase, spec: AxisLimitsParams) -> f64 {
        if tc.draw(gs::booleans()) {
            let steps: u32 = tc.draw(gs::integers().min_value(0).max_value(4));
            let rate = match tc.draw(gs::booleans()) {
                true => spec.max_acceleration,
                false => spec.max_deceleration,
            };
            return f64::from(steps) * (rate / FREQUENCY_HZ);
        }
        tc.draw(
            gs::floats()
                .min_value(0.0)
                .max_value(4.0 * spec.max_acceleration * DT),
        )
    }

    // A drive toward a target 0.5 mm ahead and 0.9 mm to the left, 1.03 mm away,
    // outside the rig's finest position tolerance, 1 mm, at a bearing of 1.06
    // rad, within an aim of 1.2 rad, runs at the rig's 0.02 m/s floor, 1 mm a
    // step, and passes the target, which then lies 0.5 mm behind, within the
    // position tolerance, and 0.9 mm abeam. The base turns toward the target and
    // drives to it, and never backs up: a drive backs up only to a target behind
    // the base past its overshoot bound, 1 mm on the rig.
    #[test]
    fn a_drive_that_passes_a_target_abeam_turns_toward_it() {
        let axes = move_axes(&AXES);
        let run = LimitedMove {
            target: pose(0.0005, 0.0009, 0.0),
            duration_s: 0.0,
            tolerances: Tolerances {
                position: axes.finest.position,
                yaw: PI,
            },
            rotate_to_heading_min_angle: 1.2,
        };
        let mut limited = LimitedRun::start(&AXES, &axes, [0.0; 2], run);
        while !limited.settled() {
            assert!(
                limited.before_horizon(),
                "{run:?} stands at {:?}",
                limited.pose
            );
            let executed = limited.step();
            assert!(
                executed.linear_x() >= 0.0,
                "{run:?} backs up at {:?}",
                limited.pose
            );
        }
    }

    // A move admitted the moment a leader's stream ends starts with the limiter
    // still carrying the base ahead. At 0.5 m/s, toward a target 13 mm ahead
    // within 2 cm, the base rolls past the target and out of the tolerance: the
    // limiter brings it to rest, and it backs up to the target and rests there,
    // its heading held, the base never turning.
    #[test]
    fn a_base_rolling_past_its_target_backs_up_to_it() {
        // Faster than botshare's 0.2 m/s, so the base rolls out of the target's tolerance.
        let rolling = BaseAxes {
            linear: AxisLimitsParams {
                min_velocity: -0.5,
                max_velocity: 0.5,
                ..AXES.linear
            },
            ..AXES
        };
        let axes = move_axes(&rolling);
        let run = LimitedMove {
            target: pose(0.013, 0.0, 0.0),
            duration_s: 0.0,
            tolerances: Tolerances {
                position: 0.02,
                yaw: 0.05,
            },
            rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        };
        let mut limited = LimitedRun::start(&rolling, &axes, [0.0; 2], run).rolling(0.5);
        let mut backed_up = false;
        while !limited.settled() {
            assert!(
                limited.before_horizon(),
                "{run:?} rolling at 0.5 m/s stands at {:?}",
                limited.pose
            );
            let executed = limited.step();
            assert_eq!(
                executed.angular_z(),
                0.0,
                "{run:?} turns at {:?}",
                limited.pose
            );
            backed_up |= executed.linear_x() < 0.0;
        }
        assert!(backed_up, "{run:?} rests at {:?}", limited.pose);
    }

    /// The rig's base turning at up to 1 rad/s, at 1 rad/s^2 each way, with a
    /// deadband of 0.2 rad/s: the limiter's ramp from rest executes from its
    /// fourth step, at 0.2 rad/s.
    const DEADBAND_OF_FOUR_STEPS: BaseAxes = BaseAxes {
        angular: AxisLimitsParams {
            min_velocity: -1.0,
            max_velocity: 1.0,
            max_acceleration: 1.0,
            max_deceleration: 1.0,
            deadband: 0.2,
        },
        ..AXES
    };

    // A turn of 0.5 rad in place through a deadband of four steps of the
    // acceleration, its floor raised to just above the deadband, 0.2 rad/s: the
    // finest yaw tolerance is a step at the floor, 0.01 rad, and the stop from
    // it at 0.15, 0.1 and 0.05 rad/s, 0.015 rad, each step counted though the
    // limiter executes those below the deadband as 0. The base rests within that
    // tolerance.
    #[test]
    fn a_turn_through_a_deadband_of_several_steps_rests_within_its_tolerances() {
        let axes = move_axes(&DEADBAND_OF_FOUR_STEPS);
        assert!((axes.finest.yaw - 0.025).abs() < 1e-6, "{axes:?}");
        let run = LimitedMove {
            target: pose(0.0, 0.0, 0.5),
            duration_s: 0.0,
            tolerances: axes.finest,
            rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        };
        assert_settles(&DEADBAND_OF_FOUR_STEPS, &axes, [0.0; 2], run);
    }

    /// The rig's base turning at 1.7 rad/s^2 up and 0.85 rad/s^2 down, with a
    /// deadband of 0.17 rad/s, two steps of the acceleration and four of the
    /// deceleration at 20 Hz: the limiter's ramp from rest comes to
    /// 0.16999999999999998 rad/s on its second step, a unit in the last place
    /// below the deadband, and executes 0 there.
    const DEADBAND_ON_THE_STEP_LATTICE: BaseAxes = BaseAxes {
        angular: AxisLimitsParams {
            max_acceleration: 1.7,
            max_deceleration: 0.85,
            deadband: 0.17,
            ..AXES.angular
        },
        ..AXES
    };

    // A turn of 0.0095 rad from rest through DEADBAND_ON_THE_STEP_LATTICE at a
    // floor of 0.4 rad/s ramps until a step executes, passes its end, and comes
    // past it by at most the finest yaw tolerance: a step at the floor, 0.02 rad,
    // and the stop from it at 0.0425 rad/s a step, 0.084375 rad. The move is
    // given a yaw tolerance below the turn, finer than the node takes, so that
    // the turn runs.
    #[test]
    fn a_turn_through_a_deadband_on_the_limiters_step_lattice_moves_and_passes_its_end_within_its_finest()
     {
        let slowest = SlowestSpeeds {
            turn_rate: 0.4,
            forward: MIN_FORWARD_SPEED_M_S,
            backward: MIN_BACKWARD_SPEED_M_S,
        };
        let axes = DEADBAND_ON_THE_STEP_LATTICE.move_axes(slowest, DT);
        assert!((axes.finest.yaw - 0.104_375).abs() < 1e-12, "{axes:?}");
        let run = LimitedMove {
            target: pose(0.0, 0.0, 0.0095),
            duration_s: 0.0,
            tolerances: Tolerances {
                position: axes.finest.position,
                yaw: 0.001,
            },
            rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        };
        let past = LimitedRun::start(&DEADBAND_ON_THE_STEP_LATTICE, &axes, [0.0; 2], run)
            .farthest(|velocity| velocity.angular_z())
            .map(|farthest| farthest.yaw() - run.target.yaw());
        assert!(
            past.is_some_and(|past| (0.0..=axes.finest.yaw).contains(&past)),
            "{run:?} comes {past:?} rad past its end"
        );
    }

    // On the rig's limits, every floor at 0.5, a turn at its floor passes its end
    // by up to the finest yaw, 0.055 rad. A move asked for 4
    // s to a target 0.5 m to the left within 0.125 m and that yaw tolerance turns
    // toward the target, which then lies within the finest yaw of the heading,
    // and its drive, aimed within twice that, holds its bearing: the base rests
    // within its tolerances by TAIL_S past its planned end.
    #[test]
    fn a_drive_aimed_within_twice_the_finest_yaw_holds_its_bearing() {
        let axes = AXES;
        let slowest = SlowestSpeeds {
            turn_rate: 0.5,
            forward: 0.5,
            backward: 0.5,
        };
        let move_axes = axes.move_axes(slowest, DT);
        assert!(
            (move_axes.finest.yaw - 0.055).abs() < 1e-12,
            "{move_axes:?}"
        );
        let run = LimitedMove {
            target: pose(0.0, 0.5, 1.0),
            duration_s: 4.0,
            tolerances: Tolerances {
                position: 0.125,
                yaw: move_axes.finest.yaw,
            },
            rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        };
        let mut limited = LimitedRun::start(&axes, &move_axes, [0.0; 2], run);
        let settled_by_ns = nanoseconds(limited.planned_s + TAIL_S);
        while !limited.settled() {
            assert!(
                limited.now_ns < settled_by_ns,
                "{run:?} stands at {:?} {TAIL_S} s after its planned end",
                limited.pose
            );
            limited.step();
        }
    }

    // A turn floor of 1 urad/s on an axis without a deadband turns 50 nrad a step
    // at 20 Hz, below Spin's end: the node takes the base, its finest yaw
    // tolerance is Spin's end, and a turn of more than it runs to its end, the
    // base resting within it.
    #[test]
    fn the_finest_yaw_tolerance_is_at_least_spins_end() {
        let mut slow_turn = params();
        slow_turn.min_turn_rate_rad_s = 1e-6;
        slow_turn.angular.deadband = 0.0;
        let axes = BaseParameters::parse(&slow_turn)
            .expect("the node takes the base")
            .move_axes;
        assert_eq!(axes.finest.yaw, TURN_END_RAD);
        let without_deadband = BaseAxes {
            angular: AxisLimitsParams {
                deadband: 0.0,
                ..AXES.angular
            },
            ..AXES
        };
        for yaw in [5e-7, 1.5e-6, 1e-5, -3e-6] {
            let run = LimitedMove {
                target: pose(0.0, 0.0, yaw),
                duration_s: 0.0,
                tolerances: axes.finest,
                rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
            };
            assert_settles(&without_deadband, &axes, [0.0; 2], run);
        }
    }

    // On the rig's limits, with their deadbands or none, any move comes to rest
    // within both tolerances ([`drawn_move`], [`LimitedRun::settle`]).
    #[hegel::test]
    fn a_move_through_the_limiter_rests_within_its_tolerances(tc: TestCase) {
        let axes = any_rig_axes(&tc);
        let move_axes = move_axes(&axes);
        let run = drawn_move(&tc, &move_axes);
        assert_settles(&axes, &move_axes, [0.0; 2], run);
    }

    // While the base stands outside its tolerances, it moves again within the
    // steps its axes spend below their deadbands, and it comes to rest within its
    // tolerances ([`LimitedRun::settle`]): on the rig's limits with each
    // deadband drawn ([`drawn_deadband`]), floors from the rig's slowest speeds
    // up to the speed, each raised to just above the deadband ([`leg_floor`]),
    // on the limits the node takes ([`BaseParameters::parse`]), and any move
    // ([`drawn_move`]).
    #[hegel::test(test_cases = 500)]
    fn a_base_outside_its_tolerances_moves_again_and_rests_within_them(tc: TestCase) {
        let axes = BaseAxes {
            linear: AxisLimitsParams {
                deadband: drawn_deadband(&tc, AXES.linear),
                ..AXES.linear
            },
            angular: AxisLimitsParams {
                deadband: drawn_deadband(&tc, AXES.angular),
                ..AXES.angular
            },
        };
        let floor = |slowest: f64, fastest: f64| {
            tc.draw(gs::floats().min_value(slowest).max_value(fastest))
        };
        let slowest = SlowestSpeeds {
            turn_rate: floor(MIN_TURN_RATE_RAD_S, axes.angular.max_velocity),
            forward: floor(MIN_FORWARD_SPEED_M_S, axes.linear.max_velocity),
            backward: floor(MIN_BACKWARD_SPEED_M_S, axes.linear.max_velocity),
        };
        let Ok(taken) = BaseParameters::parse(&params_with(&axes, slowest)) else {
            tc.reject()
        };
        let run = drawn_move(&tc, &taken.move_axes);
        assert_settles(&axes, &taken.move_axes, [0.0; 2], run);
    }

    // On botshare_openarm_sim's floors, above a step of the deceleration, any move comes
    // to rest within both tolerances ([`drawn_move`]), on a base that executes
    // what the limiter gives, or one that stands still below 0.01 m/s and 0.05
    // rad/s, the turn at which Isaac Sim's botshare base stands.
    #[hegel::test]
    fn a_move_on_floors_above_a_step_of_the_deceleration_rests_within_its_tolerances(tc: TestCase) {
        let axes = platform_move_axes();
        let run = drawn_move(&tc, &axes);
        let stuck_below = match tc.draw(gs::booleans()) {
            true => [0.01, 0.05],
            false => [0.0; 2],
        };
        assert_settles(&AXES, &axes, stuck_below, run);
    }

    // A leg comes past its end by at most the finest tolerance of its axis
    // ([`LimitedRun::farthest`]), a turn also no more than Spin's end short of
    // it: on drawn speeds, accelerations, decelerations, deadbands
    // ([`drawn_deadband`]) and floors up to the speed, on the limits the node
    // takes ([`BaseParameters::parse`]), for any duration up to 60 s, a turn in
    // place through up to 3 rad or a drive ahead of up to 3 m. The move is given
    // tolerances below the leg, finer than the node takes, so that the leg runs.
    #[hegel::test(test_cases = 500)]
    fn a_leg_comes_to_rest_past_its_end_within_its_finest_tolerance(tc: TestCase) {
        let axis = |fastest: f64| {
            let speed = tc.draw(gs::floats().min_value(fastest / 10.0).max_value(fastest));
            let spec = AxisLimitsParams {
                min_velocity: -speed,
                max_velocity: speed,
                max_acceleration: tc.draw(gs::floats().min_value(0.5).max_value(5.0)),
                max_deceleration: tc.draw(gs::floats().min_value(0.5).max_value(5.0)),
                deadband: 0.0,
            };
            AxisLimitsParams {
                deadband: drawn_deadband(&tc, spec),
                ..spec
            }
        };
        let (linear, angular) = (axis(1.0), axis(3.0));
        let floor = |spec: AxisLimitsParams| {
            tc.draw(
                gs::floats()
                    .min_value(spec.max_velocity / 100.0)
                    .max_value(spec.max_velocity),
            )
        };
        let slowest = SlowestSpeeds {
            turn_rate: floor(angular),
            forward: floor(linear),
            backward: floor(linear),
        };
        let drawn = BaseParams {
            rotate_to_heading_min_angle_rad: PI,
            ..params_with(&BaseAxes { linear, angular }, slowest)
        };
        let Ok(taken) = BaseParameters::parse(&drawn) else {
            tc.reject()
        };
        let finest = taken.move_axes.finest;
        let turning = tc.draw(gs::booleans());
        let target = match turning {
            true => {
                let yaw: f64 = tc.draw(gs::floats().min_value(1e-5).max_value(3.0));
                pose(0.0, 0.0, if tc.draw(gs::booleans()) { yaw } else { -yaw })
            }
            false => pose(
                tc.draw(gs::floats().min_value(1e-6).max_value(3.0)),
                0.0,
                0.0,
            ),
        };
        let run = LimitedMove {
            target,
            duration_s: tc.draw(gs::floats().min_value(0.0).max_value(60.0)),
            tolerances: Tolerances {
                position: 1e-9,
                yaw: 1e-9,
            },
            rotate_to_heading_min_angle: PI,
        };
        let along: fn(PlanarTwist) -> f64 = match turning {
            true => |velocity| velocity.angular_z(),
            false => |velocity| velocity.linear_x(),
        };
        let farthest = LimitedRun::start(&taken.axes, &taken.move_axes, [0.0; 2], run)
            .farthest(along)
            .unwrap_or_else(|| panic!("{run:?} on {:?} does not move", taken.axes));
        let (past, most, least) = match turning {
            true => (
                target.yaw().signum() * normalize_angle(farthest.yaw() - target.yaw()),
                finest.yaw,
                -TURN_END_RAD,
            ),
            false => (farthest.x() - target.x(), finest.position, 0.0),
        };
        assert!(
            past >= least && past <= most + 1e-12,
            "{run:?} on {:?} comes {past} past its end, the finest {most}",
            taken.axes
        );
    }

    // A move that starts while the limiter still carries the base ahead brings
    // that speed down at the deceleration before its turn starts, as it brings
    // down a leg of its own.
    #[test]
    fn a_move_started_rolling_ahead_winds_the_roll_down_before_it_turns() {
        let target = pose(0.0, 0.0, 1.57);
        let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 0.0);
        let rolling = PlanarTwist::new(0.3, 0.0, 0.0).unwrap();
        let mut controller = rig_controller(target, plan, TOLERANCES);
        let first = controller.command(PlanarPose::IDENTITY, rolling, DT);
        assert_eq!(first.angular_z(), 0.0, "{first:?}");
        assert!(
            (first.linear_x() - (0.3 - LINEAR.deceleration * DT)).abs() < 1e-12,
            "{first:?}"
        );
    }

    // A move that has not completed by the end of its settle timeout names each
    // tolerance the base stands past with its value, then what to do by how the
    // base stands, each value to send the least that takes where the base stands,
    // rounded up.
    #[test]
    fn an_unsettled_move_names_the_bounds_it_misses_and_what_to_do() {
        let controller = fastest_move_to(pose(2.0, 0.0, 0.0));
        let still = PlanarTwist::ZERO;
        let creeping = PlanarTwist::new(0.004, 0.0, 0.0).expect("a finite twist");
        let driving = PlanarTwist::new(0.05, 0.0, 0.0).expect("a finite twist");
        let ramping = PlanarTwist::new(0.001, 0.0, 0.0).expect("a finite twist");
        assert_eq!(
            controller.unsettled(pose(1.9636, 0.0, 0.0), still, still, Stillness::AtRest),
            "the base stands 0.036 m and 0.000 rad from the target at the end of its settle timeout, \
             past settle_position_tolerance_m 0.020, with the base at rest: send a \
             settle_position_tolerance_m of at least 0.0364"
        );
        assert_eq!(
            controller.unsettled(pose(1.95, 0.0, 0.05), still, still, Stillness::AtRest),
            "the base stands 0.050 m and 0.050 rad from the target at the end of its settle timeout, \
             past settle_position_tolerance_m 0.020 and past settle_orientation_tolerance_rad 0.030, \
             with the base at rest: send a settle_position_tolerance_m of at least 0.05 and a \
             settle_orientation_tolerance_rad of at least 0.05"
        );
        assert_eq!(
            controller.unsettled(pose(1.95, 0.0, 0.0), still, creeping, Stillness::Moving),
            "the base stands 0.050 m and 0.000 rad from the target at the end of its settle timeout, \
             past settle_position_tolerance_m 0.020, while the base has not come to rest, measuring \
             0.004 m/s along x and 0.000 rad/s: send a longer settle_timeout_s, or a \
             settle_position_tolerance_m of at least 0.05"
        );
        assert_eq!(
            controller.unsettled(pose(1.99, 0.0, 0.0), creeping, creeping, Stillness::Moving),
            "the base stands 0.010 m and 0.000 rad from the target at the end of its settle timeout, \
             within both tolerances, while the base has not come to rest, measuring 0.004 m/s along \
             x and 0.000 rad/s: send a longer settle_timeout_s"
        );
        assert_eq!(
            controller.unsettled(pose(1.964, 0.0, 0.0), driving, still, Stillness::Held),
            "the base stands 0.036 m and 0.000 rad from the target at the end of its settle timeout, \
             past settle_position_tolerance_m 0.020, and the base rests while move_base drives it at \
             0.050 m/s along x and 0.000 rad/s, so something holds it, such as an obstacle: clear its \
             way and send the move again"
        );
        assert_eq!(
            controller.unsettled(pose(1.99, 0.0, 0.0), driving, still, Stillness::Held),
            "the base stands 0.010 m and 0.000 rad from the target at the end of its settle timeout, \
             within both tolerances, and the base rests while move_base drives it at 0.050 m/s along \
             x and 0.000 rad/s, so something holds it, such as an obstacle: clear its way and send \
             the move again"
        );
        assert_eq!(
            controller.unsettled(pose(1.99, 0.0, 0.0), ramping, still, Stillness::BetweenLegs),
            "the base stands 0.010 m and 0.000 rad from the target at the end of its settle timeout, \
             within both tolerances, and the base rests at the start or the end of a leg of \
             move_base, its command 0.001 m/s along x and 0.000 rad/s: send a longer settle_timeout_s"
        );
    }
}
