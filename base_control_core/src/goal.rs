//! The base_motion goals, checked in the order base_motion states: each goal's fields
//! parsed off the wire ([`DriveGoal`], [`MoveGoal`], each request as base_motion carries
//! it), every value the base takes or the refusal (`rejected`) naming the value it does
//! not; then the goal placed by the robot's tree, refused with the lookup's failure kind
//! where the tree cannot place it, and its placed value held to the floor plane and to the
//! base's limits, each refused with `rejected` naming the value as placed and what to send;
//! then the goal admitted on the base's state, which claims the base's move slot for it
//! ([`admit_drive`], [`admit_move`]). An admitted goal goes with its claim and its context to
//! the control loop ([`start_drive`], [`start_move`]), and a node declares the handler of each
//! action over its generated module ([`base_motion_handlers!`](crate::base_motion_handlers)).

use std::ops::ControlFlow;
use std::time::SystemTime;

use control_core::geometry::{
    GeometryError, PLANAR_TOLERANCE, Pose, Stamped, Twist, target_off_the_floor,
};
use control_core::move_seconds::{MAX_MOVE_DURATION_S, MoveSeconds};
use control_core::move_slot::MoveSlot;
use control_core::node_clock::RuntimeClock;
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{Placer, Unplaced};
use control_core::time::nanoseconds;
use control_core::twist::PlanarTwist;
use frame_tree::arithmetic::normalize_angle;
use tracing::error;

use crate::config::{AxisSpec, BaseAxes, BaseConfig};
use crate::control::{AcceptedGoal, Event, EventSender};
use crate::failure::{Failure, FailureKind, TargetFailure};
use crate::move_control::{DriveSteering, MoveAxes, MovePlan, Tolerances, plan_move};
use crate::port::BasePort;
use crate::status::{Admitted, BaseStatus};
use crate::transforms::{ODOMETRY_FRAME, odometry_frame};

/// What to send in place of a velocity off the floor plane, or along y on a
/// differential base, as base_motion says.
const FLOOR_VELOCITY: &str = "send a velocity in the robot frame of [vx, vy, 0] and [0, 0, wz], \
                              with vy 0 on a differential base";

/// A drive_base goal as base_motion carries it: the velocity, how long (s) to
/// hold it once the command reaches it, and how long (s) the base may take to
/// rest once the command reaches 0.
#[derive(Debug)]
pub struct DriveGoal {
    pub velocity: GoalVelocity,
    pub hold_duration_s: f64,
    pub settle_timeout_s: f64,
}

/// drive_base's velocity: in `frame` at `timestamp`, the robot frame and the
/// latest time for none, its linear_velocity (m/s) and its angular_velocity
/// (rad/s).
#[derive(Debug)]
pub struct GoalVelocity {
    pub frame: Option<String>,
    pub timestamp: Option<SystemTime>,
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
}

/// A move_base goal as base_motion carries it: the target, the duration asked
/// for (s), the tolerances of its settle (m, rad), and how long (s) the base
/// may stand outside them after the planned end.
#[derive(Debug)]
pub struct MoveGoal {
    pub target: GoalTarget,
    pub duration_s: f64,
    pub settle_position_tolerance_m: f64,
    pub settle_orientation_tolerance_rad: f64,
    pub settle_timeout_s: f64,
}

/// move_base's target: in `frame` at `timestamp`, the robot frame and the
/// latest time for none, its position (m) and its orientation, a unit
/// quaternion [x, y, z, w].
#[derive(Debug)]
pub struct GoalTarget {
    pub frame: Option<String>,
    pub timestamp: Option<SystemTime>,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// A drive_base goal's fields: the velocity in its frame at its time, how long
/// (ns) to hold it once the command reaches it, and how long (ns) the base may
/// take to rest once the command reaches 0.
#[derive(Clone, Debug, PartialEq)]
struct DriveFields {
    velocity: Stamped<Twist>,
    hold_duration_ns: i64,
    settle_timeout_ns: i64,
}

/// A drive_base goal: the velocity to hold in the robot frame, for how long
/// (ns) once the command reaches it, and how long (ns) the base may take to
/// rest once the command reaches 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriveRequest {
    pub velocity: PlanarTwist,
    pub hold_duration_ns: i64,
    pub settle_timeout_ns: i64,
}

/// A move_base goal's fields: the target in its frame at its time, the
/// duration asked for (s), the tolerances, and how long (ns) the base may
/// stand outside them after the planned end.
#[derive(Clone, Debug, PartialEq)]
struct MoveFields {
    target: Stamped<Pose>,
    duration_s: f64,
    tolerances: Tolerances,
    settle_timeout_ns: i64,
}

/// A move_base goal: the target in odom, its motion planned at the base's
/// limits over the duration asked for, from where the robot frame stands at
/// acceptance, the tolerances, and how long (ns) the base may stand outside
/// them after the planned end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveRequest {
    pub target: PlanarPose,
    pub plan: MovePlan,
    pub tolerances: Tolerances,
    pub settle_timeout_ns: i64,
    /// How the drive holds its target ([`MoveAxes::steering`]).
    pub steering: DriveSteering,
}

/// The velocity `value` of `field`, placed in the robot frame, within `range`
/// of describe_base's `limits`.
fn within_range(field: &str, value: f64, limits: &str, range: &AxisSpec) -> Result<f64, String> {
    if (range.min_velocity..=range.max_velocity).contains(&value) {
        return Ok(value);
    }
    Err(format!(
        "{field}, placed in the robot frame, is {value}, outside the base's {limits} of {} to {}: \
         send a velocity within them",
        range.min_velocity, range.max_velocity
    ))
}

/// The refusal of a velocity that, placed in the robot frame, moves off the
/// floor plane.
pub fn velocity_off_the_floor(refusal: &GeometryError) -> String {
    match refusal {
        GeometryError::Vertical { z } => format!(
            "the velocity's linear_velocity, placed in the robot frame, moves {z} m/s along z: \
             {FLOOR_VELOCITY}"
        ),
        GeometryError::TiltingTurn { x, y } => format!(
            "the velocity's angular_velocity, placed in the robot frame, turns {x} rad/s about x \
             and {y} rad/s about y: {FLOOR_VELOCITY}"
        ),
        other => format!("the velocity, placed in the robot frame: {other}"),
    }
}

/// `pose` on the floor plane as the control loop steers by it, its heading
/// wrapped.
fn floor_pose(pose: PlanarPose) -> PlanarPose {
    PlanarPose::new(pose.x(), pose.y(), normalize_angle(pose.yaw()))
        .expect("a finite heading wraps to a finite heading")
}

/// A drive_base goal's fields off the wire, its velocity in the frame
/// `placer` reads the goal's frame as.
fn drive_fields(data: &DriveGoal, placer: &Placer) -> Result<DriveFields, String> {
    let hold_duration_s =
        MoveSeconds::positive_from_wire("hold_duration_s", data.hold_duration_s)?.get();
    let settle_timeout_s = MoveSeconds::from_wire("settle_timeout_s", data.settle_timeout_s)?.get();
    let velocity = &data.velocity;
    let velocity = Twist::parse(velocity.linear_velocity, velocity.angular_velocity)
        .and_then(|twist| {
            Stamped::parse(
                placer.frame_of(velocity.frame.as_deref()),
                velocity.timestamp,
                twist,
            )
        })
        .map_err(|e| format!("the velocity: {e}"))?;
    Ok(DriveFields {
        velocity,
        hold_duration_ns: nanoseconds(hold_duration_s),
        settle_timeout_ns: nanoseconds(settle_timeout_s),
    })
}

/// The drive_base goal of `fields`, its velocity `placed` in the robot frame:
/// on the floor plane, with no y past base_motion's 1e-9 of 0, the band of z
/// and of the tilt ([`PLANAR_TOLERANCE`]), and each axis within
/// describe_base's limits along `axes`. A y within the band is taken as 0.
fn drive_request(
    fields: DriveFields,
    placed: Twist,
    axes: &BaseAxes,
) -> Result<DriveRequest, String> {
    let planar = placed
        .planar()
        .map_err(|refusal| velocity_off_the_floor(&refusal))?;
    let y = planar.linear_y();
    if y.abs() > PLANAR_TOLERANCE {
        return Err(format!(
            "the velocity's linear_velocity, placed in the robot frame, moves {y} m/s along y: \
             {FLOOR_VELOCITY}"
        ));
    }
    let x = within_range(
        "the velocity's linear_velocity x",
        planar.linear_x(),
        "linear_limits along x",
        &axes.linear,
    )?;
    let turn = within_range(
        "the velocity's angular_velocity z",
        planar.angular_z(),
        "angular_limits",
        &axes.angular,
    )?;
    Ok(DriveRequest {
        velocity: PlanarTwist::new(x, 0.0, turn).expect("placed axes are finite"),
        hold_duration_ns: fields.hold_duration_ns,
        settle_timeout_ns: fields.settle_timeout_ns,
    })
}

/// A move_base goal's tolerance `field` off the wire: above 0, and none that
/// `finer` finds finer than the finest the base takes at its `limits`, which
/// a refusal shows as `shown` ([`MoveAxes::finer_position`],
/// [`MoveAxes::finer_yaw`]).
fn settle_tolerance(
    field: &str,
    value: f64,
    finer: impl Fn(f64) -> bool,
    shown: f64,
    limits: &str,
) -> Result<f64, String> {
    let value = PositiveFinite::parse_field(field, value)?.get();
    if finer(value) {
        return Err(format!(
            "{field} must be at least {shown}, the finest the base takes at its {limits}, got \
             {value}"
        ));
    }
    Ok(value)
}

/// A move_base goal's fields off the wire, its target in the frame `placer`
/// reads the goal's frame as, its tolerances no finer than the finest along
/// `axes`.
fn move_fields(data: &MoveGoal, placer: &Placer, axes: &MoveAxes) -> Result<MoveFields, String> {
    let duration_s = MoveSeconds::from_wire("duration_s", data.duration_s)?.get();
    let tolerances = Tolerances {
        position: settle_tolerance(
            "settle_position_tolerance_m",
            data.settle_position_tolerance_m,
            |position| axes.finer_position(position),
            axes.shown_finest_position(),
            "linear_limits, min_forward_speed_m_s and min_backward_speed_m_s",
        )?,
        yaw: settle_tolerance(
            "settle_orientation_tolerance_rad",
            data.settle_orientation_tolerance_rad,
            |yaw| axes.finer_yaw(yaw),
            axes.shown_finest_yaw(),
            "angular_limits and min_turn_rate_rad_s",
        )?,
    };
    let settle_timeout_s = MoveSeconds::from_wire("settle_timeout_s", data.settle_timeout_s)?.get();
    let target = &data.target;
    let target = Pose::parse(target.position, target.orientation)
        .and_then(|pose| {
            Stamped::parse(
                placer.frame_of(target.frame.as_deref()),
                target.timestamp,
                pose,
            )
        })
        .map_err(|e| format!("the target: {e}"))?;
    Ok(MoveFields {
        target,
        duration_s,
        tolerances,
        settle_timeout_ns: nanoseconds(settle_timeout_s),
    })
}

/// The move_base goal of `fields`, its target placed `in_odometry` and, where
/// the robot frame stands now, `from_robot`: on the floor plane, its motion
/// planned along `axes` from the robot frame, its drive steered by its yaw
/// tolerance and `rotate_to_heading_min_angle` (rad) ([`MoveAxes::steering`]),
/// and refused when its plan takes longer than 60 s, which the fastest move
/// to a far target does on a slow base.
fn move_request(
    fields: MoveFields,
    in_odometry: Pose,
    from_robot: Pose,
    axes: &MoveAxes,
    rotate_to_heading_min_angle: f64,
) -> Result<MoveRequest, String> {
    let on_the_floor = |pose: Pose| {
        pose.planar()
            .map(floor_pose)
            .map_err(|refusal| target_off_the_floor(&refusal, ODOMETRY_FRAME))
    };
    let target = on_the_floor(in_odometry)?;
    let plan = plan_move(
        on_the_floor(from_robot)?,
        fields.tolerances.position,
        axes.linear,
        axes.angular,
        fields.duration_s,
    );
    if plan.duration_s > MAX_MOVE_DURATION_S {
        return Err(format!(
            "the move to the target takes {:.1} s at the base's limits, more than \
             {MAX_MOVE_DURATION_S:.0} s: split it into moves to nearer targets",
            plan.duration_s
        ));
    }
    Ok(MoveRequest {
        target,
        plan,
        tolerances: fields.tolerances,
        settle_timeout_ns: fields.settle_timeout_ns,
        steering: axes.steering(fields.tolerances.yaw, rotate_to_heading_min_angle),
    })
}

fn rejected(reason: String) -> TargetFailure {
    Failure::new(FailureKind::Rejected, reason).into()
}

/// A drive_base goal off the wire: its fields, its velocity placed in the
/// robot frame by `placer`, then held to the base's limits.
fn drive(
    data: &DriveGoal,
    config: &BaseConfig,
    placer: &Placer,
) -> Result<DriveRequest, TargetFailure> {
    let fields = drive_fields(data, placer).map_err(rejected)?;
    let placed = placer
        .place_velocity_now(&fields.velocity)
        .map_err(|e| Unplaced::of("the velocity", &e))?;
    drive_request(fields, placed, &config.axes).map_err(rejected)
}

/// A move_base goal off the wire: its fields, its target placed by `placer` in
/// odom and in the robot frame, then held to the floor plane and planned.
fn movement(
    data: &MoveGoal,
    config: &BaseConfig,
    placer: &Placer,
) -> Result<MoveRequest, TargetFailure> {
    let fields = move_fields(data, placer, &config.move_axes).map_err(rejected)?;
    let unplaced = |e| Unplaced::of("the target", &e);
    let in_odometry = placer
        .place_in_now(&fields.target, &odometry_frame())
        .map_err(unplaced)?
        .value;
    let from_robot = placer.place_now(&fields.target).map_err(unplaced)?.value;
    move_request(
        fields,
        in_odometry,
        from_robot,
        &config.move_axes,
        config.rotate_to_heading_min_angle_rad,
    )
    .map_err(rejected)
}

/// The goal's request parsed and placed by `place`, then the base's move slot
/// claimed for it at the time the node's `clock` reads, or the refusal. The
/// odometry the robot's tree places by is read before the placement, and the
/// goal is admitted on it: the control loop fails a goal whose odometry
/// started over since ([`BaseStatus::odometry_start`]).
fn admit<R>(
    place: impl FnOnce() -> Result<R, TargetFailure>,
    status: &BaseStatus,
    slot: &MoveSlot,
    clock: RuntimeClock,
) -> Result<(R, Admitted), TargetFailure> {
    let placed_by = status.odometry_start();
    let request = place()?;
    let admitted = status.admit(clock().ok(), placed_by, slot)?;
    Ok((request, admitted))
}

/// Admit a drive_base goal off the wire: its fields parsed, its velocity placed in the robot
/// frame by `placer` and held to the base's limits, then the base's move slot claimed for it
/// on the base's state at the time the node's `clock` reads, giving the request and its claim,
/// or the refusal. The odometry the robot's tree places by is read before the placement, and
/// the goal is admitted on it ([`BaseStatus::odometry_start`]).
pub fn admit_drive(
    goal: &DriveGoal,
    config: &BaseConfig,
    placer: &Placer,
    status: &BaseStatus,
    slot: &MoveSlot,
    clock: RuntimeClock,
) -> Result<(DriveRequest, Admitted), TargetFailure> {
    admit(|| drive(goal, config, placer), status, slot, clock)
}

/// Admit a move_base goal off the wire: its fields parsed, its target placed by `placer` in
/// odom and in the robot frame, held to the floor plane and planned, then the base's move slot
/// claimed for it as [`admit_drive`] claims it, giving the request and its claim, or the
/// refusal.
pub fn admit_move(
    goal: &MoveGoal,
    config: &BaseConfig,
    placer: &Placer,
    status: &BaseStatus,
    slot: &MoveSlot,
    clock: RuntimeClock,
) -> Result<(MoveRequest, Admitted), TargetFailure> {
    admit(|| movement(goal, config, placer), status, slot, clock)
}

/// Hand an admitted drive_base goal with its claim to the control loop over `events`, with
/// `ctx`, the goal's context, which the control loop ends: `Break` once the control loop has
/// ended, which the handler's serving ends on, logged as
/// `drive_base: the control loop is not running`.
pub async fn start_drive<P: BasePort>(
    events: &EventSender<P>,
    (request, claim): (DriveRequest, Admitted),
    ctx: P::DriveContext,
) -> ControlFlow<()> {
    let goal = AcceptedGoal::Drive {
        request,
        ctx: Box::new(ctx),
        claim,
    };
    start(events, "drive_base", goal).await
}

/// Hand an admitted move_base goal with its claim to the control loop over `events`, with
/// `ctx`, the goal's context, which the control loop ends and gives its feedback: `Break` once
/// the control loop has ended, as [`start_drive`], logged as
/// `move_base: the control loop is not running`.
pub async fn start_move<P: BasePort>(
    events: &EventSender<P>,
    (request, claim): (MoveRequest, Admitted),
    ctx: P::MoveContext,
) -> ControlFlow<()> {
    let goal = AcceptedGoal::Move {
        request,
        ctx: Box::new(ctx),
        claim,
    };
    start(events, "move_base", goal).await
}

/// Hand `goal`, accepted by `action`'s handler, to the control loop over `events`: `Break`
/// once the control loop has ended, logged.
async fn start<P: BasePort>(
    events: &EventSender<P>,
    action: &str,
    goal: AcceptedGoal<P>,
) -> ControlFlow<()> {
    if events.send(Event::Goal(goal)).await.is_err() {
        error!("{action}: the control loop is not running");
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

/// Declares a node's handlers of base_motion's drive_base and move_base goals.
///
/// Input: the node's wrapper of a generated goal context, the node's port, the node's clock,
/// and the generated module of each action, as the node has `use`d them:
///
/// ```text
/// base_control_core::base_motion_handlers! {
///     context: Generated,
///     port: Port,
///     clock: clock::now_ns,
///     drive_base: drive_base,
///     move_base: move_base,
/// }
/// ```
///
/// Emits `run_drive_base` and `run_move_base`. Each handler exposes its action, takes each
/// goal's fields off the wire as this crate parses them, field for field ([`DriveGoal`],
/// [`MoveGoal`]), admits it ([`admit_drive`], [`admit_move`]), answers a refusal in the
/// action's failure kinds, and hands an admitted goal with its claim on the base to the
/// control loop, its generated context behind this crate's context traits ([`start_drive`],
/// [`start_move`]). A handler returns once its handle stops or the control loop has ended.
/// The two generated action modules carry distinct types with an identical surface, and each
/// gets its handler.
///
/// Needs: in each action's module, the generated `ActionHandle`, `GoalContext`,
/// `GoalDecision`, `FailureKind` and `GoalRequestData`; the node's port a [`BasePort`] whose
/// contexts are the node's wrapper of each generated one
/// ([`base_goal_contexts!`](crate::base_goal_contexts)); the clock a [`RuntimeClock`]; the
/// node's dependency `peppygen` under that name, as the path `::peppygen` names it where the
/// macro expands.
#[macro_export]
macro_rules! base_motion_handlers {
    (
        context: $context:ident,
        port: $port:ty,
        clock: $clock:path,
        drive_base: $drive:ident,
        move_base: $move:ident $(,)?
    ) => {
        $crate::base_motion_handlers!(@handler
            /// Expose `drive_base`: each goal off the wire, its fields as base_control_core
            /// parses them, field for field, placed by `placer` and held to the base's limits,
            /// then admitted on the base's state at the time the node's clock reads. The
            /// admitted request and claim pass out of the decider, which the generated handle
            /// calls once per goal, and go to the control loop over `events` as
            /// `AcceptedGoal::Drive`, the generated context behind base_control_core's context
            /// traits. Returns once the action's handle stops or the control loop has ended.
            run_drive_base: $drive, $context, $port, $clock, admit_drive, start_drive,
            |d| $crate::goal::DriveGoal {
                velocity: $crate::goal::GoalVelocity {
                    frame: d.velocity.frame.clone(),
                    timestamp: d.velocity.timestamp,
                    linear_velocity: d.velocity.linear_velocity,
                    angular_velocity: d.velocity.angular_velocity,
                },
                hold_duration_s: d.hold_duration_s,
                settle_timeout_s: d.settle_timeout_s,
            }
        );
        $crate::base_motion_handlers!(@handler
            /// Expose `move_base`: each goal off the wire, its fields as base_control_core
            /// parses them, field for field, placed by `placer`, held to the floor plane and
            /// planned, then admitted on the base's state at the time the node's clock reads.
            /// The admitted request and claim pass out of the decider, which the generated
            /// handle calls once per goal, and go to the control loop over `events` as
            /// `AcceptedGoal::Move`, the generated context behind base_control_core's context
            /// traits. Returns once the action's handle stops or the control loop has ended.
            run_move_base: $move, $context, $port, $clock, admit_move, start_move,
            |d| $crate::goal::MoveGoal {
                target: $crate::goal::GoalTarget {
                    frame: d.target.frame.clone(),
                    timestamp: d.target.timestamp,
                    position: d.target.position,
                    orientation: d.target.orientation,
                },
                duration_s: d.duration_s,
                settle_position_tolerance_m: d.settle_position_tolerance_m,
                settle_orientation_tolerance_rad: d.settle_orientation_tolerance_rad,
                settle_timeout_s: d.settle_timeout_s,
            }
        );
    };
    (@handler
        $(#[$doc:meta])*
        $run:ident: $action:ident, $context:ident, $port:ty, $clock:path, $admit:ident,
        $start:ident, |$data:ident| $goal:expr
    ) => {
        $(#[$doc])*
        pub async fn $run(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            config: ::std::sync::Arc<$crate::config::BaseConfig>,
            placer: ::std::sync::Arc<$crate::__private::control_core::robot_tree::Placer>,
            status: $crate::status::BaseStatus,
            slot: $crate::__private::control_core::move_slot::MoveSlot,
            events: $crate::control::EventSender<$port>,
        ) -> ::peppygen::Result<()> {
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            $crate::__private::control_core::serving::serve_goals(
                async move |accepted_goal| {
                    handle
                        .handle_goal_next_request(|req| {
                            let $data = &req.data;
                            let goal = $goal;
                            let admitted = $crate::goal::$admit(
                                &goal, &config, &placer, &status, &slot, $clock,
                            )
                            .map_err(|refusal| refusal.for_member($action::FailureKind::parse));
                            Ok(accepted_goal.decide(
                                admitted,
                                $action::GoalDecision::accept,
                                $action::GoalDecision::refuse,
                            ))
                        })
                        .await
                },
                async move |goal, ctx| $crate::goal::$start(&events, goal, $context(ctx)).await,
            )
            .await
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::{FRAC_PI_2, PI};
    use std::sync::Arc;
    use std::time::Duration;

    use control_core::node_clock::NodeClock;
    use control_core::odometry::WheelSetpoint;
    use control_core::port::PortError;
    use control_core::robot_tree::RobotTree;
    use frame_tree::arithmetic::{quaternion_of_yaw, rotate};
    use frame_tree::{MovingMessage, Publisher, StaticMessage, TransformRecord};
    use tokio::sync::mpsc;

    use crate::config::{BaseParameters, SlowestSpeeds};
    use crate::port::{BaseState, DriveState, FinalPose, GoalContext, MoveFeedback};
    use crate::test_rig::{
        AXES, MIN_BACKWARD_SPEED_M_S, MIN_FORWARD_SPEED_M_S, ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        SMOOTHING_FREQUENCY_HZ, botshare_sim_move_axes, move_axes, params, placer,
    };
    use crate::transforms::{ROBOT_FRAME, robot_frame};

    const IDENTITY: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

    fn drive_goal(
        linear_velocity: [f64; 3],
        angular_velocity: [f64; 3],
        hold_duration_s: f64,
        settle_timeout_s: f64,
    ) -> DriveGoal {
        DriveGoal {
            velocity: GoalVelocity {
                frame: None,
                timestamp: None,
                linear_velocity,
                angular_velocity,
            },
            hold_duration_s,
            settle_timeout_s,
        }
    }

    /// The drive_base goal of these fields in the robot frame, where the
    /// velocity places as it is given.
    fn drive(
        linear_velocity: [f64; 3],
        angular_velocity: [f64; 3],
        hold_duration_s: f64,
        settle_timeout_s: f64,
    ) -> Result<DriveRequest, String> {
        let fields = drive_fields(
            &drive_goal(
                linear_velocity,
                angular_velocity,
                hold_duration_s,
                settle_timeout_s,
            ),
            &placer(),
        )?;
        let placed = *fields.velocity.value();
        drive_request(fields, placed, &AXES)
    }

    fn move_goal(
        position: [f64; 3],
        orientation: [f64; 4],
        duration_s: f64,
        settle_timeout_s: f64,
    ) -> MoveGoal {
        MoveGoal {
            target: GoalTarget {
                frame: None,
                timestamp: None,
                position,
                orientation,
            },
            duration_s,
            settle_position_tolerance_m: 0.02,
            settle_orientation_tolerance_rad: 0.03,
            settle_timeout_s,
        }
    }

    /// The move_base goal of `data` along `axes` with the robot frame at
    /// odom's origin, where the target places in odom and in the robot frame
    /// as it is given.
    fn move_along(axes: &MoveAxes, data: &MoveGoal) -> Result<MoveRequest, String> {
        let fields = move_fields(data, &placer(), axes)?;
        let placed = *fields.target.value();
        move_request(
            fields,
            placed,
            placed,
            axes,
            ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        )
    }

    /// The move_base goal of `data` along `axes`, floored at the rig's
    /// slowest speeds ([`move_along`]).
    fn move_with(axes: &BaseAxes, data: &MoveGoal) -> Result<MoveRequest, String> {
        move_along(&move_axes(axes), data)
    }

    fn movement(
        position: [f64; 3],
        duration_s: f64,
        settle_timeout_s: f64,
    ) -> Result<MoveRequest, String> {
        move_with(
            &AXES,
            &move_goal(position, IDENTITY, duration_s, settle_timeout_s),
        )
    }

    #[test]
    fn a_drive_within_the_axes_ranges_is_taken() {
        let request =
            drive([-0.5, 0.0, 0.0], [0.0, 0.0, 1.5], 60.0, 2.0).expect("within the ranges");
        assert_eq!(request.velocity, PlanarTwist::new(-0.5, 0.0, 1.5).unwrap());
        assert_eq!(request.hold_duration_ns, 60_000_000_000);
        assert_eq!(request.settle_timeout_ns, 2_000_000_000);
    }

    #[test]
    fn a_drive_outside_an_axis_range_is_refused_naming_the_value_and_the_range() {
        assert_eq!(
            drive([0.6, 0.0, 0.0], [0.0; 3], 1.0, 1.0),
            Err(
                "the velocity's linear_velocity x, placed in the robot frame, is 0.6, outside the \
                 base's linear_limits along x of -0.5 to 0.5: send a velocity within them"
                    .to_string()
            )
        );
        assert_eq!(
            drive([0.0; 3], [0.0, 0.0, -1.6], 1.0, 1.0),
            Err(
                "the velocity's angular_velocity z, placed in the robot frame, is -1.6, outside \
                 the base's angular_limits of -1.5 to 1.5: send a velocity within them"
                    .to_string()
            )
        );
        let not_finite = drive([f64::NAN, 0.0, 0.0], [0.0; 3], 1.0, 1.0).unwrap_err();
        assert!(
            not_finite
                .starts_with("the velocity: a twist must be finite: got linear_velocity x NaN"),
            "{not_finite}"
        );
    }

    #[test]
    fn a_drive_or_a_move_off_the_floor_plane_is_refused_saying_what_to_send() {
        assert_eq!(
            drive([0.1, 0.0, 0.2], [0.0; 3], 1.0, 1.0),
            Err("the velocity's linear_velocity, placed in the robot frame, moves 0.2 m/s along z: \
                 send a velocity in the robot frame of [vx, vy, 0] and [0, 0, wz], with vy 0 on a \
                 differential base"
                .to_string())
        );
        assert_eq!(
            drive([0.1, 0.0, 0.0], [0.3, 0.0, 0.0], 1.0, 1.0),
            Err("the velocity's angular_velocity, placed in the robot frame, turns 0.3 rad/s about \
                 x and 0 rad/s about y: send a velocity in the robot frame of [vx, vy, 0] and \
                 [0, 0, wz], with vy 0 on a differential base"
                .to_string())
        );
        assert_eq!(
            movement([1.0, 0.0, -0.1], 0.0, 0.0).err(),
            Some(
                "the target's position, placed in odom, lies -0.1 m above the floor plane: send a \
                 target in odom or the robot frame with a position [x, y, 0] and an orientation \
                 [0, 0, sin(yaw/2), cos(yaw/2)]"
                    .to_string()
            )
        );
        assert_eq!(
            move_with(
                &AXES,
                &move_goal([1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], 0.0, 0.0)
            )
            .err(),
            Some(
                "the target's orientation, placed in odom, [1, 0, 0, 0] tilts 3.141592653589793 \
                 rad off the vertical: send a target in odom or the robot frame with a position \
                 [x, y, 0] and an orientation [0, 0, sin(yaw/2), cos(yaw/2)]"
                    .to_string()
            )
        );
    }

    // A y within 1e-9 of 0, placed in the robot frame, is taken as 0, as z and
    // the tilt are: a velocity along the base's heading given in odom, where
    // the robot frame stands turned 0.3 rad, places with a y of rounding size
    // at most. A y past 1e-9 moves the base along y, which a differential
    // base does not: refused, saying what to send.
    #[test]
    fn a_placed_y_within_1e_9_of_0_is_taken_as_0_and_one_past_it_is_refused() {
        let rounded = drive([0.3, 1e-16, 0.0], [0.0; 3], 1.0, 1.0).expect("a y of rounding size");
        assert_eq!(rounded.velocity, PlanarTwist::new(0.3, 0.0, 0.0).unwrap());
        let heading: f64 = 0.3;
        let along_heading = [0.3 * heading.cos(), 0.3 * heading.sin(), 0.0];
        let fields = drive_fields(&drive_goal(along_heading, [0.0; 3], 1.0, 1.0), &placer())
            .expect("the fields");
        let placed = Twist::parse(rotate(quaternion_of_yaw(-heading), along_heading), [0.0; 3])
            .expect("a twist");
        let turned = drive_request(fields, placed, &AXES).expect("a drive along the heading");
        assert_eq!(turned.velocity.linear_y(), 0.0);
        assert!(
            (turned.velocity.linear_x() - 0.3).abs() < 1e-12,
            "{turned:?}"
        );
        assert_eq!(
            drive([0.3, 2e-9, 0.0], [0.0; 3], 1.0, 1.0),
            Err(
                "the velocity's linear_velocity, placed in the robot frame, moves 0.000000002 m/s \
                 along y: send a velocity in the robot frame of [vx, vy, 0] and [0, 0, wz], with \
                 vy 0 on a differential base"
                    .to_string()
            )
        );
    }

    #[test]
    fn a_drive_refuses_a_hold_of_0_and_times_past_sixty_seconds() {
        assert_eq!(
            drive([0.1, 0.0, 0.0], [0.0; 3], 0.0, 1.0),
            Err(
                "hold_duration_s must be a number of seconds above 0 and at most 60, got 0"
                    .to_string()
            )
        );
        assert!(drive([0.1, 0.0, 0.0], [0.0; 3], 60.5, 1.0).is_err());
        assert_eq!(
            drive([0.1, 0.0, 0.0], [0.0; 3], 1.0, 61.0),
            Err("settle_timeout_s must be a number of seconds from 0 to 60, got 61".to_string())
        );
        assert!(drive([0.1, 0.0, 0.0], [0.0; 3], 1.0, 0.0).is_ok());
    }

    #[test]
    fn a_move_takes_any_target_its_plan_runs_within_sixty_seconds_and_wraps_the_heading() {
        assert!(movement([3.0, 4.01, 0.0], 0.0, 0.0).is_ok());
        let half_turns = 3.0 * PI / 2.0;
        let wrapped = move_with(
            &AXES,
            &move_goal(
                [0.0; 3],
                [0.0, 0.0, half_turns.sin(), half_turns.cos()],
                0.0,
                1.0,
            ),
        )
        .expect("any heading");
        assert!(
            (wrapped.target.yaw().abs() - PI).abs() < 1e-12,
            "{wrapped:?}"
        );
    }

    #[test]
    fn a_move_refuses_times_past_sixty_seconds_tolerances_not_above_zero_and_no_unit_quaternion() {
        assert!(movement([1.0, 0.0, 0.0], 61.0, 0.0).is_err());
        assert!(movement([1.0, 0.0, 0.0], 0.0, -1.0).is_err());
        let not_finite = movement([f64::INFINITY, 0.0, 0.0], 0.0, 0.0).unwrap_err();
        assert!(not_finite.starts_with("the target: "), "{not_finite}");
        let no_tolerance = move_with(
            &AXES,
            &MoveGoal {
                settle_position_tolerance_m: 0.0,
                ..move_goal([1.0, 0.0, 0.0], IDENTITY, 0.0, 0.0)
            },
        );
        assert_eq!(
            no_tolerance,
            Err("settle_position_tolerance_m must be a positive finite number, got 0".to_string())
        );
        let no_unit = move_with(
            &AXES,
            &move_goal([1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5], 0.0, 0.0),
        );
        assert_eq!(
            no_unit,
            Err(
                "the target: the orientation [0, 0, 0, 0.5] has a squared norm of 0.25, 0.01 or \
                 more from 1: send a unit quaternion [x, y, z, w], such as [0, 0, 0, 1]"
                    .to_string()
            )
        );
    }

    /// The move_base goal to 1 m ahead along `axes` within `position` (m)
    /// and `yaw` (rad).
    fn move_within(axes: &MoveAxes, position: f64, yaw: f64) -> Result<MoveRequest, String> {
        move_along(
            axes,
            &MoveGoal {
                settle_position_tolerance_m: position,
                settle_orientation_tolerance_rad: yaw,
                ..move_goal([1.0, 0.0, 0.0], IDENTITY, 0.0, 0.0)
            },
        )
    }

    /// The refusal of a position tolerance of `got` (m) finer than `finest`.
    fn finer_position(finest: &str, got: &str) -> String {
        format!(
            "settle_position_tolerance_m must be at least {finest}, the finest the base takes at \
             its linear_limits, min_forward_speed_m_s and min_backward_speed_m_s, got {got}"
        )
    }

    /// The refusal of an orientation tolerance of `got` (rad) finer than
    /// `finest`.
    fn finer_orientation(finest: &str, got: &str) -> String {
        format!(
            "settle_orientation_tolerance_rad must be at least {finest}, the finest the base takes \
             at its angular_limits and min_turn_rate_rad_s, got {got}"
        )
    }

    // A tolerance finer than the base takes at its limits and floors is
    // refused, naming the finest it takes; the finest is taken. On the rig's
    // base a step at each floor, 1 mm and 1.5 mrad, each stopping within the
    // step.
    #[test]
    fn a_move_refuses_a_tolerance_finer_than_the_base_takes() {
        let axes = move_axes(&AXES);
        assert_eq!(
            move_within(&axes, 0.0004, 0.03).unwrap_err(),
            finer_position("0.001", "0.0004")
        );
        assert_eq!(
            move_within(&axes, 0.02, 0.001).unwrap_err(),
            finer_orientation("0.0015", "0.001")
        );
        assert!(move_within(&axes, axes.finest.position, axes.finest.yaw).is_ok());
    }

    // A turn ends once less than Spin's 1e-6 rad of it remains, so a yaw
    // tolerance below that is refused at all, whatever the slack of the
    // finest. On a turn floor of 1 urad/s without a deadband the overshoot
    // bound, 50 nrad, lies below Spin's end, and the finest yaw is that end:
    // 1e-6 rad is taken, and 0.9999999995e-6 rad, within the slack below it,
    // is refused, naming 1e-6 rad.
    #[test]
    fn a_move_refuses_a_yaw_tolerance_below_spins_end() {
        let axes = BaseAxes {
            angular: AxisSpec {
                deadband: 0.0,
                ..AXES.angular
            },
            ..AXES
        };
        let slowest = SlowestSpeeds {
            turn_rate: 1e-6,
            forward: MIN_FORWARD_SPEED_M_S,
            backward: MIN_BACKWARD_SPEED_M_S,
        };
        let axes = axes.move_axes(slowest, 1.0 / SMOOTHING_FREQUENCY_HZ);
        let position = axes.finest.position;
        assert!(move_within(&axes, position, 1e-6).is_ok());
        assert_eq!(
            move_within(&axes, position, 0.999_999_999_5e-6).unwrap_err(),
            finer_orientation("0.000001", "0.0000009999999995")
        );
    }

    // At botshare_sim's limits and floors the sums of a step at each floor
    // and the stop from it land a few units in the last place above 5 mm and
    // 0.0375 rad: the decimals are taken, and a tolerance past the slack below
    // each is refused, naming the decimal.
    #[test]
    fn a_move_at_botshare_sims_limits_takes_its_finest_decimals() {
        let axes = botshare_sim_move_axes();
        assert!(move_within(&axes, 0.005, 0.0375).is_ok());
        assert_eq!(
            move_within(&axes, 0.004_999_999_99, 0.0375).unwrap_err(),
            finer_position("0.005", "0.00499999999")
        );
        assert_eq!(
            move_within(&axes, 0.005, 0.037_499_999_9).unwrap_err(),
            finer_orientation("0.0375", "0.0374999999")
        );
    }

    // The target the loop steers to is the one in odom, and the plan runs from
    // where the robot frame stands: 1 m ahead of a robot frame 1 m along odom's
    // x plans the 1 m move.
    #[test]
    fn a_move_steers_to_its_target_in_odom_and_plans_from_the_robot_frame() {
        let data = move_goal([2.0, 0.0, 0.0], IDENTITY, 0.0, 0.0);
        let axes = move_axes(&AXES);
        let fields = move_fields(&data, &placer(), &axes).expect("the fields");
        let in_odometry = Pose::parse([2.0, 0.0, 0.0], IDENTITY).unwrap();
        let from_robot = Pose::parse([1.0, 0.0, 0.0], IDENTITY).unwrap();
        let request = move_request(
            fields,
            in_odometry,
            from_robot,
            &axes,
            ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        )
        .expect("a move");
        assert_eq!(request.target, PlanarPose::new(2.0, 0.0, 0.0).unwrap());
        let one_meter = movement([1.0, 0.0, 0.0], 0.0, 0.0).expect("a move");
        assert_eq!(request.plan, one_meter.plan);
    }

    #[test]
    fn a_move_whose_plan_takes_longer_than_sixty_seconds_is_refused_naming_its_time() {
        // At 0.05 m/s the 5 m drive alone takes 100 s past its ramps.
        let slow = BaseAxes {
            linear: AxisSpec {
                min_velocity: -0.05,
                max_velocity: 0.05,
                deadband: 0.001,
                ..AXES.linear
            },
            ..AXES
        };
        let at = |position: [f64; 3], duration_s: f64| {
            move_with(&slow, &move_goal(position, IDENTITY, duration_s, 0.0))
        };
        let refused = at([5.0, 0.0, 0.0], 0.0).unwrap_err();
        assert!(
            refused.starts_with("the move to the target takes 100.")
                && refused.ends_with(
                    "s at the base's limits, more than 60 s: split it into moves to nearer targets"
                ),
            "{refused}"
        );
        // 2.5 m takes about 50 s: taken, its plan at least that long.
        let taken = at([2.5, 0.0, 0.0], 0.0).expect("within 60 s");
        assert!(taken.plan.duration_s > 50.0 && taken.plan.duration_s <= 60.0);
        // Asked for 60 s, the same move plans 60 s.
        let asked = at([2.5, 0.0, 0.0], 60.0).expect("within 60 s");
        assert_eq!(asked.plan.duration_s, 60.0);
    }

    /// The node's clock at 1 s.
    fn at_one_second() -> Result<i64, String> {
        Ok(1_000_000_000)
    }

    /// The rig's base on botshare_base.
    fn config() -> BaseConfig {
        BaseParameters::parse(&params())
            .expect("the rig's parameters")
            .configure("botshare_base", SystemTime::UNIX_EPOCH)
            .expect("the bundled base")
    }

    /// A placer in the robot frame on a robot's tree on the wall clock that holds `transforms`,
    /// each static.
    fn placer_holding(transforms: Vec<TransformRecord>) -> Placer {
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

    /// A placer on a robot's tree whose robot frame stands at odom's origin.
    fn placer_at_odometry_origin() -> Placer {
        placer_holding(vec![TransformRecord::new(
            ODOMETRY_FRAME,
            ROBOT_FRAME,
            [0.0; 3],
            IDENTITY,
        )])
    }

    /// The status of a base whose wheels report and whose odometry base_states reported.
    fn reporting() -> BaseStatus {
        let status = BaseStatus::default();
        status.set_wheels_report(true);
        status.set_odometry_start(SystemTime::UNIX_EPOCH);
        status
    }

    // A drive_base velocity in a frame turned a quarter turn about +z from the robot frame is
    // placed in the robot frame before the base's limits judge it: 0.1 m/s along that frame's
    // -y is 0.1 m/s ahead, and its turn about z keeps its rate. The admitted drive claims the
    // base's slot at the time the node's clock reads. The placement waits on the runtime as the
    // generated decider's does, on a multi-thread runtime.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_drive_in_a_turned_frame_is_admitted_placed_in_the_robot_frame() {
        let placer = placer_holding(vec![TransformRecord::new(
            ROBOT_FRAME,
            "turned",
            [0.2, 0.0, 0.3],
            quaternion_of_yaw(FRAC_PI_2),
        )]);
        let goal = DriveGoal {
            velocity: GoalVelocity {
                frame: Some("turned".to_owned()),
                timestamp: None,
                linear_velocity: [0.0, -0.1, 0.0],
                angular_velocity: [0.0, 0.0, 0.2],
            },
            hold_duration_s: 1.0,
            settle_timeout_s: 1.0,
        };
        let (status, slot) = (reporting(), MoveSlot::default());
        let (request, claim) =
            admit_drive(&goal, &config(), &placer, &status, &slot, at_one_second)
                .expect("a drive in the turned frame");
        let velocity = request.velocity;
        assert!(
            (velocity.linear_x() - 0.1).abs() < 1e-12
                && velocity.linear_y() == 0.0
                && (velocity.angular_z() - 0.2).abs() < 1e-12,
            "{velocity:?}"
        );
        assert_eq!(claim.admitted_ns(), 1_000_000_000);
        assert!(slot.is_claimed());
    }

    // A goal is admitted on the odometry the base reported before its placement ran: an
    // odometry that starts over while the goal is placed leaves the claim on the one before.
    #[test]
    fn a_goal_is_admitted_on_the_odometry_read_before_its_placement() {
        let (status, slot) = (reporting(), MoveSlot::default());
        let started_over = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(5);
        let placed = || {
            status.set_odometry_start(started_over);
            Ok(())
        };
        let ((), claim) = admit(placed, &status, &slot, at_one_second).expect("a placed goal");
        assert_eq!(status.odometry_start(), Some(started_over));
        assert_eq!(claim.odometry_start(), SystemTime::UNIX_EPOCH);
    }

    // A move is placed before the base's state admits it: a target in a frame the robot's tree
    // does not hold is refused unplaced while the wheels are silent, and a placed move is
    // refused while they are silent, each claiming nothing; once the wheels report, the move
    // claims the base's slot.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_move_is_placed_then_admitted_on_the_base_state() {
        let (config, placer, slot) = (config(), placer_at_odometry_origin(), MoveSlot::default());
        let admit = |goal: &MoveGoal, status: &BaseStatus| {
            admit_move(goal, &config, &placer, status, &slot, at_one_second)
        };
        let ahead = move_goal([1.0, 0.0, 0.0], IDENTITY, 0.0, 0.0);
        let mut elsewhere = move_goal([1.0, 0.0, 0.0], IDENTITY, 0.0, 0.0);
        elsewhere.target.frame = Some("elsewhere".to_owned());
        assert!(matches!(
            admit(&elsewhere, &BaseStatus::default()),
            Err(TargetFailure::Unplaced(_))
        ));
        assert!(matches!(
            admit(&ahead, &BaseStatus::default()),
            Err(TargetFailure::Failed(Failure {
                kind: FailureKind::ResourceUnavailable,
                ..
            }))
        ));
        assert!(!slot.is_claimed());
        let (request, _claim) = admit(&ahead, &reporting()).expect("a move ahead");
        assert_eq!(request.target, PlanarPose::new(1.0, 0.0, 0.0).unwrap());
        assert!(slot.is_claimed());
    }

    /// A goal context that names its goal, and whose ends and feedback reach their caller.
    struct Named(&'static str);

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
    struct Unsent;

    impl BasePort for Unsent {
        type DriveContext = Named;
        type MoveContext = Named;

        async fn send_wheel_setpoint(
            &self,
            _: SystemTime,
            _: WheelSetpoint,
        ) -> Result<(), PortError> {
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

    /// The action and the context's name of the goal `event` carries, `None` for another event.
    fn goal_of(event: Option<Event<Unsent>>) -> Option<(&'static str, &'static str)> {
        match event? {
            Event::Goal(AcceptedGoal::Drive { ctx, .. }) => Some(("drive_base", ctx.0)),
            Event::Goal(AcceptedGoal::Move { ctx, .. }) => Some(("move_base", ctx.0)),
            _ => None,
        }
    }

    // Each admitted goal goes to the control loop as its action's goal, with its context, and
    // keeps the handler serving; once the control loop has ended, a start breaks it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_start_hands_the_goal_to_the_control_loop_and_breaks_once_it_ended() {
        let (config, placer, status, slot) = (
            config(),
            placer_at_odometry_origin(),
            reporting(),
            MoveSlot::default(),
        );
        let drive = || {
            admit_drive(
                &drive_goal([0.1, 0.0, 0.0], [0.0; 3], 1.0, 1.0),
                &config,
                &placer,
                &status,
                &slot,
                at_one_second,
            )
            .expect("a drive ahead")
        };
        let (events, mut control_loop) = mpsc::channel(1);
        let started = start_drive::<Unsent>(&events, drive(), Named("first")).await;
        assert_eq!(started, ControlFlow::Continue(()));
        assert_eq!(
            goal_of(control_loop.recv().await),
            Some(("drive_base", "first"))
        );
        let movement = admit_move(
            &move_goal([1.0, 0.0, 0.0], IDENTITY, 0.0, 0.0),
            &config,
            &placer,
            &status,
            &slot,
            at_one_second,
        )
        .expect("a move ahead");
        let started = start_move(&events, movement, Named("second")).await;
        assert_eq!(started, ControlFlow::Continue(()));
        assert_eq!(
            goal_of(control_loop.recv().await),
            Some(("move_base", "second"))
        );
        drop(control_loop);
        let started = start_drive(&events, drive(), Named("third")).await;
        assert_eq!(started, ControlFlow::Break(()));
        let movement = admit_move(
            &move_goal([1.0, 0.0, 0.0], IDENTITY, 0.0, 0.0),
            &config,
            &placer,
            &status,
            &slot,
            at_one_second,
        )
        .expect("a move ahead");
        let started = start_move(&events, movement, Named("fourth")).await;
        assert_eq!(started, ControlFlow::Break(()));
    }
}
