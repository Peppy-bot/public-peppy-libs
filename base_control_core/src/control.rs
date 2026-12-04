//! The control loop: it owns the velocity limiter, the follower of
//! drive_link's leader, the odometry, the wheel stream, the goal in flight
//! and the topics of the wheels, the base's state and its transforms, each
//! named once ([`Output`]), whose messages it sends through the node's port
//! ([`BasePort`]), and it runs every event the node receives and every step
//! on the node's clock.
//!
//! Events run in arrival order: a wheel measurement, the leader's setpoint, an
//! accepted goal, a robot stop. After each event, and at each wall-time poll,
//! the loop runs every step that is due on the node's clock. The rules each
//! step, measurement and goal follow are those of botshare_backbone's README
//! ("The step", "The follower", "The robot stop", "The odometry and the
//! reports", "Goals"):
//! each wheel setpoint is control_core's [`WheelSetpoint::next`] within
//! [`BaseConfig::anchor_bound_rad`], an odometry epoch ends on
//! [`BaseConfig::wheel_reach_rad`], the wheels fall silent after
//! [`SILENT_AFTER_NS`](control_core::stream_window::SILENT_AFTER_NS), and the
//! last report goes out again, while it is at most that old, before
//! [`REPORT_PERIOD_NS`] pass without one.

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::drive_link;
use control_core::footprint::PartsWithinFootprint;
use control_core::limiter::Limiter;
use control_core::loop_time::LastTick;
use control_core::move_slot::MoveSlot;
use control_core::node_clock::{RuntimeClock, wire_from_ns};
use control_core::odometry::{Odometry, WheelSetpoint};
use control_core::planar_pose::PlanarPose;
use control_core::port::Slot;
use control_core::robot_tree::{MOBILE_ROBOT_FRAME, ODOMETRY_FRAME, RobotTree};
use control_core::stop_reason::stop_reason;
use control_core::stream_window::fresh_at;
use control_core::time::{nanoseconds, seconds};
use control_core::twist::PlanarTwist;
use frame_tree::arithmetic::normalize_angle;
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use tokio::sync::{mpsc, oneshot};
use tokio::time::MissedTickBehavior;
use tracing::{error, info, warn};

use crate::config::BaseConfig;
use crate::failure::{Failure, FailureKind};
use crate::follower::Follower;
use crate::goal::{DriveRequest, MoveRequest};
use crate::move_control::MoveController;
use crate::port::{
    BaseMode, BasePort, BaseState, DriveState, FinalPose, GoalContext, GoalEnd, MoveFeedback,
};
use crate::reports::{PendingReports, StateReport};
use crate::rest::{RestWindow, Stillness};
use crate::status::{Admitted, BaseStatus};
use crate::transforms::{self, TransformsError};

/// The longest the base goes without a base_states while the wheels report
/// (ns): base_state's 0.1 s.
const REPORT_PERIOD_NS: i64 = 100_000_000;

/// A measurement of both wheels, [left, right]: their angles (rad), when the
/// wheels measured them on the node's clock (ns), and the instance of the
/// wheel follower that sent it.
#[derive(Clone, Debug)]
pub struct WheelState {
    pub positions: [f64; 2],
    pub timestamp_ns: i64,
    pub follower: String,
}

/// A goal the action handlers accepted, with its context in the node's port
/// and the claim on the base it holds.
pub enum AcceptedGoal<P: BasePort> {
    Drive {
        request: DriveRequest,
        ctx: Box<P::DriveContext>,
        claim: Admitted,
    },
    Move {
        request: MoveRequest,
        ctx: Box<P::MoveContext>,
        claim: Admitted,
    },
}

/// What the loop receives, in arrival order.
pub enum Event<P: BasePort> {
    Wheels(WheelState),
    /// A setpoint of the leader, finite, received at `received_ns` on the
    /// node's clock.
    Setpoint {
        velocity: PlanarTwist,
        received_ns: i64,
    },
    Goal(AcceptedGoal<P>),
    /// The robot stop, answering whether it stopped the base: it ended a goal
    /// or the leader streamed.
    Stop {
        reason: String,
        reply: oneshot::Sender<bool>,
    },
}

/// The sender of the loop's events, which the node's streams, goal handlers and robot stop
/// hold.
pub type EventSender<P> = mpsc::Sender<Event<P>>;

/// A receipt time that puts a setpoint past drive_link's 0.5 s at `now_ns`:
/// the limiter takes such a setpoint as one that stopped, brings the base to
/// rest at its deceleration limits and then gives nothing.
fn expired_at(now_ns: i64) -> i64 {
    now_ns - drive_link::WINDOW_NS - 1
}

/// Why a goal fails when the base's clock reads earlier than a time the
/// base already stepped or admitted at.
const CLOCK_WENT_BACK: &str = "the base's clock went back";

/// Why a goal fails when the base's odometry starts over.
const ODOMETRY_STARTED_OVER: &str = "the base's odometry started over";

/// How an admitted goal ends as the loop takes it, when it does: cancelled
/// for a stop that came on its way, `stop`; failed when the base's clock went
/// back past its admission, or when the odometry it was placed by started
/// over; started otherwise.
fn refusal_at_start(
    stop: Option<String>,
    clock_went_back: bool,
    started_over: bool,
) -> Option<Outcome> {
    let failed = |message| Outcome::Failed(Failure::new(FailureKind::ResourceUnavailable, message));
    match (stop, clock_went_back, started_over) {
        (Some(reason), _, _) => Some(Outcome::Ending(Ending::Cancelled(reason))),
        (None, true, _) => Some(failed(CLOCK_WENT_BACK)),
        (None, false, true) => Some(failed(ODOMETRY_STARTED_OVER)),
        (None, false, false) => None,
    }
}

/// How a goal that comes to rest ends once the base rests.
#[derive(Clone, Debug)]
pub enum Ending {
    Completed,
    Cancelled(String),
}

/// How a goal ends: on its ending, or failed.
#[derive(Debug)]
pub enum Outcome {
    Ending(Ending),
    Failed(Failure),
}

/// How a goal that was to end on `ending` ends after a cancel for `reason`,
/// and whether the cancel changed it: a goal that runs, or that completed
/// and still comes to rest, ends cancelled; a goal already cancelled keeps
/// its reason. A stop and a caller's cancel each cancel by this rule.
fn cancelled(ending: Option<Ending>, reason: String) -> (Ending, bool) {
    match ending {
        None | Some(Ending::Completed) => (Ending::Cancelled(reason), true),
        Some(kept @ Ending::Cancelled(_)) => (kept, false),
    }
}

/// The motion a goal runs.
enum GoalMotion<P: BasePort> {
    /// The velocity, held for `hold_duration_ns` from `reached_ns`, the step
    /// at which the command reached it; then the command comes to 0 at
    /// `stopped_ns`, after which the base has `settle_timeout_ns` to rest.
    Drive {
        ctx: Box<P::DriveContext>,
        velocity: PlanarTwist,
        hold_duration_ns: i64,
        settle_timeout_ns: i64,
        reached_ns: Option<i64>,
        stopped_ns: Option<i64>,
    },
    /// The steering of the move, its planned end, its settle timeout and
    /// the end of its settle (ns on the node's clock).
    Move {
        ctx: Box<P::MoveContext>,
        controller: MoveController,
        planned_end_ns: i64,
        settle_timeout_ns: i64,
        settle_end_ns: i64,
    },
}

impl<P: BasePort> GoalMotion<P> {
    /// The goal's settle timeout (ns).
    fn settle_timeout_ns(&self) -> i64 {
        match self {
            Self::Drive {
                settle_timeout_ns, ..
            }
            | Self::Move {
                settle_timeout_ns, ..
            } => *settle_timeout_ns,
        }
    }
}

/// `pose`, a pose of the robot frame in odom, in the goal's frame: the robot
/// frame at `start` in odom when the goal started.
fn seen_from_start(pose: PlanarPose, start: PlanarPose) -> PlanarPose {
    pose.seen_from(start)
        .expect("two poses the odometry reaches lie a finite distance apart")
}

/// The motion an accepted goal runs from the time it was admitted at, a move
/// steering in the goal's frame, the robot frame at `start` in odom, and its
/// claim on the base.
fn goal_motion<P: BasePort>(
    accepted: AcceptedGoal<P>,
    start: PlanarPose,
) -> (GoalMotion<P>, Admitted) {
    match accepted {
        AcceptedGoal::Drive {
            request,
            ctx,
            claim,
        } => (
            GoalMotion::Drive {
                ctx,
                velocity: request.velocity,
                hold_duration_ns: request.hold_duration_ns,
                settle_timeout_ns: request.settle_timeout_ns,
                reached_ns: None,
                stopped_ns: None,
            },
            claim,
        ),
        AcceptedGoal::Move {
            request,
            ctx,
            claim,
        } => {
            let plan = request.plan;
            let planned_end_ns = claim.admitted_ns() + nanoseconds(plan.duration_s);
            (
                GoalMotion::Move {
                    ctx,
                    controller: MoveController::new(
                        seen_from_start(request.target, start),
                        plan,
                        request.tolerances,
                        request.steering,
                    ),
                    planned_end_ns,
                    settle_timeout_ns: request.settle_timeout_ns,
                    settle_end_ns: planned_end_ns + request.settle_timeout_ns,
                },
                claim,
            )
        }
    }
}

/// The goal in flight: where it started, how it ends once the base rests,
/// the end of the settle of a cancelled goal, and the claim on the base it
/// releases when it ends.
struct RunningGoal<P: BasePort> {
    start: PlanarPose,
    started: Instant,
    ending: Option<Ending>,
    /// The goal's settle timeout after the first step that found it
    /// cancelled (ns on the node's clock), once a step has.
    cancel_settle_end_ns: Option<i64>,
    motion: GoalMotion<P>,
    claim: Admitted,
}

/// Whether `velocity` has reached `target` on every axis.
fn reached(velocity: PlanarTwist, target: PlanarTwist) -> bool {
    /// The relative difference below which a ramp has arrived: the last step
    /// of a ramp lands on its target up to a rounding of the sum.
    const ARRIVED: f64 = 1e-9;
    velocity
        .axes()
        .iter()
        .zip(target.axes())
        .all(|(value, target)| (value - target).abs() <= ARRIVED * target.abs().max(1.0))
}

/// Where the odometry places the robot frame in odom, and the time of its
/// newest measurement: the final pose of a goal.
#[derive(Clone, Copy, Debug)]
struct Located {
    pose: PlanarPose,
    timestamp: SystemTime,
}

impl<P: BasePort> RunningGoal<P> {
    /// The accepted goal, started with the robot frame at `start`.
    fn new(accepted: AcceptedGoal<P>, start: PlanarPose) -> Self {
        let (motion, claim) = goal_motion(accepted, start);
        Self {
            start,
            started: Instant::now(),
            ending: None,
            cancel_settle_end_ns: None,
            motion,
            claim,
        }
    }

    /// After the step at `now_ns`: the ending of a goal a cancel or a stop
    /// ended, once its settle timeout has passed from the first step that
    /// found it cancelled, the base rested or not.
    fn unsettled_cancel(&mut self, now_ns: i64) -> Option<Ending> {
        let Some(ending @ Ending::Cancelled(_)) = &self.ending else {
            return None;
        };
        let settle_end_ns = *self
            .cancel_settle_end_ns
            .get_or_insert(now_ns + self.motion.settle_timeout_ns());
        (now_ns >= settle_end_ns).then(|| ending.clone())
    }

    /// The reason of the cancel the goal's caller sent, if it did.
    fn cancel_reason(&self) -> Option<String> {
        match &self.motion {
            GoalMotion::Drive { ctx, .. } => ctx.cancel_reason(),
            GoalMotion::Move { ctx, .. } => ctx.cancel_reason(),
        }
    }

    /// Cancel the goal for `reason` by [`cancelled`]'s rule; answers whether
    /// the cancel changed how it ends.
    fn cancel(&mut self, reason: String) -> bool {
        let (ending, changed) = cancelled(self.ending.take(), reason);
        self.ending = Some(ending);
        changed
    }

    /// End the goal on `outcome`, with the robot frame `located` in odom. The
    /// claim on the base drops first, so a goal sent on the outcome finds the
    /// base free. A failed goal gives no result.
    async fn finish(self, outcome: Outcome, located: Located) {
        let Self {
            started,
            motion,
            claim,
            ..
        } = self;
        drop(claim);
        let action_time_s = started.elapsed().as_secs_f64();
        let Located { pose, timestamp } = located;
        let (position, orientation) = transforms::position_and_orientation(pose);
        let end = GoalEnd {
            outcome,
            final_pose: FinalPose {
                frame: ODOMETRY_FRAME,
                timestamp,
                position,
                orientation,
            },
            action_time_s,
        };
        let ended = match motion {
            GoalMotion::Drive { ctx, .. } => ctx.end(end).await,
            GoalMotion::Move { ctx, .. } => ctx.end(end).await,
        };
        if let Err(e) = ended {
            error!("base goal end: {e}");
        }
    }

    /// The setpoint of the step at `now_ns`, with the robot frame at `pose`
    /// in the goal's frame and the limiter at `velocity`: zero once the goal
    /// has an ending.
    fn setpoint(
        &mut self,
        pose: PlanarPose,
        velocity: PlanarTwist,
        now_ns: i64,
        dt: f64,
    ) -> PlanarTwist {
        if self.ending.is_some() {
            return PlanarTwist::ZERO;
        }
        match &mut self.motion {
            GoalMotion::Drive {
                velocity,
                hold_duration_ns,
                reached_ns,
                ..
            } => {
                if reached_ns.is_some_and(|reached| now_ns >= reached + *hold_duration_ns) {
                    self.ending = Some(Ending::Completed);
                    return PlanarTwist::ZERO;
                }
                *velocity
            }
            GoalMotion::Move { controller, .. } => controller.command(pose, velocity, dt),
        }
    }

    /// After the step at `now_ns` left the limiter's command at `command`: a
    /// drive notes the step at which the command reached its velocity, and
    /// the step at which it came to 0 after the hold.
    fn note_command(&mut self, command: PlanarTwist, now_ns: i64) {
        let GoalMotion::Drive {
            velocity,
            reached_ns,
            stopped_ns,
            ..
        } = &mut self.motion
        else {
            return;
        };
        match self.ending {
            None if reached_ns.is_none() && reached(command, *velocity) => {
                *reached_ns = Some(now_ns);
            }
            Some(Ending::Completed) if stopped_ns.is_none() && command == PlanarTwist::ZERO => {
                *stopped_ns = Some(now_ns);
            }
            _ => {}
        }
    }

    /// After a step at `now_ns` at which the goal did not end, with the robot
    /// frame at `pose` in the goal's frame, the base commanded `command`,
    /// measured at `measured` and standing as `stillness` says: the
    /// `timeout` of a goal past its settle. A move's settle ends
    /// `settle_timeout_s` after its planned end while it runs; a completed
    /// drive's, that long after its command came to 0.
    fn settle_failure(
        &self,
        pose: PlanarPose,
        command: PlanarTwist,
        measured: PlanarTwist,
        stillness: Stillness,
        now_ns: i64,
    ) -> Option<Failure> {
        let message = match &self.motion {
            GoalMotion::Move {
                controller,
                settle_end_ns,
                ..
            } if self.ending.is_none() && now_ns >= *settle_end_ns => {
                controller.unsettled(pose, command, measured, stillness)
            }
            GoalMotion::Drive {
                settle_timeout_ns,
                stopped_ns: Some(stopped_ns),
                ..
            } if matches!(self.ending, Some(Ending::Completed))
                && now_ns >= stopped_ns + settle_timeout_ns =>
            {
                format!(
                    "the base still moves at {:.3} m/s along x and turns at {:.3} rad/s \
                     {:.3} s after the command reached 0",
                    measured.linear_x(),
                    measured.angular_z(),
                    seconds(*settle_timeout_ns)
                )
            }
            _ => return None,
        };
        Some(Failure::new(FailureKind::Timeout, message))
    }

    /// How the goal ends after the step at `now_ns`, with the robot frame at
    /// `pose` in the goal's frame and the base standing as `stillness` says,
    /// or `None` while it runs on: its ending once the base is at rest, the
    /// limiter commanding 0, and a move's completion once, at or after its
    /// planned end, the base is at rest within both tolerances.
    fn ready_ending(&self, pose: PlanarPose, now_ns: i64, stillness: Stillness) -> Option<Ending> {
        if stillness != Stillness::AtRest {
            return None;
        }
        if let Some(ending) = &self.ending {
            return Some(ending.clone());
        }
        match &self.motion {
            GoalMotion::Move {
                controller,
                planned_end_ns,
                ..
            } if now_ns >= *planned_end_ns && controller.within_tolerances(pose) => {
                Some(Ending::Completed)
            }
            _ => None,
        }
    }

    async fn publish_feedback(&self, pose: PlanarPose) {
        let GoalMotion::Move {
            ctx, controller, ..
        } = &self.motion
        else {
            return;
        };
        let (distance, yaw) = controller.remaining(pose);
        if let Err(e) = ctx.publish_feedback(distance, yaw).await {
            warn!("move_base feedback: {e}");
        }
    }
}

/// A topic the loop publishes on.
pub enum Output {
    Wheels,
    BaseStates,
    DriveStates,
    Transforms,
}

impl Output {
    /// The name its declaration and its failure log give the output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Wheels => "wheel joint_setpoints",
            Self::BaseStates => "base_states",
            Self::DriveStates => "drive_states",
            Self::Transforms => "transforms",
        }
    }
}

/// Every topic the loop publishes on, through the node's port.
pub struct Publishers<P> {
    port: P,
    wheels: Slot,
    base_states: Slot,
    drive_states: Slot,
    transforms: Slot,
    /// The robot's tree, which takes each message of the base's transforms as
    /// it is published, under `measured_by`.
    tree: Arc<RobotTree>,
    /// This base as a publisher of the robot's tree: its core node and its
    /// instance id.
    measured_by: TreePublisher,
}

impl<P: BasePort> Publishers<P> {
    /// The topics the node publishes through `port`, each message of the
    /// base's transforms taken into `tree` as published by `measured_by`.
    pub fn new(port: P, tree: Arc<RobotTree>, measured_by: TreePublisher) -> Self {
        Self {
            port,
            wheels: Slot::new(Output::Wheels.name()),
            base_states: Slot::new(Output::BaseStates.name()),
            drive_states: Slot::new(Output::DriveStates.name()),
            transforms: Slot::new(Output::Transforms.name()),
            tree,
            measured_by,
        }
    }
}

/// The last whole multiple of `period` at or before `now`.
fn grid_point_at_or_before(now: i64, period: i64) -> i64 {
    now.div_euclid(period) * period
}

/// One odometry epoch: the wheel follower it measures, its
/// odometry_start_timestamp on the wall clock, the last measurement the
/// odometry took, the wheel setpoint last sent, and whether the base's clock
/// went back to before its last measurement, which closes it: a closed
/// epoch takes no measurement and its wheels report nothing, while the wheel
/// setpoints run on from the one it sent last until the next measurement
/// starts a new epoch.
struct Epoch {
    follower: String,
    odometry_start: SystemTime,
    last: WheelState,
    sent: Option<WheelSetpoint>,
    closed: bool,
}

impl Epoch {
    /// Whether `state` continues the epoch: an open one, from its wheel
    /// follower, stamped at or after its last measurement, each wheel within
    /// `reach_rad` of the time between them (s) of its last angle.
    fn continues_with(&self, state: &WheelState, reach_rad: impl Fn(f64) -> f64) -> bool {
        let reach = reach_rad(seconds(state.timestamp_ns - self.last.timestamp_ns));
        !self.closed
            && state.follower == self.follower
            && state.timestamp_ns >= self.last.timestamp_ns
            && state
                .positions
                .iter()
                .zip(self.last.positions)
                .all(|(now, last)| (now - last).abs() <= reach)
    }
}

/// The report last published, and when on the node's clock (ns).
#[derive(Clone, Copy)]
struct Published {
    report: StateReport,
    at_ns: i64,
}

/// The control loop's state.
pub struct Base<P: BasePort> {
    config: Arc<BaseConfig>,
    status: BaseStatus,
    limits: Limiter,
    follower: Follower,
    odometry: Odometry,
    /// The odometry epoch: `None` before the first measurement. An epoch
    /// whose last measurement lies after a time the base's clock went back
    /// to stays here closed ([`Epoch`]) until the next measurement starts
    /// one.
    epoch: Option<Epoch>,
    /// Whether the last step found the wheels silent, with no measurement
    /// taken since.
    silent: bool,
    goal: Option<RunningGoal<P>>,
    /// The base's move slot, which an admitted goal holds on its way to the
    /// loop and while it runs.
    slot: MoveSlot,
    /// base_state's parts_within_footprint, read at each base_states'
    /// timestamp.
    parts: PartsWithinFootprint,
    /// The last step the loop ran, on the node's clock (ns).
    last_step: LastTick<i64>,
    /// The first step of the limiter's newest run of steps that each
    /// executed a velocity other than 0, on the node's clock (ns): `None`
    /// while it executes 0.
    executing_since_ns: Option<i64>,
    /// The reports of the epoch's measurements that no publish has taken.
    pending: PendingReports,
    published: Option<Published>,
    rest: RestWindow,
    publishers: Publishers<P>,
    /// The odometry_start_timestamp of the newest epoch.
    last_odometry_start: Option<SystemTime>,
    /// The node's clock: now (ns), or why it gives no time, as on a simulated
    /// domain before its first tick.
    clock: RuntimeClock,
}

impl<P: BasePort> Base<P> {
    /// The loop of the base `config` gives, which writes `status` for the
    /// goal handlers and holds `slot`, reads whether the robot's parts stand
    /// within its footprint from `parts`, publishes through `publishers`, and
    /// reads the node's `clock`.
    pub fn new(
        config: Arc<BaseConfig>,
        status: BaseStatus,
        slot: MoveSlot,
        parts: PartsWithinFootprint,
        publishers: Publishers<P>,
        clock: RuntimeClock,
    ) -> Self {
        Self {
            limits: config.limiter.start(),
            follower: Follower::default(),
            odometry: config.odometry.clone(),
            config,
            status,
            epoch: None,
            silent: false,
            goal: None,
            slot,
            parts,
            last_step: LastTick::none(),
            executing_since_ns: None,
            pending: PendingReports::default(),
            published: None,
            rest: RestWindow::default(),
            publishers,
            last_odometry_start: None,
            clock,
        }
    }

    /// The node's clock now (ns), or `None` while it reads no time.
    fn now_ns(&self) -> Option<i64> {
        (self.clock)().ok()
    }

    /// The robot frame in the odometry frame, its heading wrapped.
    fn pose(&self) -> PlanarPose {
        PlanarPose::new(
            self.odometry.x(),
            self.odometry.y(),
            normalize_angle(self.odometry.heading()),
        )
        .expect("the odometry takes finite updates alone")
    }

    /// Where the odometry places the robot frame in odom, at the time of the
    /// newest wheel measurement.
    fn located(&self) -> Located {
        let measured_ns = self
            .epoch
            .as_ref()
            .map_or(0, |epoch| epoch.last.timestamp_ns);
        Located {
            pose: self.pose(),
            timestamp: wire_from_ns(measured_ns),
        }
    }

    /// The velocity the odometry measures.
    fn measured_velocity(&self) -> PlanarTwist {
        PlanarTwist::new(self.odometry.linear(), 0.0, self.odometry.angular())
            .expect("the odometry takes finite updates alone")
    }

    /// How the base stands at `now_ns`: base_state's rest holds while the
    /// wheels report and the rest window holds it, the limiter's command is
    /// its last velocity, and it has executed a velocity other than 0 since
    /// `executing_since_ns`.
    fn stillness(&self, now_ns: i64) -> Stillness {
        Stillness::of(
            self.wheels_report_at(now_ns) && self.rest.rests(self.config.rest.bounds()),
            self.limits.last_velocity(),
            self.executing_since_ns.map(|since| now_ns - since),
        )
    }

    /// Whether the wheels report, as of `now_ns`: base_state's motion sensing
    /// is not silent. While it is, the follower holds the base, and the goal
    /// handlers read the base as moving until the next base_states
    /// ([`BaseStatus::at_rest`]).
    fn set_reporting(&mut self, reporting: bool, now_ns: i64) {
        self.status.set_wheels_report(reporting);
        match reporting {
            true => self.follower.silence_ends(now_ns),
            false => self.follower.silence_starts(now_ns),
        }
    }

    /// base_states' rest starts over: the rest window forgets every
    /// base_states, and the goal handlers read the base as moving until the
    /// next base_states ([`BaseStatus::at_rest`]).
    fn start_rest_over(&mut self) {
        self.rest.clear();
        self.status.set_at_rest(false);
    }

    /// The odometry_start_timestamp of a new epoch: the wall clock now, or
    /// 1 ns past the last epoch's when the wall clock reads no later, so it
    /// is a value base_states has not carried before.
    fn new_odometry_start(&mut self) -> SystemTime {
        let now = SystemTime::now();
        let start = match self.last_odometry_start {
            Some(last) if now <= last => last + Duration::from_nanos(1),
            _ => now,
        };
        self.last_odometry_start = Some(start);
        start
    }

    /// Whether the wheels' newest measurement, by its stamp, is fresh at
    /// `now_ns` ([`fresh_at`]); one stamped after `now_ns` reports.
    fn wheels_report_at(&self, now_ns: i64) -> bool {
        self.epoch
            .as_ref()
            .is_some_and(|epoch| !epoch.closed && fresh_at(epoch.last.timestamp_ns, now_ns))
    }

    /// End the goal in flight on `outcome` at once, wherever the base
    /// stands. A goal that ends while the limiter's command is not 0 leaves
    /// the base coming to rest from it, which refuses a goal until a step
    /// finds the command at 0.
    async fn end_goal_now(&mut self, outcome: Outcome) {
        let Some(goal) = self.goal.take() else { return };
        self.status
            .set_resting(self.limits.last_velocity() != PlanarTwist::ZERO);
        goal.finish(outcome, self.located()).await;
    }

    /// Fail the goal in flight with `failure` at once, and bring the base to
    /// rest from it: the limiter takes a zero setpoint past drive_link's
    /// 0.5 s at `at_ns`.
    async fn fail_goal_now(&mut self, failure: Failure, at_ns: i64) {
        if self.goal.is_none() {
            return;
        }
        self.end_goal_now(Outcome::Failed(failure)).await;
        self.limits
            .take_setpoint(PlanarTwist::ZERO, expired_at(at_ns));
    }

    async fn handle(&mut self, event: Event<P>) {
        match event {
            Event::Wheels(state) => self.take_wheels(state).await,
            Event::Setpoint {
                velocity,
                received_ns,
            } => self.take_setpoint(velocity, received_ns),
            Event::Goal(goal) => self.start_goal(goal).await,
            Event::Stop { reason, reply } => {
                let _ = reply.send(self.stop(&reason));
            }
        }
    }

    /// Take a wheel measurement: into the odometry over the time since the
    /// last one when it continues the epoch, else as the start of a new
    /// epoch. A measurement the odometry refuses, stamped within a
    /// microsecond after the last one, is dropped. The wheel joints'
    /// transforms at the measurement go out, the wheels then report when the
    /// measurement is fresh at the last step's time ([`fresh_at`]), and its
    /// report waits for a publish to take it.
    async fn take_wheels(&mut self, state: WheelState) {
        let continues = self.epoch.as_ref().is_some_and(|epoch| {
            epoch.continues_with(&state, |dt_s| self.config.wheel_reach_rad(dt_s))
        });
        if !continues {
            self.start_epoch(state.clone()).await;
        } else if !self.continue_epoch(&state) {
            return;
        }
        let wheels = self
            .config
            .joint_transforms
            .message_at(wire_from_ns(state.timestamp_ns), state.positions);
        self.publish_transforms(wheels).await;
        let judged_ns = self.last_step.time().unwrap_or(state.timestamp_ns);
        if self.wheels_report_at(judged_ns) {
            self.set_reporting(true, judged_ns);
        }
        let odometry_start = self
            .epoch
            .as_ref()
            .map(|epoch| epoch.odometry_start)
            .expect("a measurement the odometry took belongs to an epoch");
        self.pending.push(StateReport {
            timestamp_ns: state.timestamp_ns,
            odometry_start,
            pose: self.pose(),
            linear: self.odometry.linear(),
            angular: self.odometry.angular(),
        });
    }

    /// Start a new odometry epoch on `state`: the odometry starts at the
    /// origin, anchored on its angles, the wheel setpoints anchor on them,
    /// the wheels hold where they stand, a setpoint of rate 0 at the measured
    /// angles sent at once, the limiter starts over at rest, so no step
    /// moves the base again before a goal or the leader asks it to, and
    /// base_states' rest and reports start over. When an open epoch ran, the
    /// wheels' positions started over, and a goal in flight fails with
    /// `resource_unavailable`. The goals are placed by the new odometry from
    /// its first report on ([`Base::publish`]).
    async fn start_epoch(&mut self, state: WheelState) {
        if self.epoch.as_ref().is_some_and(|epoch| !epoch.closed) {
            warn!(
                "the wheels of {} started over at {} ns: the odometry starts over",
                state.follower, state.timestamp_ns
            );
            let failure = Failure::new(FailureKind::ResourceUnavailable, ODOMETRY_STARTED_OVER);
            self.end_goal_now(Outcome::Failed(failure)).await;
        }
        // The hold stops the base: the limiter's command starts at 0, as
        // base_state's limiter has it from the step at which the base's
        // drives stop the base by themselves.
        self.limits = self.config.limiter.start();
        self.executing_since_ns = None;
        self.status.set_resting(false);
        let [left, right] = state.positions;
        self.odometry = self.config.odometry.clone();
        self.odometry
            .anchor_wheels(left, right)
            .expect("the wheel stream drops every measurement whose angles are not finite");
        let odometry_start = self.new_odometry_start();
        let held_ns = self.now_ns().unwrap_or(state.timestamp_ns);
        self.epoch = Some(Epoch {
            follower: state.follower.clone(),
            odometry_start,
            last: state,
            sent: None,
            closed: false,
        });
        self.silent = false;
        self.pending.clear();
        self.published = None;
        self.start_rest_over();
        // A follower can still run the last setpoint of a node that ended
        // before this one started: the hold stops it before any goal.
        self.send_wheel_setpoint(PlanarTwist::ZERO, true, held_ns)
            .await;
    }

    /// Integrate `state` into the odometry over the time since the epoch's
    /// last measurement, a silence included; after a silence, the wheel
    /// setpoints anchor on its angles. False, taking nothing, when the
    /// odometry refuses it.
    fn continue_epoch(&mut self, state: &WheelState) -> bool {
        let Some(epoch) = self.epoch.as_mut() else {
            return false;
        };
        let [left, right] = state.positions;
        let dt = seconds(state.timestamp_ns - epoch.last.timestamp_ns);
        if !self.odometry.update_from_positions(left, right, dt) {
            return false;
        }
        epoch.last = state.clone();
        if self.silent {
            epoch.sent = None;
            self.silent = false;
        }
        true
    }

    /// A setpoint of the leader, received at `received_ns`, counts for the
    /// follower's rules and the goals' admission, and becomes the limiter's
    /// setpoint when the base follows it. A setpoint received after the time
    /// the clock reads now, as one in flight while the clock went back, takes
    /// that time, as [`Follower::clock_went_back`] gives the newest one.
    fn take_setpoint(&mut self, velocity: PlanarTwist, received_ns: i64) {
        let received_ns = self
            .now_ns()
            .map_or(received_ns, |now_ns| received_ns.min(now_ns));
        self.status.note_setpoint(received_ns);
        if self.follower.setpoint(received_ns, self.slot.is_claimed()) {
            self.limits.take_setpoint(velocity, received_ns);
        }
    }

    /// Start an accepted goal in the robot frame where the base stands, or
    /// end it at once: cancelled for a stop that came while it was on its
    /// way to the loop, and failed when the base's clock reads earlier than
    /// its admission or the odometry it was placed by has started over.
    async fn start_goal(&mut self, accepted: AcceptedGoal<P>) {
        let goal = RunningGoal::new(accepted, self.pose());
        let admitted_ns = goal.claim.admitted_ns();
        let clock_went_back = self.now_ns().is_some_and(|now_ns| now_ns < admitted_ns);
        let odometry_start = self.epoch.as_ref().map(|epoch| epoch.odometry_start);
        let refusal = refusal_at_start(
            self.slot.take_stop(),
            clock_went_back,
            Some(goal.claim.odometry_start()) != odometry_start,
        );
        match refusal {
            None => self.goal = Some(goal),
            Some(outcome) => goal.finish(outcome, self.located()).await,
        }
    }

    /// The robot stop: a goal that runs, or that completed and still comes
    /// to rest, comes to rest and ends cancelled for the stop; a goal
    /// admitted and on its way to the loop ends cancelled for it as it
    /// arrives. The follower holds the base against the leader, and the
    /// limiter brings the base to rest. Answers whether the stop stopped the
    /// base: it changed how a goal ends, or the leader streamed.
    fn stop(&mut self, reason: &str) -> bool {
        let reason = stop_reason(reason);
        info!("robot stop: {reason}");
        let ended_goal = match &mut self.goal {
            Some(goal) => {
                // A cancel its caller sent before the stop keeps its reason.
                if let Some(cancel) = goal.cancel_reason() {
                    goal.cancel(cancel);
                }
                goal.cancel(reason)
            }
            None => self.slot.stop_unstarted(&reason),
        };
        let stream_live = match self.now_ns() {
            Some(now_ns) => {
                self.limits
                    .take_setpoint(PlanarTwist::ZERO, expired_at(now_ns));
                self.follower.stop(now_ns)
            }
            None => false,
        };
        ended_goal || stream_live
    }

    /// Run every step due on the node's clock, then publish the report of the
    /// newest measurement the clock has reached. A clock that reads earlier
    /// than the last step forgets the step ([`LastTick::went_back`]) and starts
    /// the base's timing over first. With no step, the next falls on the grid
    /// point at or before the clock's time, so a clock that reads between grid
    /// points steps the base at once.
    async fn advance(&mut self) {
        let Some(now_ns) = self.now_ns() else {
            return;
        };
        if self.last_step.went_back(now_ns) {
            self.start_timing_over(now_ns).await;
        }
        let step_ns = self.config.step_ns;
        let mut next_ns = self.last_step.time().map_or_else(
            || grid_point_at_or_before(now_ns, step_ns),
            |last_ns| last_ns + step_ns,
        );
        while next_ns <= now_ns {
            self.step(next_ns).await;
            next_ns += step_ns;
        }
        self.publish_reports(now_ns).await;
    }

    /// The base's clock reads `now_ns`, earlier than the last step, which the
    /// loop forgot: the base's timing starts over on that time. A goal in
    /// flight fails with `resource_unavailable` and the base comes to rest
    /// through the limiter, the steps fall on the grid of the new time, the
    /// leader's stream and the robot stop's hold last on from `now_ns`, and
    /// an epoch whose last measurement lies after `now_ns` closes, so the
    /// wheels start a new epoch on their next measurement.
    async fn start_timing_over(&mut self, now_ns: i64) {
        warn!("the base's clock went back to {now_ns} ns: its timing starts over");
        let failure = Failure::new(FailureKind::ResourceUnavailable, CLOCK_WENT_BACK);
        self.fail_goal_now(failure, now_ns).await;
        self.limits
            .take_setpoint(PlanarTwist::ZERO, expired_at(now_ns));
        self.executing_since_ns = None;
        self.follower.clock_went_back(now_ns);
        self.status.clock_went_back(now_ns);
        if let Some(epoch) = self
            .epoch
            .as_mut()
            .filter(|epoch| epoch.last.timestamp_ns > now_ns)
        {
            epoch.closed = true;
            self.published = None;
            self.start_rest_over();
            self.set_reporting(false, now_ns);
        }
    }

    /// One step of the limiter at `now_ns`, the wheels judged at that time.
    async fn step(&mut self, now_ns: i64) {
        self.last_step.tick(now_ns);
        let reporting = self.wheels_report_at(now_ns);
        self.set_reporting(reporting, now_ns);
        if !reporting {
            self.silent = true;
            let failure = Failure::new(
                FailureKind::ResourceUnavailable,
                "the wheels stopped reporting",
            );
            self.fail_goal_now(failure, now_ns).await;
            // A base on silent wheels takes no setpoint, the leader's
            // included.
            self.limits
                .take_setpoint(PlanarTwist::ZERO, expired_at(now_ns));
        }
        let dt = seconds(self.config.step_ns);
        let pose = self.pose();
        let velocity = self.limits.last_velocity();
        if let Some(goal) = &mut self.goal {
            if let Some(reason) = goal.cancel_reason() {
                goal.cancel(reason);
            }
            let setpoint = goal.setpoint(seen_from_start(pose, goal.start), velocity, now_ns, dt);
            self.limits.take_setpoint(setpoint, now_ns);
        }
        let output = self.limits.tick(now_ns);
        self.executing_since_ns = match output {
            Some(executed) if executed != PlanarTwist::ZERO => {
                Some(self.executing_since_ns.unwrap_or(now_ns))
            }
            _ => None,
        };
        let command = self.limits.last_velocity();
        if command == PlanarTwist::ZERO {
            self.status.set_resting(false);
        }
        if let Some(velocity) = output {
            self.send_wheel_setpoint(velocity, reporting, now_ns).await;
        }
        self.publish_reports(now_ns).await;
        let stillness = self.stillness(now_ns);
        let measured = self.measured_velocity();
        let Some(goal) = &mut self.goal else { return };
        goal.note_command(command, now_ns);
        let pose = seen_from_start(pose, goal.start);
        // Completion is decided first: a base that rests within its
        // tolerances when its settle ends completes.
        if let Some(ending) = goal.ready_ending(pose, now_ns, stillness) {
            return self.end_goal_now(Outcome::Ending(ending)).await;
        }
        if let Some(ending) = goal.unsettled_cancel(now_ns) {
            warn!(
                "the base still moves at {:.3} m/s along x and turns at {:.3} rad/s \
                 {:.3} s after its goal was cancelled: the goal ends",
                measured.linear_x(),
                measured.angular_z(),
                seconds(goal.motion.settle_timeout_ns())
            );
            return self.end_goal_now(Outcome::Ending(ending)).await;
        }
        if let Some(failure) = goal.settle_failure(pose, command, measured, stillness, now_ns) {
            return self.fail_goal_now(failure, now_ns).await;
        }
        goal.publish_feedback(pose).await;
    }

    /// Stream the wheel setpoint of `velocity` over one step
    /// ([`WheelSetpoint::next`]) on the measured angles while the wheels are
    /// `reporting`; while they are silent, on the angles the setpoint last
    /// sent in the epoch put them at, so each wheel runs on from it.
    async fn send_wheel_setpoint(&mut self, velocity: PlanarTwist, reporting: bool, now_ns: i64) {
        let rates = self.config.wheels.wheel_rates(velocity);
        let dt = seconds(self.config.step_ns);
        let bound = self.config.anchor_bound_rad();
        let Some(epoch) = self.epoch.as_mut() else {
            return;
        };
        let measured = match epoch.sent {
            Some(sent) if !reporting => sent.positions,
            _ => epoch.last.positions,
        };
        let setpoint = WheelSetpoint::next(epoch.sent, measured, rates, bound, dt);
        epoch.sent = Some(setpoint);
        let publishers = &mut self.publishers;
        let sent = publishers
            .port
            .send_wheel_setpoint(wire_from_ns(now_ns), setpoint)
            .await;
        publishers.wheels.log_unsent(sent);
    }

    /// Take `message` into the robot's tree and publish it on transforms, the
    /// log naming why a set of transforms makes no message: whether the tree
    /// took it.
    async fn publish_transforms(
        &mut self,
        message: Result<MovingMessage, TransformsError>,
    ) -> bool {
        let publishers = &mut self.publishers;
        let message = match message {
            Ok(message) => message,
            Err(e) => {
                publishers
                    .transforms
                    .log_throttled(|| error!("transforms build: {e}"));
                return false;
            }
        };
        let taken = publishers
            .tree
            .take_moving(&publishers.measured_by, &message);
        if let Err(e) = &taken {
            publishers
                .transforms
                .log_throttled(|| error!("the robot's tree refused the transforms: {e}"));
        }
        let sent = publishers.port.send_transforms(message).await;
        publishers.transforms.log_unsent(sent);
        taken.is_ok()
    }

    /// At `now_ns`, while the wheels report: publish the report of the newest
    /// measurement the clock has reached since the last one; with none,
    /// publish the last one again, while it is fresh ([`fresh_at`]), when
    /// waiting a step more would leave [`REPORT_PERIOD_NS`] without one.
    async fn publish_reports(&mut self, now_ns: i64) {
        if !self.wheels_report_at(now_ns) {
            return;
        }
        if let Some(report) = self.pending.take_newest_reached(now_ns) {
            self.rest
                .note(report.timestamp_ns, [report.linear, 0.0, report.angular]);
            return self.publish(report, now_ns).await;
        }
        let Some(Published { report, at_ns }) = self.published else {
            return;
        };
        if fresh_at(report.timestamp_ns, now_ns)
            && now_ns - at_ns + self.config.step_ns > REPORT_PERIOD_NS
        {
            self.publish(report, now_ns).await;
        }
    }

    /// Publish `report` at `now_ns`: first the transform odom to
    /// base_footprint on transforms, which the robot's tree takes, the goals
    /// placed by the report's odometry from then
    /// ([`BaseStatus::odometry_start`]); then base_states, and drive_states to
    /// the leader with the limits describe_base answers
    /// ([`BaseConfig::motion_limits`]) and its follow_state. A goal sent on a
    /// base_states is so placed by the odometry it reports. The mode is
    /// standing while the base rests by base_state's rule as of the report and
    /// moving otherwise: the node senses no state of the base's drives. The
    /// goal handlers read the base's rest from this base_states on
    /// ([`BaseStatus::at_rest`]). Its parts_within_footprint is the robot's
    /// flag at the report's timestamp ([`PartsWithinFootprint::at`]).
    async fn publish(&mut self, report: StateReport, now_ns: i64) {
        self.published = Some(Published {
            report,
            at_ns: now_ns,
        });
        let StateReport {
            timestamp_ns,
            odometry_start,
            pose,
            linear,
            angular,
        } = report;
        let timestamp = wire_from_ns(timestamp_ns);
        let odometry = transforms::odometry_message(timestamp, pose, odometry_start);
        if self.publish_transforms(odometry).await {
            self.status.set_odometry_start(odometry_start);
        }
        let (position, orientation) = transforms::position_and_orientation(pose);
        let at_rest = self.rest.rests(self.config.rest.bounds());
        self.status.set_at_rest(at_rest);
        let mode = match at_rest {
            true => BaseMode::Standing,
            false => BaseMode::Moving,
        };
        let state = BaseState {
            timestamp,
            odometry_start,
            frame: ODOMETRY_FRAME,
            child_frame: MOBILE_ROBOT_FRAME,
            position,
            orientation,
            linear_velocity: [linear, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, angular],
            mode,
            parts_within_footprint: self.parts.at(timestamp_ns),
        };
        let sent = self.publishers.port.send_base_state(state).await;
        self.publishers.base_states.log_unsent(sent);
        let follow_state = self.follower.state(now_ns, self.slot.is_claimed());
        let drive = DriveState {
            state,
            limits: self.config.motion_limits(),
            follow_state,
        };
        let sent = self.publishers.port.send_drive_state(drive).await;
        self.publishers.drive_states.log_unsent(sent);
    }
}

/// Run the loop until `cancelled` resolves or every event sender is gone.
/// The poll wakes the loop once per step of wall time, so it steps while no
/// event arrives; every time the loop reads is the node's clock.
pub async fn run<P: BasePort>(
    mut base: Base<P>,
    mut events: mpsc::Receiver<Event<P>>,
    cancelled: impl Future<Output = ()>,
) {
    let mut cancelled = std::pin::pin!(cancelled);
    let step = Duration::from_nanos(base.config.step_ns.unsigned_abs());
    let mut poll = tokio::time::interval(step);
    poll.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            () = &mut cancelled => return,
            event = events.recv() => match event {
                Some(event) => base.handle(event).await,
                None => return,
            },
            _ = poll.tick() => {}
        }
        base.advance().await;
    }
}

#[cfg(test)]
mod tests;
