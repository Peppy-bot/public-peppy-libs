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
//! step, measurement and goal follow are this module's and those of the
//! modules it runs: the follower's holds (`follower`), the reports that wait
//! for a publish (`reports`), base_state's rest (`rest`), the checks and the
//! admission of each goal ([`goal`](crate::goal)) and move_base's plan and
//! steering (`move_control`). In this module, each step runs in order: the
//! wheels judged at its time, the setpoint of the goal in flight, the
//! limiter, the wheel setpoint, the reports and the end of the goal; and
//! each wheel setpoint is control_core's [`WheelSetpoint::next`] within
//! `BaseConfig::anchor_bound_rad`, an odometry epoch ends on
//! `BaseConfig::wheel_reach_rad`, the wheels fall silent after
//! [`SILENT_AFTER_NS`](control_core::stream_window::SILENT_AFTER_NS), and the
//! last report goes out again, while it is at most that old, before
//! `REPORT_PERIOD_NS` pass without one.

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
#[derive(Debug)]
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
mod tests {
    use super::*;

    use std::sync::Mutex;

    use control_core::drive_link::FollowState;
    use control_core::footprint::{PartsWithinFootprint, StampedFlags};
    use control_core::node_clock::NodeClock;
    use control_core::odometry::WheelSetpoint;
    use control_core::port::PortError;
    use control_core::stream_window::SILENT_AFTER_NS;
    use control_core::sync::lock_ignoring_poison;
    use node_test_support::{RUNTIME_NS, runtime_clock};

    use crate::config::BaseParameters;
    use crate::test_support::{AXES, HOLDER, NoGoal, params};

    /// The rig's port: it keeps each base_states and the follow_state of each
    /// drive_states it sends.
    #[derive(Clone, Default)]
    struct Sent {
        base_states: Arc<Mutex<Vec<BaseState>>>,
        follow_states: Arc<Mutex<Vec<FollowState>>>,
    }

    impl Sent {
        fn last_base_state(&self) -> BaseState {
            *lock_ignoring_poison(&self.base_states)
                .last()
                .expect("a base_states went out")
        }

        fn last_follow_state(&self) -> FollowState {
            *lock_ignoring_poison(&self.follow_states)
                .last()
                .expect("a drive_states went out")
        }
    }

    impl BasePort for Sent {
        type DriveContext = NoGoal;
        type MoveContext = NoGoal;

        async fn send_wheel_setpoint(
            &self,
            _timestamp: SystemTime,
            _setpoint: WheelSetpoint,
        ) -> Result<(), PortError> {
            Ok(())
        }

        async fn send_base_state(&self, state: BaseState) -> Result<(), PortError> {
            lock_ignoring_poison(&self.base_states).push(state);
            Ok(())
        }

        async fn send_drive_state(&self, state: DriveState) -> Result<(), PortError> {
            lock_ignoring_poison(&self.follow_states).push(state.follow_state);
            Ok(())
        }

        async fn send_transforms(&self, _message: MovingMessage) -> Result<(), PortError> {
            Ok(())
        }
    }

    /// The control loop of the rig's base on botshare_base, whose wheels are
    /// 0.1 m in radius, with its port, the status it writes and its move slot.
    struct Rig {
        base: Base<Sent>,
        sent: Sent,
        status: BaseStatus,
        slot: MoveSlot,
    }

    impl Rig {
        fn new(parts: PartsWithinFootprint) -> Self {
            let config = BaseParameters::parse(&params())
                .expect("the rig's parameters")
                .configure("botshare_base", SystemTime::UNIX_EPOCH)
                .expect("the bundled base");
            let tree = RobotTree::new(Duration::from_secs(10), NodeClock::wall())
                .expect("a window above 0");
            let measured_by = TreePublisher {
                core_node: "core".to_string(),
                instance_id: "base".to_string(),
            };
            let (sent, status, slot) =
                (Sent::default(), BaseStatus::default(), MoveSlot::default());
            let base = Base::new(
                Arc::new(config),
                status.clone(),
                slot.clone(),
                parts,
                Publishers::new(sent.clone(), Arc::new(tree), measured_by),
                runtime_clock,
            );
            Self {
                base,
                sent,
                status,
                slot,
            }
        }

        /// The rig's base of a robot with no limb, standing at 0 on the clock:
        /// its wheels' first measurement taken and reported.
        async fn standing() -> Self {
            let mut rig = Self::new(PartsWithinFootprint::NoLimbs);
            rig.wheels(0, 0.0).await;
            rig.advance_to(0).await;
            assert!(rig.status.at_rest(), "the first report stands");
            rig
        }

        /// One step of the base's limiter (ns).
        fn step_ns(&self) -> i64 {
            self.base.config.step_ns
        }

        /// The loop takes a measurement of `follower` with each wheel at `angle`
        /// (rad), taken at `at_ns`, the clock reading that time.
        async fn wheels_of(&mut self, follower: &str, at_ns: i64, angle: f64) {
            RUNTIME_NS.set(at_ns);
            let state = WheelState {
                positions: [angle; 2],
                timestamp_ns: at_ns,
                follower: follower.to_string(),
            };
            self.base.handle(Event::Wheels(state)).await;
        }

        /// The loop takes a measurement of its wheels' follower ([`Rig::wheels_of`]).
        async fn wheels(&mut self, at_ns: i64, angle: f64) {
            self.wheels_of("wheels", at_ns, angle).await;
        }

        /// The loop takes a setpoint of the leader of `velocity`, received at
        /// `at_ns`, the clock reading that time.
        async fn setpoint(&mut self, velocity: PlanarTwist, at_ns: i64) {
            RUNTIME_NS.set(at_ns);
            self.base
                .handle(Event::Setpoint {
                    velocity,
                    received_ns: at_ns,
                })
                .await;
        }

        /// The clock reads `now_ns`, and the loop runs every step due.
        async fn advance_to(&mut self, now_ns: i64) {
            RUNTIME_NS.set(now_ns);
            self.base.advance().await;
        }
    }

    // Each output of the control loop is named for its declaration and its failure log by the
    // topic it publishes on.
    #[test]
    fn each_output_is_named_by_its_topic() {
        let outputs = [
            Output::Wheels,
            Output::BaseStates,
            Output::DriveStates,
            Output::Transforms,
        ];
        assert_eq!(
            outputs.map(Output::name),
            [
                "wheel joint_setpoints",
                "base_states",
                "drive_states",
                "transforms"
            ]
        );
    }

    #[test]
    fn grid_points_fall_on_whole_periods() {
        assert_eq!(grid_point_at_or_before(1_000, 50), 1_000);
        assert_eq!(grid_point_at_or_before(1_049, 50), 1_000);
        assert_eq!(grid_point_at_or_before(0, 50), 0);
        assert_eq!(grid_point_at_or_before(-1, 50), -50);
    }

    #[test]
    fn a_ramp_reaches_its_target_up_to_rounding() {
        let target = PlanarTwist::new(0.3, 0.0, -1.0).unwrap();
        let rounded = PlanarTwist::new(0.1 + 0.2, 0.0, -1.0).unwrap();
        assert!(reached(rounded, target));
        assert!(!reached(PlanarTwist::new(0.29, 0.0, -1.0).unwrap(), target));
    }

    #[test]
    fn a_cancel_ends_a_running_or_completed_goal_cancelled_and_keeps_an_earlier_cancel() {
        let stop = || "stopped".to_string();
        assert!(matches!(
            cancelled(None, stop()),
            (Ending::Cancelled(reason), true) if reason == "stopped"
        ));
        assert!(matches!(
            cancelled(Some(Ending::Completed), stop()),
            (Ending::Cancelled(reason), true) if reason == "stopped"
        ));
        assert!(matches!(
            cancelled(Some(Ending::Cancelled("by its caller".to_string())), stop()),
            (Ending::Cancelled(reason), false) if reason == "by its caller"
        ));
    }

    #[test]
    fn an_epoch_goes_on_with_its_follower_at_or_after_its_last_stamp_within_the_wheels_reach() {
        let state = |follower: &str, timestamp_ns, angle| WheelState {
            positions: [angle; 2],
            timestamp_ns,
            follower: follower.to_string(),
        };
        let epoch = Epoch {
            follower: "wheels".to_string(),
            odometry_start: std::time::SystemTime::UNIX_EPOCH,
            last: state("wheels", 1_000, 0.0),
            sent: None,
            closed: false,
        };
        // A wheel reaches 1 rad a second and 0.5 rad more.
        let reach = |dt_s: f64| dt_s + 0.5;
        assert!(epoch.continues_with(&state("wheels", 1_000, 0.5), reach));
        assert!(
            epoch.continues_with(&state("wheels", 9_000_001_000, 9.5), reach),
            "a silence goes on with the epoch"
        );
        assert!(!epoch.continues_with(&state("wheels", 999, 0.0), reach));
        assert!(!epoch.continues_with(&state("other_wheels", 2_000, 0.0), reach));
        assert!(
            !epoch.continues_with(&state("wheels", 1_001_000, -0.6), reach),
            "wheels past their reach started over"
        );
        let closed = Epoch {
            closed: true,
            ..epoch
        };
        assert!(
            !closed.continues_with(&state("wheels", 2_000, 0.0), reach),
            "a closed epoch takes no measurement"
        );
    }

    // While the wheels are silent, each step hands the limiter a zero setpoint
    // past drive_link's 0.5 s after any leader's setpoint: the base slows at the
    // deceleration limit, 0.125 m/s a step here, and once at rest the limiter
    // gives nothing.
    #[test]
    fn a_zero_setpoint_past_its_hold_brings_the_base_to_rest_then_gives_nothing() {
        let step_ns = 50_000_000;
        let mut limiter = AXES.limiter_settings(20.0).expect("the rig's axes").start();
        limiter.take_setpoint(PlanarTwist::new(0.2, 0.0, 0.0).unwrap(), 0);
        for step in 1..=4 {
            limiter.tick(step * step_ns);
        }
        let speeds: Vec<Option<f64>> = (5..=8)
            .map(|step| {
                let now_ns = step * step_ns;
                limiter.take_setpoint(PlanarTwist::new(0.5, 0.0, 0.0).unwrap(), now_ns - 1);
                limiter.take_setpoint(PlanarTwist::ZERO, expired_at(now_ns));
                limiter.tick(now_ns).map(PlanarTwist::linear_x)
            })
            .collect();
        assert!(
            matches!(
                speeds.as_slice(),
                [Some(slower), Some(rest), None, None]
                    if (slower - 0.075).abs() < 1e-12 && *rest == 0.0
            ),
            "{speeds:?}"
        );
    }

    // An admitted goal the loop takes ends cancelled for a stop that came on its
    // way, then fails for a clock that went back, then for an odometry that
    // started over since its admission, and starts otherwise.
    #[test]
    fn a_goal_on_its_way_ends_for_a_stop_then_a_clock_back_then_an_odometry_start_over() {
        let failure = |outcome: Option<Outcome>| match outcome {
            Some(Outcome::Failed(failure)) => Some(failure.message),
            _ => None,
        };
        assert!(matches!(
            refusal_at_start(Some("stopped".to_string()), true, true),
            Some(Outcome::Ending(Ending::Cancelled(reason))) if reason == "stopped"
        ));
        assert_eq!(
            failure(refusal_at_start(None, true, true)),
            Some(CLOCK_WENT_BACK.to_string())
        );
        assert_eq!(
            failure(refusal_at_start(None, false, true)),
            Some(ODOMETRY_STARTED_OVER.to_string())
        );
        assert!(refusal_at_start(None, false, false).is_none());
    }

    // The goal handlers read the base's rest from each base_states as it goes out:
    // standing on the first report, moving from the report of a step of 0.1 rad,
    // 0.2 m/s on 0.1 m wheels, and standing again once 0.2 s of reports at rest
    // pass; then moving from when the wheels fall silent, a new epoch starts or the
    // clock goes back past the newest measurement, each until the next base_states.
    #[tokio::test]
    async fn the_status_reads_the_base_at_rest_as_the_newest_base_states_reports_it() {
        let mut rig = Rig::new(PartsWithinFootprint::NoLimbs);
        let step_ns = rig.step_ns();
        let mut modes = Vec::new();
        for (step, angle) in (0..).zip([0.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]) {
            let at_ns = step * step_ns;
            rig.wheels(at_ns, angle).await;
            rig.advance_to(at_ns).await;
            let mode = rig.sent.last_base_state().mode;
            assert_eq!(
                rig.status.at_rest(),
                matches!(mode, BaseMode::Standing),
                "step {step}"
            );
            modes.push(mode.as_str());
        }
        assert_eq!(
            modes,
            [
                "standing", "moving", "moving", "moving", "moving", "moving", "standing"
            ]
        );

        let newest_ns = 6 * step_ns;
        let silent_ns = newest_ns + SILENT_AFTER_NS + step_ns;
        rig.advance_to(silent_ns - step_ns).await;
        assert!(
            rig.status.at_rest(),
            "the wheels report through 0.5 s after their newest measurement"
        );
        rig.advance_to(silent_ns).await;
        assert!(!rig.status.reports() && !rig.status.at_rest(), "silent");
        let resumed_ns = silent_ns + step_ns;
        rig.wheels(resumed_ns, 0.1).await;
        assert!(
            rig.status.reports() && !rig.status.at_rest(),
            "the wheels report again, and the base's rest waits for a base_states"
        );
        rig.advance_to(resumed_ns).await;
        assert!(rig.status.at_rest());

        let epoch_ns = resumed_ns + step_ns;
        rig.wheels_of("other_wheels", epoch_ns, 0.0).await;
        assert!(
            rig.status.reports() && !rig.status.at_rest(),
            "a new epoch starts its rest over"
        );
        rig.advance_to(epoch_ns).await;
        assert!(rig.status.at_rest());

        rig.advance_to(epoch_ns - step_ns).await;
        assert!(
            !rig.status.reports() && !rig.status.at_rest(),
            "a clock that went back past the newest measurement closes its epoch"
        );
    }

    // A hold of the base and a setpoint of the leader meet under the status's
    // lock: a setpoint the loop takes before the hold streams, so the hold is
    // refused and the base follows the setpoint; one it takes after the hold finds
    // the slot held, so the follower drops it and drive_states tells the leader
    // follower_goal.
    #[tokio::test]
    async fn a_setpoint_before_a_hold_refuses_it_and_one_after_it_is_dropped() {
        let forward = PlanarTwist::new(0.2, 0.0, 0.0).expect("a finite velocity");
        let mut before = Rig::standing().await;
        let step_ns = before.step_ns();
        before.setpoint(forward, 0).await;
        assert_eq!(
            before
                .status
                .hold(0, &before.slot, HOLDER)
                .err()
                .map(|failure| failure.kind),
            Some(FailureKind::LeaderStreaming)
        );
        before.wheels(step_ns, 0.0).await;
        before.advance_to(step_ns).await;
        assert_ne!(
            before.base.limits.last_velocity(),
            PlanarTwist::ZERO,
            "the base follows the setpoint"
        );
        assert_eq!(before.sent.last_follow_state(), FollowState::Following);

        let mut after = Rig::standing().await;
        let _held = after
            .status
            .hold(0, &after.slot, HOLDER)
            .expect("the base rests");
        after.setpoint(forward, 0).await;
        after.wheels(step_ns, 0.0).await;
        after.advance_to(step_ns).await;
        assert_eq!(
            after.base.limits.last_velocity(),
            PlanarTwist::ZERO,
            "the follower drops the setpoint"
        );
        assert_eq!(after.sent.last_follow_state(), FollowState::FollowerGoal);
    }

    // Each base_states carries the parts flag at its timestamp: on a robot with
    // limbs, false before their readout records one, then the newest it recorded
    // at or before the timestamp, a flag recorded later than it left out; on a
    // robot with no limb, true.
    #[tokio::test]
    async fn base_states_carries_the_parts_flag_at_its_timestamp() {
        let flags = StampedFlags::new(Duration::from_secs(1));
        let mut rig = Rig::new(PartsWithinFootprint::Limbs(flags.clone()));
        let step_ns = rig.step_ns();
        let mut carried = Vec::new();
        for (step, recorded) in
            (0..).zip([None, Some((0, false)), Some((0, true)), Some((1, false))])
        {
            let at_ns = step * step_ns;
            if let Some((after_ns, within)) = recorded {
                flags.record(at_ns + after_ns, within);
            }
            rig.wheels(at_ns, 0.0).await;
            rig.advance_to(at_ns).await;
            carried.push(rig.sent.last_base_state().parts_within_footprint);
        }
        assert_eq!(carried, [false, false, true, true]);

        let no_limbs = Rig::standing().await;
        assert!(no_limbs.sent.last_base_state().parts_within_footprint);
    }

    // A clock that steps back starts the grid of the steps over: the loop steps at once on the
    // grid point at or before the clock's reading, then on each grid point the clock passes from
    // there.
    #[tokio::test]
    async fn a_clock_that_steps_back_starts_the_grid_over_at_its_reading() {
        let mut rig = Rig::standing().await;
        let step_ns = rig.step_ns();
        rig.advance_to(10 * step_ns).await;
        assert_eq!(rig.base.last_step.time(), Some(10 * step_ns));
        rig.advance_to(3 * step_ns + step_ns / 2).await;
        assert_eq!(
            rig.base.last_step.time(),
            Some(3 * step_ns),
            "the grid point at or before the reading"
        );
        rig.advance_to(5 * step_ns).await;
        assert_eq!(rig.base.last_step.time(), Some(5 * step_ns));
    }
}
