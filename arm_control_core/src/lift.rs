//! The lift that carries the arms, as the coordination loop runs it beside
//! them ([`Lift`]): its measurements, which the loop keeps over lift_state's
//! silence and stands each arm's base on, the goals of lift_motion that a
//! node's handler admits ([`LiftGoal`]), the lift's move slot, the run of each
//! goal, which the node implements ([`LiftControl`]), and the lift's sends
//! through the output port the node implements over its publishers
//! ([`LiftOutputs`]), each with the throttled log of its failures. A node
//! whose robot has no lift passes none, of the type [`NoLift`] names.
//!
//! Each tick the loop reads the lift's measurement once, hands the run its
//! tick ([`LiftTick`]), judges the command the run wants with the guard
//! ([`crate::governor::Governor::guard_lift_step`]), sends it, and tells the
//! run what went out ([`LiftControl::sent`]). The run asks the loop to judge
//! a move against the robot's body before the lift moves ([`LiftCheck`]), and
//! the verdict comes back on a later tick.

use std::collections::VecDeque;
use std::future::Future;
use std::time::{Duration, SystemTime};

use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::node_clock::ns_from_wire;
use control_core::port::{PortError, Slot};
use control_core::positive_finite::PositiveFinite;
use control_core::stream_window::{SILENT_AFTER_NS, fresh_at};
use tokio::sync::{mpsc, watch};
use tracing::error;

use crate::failure::{Failure, FailureKind, PathFailure};
use crate::path_checks::Verdict;
use crate::planner::GoalEnd;
use crate::settle::Settle;

/// The words a goal of lift_motion holds the slot of each limb by, which a
/// goal of the limb that the slot refuses gives.
pub const LIFT_GOAL_RUNS: &str =
    "a goal of lift_motion runs on the lift: wait for it to end, then retry";

/// The refusal of a goal of an arm, and of a plan check, while the arm is
/// held for the lift's silence ([`crate::liveness::Readiness::LiftHeld`]).
pub const LIFT_SILENT: &str = "the lift's position sensing is silent and the lift may still move: retry once lift_states reports";

/// The spacing of the probes of a move of the lift that the loop judges
/// before the lift moves, as a fraction of the lift's range: lift_motion's
/// 0.005, MoveIt's longest valid segment fraction.
const CHECK_SPACING_OF_RANGE: f64 = 0.005;

/// The failure of a running move of an arm the loop holds for the lift's
/// silence.
pub fn lift_silent_failure() -> Failure {
    Failure::new(
        FailureKind::AttemptFailed,
        "the lift's position sensing fell silent with the lift away from its command: the arm \
         holds where it stands",
    )
}

/// One measurement of the lift: the position (m) and the velocity (m/s) of
/// its joint, at the time its follower stamped them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftState {
    pub position: f64,
    pub velocity: f64,
    pub timestamp: SystemTime,
}

/// What a move_lift goal asks for, parsed: the position to move the lift's
/// joint to, within its limits, the least time the move takes, and its
/// settle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftRequest {
    pub target: f64,
    pub duration: Duration,
    pub settle: Settle<f64>,
}

/// The context of a move_lift goal, which the node implements over its
/// generated one: the reason of its caller's cancel, and each end of the
/// goal, built as its reply.
pub trait LiftContext: Send + Sync {
    /// The reason of the cancel the goal's caller sent, or `None` before one.
    fn cancel_reason(&self) -> Option<String>;

    /// Complete the goal: the lift measured at `final_position` (m) when it
    /// ended, `action_time_s` of wall time after the loop took it.
    fn complete(&self, final_position: f64, action_time_s: f64) -> GoalEnd<'_>;

    /// End the goal cancelled for `reason`, with its result.
    fn complete_cancelled(
        &self,
        reason: String,
        final_position: f64,
        action_time_s: f64,
    ) -> GoalEnd<'_>;

    /// Fail the goal with `failure`, with no result.
    fn fail(&self, failure: PathFailure) -> GoalEnd<'_>;
}

/// A move_lift goal the node's handler admitted: its request, its context,
/// and the releases of the claim of the lift's slot and of every hold its
/// admission took, which each end of the goal drops before its reply is
/// built.
pub struct LiftGoal {
    pub request: LiftRequest,
    pub ctx: Box<dyn LiftContext>,
    pub claims: Vec<SlotRelease>,
}

impl LiftGoal {
    /// Fail the goal with `failure` before the lift moved, every claim freed
    /// before the failure is built.
    pub async fn fail(self, failure: PathFailure) {
        let Self { ctx, claims, .. } = self;
        drop(claims);
        if let Err(e) = ctx.fail(failure).await {
            error!("move_lift end: {e}");
        }
    }

    /// End the goal cancelled for `reason` before the lift moved, the lift
    /// measured at `measured`, every claim freed before the end is built.
    /// The loop ends it as it takes it, so no time has passed.
    pub async fn stop(self, reason: &str, measured: f64) {
        let Self { ctx, claims, .. } = self;
        drop(claims);
        if let Err(e) = ctx
            .complete_cancelled(reason.to_string(), measured, 0.0)
            .await
        {
            error!("move_lift end: {e}");
        }
    }
}

/// Where the loop sends the lift's command and its state: a node implements
/// it over the publishers of its lift's pairing slot and of lift_states, each
/// send building its message under `timestamp` and publishing it, or saying
/// why it did not go out.
pub trait LiftOutputs: Send + Sync {
    /// Send the lift's command on its pairing slot: its position, and the
    /// velocity of the step to it.
    fn send_lift_setpoint(
        &self,
        timestamp: SystemTime,
        position: f64,
        velocity: f64,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Send one lift_states: the lift's measured position and velocity at
    /// `timestamp`, the time of the limb_states it goes with.
    fn send_lift_states(
        &self,
        timestamp: SystemTime,
        position: f64,
        velocity: f64,
    ) -> impl Future<Output = Result<(), PortError>> + Send;
}

/// The lift of a robot that has none: no value of it exists, so a node with
/// no lift names its `None` as `None::<Lift<NoLift>>`.
pub enum NoLift {}

impl LiftOutputs for NoLift {
    async fn send_lift_setpoint(&self, _: SystemTime, _: f64, _: f64) -> Result<(), PortError> {
        match *self {}
    }

    async fn send_lift_states(&self, _: SystemTime, _: f64, _: f64) -> Result<(), PortError> {
        match *self {}
    }
}

/// What the loop hands the lift's run on a tick.
pub struct LiftTick {
    /// The runtime clock's time (ns), `None` while it gives none.
    pub now_ns: Option<i64>,
    /// The lift's newest measurement, `None` while its sensing is silent.
    pub measured: Option<LiftState>,
    /// The command the loop sent last.
    pub commanded: f64,
    /// The goal that arrived on this tick, with no stop before it.
    pub arrived: Option<LiftGoal>,
    /// The verdict on the move the run asked the loop to judge, on the tick
    /// it came.
    pub verdict: Option<Verdict>,
}

/// The command the lift's run wants on a tick: a position, and whether it
/// is a step of a hold, the command on its way to where the lift stands,
/// which asks the lift for no velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftCommand {
    pub position: f64,
    pub holds: bool,
}

/// What the lift's run asks of the loop on a tick: the command it wants,
/// none while the lift is to get none, and a judgment to start or stop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftStep {
    pub command: Option<LiftCommand>,
    pub check: Option<LiftCheck>,
}

/// A judgment of a move of the lift against the robot's body, which the loop
/// runs beside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiftCheck {
    /// Judge the move of the lift from `from` to `to`, every limb where it
    /// measures: the verdict comes in a later tick's [`LiftTick::verdict`].
    Judge { from: f64, to: f64 },
    /// Stop the judgment that runs: no verdict comes.
    Stop,
}

/// The command the loop sent on a tick, as the guard let it through, and
/// the command the run wanted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftSent {
    pub command: f64,
    pub wanted: f64,
}

/// The run of the lift's goals, which the node implements: the plan, the
/// chase and the ends of each goal.
pub trait LiftControl: Send + Sync {
    /// This tick's step of the run.
    fn tick(&mut self, tick: LiftTick) -> LiftStep;

    /// What the loop sent on this tick, `None` on a tick it sent no command,
    /// and the reply of the goal that ends on it. Each end takes the goal out
    /// of the run and drops its claims before its reply is built, so a goal
    /// a caller sends on the reply finds every slot free.
    fn sent(&mut self, sent: Option<LiftSent>) -> Option<GoalEnd<'_>>;

    /// End the running goal for robot_stop's `reason`, which names the stop:
    /// whether the stop names the lift. A goal that ends before the lift
    /// moved replies on the tick's [`LiftControl::sent`].
    fn stop(&mut self, reason: &str) -> bool;
}

/// The lift the loop runs beside the arms: its part name, the spacing of the
/// probes of a move's judgment, its measurements, the goals the node's
/// handler admits on its slot, the run of each goal, and its sends.
pub struct Lift<L> {
    name: String,
    check_spacing: PositiveFinite,
    measured: watch::Receiver<Option<LiftState>>,
    goals: mpsc::Receiver<LiftGoal>,
    slot: MoveSlot,
    control: Box<dyn LiftControl>,
    outputs: L,
    setpoints: Slot,
    states: Slot,
    /// The lift's measurements stamped within lift_state's silence of the
    /// newest, in timestamp order, the newest last: the one the loop read
    /// last on each tick.
    window: VecDeque<LiftState>,
    /// The command the loop sent last, from the seed on the position the lift
    /// first measured.
    commanded: f64,
}

impl<L: LiftOutputs> Lift<L> {
    /// The lift `lift` describes, measured on `measured`, its goals received
    /// on `goals` and admitted on `slot`, each run by `control`, its sends
    /// through `outputs`.
    pub fn new(
        lift: &robot_description::Lift,
        measured: watch::Receiver<Option<LiftState>>,
        goals: mpsc::Receiver<LiftGoal>,
        slot: MoveSlot,
        control: Box<dyn LiftControl>,
        outputs: L,
    ) -> Self {
        let check_spacing =
            PositiveFinite::parse(CHECK_SPACING_OF_RANGE * (lift.upper - lift.lower))
                .expect("a lift's upper limit lies above its lower one");
        Self {
            name: lift.name.clone(),
            check_spacing,
            measured,
            goals,
            slot,
            control,
            outputs,
            setpoints: Slot::new(format!("{} joint_setpoints", lift.name)),
            states: Slot::new("lift_states"),
            window: VecDeque::new(),
            commanded: 0.0,
        }
    }

    /// The lift's part name, which robot_stop's stop answers for it.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// The spacing of the probes of a move's judgment.
    pub(crate) fn check_spacing(&self) -> PositiveFinite {
        self.check_spacing
    }

    /// The watch of the lift's measurements, which the seed waits on.
    pub(crate) fn measured(&self) -> &watch::Receiver<Option<LiftState>> {
        &self.measured
    }

    /// The goal queued for the loop, if one is.
    pub(crate) fn queued(&mut self) -> Option<LiftGoal> {
        self.goals.try_recv().ok()
    }

    /// The next goal queued for the loop, once one is; `None` once no handler
    /// can send one.
    pub(crate) async fn queued_wait(&mut self) -> Option<LiftGoal> {
        self.goals.recv().await
    }

    /// The lift's slot.
    pub(crate) fn slot(&self) -> &MoveSlot {
        &self.slot
    }

    /// The run of the lift's goals.
    pub(crate) fn control(&mut self) -> &mut dyn LiftControl {
        &mut *self.control
    }

    /// Take the lift's first measurement, which the seed waited for, and
    /// command the lift where it stands.
    pub(crate) fn seed(&mut self) {
        self.commanded = self.read().position;
    }

    /// The command the loop sent last.
    pub(crate) fn commanded(&self) -> f64 {
        self.commanded
    }

    /// Note `command` as the command the loop sent last.
    pub(crate) fn command(&mut self, command: f64) {
        self.commanded = command;
    }

    /// The newest measurement kept, which the seed proved there is.
    pub(crate) fn newest(&self) -> LiftState {
        *self
            .window
            .back()
            .expect("the seed took the lift's first measurement")
    }

    /// Read the lift's measurement once, keeping it when it is new: the
    /// newest measurement, which the seed proved there is.
    pub(crate) fn read(&mut self) -> LiftState {
        let newest = self
            .measured
            .borrow_and_update()
            .expect("the seed waited for the lift's first measurement");
        self.keep(newest);
        newest
    }

    /// Keep `measurement` in the window when it is newer than the newest kept,
    /// and let go of each measurement stamped more than lift_state's silence
    /// before it.
    fn keep(&mut self, measurement: LiftState) {
        if self
            .window
            .back()
            .is_some_and(|newest| newest.timestamp >= measurement.timestamp)
        {
            return;
        }
        let silence = Duration::from_nanos(SILENT_AFTER_NS.unsigned_abs());
        self.window.retain(|kept| {
            measurement
                .timestamp
                .duration_since(kept.timestamp)
                .is_ok_and(|age| age <= silence)
        });
        self.window.push_back(measurement);
    }

    /// The newest measurement kept, `None` while lift_state's silence holds
    /// at `now_ns` on the runtime clock, and while that clock gives no time.
    pub(crate) fn reporting(&self, now_ns: Option<i64>) -> Option<LiftState> {
        let newest = *self.window.back()?;
        let stamp_ns = ns_from_wire(newest.timestamp)?;
        fresh_at(stamp_ns, now_ns?).then_some(newest)
    }

    /// The newest measurement kept that is stamped at or before `at`.
    pub(crate) fn at_or_before(&self, at: SystemTime) -> Option<LiftState> {
        self.window
            .iter()
            .rev()
            .find(|kept| kept.timestamp <= at)
            .copied()
    }

    /// Send the lift's command at `timestamp`: its position, and the velocity
    /// of the step to it.
    pub(crate) async fn setpoint(&mut self, timestamp: SystemTime, position: f64, velocity: f64) {
        let sent = self
            .outputs
            .send_lift_setpoint(timestamp, position, velocity)
            .await;
        self.setpoints.log_unsent(sent);
    }

    /// Send one lift_states at `timestamp` of `measured`.
    pub(crate) async fn states(&mut self, timestamp: SystemTime, measured: &LiftState) {
        let sent = self
            .outputs
            .send_lift_states(timestamp, measured.position, measured.velocity)
            .await;
        self.states.log_unsent(sent);
    }

    /// Log that the lift's command did not go out: the runtime clock gives no
    /// time to stamp it.
    pub(crate) fn setpoint_unstamped(&mut self, why: &str) {
        self.setpoints
            .log_unsent(Err(PortError::Build(why.to_string())));
    }
}
