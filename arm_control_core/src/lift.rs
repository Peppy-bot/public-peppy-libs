//! The lift that carries the arms, as the coordination loop runs it beside
//! them ([`Lift`]): the lift of the robot's model a backbone runs on its
//! lift's pairing slot ([`LiftModel`]), its measurements, which the loop
//! keeps over lift_state's silence and stands each arm's base on, whether its
//! sensing reports, which the loop writes each tick and a node's handler
//! admits a goal on ([`LiftStatus`]), the goals of lift_motion that a node's
//! handler admits ([`LiftGoal`]), the lift's move slot, the run of each goal
//! ([`LiftControl`], [`run::LiftRun`]) on the base the lift stands on, which
//! the node gives as a goal reads it ([`LiftBase`]), and the lift's sends
//! through its output port ([`LiftOutputs`]), each with the throttled log of
//! its failures. A node whose robot has no lift passes none, of the type
//! [`NoLift`] names.
//!
//! Each tick the loop reads the lift's measurement once, hands the run its
//! tick ([`LiftTick`]), judges the command the run wants with the
//! self-collision governor's guard of a lift step, sends it, and tells the
//! run what went out ([`LiftControl::sent`]). The run asks the loop to judge
//! a move against the robot's body before the lift moves ([`LiftCheck`]), and
//! the verdict comes back on a later tick.

pub mod run;

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::node_clock::ns_from_wire;
use control_core::port::{PortError, Slot};
use control_core::positive_finite::PositiveFinite;
use control_core::stream_window::fresh_at;
use control_core::sync::take_newest;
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

/// The words of the refusal of the lift's silence ([`lift_silent_refusal`]).
const LIFT_SILENT: &str = "the lift's position sensing is silent and the lift may still move: retry once lift_states reports";

/// The spacing of the probes of a move of the lift that the loop judges
/// before the lift moves, as a fraction of the lift's range: lift_motion's
/// 0.005, MoveIt's longest valid segment fraction.
const CHECK_SPACING_OF_RANGE: f64 = 0.005;

/// The refusal of a goal of an arm or a gripper, of a plan check and of a
/// joint path while the loop holds the limbs for the lift's silence
/// ([`crate::liveness::Readiness::LiftHeld`]).
pub fn lift_silent_refusal() -> Failure {
    Failure::new(FailureKind::ResourceUnavailable, LIFT_SILENT)
}

/// The words of the failure of the lift's silence that come before what the
/// part it fails does ([`lift_silent_arm_failure`],
/// [`lift_silent_gripper_failure`]).
const LIFT_FELL_SILENT: &str =
    "the lift's position sensing fell silent with the lift away from its command";

/// The failure of a running move of an arm the loop holds for the lift's
/// silence.
pub fn lift_silent_arm_failure() -> Failure {
    Failure::new(
        FailureKind::AttemptFailed,
        format!("{LIFT_FELL_SILENT}: the arm holds where it stands"),
    )
}

/// The failure of a running move of a gripper the loop holds for the lift's
/// silence.
pub fn lift_silent_gripper_failure() -> Failure {
    Failure::new(
        FailureKind::AttemptFailed,
        format!("{LIFT_FELL_SILENT}: the gripper holds its last setpoint"),
    )
}

/// Why a backbone does not run the lift of a robot's model.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum LiftModelError {
    #[error(
        "the robot's lift is the group {group} of its SRDF, and this backbone runs its lift on \
         the pairing slot {slot}: name the group {slot}"
    )]
    OtherName { group: String, slot: &'static str },

    #[error(
        "the lift's group {group} names {}, and a backbone steps the lift by the least spacing of \
         two named states or more: give the group {group} {} in the SRDF",
        .state.as_deref().map_or_else(|| "no state".to_owned(), |state| format!("one state, {state}")),
        if .state.is_some() { "a second named state" } else { "two named states" }
    )]
    FewerThanTwoStates {
        group: String,
        /// The one state the group names, if it names one.
        state: Option<String>,
    },
}

/// The robot's lift as a backbone runs it on its lift's pairing slot: its
/// group named by the slot's link id, with two named states or more, the
/// least spacing between adjacent ones its step.
#[derive(Debug)]
pub struct LiftModel {
    lift: Arc<robot_description::Lift>,
    step_length: f64,
}

impl LiftModel {
    /// The lift `lift` of the robot's model, run on the pairing slot whose
    /// link id is `slot`, or why a backbone does not run it.
    pub fn of(lift: robot_description::Lift, slot: &'static str) -> Result<Self, LiftModelError> {
        if lift.name != slot {
            return Err(LiftModelError::OtherName {
                group: lift.name,
                slot,
            });
        }
        let step_length = lift
            .step_length()
            .ok_or_else(|| LiftModelError::FewerThanTwoStates {
                group: lift.name.clone(),
                state: lift
                    .named_states
                    .as_slice()
                    .first()
                    .map(|state| state.name.clone()),
            })?;
        Ok(Self {
            lift: Arc::new(lift),
            step_length,
        })
    }

    /// The lift, as the robot's model gives it, which the admission of its
    /// goals shares.
    pub fn lift(&self) -> &Arc<robot_description::Lift> {
        &self.lift
    }

    /// The length of the lift's step (m), above 0: the least spacing between
    /// adjacent named states.
    pub fn step_length(&self) -> f64 {
        self.step_length
    }
}

/// The time a measurement counts at on the runtime clock (ns): the earlier
/// of its stamp and its arrival, the clock's reading when the loop takes it.
/// One rule holds at every reading:
/// - a sample stamped a few milliseconds ahead of the clock counts at its
///   arrival: its time moves earlier, never later;
/// - a late sample from before a step back of the clock counts at its
///   arrival after the step, and stands as the newest until a sample that
///   counts after it, or at its time with a later stamp, arrives.
///
/// A stamp that no time of the clock's nanoseconds holds ([`ns_from_wire`]),
/// one before the clock's origin or past the last of them, counts at no
/// time, and the window does not keep its measurement.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
pub(crate) struct CountedAt(i64);

impl CountedAt {
    /// The time a measurement stamped `stamp` counts at, taken by the loop
    /// at `arrival_ns` on the runtime clock; `None` for a stamp that no time
    /// of the clock's nanoseconds holds.
    pub(crate) fn of(stamp: SystemTime, arrival_ns: i64) -> Option<Self> {
        ns_from_wire(stamp).map(|stamp_ns| Self(stamp_ns.min(arrival_ns)))
    }

    /// The time in nanoseconds of the runtime clock.
    fn ns(self) -> i64 {
        self.0
    }

    /// Whether a measurement that counts at this time is at most lift_state's
    /// silence
    /// ([`SILENT_AFTER_NS`](control_core::stream_window::SILENT_AFTER_NS))
    /// old at `at_ns`, judged for any two times the clock's nanoseconds hold.
    fn fresh_at(self, at_ns: i64) -> bool {
        fresh_at(self.0, at_ns)
    }
}

/// A measurement of the lift the loop keeps, as its follower stamped it, and
/// the time it counts at.
struct Kept {
    measured: LiftState,
    at: CountedAt,
}

impl Kept {
    /// `measured`, taken by the loop at `now_ns` on the runtime clock; `None`
    /// while the clock gives no time, and for a stamp that counts at no time
    /// ([`CountedAt::of`]).
    fn on_arrival(measured: LiftState, now_ns: Option<i64>) -> Option<Self> {
        let at = CountedAt::of(measured.timestamp, now_ns?)?;
        Some(Self { measured, at })
    }

    /// Where the measurement stands in the window's order: by the time it
    /// counts at, then by its stamp, so of two that count at one time on a
    /// clock that moves in steps the later stamped is the newer.
    fn order(&self) -> (CountedAt, SystemTime) {
        (self.at, self.measured.timestamp)
    }
}

/// Whether the lift's position sensing reports, as the goal handlers read
/// it: the coordination loop writes it each tick from the reading the tick
/// acts on, which judges lift_state's silence by the time the newest
/// measurement kept counts at (`Lift::reporting`). It does not report
/// before the loop's first tick, and while the runtime clock gives no time.
/// Clones share it.
#[derive(Clone, Debug, Default)]
pub struct LiftStatus(Arc<AtomicBool>);

impl LiftStatus {
    /// Whether the lift reports, as of the coordination loop's last tick:
    /// lift_state's position sensing is not silent.
    pub fn reports(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    /// Whether the lift reports, as this tick's reading judged it.
    pub(crate) fn set_reports(&self, reports: bool) {
        self.0.store(reports, Ordering::Release);
    }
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
#[derive(Clone, Copy, Debug)]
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

/// Where the loop sends the lift's command and its state: the port over a
/// node's messaging ([`LiftPort`](crate::port::LiftPort)) holds the
/// publishers of the lift's pairing slot and of lift_states, each send
/// building its message under `timestamp` and publishing it, or saying why it
/// did not go out.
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
    /// Whether the runtime clock went back on this tick, to before the last
    /// tick's reading.
    pub clock_went_back: bool,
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

/// The run of the lift's goals: the plan, the chase and the ends of each
/// goal ([`run::LiftRun`]).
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

/// The base the lift stands on, as a goal of the lift reads it and holds it:
/// a node whose robot carries its lift on a base implements it over the
/// base's state and move slot.
pub trait LiftBase: Send + Sync + 'static {
    /// Whether the base's motion sensing reports.
    fn reports(&self) -> bool;

    /// Whether the newest report of the base's motion reported it standing.
    fn at_rest(&self) -> bool;

    /// Hold the base standing at `now_ns` on the runtime clock for a goal of
    /// the lift, by `holder`, the words a goal of the base that the hold
    /// refuses gives: the release that frees the base, or the refusal,
    /// `leader_streaming` while a leader streams the base and
    /// `precondition_failed` while the base moves or another goal holds it.
    fn hold(&self, now_ns: i64, holder: &'static str) -> Result<SlotRelease, Failure>;
}

/// The name the lift's command goes out under, in its port's declare and in
/// the log of its failures: the lift's pairing slot `slot` and the topic.
pub fn setpoints_output(slot: &str) -> String {
    format!("{slot} joint_setpoints")
}

/// The name lift_states goes out under, in its port's declare and in the log
/// of its failures.
pub const STATES_OUTPUT: &str = "lift_states";

/// The lift the loop runs beside the arms: its part name, the spacing of the
/// probes of a move's judgment, its measurements, the goals the node's
/// handler admits on its slot, whether its sensing reports, as that handler
/// reads it, the run of each goal, and its sends.
pub struct Lift<L> {
    name: String,
    check_spacing: PositiveFinite,
    measured: watch::Receiver<Option<LiftState>>,
    goals: mpsc::Receiver<LiftGoal>,
    slot: MoveSlot,
    status: LiftStatus,
    control: Box<dyn LiftControl>,
    outputs: L,
    setpoints: Slot,
    states: Slot,
    /// The lift's measurements that count within lift_state's silence of
    /// the newest, one at each time they count at, in the order of those
    /// times ([`Kept::order`]), the newest last, none at a time after the
    /// runtime clock's last reading.
    window: VecDeque<Kept>,
    /// The command the loop sent last, from the seed on the position the lift
    /// first measured.
    commanded: f64,
}

impl<L: LiftOutputs> Lift<L> {
    /// The lift `lift` describes, measured on `measured`, its goals received
    /// on `goals` and admitted on `slot`, whether it reports written to
    /// `status`, each run by `control`, its sends through `outputs`.
    pub fn new(
        lift: &robot_description::Lift,
        measured: watch::Receiver<Option<LiftState>>,
        goals: mpsc::Receiver<LiftGoal>,
        slot: MoveSlot,
        status: LiftStatus,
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
            status,
            control,
            outputs,
            setpoints: Slot::new(setpoints_output(&lift.name)),
            states: Slot::new(STATES_OUTPUT),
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

    /// Whether the lift reports, as the goal handlers read it.
    pub(crate) fn status(&self) -> &LiftStatus {
        &self.status
    }

    /// The run of the lift's goals.
    pub(crate) fn control(&mut self) -> &mut dyn LiftControl {
        &mut *self.control
    }

    /// Take the lift's first measurement, which the seed waited for, at
    /// `now_ns` on the runtime clock, and command the lift where it stands.
    /// The window keeps it while the clock gives a time and its stamp counts
    /// at one ([`Kept::on_arrival`]).
    pub(crate) fn seed(&mut self, now_ns: Option<i64>) {
        let first = self
            .measured
            .borrow_and_update()
            .expect("the seed waited for the lift's first measurement");
        if let Some(kept) = Kept::on_arrival(first, now_ns) {
            self.keep(kept);
        }
        self.commanded = first.position;
    }

    /// The command the loop sent last.
    pub(crate) fn commanded(&self) -> f64 {
        self.commanded
    }

    /// Note `command` as the command the loop sent last.
    pub(crate) fn command(&mut self, command: f64) {
        self.commanded = command;
    }

    /// The lift's newest measurement, which the seed proved there is.
    pub(crate) fn newest(&self) -> LiftState {
        self.measured
            .borrow()
            .expect("the seed took the lift's first measurement")
    }

    /// The runtime clock went back to `now_ns`, before the loop's last
    /// reading of it: the window lets go of each measurement that counts
    /// after `now_ns`, so it holds no time after the clock's reading; one that
    /// counts at or before it stays, and the lift reports on it while it is
    /// fresh.
    pub(crate) fn clock_went_back(&mut self, now_ns: i64) {
        self.window.retain(|kept| kept.at.ns() <= now_ns);
    }

    /// Read the lift's measurement once at `now_ns` on the runtime clock,
    /// keeping a measurement that arrived since the last read, counted at
    /// that reading, when it is new ([`Lift::keep`]); one that arrives while
    /// the clock gives no time, or whose stamp counts at no time
    /// ([`Kept::on_arrival`]), is not kept. One borrow reads the measurement,
    /// marks it seen and says whether it arrived since the last read
    /// ([`take_newest`]). The newest measurement, which the seed proved there
    /// is.
    pub(crate) fn read(&mut self, now_ns: Option<i64>) -> LiftState {
        let (newest, arrived) = take_newest(&mut self.measured);
        let newest = newest.expect("the seed waited for the lift's first measurement");
        if arrived && let Some(kept) = Kept::on_arrival(newest, now_ns) {
            self.keep(kept);
        }
        newest
    }

    /// Keep `measurement` in the window when it comes after the newest kept
    /// ([`Kept::order`]), and let go of each measurement that counts at its
    /// time or more than lift_state's silence before it.
    fn keep(&mut self, measurement: Kept) {
        if self
            .window
            .back()
            .is_some_and(|newest| newest.order() >= measurement.order())
        {
            return;
        }
        self.window
            .retain(|kept| kept.at < measurement.at && kept.at.fresh_at(measurement.at.ns()));
        self.window.push_back(measurement);
    }

    /// The newest measurement kept, `None` while lift_state's silence holds
    /// at `now_ns` on the runtime clock, and while that clock gives no time.
    pub(crate) fn reporting(&self, now_ns: Option<i64>) -> Option<LiftState> {
        let newest = self.window.back()?;
        newest.at.fresh_at(now_ns?).then_some(newest.measured)
    }

    /// The times of the measurements the window keeps (ns), oldest first.
    #[cfg(test)]
    pub(crate) fn kept_ns(&self) -> Vec<i64> {
        self.window.iter().map(|kept| kept.at.ns()).collect()
    }

    /// The newest measurement kept that counts at or before `at`, as its
    /// follower stamped it.
    pub(crate) fn at_or_before(&self, at: CountedAt) -> Option<LiftState> {
        self.window
            .iter()
            .rev()
            .find(|kept| kept.at <= at)
            .map(|kept| kept.measured)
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

#[cfg(test)]
mod tests {
    use super::*;

    use arm_fixtures::PLATFORM;
    use robot_description::RobotDescription;

    /// The link id of the platform's lift slot, the name its SRDF gives the
    /// lift's group.
    const SLOT: &str = "lift";

    /// The lift of the platform's model, its SRDF edited by `srdf`.
    fn lift_of(srdf: impl FnOnce(&str) -> String) -> robot_description::Lift {
        let model = robot_description::model(PLATFORM).expect("the bundled platform");
        RobotDescription::parse(model.urdf(), &srdf(model.srdf()))
            .expect("the edited description parses")
            .lift()
            .expect("the edited lift is a lift")
            .expect("the platform has a lift")
    }

    /// `srdf` with each `from` replaced by `to`, which it holds at least once.
    fn replaced(srdf: &str, from: &str, to: &str) -> String {
        assert!(srdf.contains(from), "the SRDF holds {from:?}");
        srdf.replace(from, to)
    }

    // The platform's lift runs, its step the spacing of its three named
    // states, 0.175 m.
    #[test]
    fn the_platforms_lift_runs_with_the_spacing_of_its_states_as_its_step() {
        let lift = LiftModel::of(lift_of(str::to_owned), SLOT).expect("the platform's lift");
        assert_eq!(lift.lift().name, SLOT);
        assert!((lift.step_length() - 0.175).abs() < 1e-12, "{lift:?}");
    }

    // A lift group named other than the lift's pairing slot is refused,
    // naming both.
    #[test]
    fn a_lift_group_of_another_name_is_refused_naming_both() {
        let lift = lift_of(|srdf| {
            let srdf = replaced(srdf, r#"group name="lift""#, r#"group name="column""#);
            replaced(&srdf, r#"group="lift""#, r#"group="column""#)
        });
        let refused = LiftModel::of(lift, SLOT).expect_err("a lift named column");
        assert_eq!(
            refused.to_string(),
            "the robot's lift is the group column of its SRDF, and this backbone runs its lift \
             on the pairing slot lift: name the group lift"
        );
    }

    /// `srdf` without its group state `name` of the lift.
    fn without_state(srdf: &str, name: &str) -> String {
        let opening = format!(r#"<group_state name="{name}" group="lift">"#);
        let start = srdf.find(&opening).expect("the SRDF names the state");
        let closing = "</group_state>";
        let end = start + srdf[start..].find(closing).expect("the state closes") + closing.len();
        format!("{}{}", &srdf[..start], &srdf[end..])
    }

    // A lift of fewer than two named states is refused at start, naming the
    // lift's group and the states it names: a backbone steps a lift by the
    // least spacing of its named states.
    #[test]
    fn a_lift_of_fewer_than_two_named_states_is_refused_naming_its_group_and_states() {
        let one = lift_of(|srdf| without_state(&without_state(srdf, "L1175"), "L1350"));
        assert_eq!(one.named_states.as_slice().len(), 1, "{one:?}");
        assert_eq!(
            LiftModel::of(one, SLOT)
                .expect_err("a lift of one state")
                .to_string(),
            "the lift's group lift names one state, L1000, and a backbone steps the lift by the \
             least spacing of two named states or more: give the group lift a second named state \
             in the SRDF"
        );
        let none = lift_of(|srdf| {
            without_state(
                &without_state(&without_state(srdf, "L1000"), "L1175"),
                "L1350",
            )
        });
        assert!(none.named_states.as_slice().is_empty(), "{none:?}");
        assert_eq!(
            LiftModel::of(none, SLOT)
                .expect_err("a lift of no state")
                .to_string(),
            "the lift's group lift names no state, and a backbone steps the lift by the least \
             spacing of two named states or more: give the group lift two named states in the \
             SRDF"
        );
    }
}
