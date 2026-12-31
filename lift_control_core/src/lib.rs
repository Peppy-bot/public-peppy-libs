//! A vertical prismatic joint on the instance clock. The caller supplies
//! measured state, checks the other moving parts and sends each command.

#![forbid(unsafe_code)]

mod model;
mod motion;

use std::time::{Duration, SystemTime};

use control_core::halt::HoldRefusalKind;
use control_core::node_clock::wire_from_ns;
use control_core::robot_tree;
use control_core::time::Rewind;

pub use model::{LiftModel, LiftModelError};
use motion::Plan;
pub use motion::{LiftCommand, LiftGoalFields};

const SILENCE: Duration = Duration::from_millis(500);
const REST_VELOCITY_M_S: f64 = 0.001;
const HOLD_TOLERANCE_M: f64 = 0.001;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    Rejected,
    PreconditionFailed,
    ResourceUnavailable,
    AttemptFailed,
    Timeout,
    Halted,
    LeaderStreaming,
}

impl From<HoldRefusalKind> for FailureKind {
    fn from(kind: HoldRefusalKind) -> Self {
        match kind {
            HoldRefusalKind::Halted => Self::Halted,
            HoldRefusalKind::ResourceUnavailable => Self::ResourceUnavailable,
        }
    }
}

pub type Failure = robot_tree::Failure<FailureKind>;

fn silent() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "the lift is silent. Retry once lift_states reports",
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftState {
    pub position: f64,
    pub velocity: f64,
    pub timestamp: SystemTime,
}

struct Report {
    state: LiftState,
    counted_at: SystemTime,
}

impl Report {
    fn fresh_at(&self, now: SystemTime) -> bool {
        now.duration_since(self.counted_at)
            .is_ok_and(|age| age <= SILENCE)
    }
}

pub enum Signal {
    Run,
    Cancel(String),
    Fail(Failure),
}

#[derive(Debug, PartialEq)]
pub enum End {
    Completed(f64),
    Cancelled { reason: String, position: f64 },
    Failed(Failure),
}

pub struct Step {
    pub command: Option<LiftCommand>,
    pub end: Option<End>,
}

pub struct LiftControl {
    model: LiftModel,
    report: Option<Report>,
    early: Option<Report>,
    commanded: Option<f64>,
    plan: Option<Plan>,
    clock: Rewind<i64>,
}

impl LiftControl {
    pub fn new(model: LiftModel) -> Self {
        Self {
            model,
            report: None,
            early: None,
            commanded: None,
            plan: None,
            clock: Rewind::new(0, 0),
        }
    }

    pub fn active(&self) -> bool {
        self.plan.is_some()
    }

    /// Publish the sample when this returns true. A simulator can send a
    /// measurement before its clock tick. Keep the nearest one for advance.
    pub fn observe(&mut self, state: LiftState, now_ns: i64) -> bool {
        let now = wire_from_ns(now_ns);
        let report = Report {
            state,
            counted_at: state.timestamp.min(now),
        };
        if now_ns < 0
            || !state.position.is_finite()
            || !state.velocity.is_finite()
            || state.timestamp < SystemTime::UNIX_EPOCH
            || state
                .timestamp
                .duration_since(now)
                .is_ok_and(|ahead| ahead > SILENCE)
            || !report.fresh_at(now)
            || self
                .report
                .as_ref()
                .is_some_and(|last| state.timestamp <= last.state.timestamp)
            || self
                .early
                .as_ref()
                .is_some_and(|early| state.timestamp == early.state.timestamp)
        {
            return false;
        }
        if state.timestamp > now {
            if self
                .early
                .as_ref()
                .is_none_or(|early| !early.fresh_at(now) || state.timestamp < early.state.timestamp)
            {
                self.early = Some(report);
            }
            return false;
        }
        self.accept(report, now_ns);
        true
    }

    /// Call before the other parts check the lift and before tick. A buffered
    /// sample counts from arrival and is published once its stamp is reached.
    pub fn advance(&mut self, now_ns: i64) -> Option<LiftState> {
        if self.clock.observe_stamp(now_ns) {
            return None;
        }
        let now = wire_from_ns(now_ns);
        let report = self.early.take_if(|early| early.state.timestamp <= now)?;
        if !report.fresh_at(now) {
            return None;
        }
        Some(self.accept(report, now_ns))
    }

    fn accept(&mut self, report: Report, now_ns: i64) -> LiftState {
        let state = report.state;
        self.early
            .take_if(|early| early.state.timestamp <= state.timestamp);
        if self.measured(now_ns).is_none() {
            self.commanded = Some(self.limited(state.position));
            if let Some(plan) = &mut self.plan {
                plan.lost_sensing = true;
            }
        }
        self.report = Some(report);
        state
    }

    pub fn measured(&self, now_ns: i64) -> Option<LiftState> {
        let report = self.report.as_ref()?;
        let now = wire_from_ns(now_ns);
        (now_ns >= 0 && report.state.timestamp <= now && report.fresh_at(now))
            .then_some(report.state)
    }

    pub fn at_rest(&self, now_ns: i64) -> bool {
        !self.active()
            && self.measured(now_ns).is_some_and(|state| {
                state.velocity.abs() <= REST_VELOCITY_M_S
                    && self
                        .commanded
                        .is_some_and(|hold| (hold - state.position).abs() <= HOLD_TOLERANCE_M)
            })
    }

    fn limited(&self, position: f64) -> f64 {
        let lift = self.model.lift();
        position.clamp(lift.lower, lift.upper)
    }

    pub fn start(&mut self, fields: LiftGoalFields, now_ns: i64) -> Result<(), Failure> {
        let plan = Plan::new(self.model.lift(), fields, self.measured(now_ns), now_ns)?;
        if self.active() {
            return Err(Failure::new(
                FailureKind::PreconditionFailed,
                "another move_lift is running. Wait for it to end, then retry",
            ));
        }
        self.clock = Rewind::new(now_ns, 0);
        self.plan = Some(plan);
        Ok(())
    }

    /// The node also calls this for a reset between two increasing ticks.
    pub fn reset(&mut self) -> Option<End> {
        self.report = None;
        self.early = None;
        self.commanded = None;
        self.clock = Rewind::new(0, 0);
        self.plan.take().map(|_| {
            End::Failed(Failure::new(
                FailureKind::ResourceUnavailable,
                "the clock went back. Retry once lift_states reports",
            ))
        })
    }

    pub fn tick(&mut self, now_ns: i64, signal: Signal) -> Step {
        if self.clock.observe_stamp(now_ns) {
            return Step {
                end: self.reset(),
                command: None,
            };
        }
        let measured = self.measured(now_ns);
        let end = self
            .plan
            .as_ref()
            .and_then(|plan| match (signal, measured) {
                (Signal::Cancel(reason), _) => Some(End::Cancelled {
                    reason,
                    position: self
                        .report
                        .as_ref()
                        .expect("a plan starts with a measurement")
                        .state
                        .position,
                }),
                (_, Some(_)) if plan.lost_sensing => Some(End::Failed(silent())),
                (_, None) => Some(End::Failed(silent())),
                (Signal::Fail(failure), _) => Some(End::Failed(failure)),
                (Signal::Run, Some(state)) => plan.ending(now_ns, state.position),
            });
        if let Some(outcome) = &end {
            let plan = self.plan.take().expect("a goal ended");
            self.commanded = match outcome {
                End::Completed(_) => Some(plan.target),
                End::Cancelled { .. } | End::Failed(_) => measured
                    .map(|s| self.limited(s.position))
                    .or(self.commanded),
            };
        }
        let command = match &self.plan {
            Some(plan) => {
                let command = plan.command(now_ns);
                self.commanded = Some(command.position);
                Some(command)
            }
            None => self.commanded.map(LiftCommand::hold),
        };
        Step { command, end }
    }
}
