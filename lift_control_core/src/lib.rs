//! A vertical prismatic joint on the instance clock. The caller supplies
//! measured state, checks the other moving parts and sends each command.

#![forbid(unsafe_code)]

mod model;
mod motion;

use std::collections::VecDeque;
use std::time::{Duration, SystemTime};

use control_core::halt::HoldRefusalKind;
use control_core::node_clock::wire_from_ns;
use control_core::robot_tree;
use control_core::time::Rewind;

pub use model::{LiftModel, LiftModelError};
use motion::Plan;
pub use motion::{LiftCommand, LiftGoalFields};

const SILENCE: Duration = Duration::from_millis(500);
// One silence window of readings at 1 kHz, even with the clock paused.
const MAX_EARLY: usize = SILENCE.as_millis() as usize;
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
    fn due(&self, now: SystemTime) -> bool {
        self.state.timestamp <= now && self.fresh_at(now)
    }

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

// A successful move keeps commanding the target. Under load the lift can
// come to rest elsewhere inside the goal's settling tolerance.
#[derive(Clone, Copy)]
enum Hold {
    Target,
    Settling { tolerance: f64 },
    Settled { position: f64 },
}

pub struct LiftControl {
    model: LiftModel,
    report: Option<Report>,
    early: VecDeque<Report>,
    unpublished: bool,
    commanded: Option<f64>,
    hold: Hold,
    plan: Option<Plan>,
    clock: Rewind<i64>,
}

impl LiftControl {
    pub fn new(model: LiftModel) -> Self {
        Self {
            model,
            report: None,
            early: VecDeque::new(),
            unpublished: false,
            commanded: None,
            hold: Hold::Target,
            plan: None,
            clock: Rewind::new(0, 0),
        }
    }

    pub fn active(&self) -> bool {
        self.plan.is_some()
    }

    /// Publish the sample when this returns true. A simulator can send a
    /// measurement before its clock tick. Keep the nearest stamps for advance.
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
        {
            return false;
        }
        self.promote_due(now);
        if self
            .report
            .as_ref()
            .is_some_and(|last| state.timestamp <= last.state.timestamp)
        {
            return false;
        }
        if state.timestamp > now {
            if let Err(index) = self
                .early
                .binary_search_by_key(&state.timestamp, |r| r.state.timestamp)
                && index < MAX_EARLY
            {
                if self.early.len() == MAX_EARLY {
                    self.early.pop_back();
                }
                self.early.insert(index, report);
            }
            return false;
        }
        self.accept(report, now);
        true
    }

    /// Return the newest buffered measurement for publication once. Admission
    /// checks can already read it when the clock reaches its stamp.
    pub fn advance(&mut self, now_ns: i64) -> Option<LiftState> {
        if self.clock.observe_stamp(now_ns) {
            return None;
        }
        self.promote_due(wire_from_ns(now_ns));
        if std::mem::take(&mut self.unpublished) {
            return self.measured(now_ns);
        }
        None
    }

    fn promote_due(&mut self, now: SystemTime) {
        let reached = self.early.partition_point(|r| r.state.timestamp <= now);
        let newest = self.early.drain(..reached).next_back();
        if let Some(report) = newest {
            self.accept(report, now);
        }
    }

    fn live_command(&self, now: SystemTime) -> Option<f64> {
        self.report.as_ref().filter(|r| r.due(now))?;
        self.commanded
    }

    fn accept(&mut self, report: Report, now: SystemTime) {
        if report.fresh_at(now) && self.live_command(now).is_none() {
            self.commanded = Some(self.limited(report.state.position));
            if let Some(plan) = &mut self.plan {
                plan.lost_sensing = true;
            }
        }
        if report.fresh_at(now) {
            self.hold = self.hold_at(report.state, now);
        }
        self.unpublished = report.state.timestamp > report.counted_at;
        self.report = Some(report);
    }

    pub fn measured(&self, now_ns: i64) -> Option<LiftState> {
        if now_ns < 0 {
            return None;
        }
        let now = wire_from_ns(now_ns);
        self.early
            .iter()
            .rev()
            .chain(self.report.iter())
            .find(|r| r.state.timestamp <= now)
            .filter(|r| r.fresh_at(now))
            .map(|r| r.state)
    }

    fn hold_at(&self, state: LiftState, now: SystemTime) -> Hold {
        let Some(target) = self.live_command(now) else {
            return Hold::Target;
        };
        if state.velocity.abs() > REST_VELOCITY_M_S {
            return self.hold;
        }
        let distance = (target - state.position).abs();
        if distance <= HOLD_TOLERANCE_M {
            return Hold::Target;
        }
        match self.hold {
            Hold::Settling { tolerance } if distance <= tolerance => Hold::Settled {
                position: self.limited(state.position),
            },
            hold => hold,
        }
    }

    /// A stationary command and a fresh measurement within 1 mm of the hold.
    /// Wheel acceleration can briefly shake a carriage that stays in this band.
    pub fn holding(&self, now_ns: i64) -> bool {
        self.held_state(now_ns).is_some()
    }

    pub fn at_rest(&self, now_ns: i64) -> bool {
        self.held_state(now_ns)
            .is_some_and(|state| state.velocity.abs() <= REST_VELOCITY_M_S)
    }

    fn held_state(&self, now_ns: i64) -> Option<LiftState> {
        if self.active() {
            return None;
        }
        let state = self.measured(now_ns)?;
        let now = wire_from_ns(now_ns);
        let reference = match self.hold_at(state, now) {
            Hold::Target => self
                .live_command(now)
                .unwrap_or_else(|| self.limited(state.position)),
            Hold::Settled { position } => position,
            Hold::Settling { .. } => return None,
        };
        ((reference - state.position).abs() <= HOLD_TOLERANCE_M).then_some(state)
    }

    fn limited(&self, position: f64) -> f64 {
        let lift = self.model.lift();
        position.clamp(lift.lower, lift.upper)
    }

    pub fn start(&mut self, fields: LiftGoalFields, now_ns: i64) -> Result<(), Failure> {
        self.promote_due(wire_from_ns(now_ns));
        let plan = Plan::new(self.model.lift(), fields, self.measured(now_ns), now_ns)?;
        if self.active() {
            return Err(Failure::new(
                FailureKind::PreconditionFailed,
                "another move_lift is running. Wait for it to end, then retry",
            ));
        }
        self.clock = Rewind::new(now_ns, 0);
        self.hold = Hold::Target;
        self.plan = Some(plan);
        Ok(())
    }

    /// The node also calls this for a reset between two increasing ticks.
    pub fn reset(&mut self) -> Option<End> {
        self.report = None;
        self.early.clear();
        self.unpublished = false;
        self.commanded = None;
        self.hold = Hold::Target;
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
        self.promote_due(wire_from_ns(now_ns));
        let measured = self.measured(now_ns);
        let stop = matches!(signal, Signal::Cancel(_));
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
        if matches!(end, Some(End::Completed(_))) {
            let plan = self.plan.take().expect("a completed goal has a plan");
            self.commanded = Some(plan.target);
            self.hold = Hold::Settling {
                tolerance: plan.tolerance.get(),
            };
            self.hold = self.hold_at(
                measured.expect("completion requires a measurement"),
                wire_from_ns(now_ns),
            );
        } else if stop || end.is_some() {
            // The previous goal can have settled within tolerance while the lift
            // is still approaching its target.
            self.plan = None;
            self.hold = Hold::Target;
            self.commanded = measured
                .map(|s| self.limited(s.position))
                .or(self.commanded);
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
