//! A person's steps of a robot's lift, as a leader that a page drives sends them.
//!
//! While a step control is held, the leader sends lift_motion's move_lift goals to the lift's
//! node, one at a time, each to the next of the lift's named states above or below its
//! measured position, as describe_lift gives them, or on a lift with none, to the measured
//! position plus or minus describe_lift's step length, within its limits; on release, it
//! cancels the running goal. When a goal completes and the control is still held, the next
//! goes from the new measured position. A goal that the lift's node refuses, one that fails,
//! one that another caller ends, one that reaches the last step in its direction, and a press
//! with no step left in its direction stop the held step: nothing more is sent until the
//! control is released, and the line says why until the next press. A change of the robot the
//! leader drives reaches the steps as a release.
//!
//! The lift's node refuses a move_lift while a leader streams to the base (`leader_streaming`),
//! through drive_link's window after the leader's last setpoint arrives. So a step held while
//! the leader's own stream is within that window, its release burst included, sends no goal
//! through one step of the leader's loop past it, the setpoint's transit
//! ([`window_ends_ns`](super::window_ends_ns)): its line says it waits, and its goal goes once
//! that passes while the step is still held, as twist_mux 4.5.1 hands the output to a lower
//! input once the higher input's timeout passes (twist_mux.cpp:203-223). A refusal for any
//! other leader's stream stops the held step as every refusal does.

use thiserror::Error;

use super::LiftDeflection;
use crate::positive_finite::PositiveFinite;
use crate::stream_window::StreamWindow;

/// How long a lift may send no lift_states the leader reads before its position sensing is
/// silent (ns): lift_state's bound of silence, 0.5 s.
const MEASURED_WITHIN: StreamWindow<i64> = StreamWindow::new(500_000_000);
/// The duration a step asks for (s): lift_motion's 0, the fastest that describe_lift's
/// max_velocity allows, as a full deflection of a stick asks for the base's limit.
const FASTEST_S: f64 = 0.0;
/// The longest settle_timeout_s that lift_motion's move_lift takes (s).
const SETTLE_TIMEOUT_MAX_S: f64 = 60.0;
/// How near a named state a lift stands at it (m): a step goes to a named state farther than
/// this from the measured position, and settles within it. It is the ramp lag of the
/// platform's simulated lift servo, 1 mm, plus the lift's travel at its 0.018 m/s in one
/// 0.05 s period of lift_states, 0.9 mm, rounded up to the millimeter.
const AT_NAMED_STATE_M: f64 = 0.002;
/// The least travel a step by the step length aims at (m): lift_motion's margin of 0.001 m,
/// within which a measured position counts as at a limit. A shorter step sends no goal.
const LEAST_TRAVEL_M: f64 = 0.001;

/// A step of the lift: up or down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiftStep {
    Up,
    Down,
}

impl LiftStep {
    /// The step that the control of the lift pushed `lift` asks for: up for a deflection above
    /// 0, down for one below, none at rest.
    pub fn of(lift: LiftDeflection) -> Option<Self> {
        let value = lift.value();
        if value > 0.0 {
            return Some(Self::Up);
        }
        if value < 0.0 {
            return Some(Self::Down);
        }
        None
    }
}

/// The limits of a lift's motion that its steps keep within, as describe_lift gives them: the
/// lowest and the highest position of its joint (m) and its fastest velocity (m/s).
#[derive(Clone, Debug, PartialEq)]
pub struct LiftLimits {
    lower: f64,
    upper: f64,
    max_velocity: f64,
}

/// A describe_lift whose limits are not a lift's, by the values it gives.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum UnreadableLimits {
    #[error(
        "describe_lift gives a lower_limit of {lower} and an upper_limit of {upper}: both are \
         finite, the upper limit above the lower"
    )]
    Range { lower: f64, upper: f64 },
    #[error("describe_lift gives a max_velocity of {0}: a finite velocity above 0")]
    Velocity(f64),
}

impl LiftLimits {
    /// The limits that describe_lift gives: its `lower_limit`, its `upper_limit` and its
    /// `max_velocity`.
    pub fn parse(
        lower_limit: f64,
        upper_limit: f64,
        max_velocity: f64,
    ) -> Result<Self, UnreadableLimits> {
        if !(lower_limit.is_finite() && upper_limit.is_finite() && upper_limit > lower_limit) {
            return Err(UnreadableLimits::Range {
                lower: lower_limit,
                upper: upper_limit,
            });
        }
        let max_velocity = PositiveFinite::parse(max_velocity)
            .map_err(|_| UnreadableLimits::Velocity(max_velocity))?
            .get();
        Ok(Self {
            lower: lower_limit,
            upper: upper_limit,
            max_velocity,
        })
    }
}

/// Where a lift's steps go, as describe_lift gives it.
#[derive(Clone, Debug, PartialEq)]
pub enum StepTargets {
    /// To the next of the lift's named states: their positions (m), from lowest to highest,
    /// each within the limits and at a position of its own.
    NamedStates(Vec<f64>),
    /// On a lift with no named state, by the length of its step (m), above 0.
    StepLength(f64),
}

/// What the leader reads of a lift's describe_lift: the limits of its motion and where its
/// steps go.
#[derive(Clone, Debug, PartialEq)]
pub struct LiftDescription {
    limits: LiftLimits,
    targets: StepTargets,
}

/// A describe_lift that gives no lift the leader steps, by the values it gives.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum UnreadableDescription {
    #[error(transparent)]
    Limits(#[from] UnreadableLimits),
    #[error(
        "describe_lift gives the named states at {positions:?}: each a finite position within \
         lower_limit and upper_limit, from lowest to highest, at a position of its own"
    )]
    NamedStates { positions: Vec<f64> },
    #[error("describe_lift gives a step_length of {0}: a finite length above 0 (m)")]
    StepLength(f64),
}

impl LiftDescription {
    /// What describe_lift gives: the limits of [`LiftLimits::parse`], the positions of its
    /// `named_states`, and its `step_length`, above 0 on every lift.
    pub fn parse(
        limits: LiftLimits,
        named_states: Vec<f64>,
        step_length: f64,
    ) -> Result<Self, UnreadableDescription> {
        let step_length = PositiveFinite::parse(step_length)
            .map_err(|_| UnreadableDescription::StepLength(step_length))?
            .get();
        let within = |position: &f64| (limits.lower..=limits.upper).contains(position);
        let ascending = named_states.windows(2).all(|pair| pair[0] < pair[1]);
        if !(named_states.iter().all(within) && ascending) {
            return Err(UnreadableDescription::NamedStates {
                positions: named_states,
            });
        }
        let targets = if named_states.is_empty() {
            StepTargets::StepLength(step_length)
        } else {
            StepTargets::NamedStates(named_states)
        };
        Ok(Self { limits, targets })
    }
}

/// A lift_states whose joint_position is not a position.
#[derive(Debug, Error)]
#[error("a lift_states gives a joint_position of {0}: a finite position (m)")]
pub struct NotAPosition(pub f64);

/// A lift's newest lift_states as the leader keeps it: the measured position of its joint (m)
/// and when it arrived on the leader's timeline (ns).
#[derive(Debug, PartialEq)]
pub struct LiftReport {
    position: f64,
    arrived_ns: i64,
}

impl LiftReport {
    /// The lift_states that arrived at `arrived_ns`, giving `joint_position`.
    pub fn parse(joint_position: f64, arrived_ns: i64) -> Result<Self, NotAPosition> {
        if !joint_position.is_finite() {
            return Err(NotAPosition(joint_position));
        }
        Ok(Self {
            position: joint_position,
            arrived_ns,
        })
    }

    /// The measured position at `now_ns`, while the lift_states arrived within 0.5 s.
    fn measured_at(&self, now_ns: i64) -> Option<f64> {
        MEASURED_WITHIN
            .streams(Some(self.arrived_ns), now_ns)
            .then_some(self.position)
    }
}

/// How far the leader has read a lift's describe_lift.
#[derive(Clone, Debug, PartialEq)]
pub enum DescriptionRead {
    /// No answer yet: the leader has not asked, or waits for the answer.
    Unread,
    Read(LiftDescription),
    /// The call failed, or its answer gives no lift the leader steps: why.
    Unreadable(String),
}

/// What the leader knows of the lift of the robot it drives now.
#[derive(Clone, Debug, PartialEq)]
pub enum LiftView {
    /// The robot has no lift that the leader reaches: no node of the robot gives it lift_state
    /// and lift_motion.
    NoLift,
    /// The leader has no answer of describe_lift yet.
    ReadingDescription,
    /// describe_lift failed, or gave no lift the leader steps: why.
    DescriptionUnreadable(String),
    /// No lift_states that the leader reads has arrived for more than 0.5 s, or none has yet.
    NotReporting,
    /// The lift reports, and the leader's own stream to the base is within drive_link's
    /// window: the lift's node refuses a move_lift until the window passes.
    LeaderStreaming,
    /// What describe_lift gives of the lift and its measured position (m).
    Reporting {
        description: LiftDescription,
        measured: f64,
    },
}

impl LiftView {
    /// The view at `now_ns` of a lift whose describe_lift reads as `description` and whose
    /// newest lift_states is `report`, none before the first, while drive_link's window of
    /// the leader's own stream ends at `stream_ends_ns`, none before its first setpoint
    /// ([`Stream::window_ends_ns`](super::Stream::window_ends_ns)).
    pub fn of(
        description: &DescriptionRead,
        report: Option<&LiftReport>,
        stream_ends_ns: Option<i64>,
        now_ns: i64,
    ) -> Self {
        let description = match description {
            DescriptionRead::Unread => return Self::ReadingDescription,
            DescriptionRead::Unreadable(why) => return Self::DescriptionUnreadable(why.clone()),
            DescriptionRead::Read(description) => description,
        };
        let Some(measured) = report.and_then(|report| report.measured_at(now_ns)) else {
            return Self::NotReporting;
        };
        if stream_ends_ns.is_some_and(|ends_ns| now_ns <= ends_ns) {
            return Self::LeaderStreaming;
        }
        Self::Reporting {
            description: description.clone(),
            measured,
        }
    }
}

/// A move_lift goal of a step, by the fields of its request.
#[derive(Debug, PartialEq)]
pub struct StepGoal {
    pub joint_position: f64,
    pub duration_s: f64,
    pub settle_tolerance_m: f64,
    pub settle_timeout_s: f64,
}

/// What the leader asks of the lift's node after a step of [`LiftSteps`].
#[derive(Debug, PartialEq)]
pub enum LiftOrder {
    /// Send this goal to the lift's node of the robot the leader drives.
    Send(StepGoal),
    /// Cancel the goal that the lift's node accepted.
    Cancel,
}

/// How a goal that the lift's node accepted ended.
#[derive(Clone, Debug, PartialEq)]
pub enum StepEnd {
    Completed,
    /// Cancelled by another caller than the leader, such as robot_stop's stop, for `reason`.
    Cancelled {
        reason: String,
    },
    /// Failed, or ended with no result: why.
    Failed {
        why: String,
    },
}

/// What the leader tells of its steps of the lift: the first that holds.
#[derive(Clone, Debug, PartialEq)]
pub enum LiftLine {
    /// A goal of a step up runs or is sent, to `target` (m).
    Raising { target: f64 },
    /// A goal of a step down runs or is sent, to `target` (m).
    Lowering { target: f64 },
    /// The leader cancelled its goal and waits for it to end.
    Stopping,
    /// No step up remains: the lift stands at its highest named state, or on a lift with
    /// none, at its upper limit.
    AtTop,
    /// No step down remains: the lift stands at its lowest named state, or on a lift with
    /// none, at its lower limit.
    AtBottom,
    /// The lift's node refused the last step: why.
    Refused { why: String },
    /// The last step failed: why.
    Failed { why: String },
    /// Another caller ended the last step: why.
    Ended { why: String },
    /// A step is held on a robot whose lift the leader does not reach.
    NoLift,
    /// A step is held before the leader has the lift's describe_lift.
    ReadingDescription,
    /// A step is held while the lift's describe_lift cannot be read: why.
    DescriptionUnreadable { why: String },
    /// A step is held while the lift does not report.
    NotReporting,
    /// A step is held while the leader's own stream to the base is within drive_link's
    /// window, through which the lift's node refuses a move_lift: its goal goes once the
    /// window passes.
    Waiting,
}

impl LiftLine {
    /// The name a page reads the line by.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Raising { .. } => "raising",
            Self::Lowering { .. } => "lowering",
            Self::Stopping => "stopping",
            Self::AtTop => "at_top",
            Self::AtBottom => "at_bottom",
            Self::Refused { .. } => "refused",
            Self::Failed { .. } => "failed",
            Self::Ended { .. } => "ended",
            Self::NoLift => "no_lift",
            Self::ReadingDescription => "reading_description",
            Self::DescriptionUnreadable { .. } => "description_unreadable",
            Self::NotReporting => "not_reporting",
            Self::Waiting => "waiting",
        }
    }

    /// The target of the goal that runs or is sent, for a line that has one.
    pub fn target(&self) -> Option<f64> {
        match self {
            Self::Raising { target } | Self::Lowering { target } => Some(*target),
            _ => None,
        }
    }

    /// Why, for a line that says why.
    pub fn why(&self) -> Option<&str> {
        match self {
            Self::Refused { why }
            | Self::Failed { why }
            | Self::Ended { why }
            | Self::DescriptionUnreadable { why } => Some(why),
            _ => None,
        }
    }
}

/// What a goal of the leader aims for: the step it is for, its target (m), how near the
/// target it settles (m), and whether that target is the last step in the step's direction.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Aim {
    step: LiftStep,
    target: f64,
    tolerance: f64,
    at_limit: bool,
}

impl Aim {
    fn line(self) -> LiftLine {
        match self.step {
            LiftStep::Up => LiftLine::Raising {
                target: self.target,
            },
            LiftStep::Down => LiftLine::Lowering {
                target: self.target,
            },
        }
    }
}

/// The leader's goal on the lift's node, one at a time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Goal {
    #[default]
    None,
    /// Sent, its answer not come.
    Sent(Aim),
    /// Accepted: it runs.
    Running(Aim),
    /// Sent for a step that the controls released: once accepted, the leader cancels it.
    Withdrawn(Aim),
    /// Cancelled by the leader, its end not come.
    Ending,
}

/// Why a step stopped.
#[derive(Clone, Debug, PartialEq)]
enum Stop {
    AtLimit,
    Refused(String),
    Failed(String),
    Ended(String),
}

/// The last step that stopped: the step, why, and whether it is still held since it stopped,
/// which holds back the next goal.
#[derive(Clone, Debug, PartialEq)]
struct Stopped {
    step: LiftStep,
    why: Stop,
    held: bool,
}

impl Stopped {
    fn line(&self) -> LiftLine {
        match (&self.why, self.step) {
            (Stop::AtLimit, LiftStep::Up) => LiftLine::AtTop,
            (Stop::AtLimit, LiftStep::Down) => LiftLine::AtBottom,
            (Stop::Refused(why), _) => LiftLine::Refused { why: why.clone() },
            (Stop::Failed(why), _) => LiftLine::Failed { why: why.clone() },
            (Stop::Ended(why), _) => LiftLine::Ended { why: why.clone() },
        }
    }
}

/// The leader's steps of the lift, as the module states. Each goal asks for the fastest move
/// the lift's limits allow, and settles within the time its travel takes at the lift's
/// max_velocity after its planned end, at most lift_motion's 60 s: a step to a named state
/// within `AT_NAMED_STATE_M` of it, and a step by the step length within half its travel,
/// so a step that completes moves the lift at least half of it.
#[derive(Debug, Default)]
pub struct LiftSteps {
    goal: Goal,
    /// The step held at the last reading.
    held: Option<LiftStep>,
    stopped: Option<Stopped>,
}

impl LiftSteps {
    /// A reading of the controls that hold the step `held`, none while the control of the
    /// lift rests, with the lift of the robot the leader drives as `view` gives it: the order
    /// for the lift's node, if any. A goal sent for a step that the reading does not hold is
    /// withdrawn, and a running one is cancelled. With no goal of the leader in flight and a
    /// step held that has not stopped since its press, a goal goes to the next named state in
    /// the step's direction, or the measured position plus or minus the step length within the
    /// lift's limits, while the lift reports and the leader's own stream is past its window;
    /// with no step left that way, the step stops.
    pub fn step(&mut self, held: Option<LiftStep>, view: &LiftView) -> Option<LiftOrder> {
        let pressed = held.is_some() && held != self.held;
        self.held = held;
        self.stopped = match self.stopped.take() {
            Some(stopped) if !pressed => Some(Stopped {
                held: stopped.held && held == Some(stopped.step),
                ..stopped
            }),
            _ => None,
        };
        match self.goal {
            Goal::Sent(aim) if held != Some(aim.step) => {
                self.goal = Goal::Withdrawn(aim);
                None
            }
            Goal::Running(aim) if held != Some(aim.step) => {
                self.goal = Goal::Ending;
                Some(LiftOrder::Cancel)
            }
            Goal::None => self.send(view),
            Goal::Sent(_) | Goal::Running(_) | Goal::Withdrawn(_) | Goal::Ending => None,
        }
    }

    /// The answer of the lift's node to the goal the leader sent: accepted, or refused, why.
    /// A refusal stops the step; a withdrawn goal that was accepted is cancelled.
    pub fn answered(&mut self, answer: Result<(), String>) -> Option<LiftOrder> {
        match (self.goal, answer) {
            (Goal::Sent(aim), Ok(())) => {
                self.goal = Goal::Running(aim);
                None
            }
            (Goal::Withdrawn(_), Ok(())) => {
                self.goal = Goal::Ending;
                Some(LiftOrder::Cancel)
            }
            (Goal::Sent(aim) | Goal::Withdrawn(aim), Err(why)) => {
                self.goal = Goal::None;
                self.stop(aim.step, Stop::Refused(why));
                None
            }
            (goal, _) => {
                tracing::warn!("an answer of a lift step came to no sent goal ({goal:?})");
                None
            }
        }
    }

    /// The end of the goal that the lift's node accepted. A goal that reached the lift's limit,
    /// one that another caller ended and one that failed stop the step; once the leader's
    /// cancel ended its goal, the next goal may go.
    pub fn ended(&mut self, end: StepEnd) {
        match self.goal {
            Goal::Running(aim) => {
                self.goal = Goal::None;
                match end {
                    StepEnd::Completed if aim.at_limit => self.stop(aim.step, Stop::AtLimit),
                    StepEnd::Completed => {}
                    StepEnd::Cancelled { reason } => self.stop(aim.step, Stop::Ended(reason)),
                    StepEnd::Failed { why } => self.stop(aim.step, Stop::Failed(why)),
                }
            }
            Goal::Ending => self.goal = Goal::None,
            goal => tracing::warn!("the end of a lift step came to no accepted goal ({goal:?})"),
        }
    }

    /// What the leader tells of its steps, with the lift of the robot it drives as `view` gives
    /// it: the goal in flight; else the last step that stopped, until the next press; else, while
    /// a step is held, why no goal goes; none otherwise.
    pub fn line(&self, view: &LiftView) -> Option<LiftLine> {
        match self.goal {
            Goal::Sent(aim) | Goal::Running(aim) => return Some(aim.line()),
            Goal::Withdrawn(_) | Goal::Ending => return Some(LiftLine::Stopping),
            Goal::None => {}
        }
        if let Some(stopped) = &self.stopped {
            return Some(stopped.line());
        }
        self.held?;
        match view {
            LiftView::NoLift => Some(LiftLine::NoLift),
            LiftView::ReadingDescription => Some(LiftLine::ReadingDescription),
            LiftView::DescriptionUnreadable(why) => {
                Some(LiftLine::DescriptionUnreadable { why: why.clone() })
            }
            LiftView::NotReporting => Some(LiftLine::NotReporting),
            LiftView::LeaderStreaming => Some(LiftLine::Waiting),
            LiftView::Reporting { .. } => None,
        }
    }

    /// A goal for the step held, while one may go and `view` gives the lift's measured
    /// position; a stop where no step is left in its direction.
    fn send(&mut self, view: &LiftView) -> Option<LiftOrder> {
        let step = self.held?;
        if self.stopped.as_ref().is_some_and(|stopped| stopped.held) {
            return None;
        }
        let LiftView::Reporting {
            description,
            measured,
        } = view
        else {
            return None;
        };
        let Some(aim) = aim(step, description, *measured) else {
            self.stop(step, Stop::AtLimit);
            return None;
        };
        self.goal = Goal::Sent(aim);
        let travel = (aim.target - measured).abs();
        Some(LiftOrder::Send(StepGoal {
            joint_position: aim.target,
            duration_s: FASTEST_S,
            settle_tolerance_m: aim.tolerance,
            settle_timeout_s: (travel / description.limits.max_velocity).min(SETTLE_TIMEOUT_MAX_S),
        }))
    }

    fn stop(&mut self, step: LiftStep, why: Stop) {
        self.stopped = Some(Stopped {
            step,
            why,
            held: self.held == Some(step),
        });
    }
}

/// The aim of a step from `measured` on the lift `description` gives: the nearest named state
/// farther than [`AT_NAMED_STATE_M`] in the step's direction, or the step length on within the
/// lift's limits, at least [`LEAST_TRAVEL_M`] away; none where no step is left that way.
fn aim(step: LiftStep, description: &LiftDescription, measured: f64) -> Option<Aim> {
    match &description.targets {
        StepTargets::NamedStates(positions) => {
            let ahead = |position: &&f64| match step {
                LiftStep::Up => **position > measured + AT_NAMED_STATE_M,
                LiftStep::Down => **position < measured - AT_NAMED_STATE_M,
            };
            let (target, last) = match step {
                LiftStep::Up => (positions.iter().find(ahead), positions.last()),
                LiftStep::Down => (positions.iter().rev().find(ahead), positions.first()),
            };
            let target = *target?;
            Some(Aim {
                step,
                target,
                tolerance: AT_NAMED_STATE_M,
                at_limit: Some(&target) == last,
            })
        }
        StepTargets::StepLength(length) => {
            let limits = &description.limits;
            let (wanted, limit) = match step {
                LiftStep::Up => (measured + length, limits.upper),
                LiftStep::Down => (measured - length, limits.lower),
            };
            let target = wanted.clamp(limits.lower, limits.upper);
            let travel = (target - measured).abs();
            (travel >= LEAST_TRAVEL_M).then_some(Aim {
                step,
                target,
                tolerance: travel / 2.0,
                at_limit: target == limit,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive_controls::Stream;
    use crate::twist::PlanarTwist;

    const MS: i64 = 1_000_000;
    /// A lift of 0.375 m stroke at 0.0625 m/s, of no named state, stepped 0.125 m at a time:
    /// each a sum of powers of 2, so every target below is exact.
    const STEP_M: f64 = 0.125;
    /// The named states of the same lift: its two limits and a state between them.
    const NAMED: [f64; 3] = [0.0, 0.1875, 0.375];

    fn limits() -> LiftLimits {
        LiftLimits::parse(0.0, 0.375, 0.0625).unwrap()
    }

    fn by_length() -> LiftDescription {
        LiftDescription::parse(limits(), Vec::new(), STEP_M).unwrap()
    }

    fn by_states() -> LiftDescription {
        LiftDescription::parse(limits(), NAMED.to_vec(), NAMED[1]).unwrap()
    }

    /// The lift of no named state, measured at `measured`.
    fn at(measured: f64) -> LiftView {
        LiftView::Reporting {
            description: by_length(),
            measured,
        }
    }

    /// The lift of [`NAMED`], measured at `measured`.
    fn named_at(measured: f64) -> LiftView {
        LiftView::Reporting {
            description: by_states(),
            measured,
        }
    }

    /// The view at `now_ns` of the lift of no named state, measured at `measured` by a
    /// lift_states that arrived then, while drive_link's window of the leader's own stream
    /// ends at `stream_ends_ns`.
    fn view_at(measured: f64, stream_ends_ns: Option<i64>, now_ns: i64) -> LiftView {
        let report = LiftReport::parse(measured, now_ns).unwrap();
        LiftView::of(
            &DescriptionRead::Read(by_length()),
            Some(&report),
            stream_ends_ns,
            now_ns,
        )
    }

    fn steps() -> LiftSteps {
        LiftSteps::default()
    }

    /// The goal `order` sends.
    fn goal_of(order: Option<LiftOrder>) -> StepGoal {
        match order {
            Some(LiftOrder::Send(goal)) => goal,
            other => panic!("no goal sent: {other:?}"),
        }
    }

    /// The target of the goal `order` sends.
    fn sent_to(order: Option<LiftOrder>) -> f64 {
        match order {
            Some(LiftOrder::Send(goal)) => goal.joint_position,
            other => panic!("no goal sent: {other:?}"),
        }
    }

    #[test]
    fn a_held_step_sends_a_goal_a_step_on_and_the_next_once_it_completes() {
        let mut steps = steps();
        assert_eq!(
            steps.step(None, &at(0.125)),
            None,
            "nothing while nothing is held"
        );
        let Some(LiftOrder::Send(goal)) = steps.step(Some(LiftStep::Up), &at(0.125)) else {
            panic!("a goal goes at the press");
        };
        assert_eq!(
            goal,
            StepGoal {
                joint_position: 0.25,
                duration_s: 0.0,
                settle_tolerance_m: 0.0625,
                settle_timeout_s: 2.0,
            }
        );
        assert_eq!(
            steps.step(Some(LiftStep::Up), &at(0.15)),
            None,
            "one goal at a time"
        );
        assert_eq!(steps.answered(Ok(())), None);
        assert_eq!(
            steps.line(&at(0.2)),
            Some(LiftLine::Raising { target: 0.25 })
        );
        steps.ended(StepEnd::Completed);
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Up), &at(0.1875))),
            0.3125,
            "the next from the new measured position"
        );
    }

    #[test]
    fn a_step_down_goes_the_other_way_and_releasing_it_cancels_the_running_goal() {
        let mut steps = steps();
        assert_eq!(sent_to(steps.step(Some(LiftStep::Down), &at(0.375))), 0.25);
        steps.answered(Ok(()));
        assert_eq!(
            steps.line(&at(0.3)),
            Some(LiftLine::Lowering { target: 0.25 })
        );
        assert_eq!(steps.step(None, &at(0.3125)), Some(LiftOrder::Cancel));
        assert_eq!(steps.line(&at(0.3125)), Some(LiftLine::Stopping));
        assert_eq!(
            steps.step(Some(LiftStep::Down), &at(0.3125)),
            None,
            "no goal until the cancelled one ends"
        );
        steps.ended(StepEnd::Completed);
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Down), &at(0.3125))),
            0.1875
        );
    }

    #[test]
    fn a_goal_released_before_its_answer_is_cancelled_once_accepted() {
        let mut steps = steps();
        sent_to(steps.step(Some(LiftStep::Up), &at(0.0)));
        assert_eq!(steps.step(None, &at(0.0)), None);
        assert_eq!(steps.answered(Ok(())), Some(LiftOrder::Cancel));
        steps.ended(StepEnd::Cancelled {
            reason: "cancelled by its caller".into(),
        });
        assert_eq!(
            steps.line(&at(0.02)),
            None,
            "the leader's own cancel says nothing"
        );
    }

    #[test]
    fn a_refused_step_shows_why_and_sends_nothing_more_until_it_is_released() {
        let mut steps = steps();
        let why = "leader_streaming: a leader of drive_link drives the base";
        sent_to(steps.step(Some(LiftStep::Up), &at(0.125)));
        assert_eq!(steps.answered(Err(why.into())), None);
        let refused = Some(LiftLine::Refused { why: why.into() });
        assert_eq!(steps.line(&at(0.125)), refused);
        assert_eq!(steps.step(Some(LiftStep::Up), &at(0.125)), None);
        assert_eq!(steps.step(None, &at(0.125)), None);
        assert_eq!(
            steps.line(&at(0.125)),
            refused,
            "the line stands until the next press"
        );
        assert_eq!(sent_to(steps.step(Some(LiftStep::Up), &at(0.125))), 0.25);
    }

    #[test]
    fn a_refusal_that_comes_after_the_release_still_shows_why() {
        let mut steps = steps();
        sent_to(steps.step(Some(LiftStep::Down), &at(0.25)));
        steps.step(None, &at(0.25));
        let why = "precondition_failed: the base moves";
        assert_eq!(steps.answered(Err(why.into())), None);
        assert_eq!(
            steps.line(&at(0.25)),
            Some(LiftLine::Refused { why: why.into() })
        );
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Down), &at(0.25))),
            0.125,
            "a released step goes again at its next press"
        );
    }

    // A step pressed while the leader's own stream is within drive_link's window waits
    // through the window's end, its line saying so, and its goal goes once the window passes
    // while the step is still held. After a goal that completes inside a later window, the
    // next waits the same way.
    #[test]
    fn a_step_pressed_inside_the_leaders_own_window_waits_and_goes_once_it_passes() {
        let mut steps = steps();
        let ends_ns = Some(850 * MS);
        for now_ns in [400 * MS, 850 * MS] {
            let view = view_at(0.125, ends_ns, now_ns);
            assert_eq!(steps.step(Some(LiftStep::Up), &view), None, "{now_ns}");
            assert_eq!(
                steps.line(&view).as_ref().map(LiftLine::as_str),
                Some("waiting"),
                "{now_ns}"
            );
        }
        let passed = view_at(0.125, ends_ns, 850 * MS + 1);
        assert_eq!(sent_to(steps.step(Some(LiftStep::Up), &passed)), 0.25);
        steps.answered(Ok(()));
        steps.ended(StepEnd::Completed);
        let ends_ns = Some(2_000 * MS);
        let streaming = view_at(0.25, ends_ns, 1_500 * MS);
        assert_eq!(steps.step(Some(LiftStep::Up), &streaming), None);
        assert_eq!(steps.line(&streaming), Some(LiftLine::Waiting));
        let passed = view_at(0.25, ends_ns, 2_000 * MS + 1);
        assert_eq!(sent_to(steps.step(Some(LiftStep::Up), &passed)), 0.375);
    }

    // A leader whose loop steps every 30 ms sent its last setpoint at 0 ms: drive_link's bare
    // window ends at 500 ms, within its step from 480 ms to 510 ms. The held step still waits
    // at 510 ms, the first step past the bare window, and its goal goes at 540 ms, the next.
    #[test]
    fn a_held_step_waits_one_step_of_the_leaders_loop_past_the_bare_window() {
        const LOOP_STEP_NS: i64 = 30 * MS;
        let forward = PlanarTwist::new(0.5, 0.0, 0.0).unwrap();
        let mut stream = Stream::default();
        assert_eq!(stream.step(0, Some(("alpha", forward)), |_| false).len(), 1);
        let mut steps = steps();
        let mut goals = Vec::new();
        for now_ns in (1..=20).map(|step| step * LOOP_STEP_NS) {
            assert_eq!(stream.step(now_ns, None, |_| false), []);
            let view = view_at(0.125, stream.window_ends_ns(LOOP_STEP_NS), now_ns);
            let order = steps.step(Some(LiftStep::Up), &view);
            if order.is_some() {
                goals.push((now_ns / MS, sent_to(order)));
            }
            if now_ns == 510 * MS {
                assert_eq!(steps.line(&view), Some(LiftLine::Waiting));
            }
        }
        assert_eq!(goals, [(540, 0.25)]);
    }

    // A step pressed once the leader's own stream has passed its window, or before the
    // leader's first setpoint, goes at once.
    #[test]
    fn a_step_pressed_past_the_leaders_own_window_or_before_any_setpoint_goes_at_once() {
        for ends_ns in [Some(850 * MS), None] {
            let mut steps = steps();
            let view = view_at(0.125, ends_ns, 850 * MS + 1);
            assert_eq!(
                sent_to(steps.step(Some(LiftStep::Up), &view)),
                0.25,
                "{ends_ns:?}"
            );
        }
    }

    // A goal sent once the leader's own stream has passed its window, refused for another
    // leader's stream or for the base moving, stops the held step as every refusal does.
    #[test]
    fn a_refusal_past_the_leaders_own_window_stops_the_held_step() {
        let ends_ns = Some(850 * MS);
        for why in [
            "leader_streaming: another leader of drive_link drives the base",
            "precondition_failed: the base moves",
        ] {
            let mut steps = steps();
            steps.step(Some(LiftStep::Up), &view_at(0.125, ends_ns, 800 * MS));
            sent_to(steps.step(Some(LiftStep::Up), &view_at(0.125, ends_ns, 850 * MS + 1)));
            assert_eq!(steps.answered(Err(why.into())), None);
            let later = view_at(0.125, ends_ns, 2_000 * MS);
            assert_eq!(steps.step(Some(LiftStep::Up), &later), None, "{why}");
            assert_eq!(
                steps.line(&later),
                Some(LiftLine::Refused { why: why.into() })
            );
        }
    }

    // A step released while it waits sends nothing, then or once the window passes, and
    // leaves no line.
    #[test]
    fn a_step_released_while_it_waits_sends_nothing() {
        let mut steps = steps();
        let ends_ns = Some(850 * MS);
        assert_eq!(
            steps.step(Some(LiftStep::Up), &view_at(0.125, ends_ns, 400 * MS)),
            None
        );
        assert_eq!(steps.step(None, &view_at(0.125, ends_ns, 500 * MS)), None);
        let passed = view_at(0.125, ends_ns, 850 * MS + 1);
        assert_eq!(steps.step(None, &passed), None);
        assert_eq!(steps.line(&passed), None);
    }

    #[test]
    fn a_failed_goal_and_one_another_caller_ends_stop_the_held_step() {
        let mut steps = steps();
        sent_to(steps.step(Some(LiftStep::Up), &at(0.125)));
        steps.answered(Ok(()));
        steps.ended(StepEnd::Failed {
            why: "timeout: still 0.08 m from the target".into(),
        });
        assert_eq!(steps.step(Some(LiftStep::Up), &at(0.15)), None);
        assert!(matches!(
            steps.line(&at(0.15)),
            Some(LiftLine::Failed { .. })
        ));
        steps.step(None, &at(0.15));
        sent_to(steps.step(Some(LiftStep::Up), &at(0.15)));
        steps.answered(Ok(()));
        steps.ended(StepEnd::Cancelled {
            reason: "robot_stop: stopped by the headset".into(),
        });
        assert_eq!(steps.step(Some(LiftStep::Up), &at(0.2)), None);
        assert_eq!(
            steps.line(&at(0.2)).as_ref().and_then(LiftLine::why),
            Some("robot_stop: stopped by the headset")
        );
    }

    // A held step of a lift of named states goes to the next state in its direction, settles
    // within AT_NAMED_STATE_M of it in the time its travel takes, and goes on from there to
    // the last, where it stops.
    #[test]
    fn a_held_step_goes_from_named_state_to_named_state_and_stops_at_the_last() {
        let mut steps = steps();
        assert_eq!(
            goal_of(steps.step(Some(LiftStep::Up), &named_at(0.0))),
            StepGoal {
                joint_position: 0.1875,
                duration_s: 0.0,
                settle_tolerance_m: AT_NAMED_STATE_M,
                settle_timeout_s: 3.0,
            }
        );
        steps.answered(Ok(()));
        steps.ended(StepEnd::Completed);
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Up), &named_at(0.1865))),
            0.375,
            "a lift within AT_NAMED_STATE_M of a state steps on to the next"
        );
        steps.answered(Ok(()));
        steps.ended(StepEnd::Completed);
        assert_eq!(steps.step(Some(LiftStep::Up), &named_at(0.375)), None);
        assert_eq!(steps.line(&named_at(0.375)), Some(LiftLine::AtTop));
        steps.step(None, &named_at(0.375));
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Down), &named_at(0.30))),
            0.1875
        );
    }

    // A press with no named state farther than AT_NAMED_STATE_M in its direction sends no
    // goal and says so until the next press.
    #[test]
    fn a_press_with_no_named_state_left_in_its_direction_stops_at_once() {
        let mut steps = steps();
        assert_eq!(steps.step(Some(LiftStep::Up), &named_at(0.374)), None);
        assert_eq!(steps.line(&named_at(0.374)), Some(LiftLine::AtTop));
        assert_eq!(steps.step(Some(LiftStep::Up), &named_at(0.374)), None);
        steps.step(None, &named_at(0.374));
        assert_eq!(steps.line(&named_at(0.374)), Some(LiftLine::AtTop));
        assert_eq!(steps.step(Some(LiftStep::Down), &named_at(0.0015)), None);
        assert_eq!(steps.line(&named_at(0.0015)), Some(LiftLine::AtBottom));
        steps.step(None, &named_at(0.0015));
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Down), &named_at(0.1890))),
            0.0,
            "a lift 1.5 mm above a state steps past it"
        );
    }

    // A step by the step length near a limit aims at the limit and settles within half its
    // travel; one of less than lift_motion's 0.001 m margin sends no goal.
    #[test]
    fn a_step_by_the_step_length_settles_within_half_its_travel_and_none_goes_under_a_millimeter() {
        let mut steps = steps();
        let goal = goal_of(steps.step(Some(LiftStep::Up), &at(0.3125)));
        assert_eq!(
            (
                goal.joint_position,
                goal.settle_tolerance_m,
                goal.settle_timeout_s
            ),
            (0.375, 0.03125, 1.0)
        );
        steps.answered(Ok(()));
        steps.ended(StepEnd::Completed);
        steps.step(None, &at(0.375));
        for measured in [0.375, 0.3745] {
            assert_eq!(
                steps.step(Some(LiftStep::Up), &at(measured)),
                None,
                "{measured}"
            );
            assert_eq!(
                steps.line(&at(measured)),
                Some(LiftLine::AtTop),
                "{measured}"
            );
            steps.step(None, &at(measured));
        }
    }

    #[test]
    fn a_step_is_clamped_at_the_limits_and_one_that_reaches_a_limit_stops_there() {
        let mut steps = steps();
        assert_eq!(sent_to(steps.step(Some(LiftStep::Up), &at(0.3125))), 0.375);
        steps.answered(Ok(()));
        steps.ended(StepEnd::Completed);
        assert_eq!(steps.step(Some(LiftStep::Up), &at(0.374)), None);
        assert_eq!(steps.line(&at(0.374)), Some(LiftLine::AtTop));
        steps.step(None, &at(0.374));
        assert_eq!(sent_to(steps.step(Some(LiftStep::Down), &at(0.0625))), 0.0);
        steps.answered(Ok(()));
        steps.ended(StepEnd::Completed);
        assert_eq!(steps.step(Some(LiftStep::Down), &at(0.001)), None);
        assert_eq!(steps.line(&at(0.001)), Some(LiftLine::AtBottom));
        steps.step(None, &at(0.001));
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Up), &at(-0.25))),
            0.0,
            "a position below the limits steps up to the lower limit"
        );
    }

    #[test]
    fn a_held_step_says_why_no_goal_goes_while_the_lift_is_not_ready() {
        let mut steps = steps();
        assert_eq!(steps.line(&LiftView::NoLift), None, "nothing held");
        for (view, line) in [
            (LiftView::NoLift, LiftLine::NoLift),
            (LiftView::ReadingDescription, LiftLine::ReadingDescription),
            (
                LiftView::DescriptionUnreadable("no answer".into()),
                LiftLine::DescriptionUnreadable {
                    why: "no answer".into(),
                },
            ),
            (LiftView::NotReporting, LiftLine::NotReporting),
        ] {
            assert_eq!(steps.step(Some(LiftStep::Up), &view), None, "{view:?}");
            assert_eq!(steps.line(&view), Some(line));
        }
        assert_eq!(
            sent_to(steps.step(Some(LiftStep::Up), &at(0.0))),
            0.125,
            "a step held until the lift reports goes then"
        );
    }

    #[test]
    fn the_settle_timeout_is_the_travel_at_the_fastest_and_at_most_a_minute() {
        let slow = LiftLimits::parse(0.0, 0.375, 0.001).unwrap();
        let mut steps = steps();
        let goal = goal_of(steps.step(
            Some(LiftStep::Up),
            &LiftView::Reporting {
                description: LiftDescription::parse(slow, Vec::new(), STEP_M).unwrap(),
                measured: 0.0,
            },
        ));
        assert_eq!(goal.settle_timeout_s, 60.0);
    }

    // A describe_lift whose step length is not a length above 0, or whose named states are
    // not ascending positions of their own within the limits, is refused, naming them.
    #[test]
    fn a_description_of_no_step_or_of_named_states_out_of_order_is_refused() {
        for length in [0.0, -0.1, f64::NAN] {
            assert!(matches!(
                LiftDescription::parse(limits(), Vec::new(), length),
                Err(UnreadableDescription::StepLength(_))
            ));
        }
        for states in [
            vec![0.0, 0.4],
            vec![-0.1, 0.2],
            vec![0.2, 0.1],
            vec![0.1, 0.1],
            vec![f64::NAN],
        ] {
            assert!(
                matches!(
                    LiftDescription::parse(limits(), states.clone(), STEP_M),
                    Err(UnreadableDescription::NamedStates { .. })
                ),
                "{states:?}"
            );
        }
        assert_eq!(
            LiftDescription::parse(limits(), vec![0.2, 0.1], STEP_M)
                .unwrap_err()
                .to_string(),
            "describe_lift gives the named states at [0.2, 0.1]: each a finite position within \
             lower_limit and upper_limit, from lowest to highest, at a position of its own"
        );
        assert_eq!(
            by_states().targets,
            StepTargets::NamedStates(NAMED.to_vec())
        );
        assert_eq!(by_length().targets, StepTargets::StepLength(STEP_M));
    }

    #[test]
    fn limits_and_positions_that_are_not_a_lifts_are_refused() {
        assert_eq!(
            LiftLimits::parse(0.375, 0.0, 0.0625)
                .unwrap_err()
                .to_string(),
            "describe_lift gives a lower_limit of 0.375 and an upper_limit of 0: both are finite, \
             the upper limit above the lower"
        );
        assert!(LiftLimits::parse(f64::NAN, 0.375, 0.0625).is_err());
        assert_eq!(
            LiftLimits::parse(0.0, 0.375, 0.0),
            Err(UnreadableLimits::Velocity(0.0))
        );
        assert_eq!(
            LiftReport::parse(f64::INFINITY, 0).unwrap_err().to_string(),
            "a lift_states gives a joint_position of inf: a finite position (m)"
        );
    }

    #[test]
    fn the_view_reads_the_description_then_the_newest_measurement_within_half_a_second() {
        let report = LiftReport::parse(0.25, 100 * MS).unwrap();
        let read = DescriptionRead::Read(by_length());
        assert_eq!(
            LiftView::of(&DescriptionRead::Unread, Some(&report), None, 100 * MS),
            LiftView::ReadingDescription
        );
        assert_eq!(
            LiftView::of(&DescriptionRead::Unreadable("why".into()), None, None, 0),
            LiftView::DescriptionUnreadable("why".into())
        );
        assert_eq!(LiftView::of(&read, None, None, 0), LiftView::NotReporting);
        assert_eq!(LiftView::of(&read, Some(&report), None, 600 * MS), at(0.25));
        assert_eq!(
            LiftView::of(&read, Some(&report), None, 600 * MS + 1),
            LiftView::NotReporting
        );
    }

    // The view of a reporting lift is the leader's own stream through the end of its window,
    // and the measured position past it; a lift that does not report says so first.
    #[test]
    fn the_view_waits_through_the_leaders_own_window_once_the_lift_reports() {
        let ends_ns = Some(850 * MS);
        assert_eq!(view_at(0.25, ends_ns, 850 * MS), LiftView::LeaderStreaming);
        assert_eq!(view_at(0.25, ends_ns, 850 * MS + 1), at(0.25));
        assert_eq!(view_at(0.25, None, 0), at(0.25));
        assert_eq!(
            LiftView::of(&DescriptionRead::Read(by_length()), None, ends_ns, 0),
            LiftView::NotReporting
        );
    }

    #[test]
    fn a_deflection_of_the_lift_control_asks_for_a_step_by_its_sign() {
        let of = |value| LiftStep::of(LiftDeflection::parse(value).unwrap());
        assert_eq!(of(0.3), Some(LiftStep::Up));
        assert_eq!(of(-1.0), Some(LiftStep::Down));
        assert_eq!(of(0.0), None);
        assert_eq!(of(-0.0), None);
    }
}
