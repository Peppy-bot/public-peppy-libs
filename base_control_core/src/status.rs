//! What the goal handlers place and admit a goal on: whether the wheels
//! report, whether the newest base_states reported the base standing, when
//! the leader's newest setpoint arrived, whether the base comes to rest from
//! an earlier goal and the odometry the robot's tree places by, all written by
//! the control loop, and the base's move slot. A goal handler claims the slot
//! when it admits a goal, at the time the admission read; the goal releases it
//! when it ends. A goal of another part of the robot that needs the base to
//! stand, such as a move of its lift, holds the slot while the base rests
//! ([`BaseStatus::hold`]).

use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use control_core::drive_link;
use control_core::move_slot::{Busy, MoveSlot, SlotRelease};
use control_core::sync::lock_ignoring_poison;

use crate::failure::{Failure, FailureKind};

const WHEELS_SILENT: &str = "the base's wheels are silent: retry once base_states reports";
const NO_ODOMETRY: &str = "the base's odometry has no report yet: retry once base_states reports";
const LEADER_STREAMS: &str = "the leader of drive_link streams to the base: stop the leader, or wait until 0.5 s pass after its last setpoint, then retry";
const GOAL_RUNS: &str =
    "the base runs another goal, or still comes to rest from one: wait for it to end, then retry";
const BASE_MOVES: &str = "the base moves: wait until base_states reports it standing";
const BASE_GOAL_RUNS: &str =
    "a goal of base_motion runs on the base: wait for it to end, then retry";

#[derive(Debug, Default)]
struct BaseStatusState {
    wheels_report: bool,
    /// Whether the newest base_states reported the base standing, by
    /// base_state's rest: false before the first, and from when the wheels
    /// fall silent or base_states' rest starts over until the next.
    at_rest: bool,
    /// When the leader's newest setpoint arrived on the node's clock (ns),
    /// followed or dropped.
    setpoint_ns: Option<i64>,
    /// The odometry_start_timestamp of the transform odom to base_footprint
    /// the robot's tree took last, ahead of the base_states that reports it:
    /// the odometry a goal is placed by. `None` before the first base_states.
    odometry_start: Option<SystemTime>,
    /// Whether the base comes to rest from an earlier goal: from the end of a
    /// goal that ended while the limiter's command was not 0, completed,
    /// cancelled or failed, until the command reaches 0 or the odometry
    /// starts over, whose hold stops the base.
    resting: bool,
}

impl BaseStatusState {
    /// The refusal while the leader streams at `now_ns`, as drive_link
    /// defines it.
    fn refuse_while_streaming(&self, now_ns: i64) -> Result<(), Failure> {
        match drive_link::LEADER_STREAM.streams(self.setpoint_ns, now_ns) {
            true => Err(Failure::new(FailureKind::LeaderStreaming, LEADER_STREAMS)),
            false => Ok(()),
        }
    }
}

/// The refusal by a slot that `busy` holds: in `goal`, the refused caller's
/// words, while a goal of base_motion holds it, and in the holder's words
/// otherwise.
fn refused_by(busy: Busy, goal: &'static str) -> Failure {
    Failure::new(FailureKind::PreconditionFailed, busy.words(goal))
}

/// The base's state as the goal handlers read it.
#[derive(Clone, Debug, Default)]
pub struct BaseStatus(Arc<Mutex<BaseStatusState>>);

impl BaseStatus {
    /// The odometry_start_timestamp of the odometry the robot's tree places
    /// by now. Read before a goal's placement, it names the odometry that
    /// placement used, or one before it.
    pub fn odometry_start(&self) -> Option<SystemTime> {
        lock_ignoring_poison(&self.0).odometry_start
    }

    /// Whether the wheels report, as of the control loop's last step or
    /// measurement: base_state's motion sensing is not silent.
    pub fn reports(&self) -> bool {
        lock_ignoring_poison(&self.0).wheels_report
    }

    /// Whether the base rests, as base_state defines rest, by the newest
    /// base_states: true from a base_states that reported the base standing
    /// until the next base_states, the wheels' silence or the start over of
    /// base_states' rest.
    pub fn at_rest(&self) -> bool {
        lock_ignoring_poison(&self.0).at_rest
    }

    /// Admit a goal at `now_ns` (`None` while the clock reads no time),
    /// placed by the odometry `placed_by` names
    /// ([`BaseStatus::odometry_start`]), and claim `slot` for it from then, or
    /// the refusal, in base_motion's order: the wheels are silent, or
    /// base_states has reported none of their odometry yet
    /// (`resource_unavailable`), the leader streams, as drive_link defines it
    /// (`leader_streaming`), the base comes to rest from an earlier goal,
    /// another goal holds the slot, running or coming to rest, or a holder
    /// that is no goal holds it, in the holder's words (`precondition_failed`).
    pub fn admit(
        &self,
        now_ns: Option<i64>,
        placed_by: Option<SystemTime>,
        slot: &MoveSlot,
    ) -> Result<Admitted, Failure> {
        let state = lock_ignoring_poison(&self.0);
        let Some(now_ns) = now_ns.filter(|_| state.wheels_report) else {
            return Err(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT,
            ));
        };
        let Some(odometry_start) = placed_by else {
            return Err(Failure::new(FailureKind::ResourceUnavailable, NO_ODOMETRY));
        };
        state.refuse_while_streaming(now_ns)?;
        if state.resting {
            return Err(Failure::new(FailureKind::PreconditionFailed, GOAL_RUNS));
        }
        let release = slot.claim().map_err(|busy| refused_by(busy, GOAL_RUNS))?;
        Ok(Admitted {
            _release: release,
            admitted_ns: now_ns,
            odometry_start,
        })
    }

    /// Hold `slot` at `now_ns` by `holder`, the words of a goal of another
    /// part of the robot that needs the base to stand, giving the release
    /// that frees the base, or the refusal, in lift_motion's order: the
    /// leader streams, as drive_link defines it (`leader_streaming`), the
    /// base moves, as the newest base_states reports its rest
    /// ([`BaseStatus::at_rest`]), and a goal of base_motion or another holder
    /// holds the slot, in the holder's words (`precondition_failed`). A base
    /// whose limiter still brings it to rest from an earlier goal is held
    /// once base_states reports it standing.
    ///
    /// The check and the hold run under the status's one lock, as an
    /// admission's do: a setpoint of the leader that the control loop notes
    /// before the hold streams, and one it notes after the hold finds the
    /// slot held, so the follower drops it.
    pub fn hold(
        &self,
        now_ns: i64,
        slot: &MoveSlot,
        holder: &'static str,
    ) -> Result<SlotRelease, Failure> {
        let state = lock_ignoring_poison(&self.0);
        state.refuse_while_streaming(now_ns)?;
        if !state.at_rest {
            return Err(Failure::new(FailureKind::PreconditionFailed, BASE_MOVES));
        }
        slot.hold(holder)
            .map_err(|busy| refused_by(busy, BASE_GOAL_RUNS))
    }

    /// The robot's tree took the transform odom to base_footprint of the
    /// odometry whose odometry_start_timestamp is `start`.
    pub(crate) fn set_odometry_start(&self, start: SystemTime) {
        lock_ignoring_poison(&self.0).odometry_start = Some(start);
    }

    /// Whether the wheels report. Wheels that fall silent leave the base read
    /// as moving until the next base_states.
    pub(crate) fn set_wheels_report(&self, report: bool) {
        let mut state = lock_ignoring_poison(&self.0);
        state.wheels_report = report;
        state.at_rest &= report;
    }

    /// Whether the newest base_states reported the base standing, or
    /// base_states' rest started over (`false`).
    pub(crate) fn set_at_rest(&self, at_rest: bool) {
        lock_ignoring_poison(&self.0).at_rest = at_rest;
    }

    /// A setpoint of the leader arrived at `received_ns`.
    pub(crate) fn note_setpoint(&self, received_ns: i64) {
        lock_ignoring_poison(&self.0).setpoint_ns = Some(received_ns);
    }

    /// The base's clock went back to `now_ns`: the leader's newest setpoint,
    /// when it came after it, takes `now_ns` as its time, as the follower's
    /// does ([`crate::follower::Follower::clock_went_back`]).
    pub(crate) fn clock_went_back(&self, now_ns: i64) {
        let mut state = lock_ignoring_poison(&self.0);
        state.setpoint_ns = state.setpoint_ns.map(|received_ns| received_ns.min(now_ns));
    }

    /// Whether the base comes to rest from an earlier goal.
    pub(crate) fn set_resting(&self, resting: bool) {
        lock_ignoring_poison(&self.0).resting = resting;
    }
}

/// An admitted goal: the release of the move slot it holds, which frees the
/// slot on every end of the goal and when the goal never reaches the control
/// loop, the time it was admitted at, and the odometry it was placed by. A
/// goal that starts on a reading of the runtime clock earlier than its
/// admission's was admitted before a step back of that clock, and fails. On
/// the host's time three of arm_control_core's five handler macros read no
/// runtime clock, so the arms keep one rule for every arm and gripper goal:
/// an arm goal's claim keeps the host's monotonic instant of its admission,
/// which the arms' loop orders against the instant it read the step back.
pub struct Admitted {
    _release: SlotRelease,
    admitted_ns: i64,
    odometry_start: SystemTime,
}

impl Admitted {
    /// When the admission admitted the goal, on the runtime clock (ns).
    pub(crate) fn admitted_ns(&self) -> i64 {
        self.admitted_ns
    }

    /// The odometry_start_timestamp of the odometry the goal was placed by.
    pub fn odometry_start(&self) -> SystemTime {
        self.odometry_start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::HOLDER;

    /// The odometry_start_timestamp of an odometry the base reported.
    const REPORTED: Option<SystemTime> = Some(SystemTime::UNIX_EPOCH);

    fn kind<T>(taken: Result<T, Failure>) -> Option<FailureKind> {
        taken.err().map(|failure| failure.kind)
    }

    /// The status of a base whose wheels report and whose newest base_states
    /// reported it standing.
    fn standing() -> BaseStatus {
        let status = BaseStatus::default();
        status.set_wheels_report(true);
        status.set_at_rest(true);
        status
    }

    #[test]
    fn a_goal_is_refused_by_the_wheels_first_then_the_leader_then_the_goal() {
        let (status, slot) = (BaseStatus::default(), MoveSlot::default());
        let (streaming_ns, free_ns) = (
            1_000 + drive_link::WINDOW_NS,
            1_000 + drive_link::WINDOW_NS + 1,
        );
        status.note_setpoint(1_000);
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::ResourceUnavailable)
        );
        status.set_wheels_report(true);
        assert_eq!(
            kind(status.admit(None, REPORTED, &slot)),
            Some(FailureKind::ResourceUnavailable)
        );
        assert_eq!(
            kind(status.admit(Some(streaming_ns), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming),
            "the leader streams until more than 0.5 s pass"
        );
        let claim = status
            .admit(Some(free_ns), REPORTED, &slot)
            .expect("the base is free");
        assert_eq!(claim.admitted_ns(), free_ns);
        assert!(slot.is_claimed(), "the admitted goal holds the slot");
        assert_eq!(
            status.admit(Some(free_ns), REPORTED, &slot).err(),
            Some(Failure::new(FailureKind::PreconditionFailed, GOAL_RUNS))
        );
        drop(claim);
        assert!(!slot.is_claimed(), "the dropped release frees the slot");
    }

    #[test]
    fn a_base_a_holder_holds_refuses_a_goal_in_the_holders_words() {
        let (status, slot) = (BaseStatus::default(), MoveSlot::default());
        status.set_wheels_report(true);
        let held = slot.hold(HOLDER).expect("a free slot is held");
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(FailureKind::PreconditionFailed, HOLDER))
        );
        drop(held);
        assert!(
            status.admit(Some(1_000), REPORTED, &slot).is_ok(),
            "the released hold frees the base"
        );
    }

    // A goal placed before base_states reported an odometry, while the wheels
    // report, is refused for the odometry's missing report, and one on silent
    // wheels for their silence; an admitted goal names the odometry its
    // handler read before placing it, whatever odometry the tree places by at
    // its admission.
    #[test]
    fn a_goal_is_admitted_on_the_odometry_its_handler_read_before_placing_it() {
        let (status, slot) = (BaseStatus::default(), MoveSlot::default());
        assert_eq!(
            status.admit(Some(1_000), None, &slot).err(),
            Some(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT
            ))
        );
        status.set_wheels_report(true);
        assert_eq!(status.odometry_start(), None);
        assert_eq!(
            status
                .admit(Some(1_000), status.odometry_start(), &slot)
                .err(),
            Some(Failure::new(FailureKind::ResourceUnavailable, NO_ODOMETRY))
        );
        let placed_by = SystemTime::UNIX_EPOCH;
        status.set_odometry_start(placed_by + std::time::Duration::from_nanos(1));
        let claim = status
            .admit(Some(1_000), Some(placed_by), &slot)
            .expect("the base is free");
        assert_eq!(claim.odometry_start(), placed_by);
    }

    #[test]
    fn a_setpoint_after_a_clock_that_went_back_streams_from_the_new_time() {
        let (status, slot) = (BaseStatus::default(), MoveSlot::default());
        status.set_wheels_report(true);
        status.note_setpoint(2_000);
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming),
            "a setpoint later than the time streams"
        );
        status.clock_went_back(1_000);
        let streaming_ns = 1_000 + drive_link::WINDOW_NS;
        assert_eq!(
            kind(status.admit(Some(streaming_ns), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming),
            "the stream lasts 0.5 s from the new time"
        );
        assert!(
            status
                .admit(Some(streaming_ns + 1), REPORTED, &slot)
                .is_ok(),
            "then the leader streams no more"
        );
    }

    #[test]
    fn a_base_coming_to_rest_from_an_earlier_goal_refuses_a_goal() {
        let (status, slot) = (BaseStatus::default(), MoveSlot::default());
        status.set_wheels_report(true);
        status.set_resting(true);
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::PreconditionFailed)
        );
        status.set_resting(false);
        assert!(
            status.admit(Some(1_000), REPORTED, &slot).is_ok(),
            "the base rests"
        );
    }

    // A hold is refused while the leader streams, then while the base moves,
    // then while a goal of base_motion holds the slot, and while a holder
    // holds it, in the holder's words; a refused hold leaves the slot as it
    // was. On a resting base the hold holds the slot, which refuses a goal of
    // base_motion in the holder's words until the release drops.
    #[test]
    fn a_hold_is_refused_by_the_leader_first_then_the_base_moving_then_the_slots_holder() {
        const OTHER: &str = "a goal of a third part holds the base: wait for it to end";
        let (status, slot) = (BaseStatus::default(), MoveSlot::default());
        status.set_wheels_report(true);
        status.note_setpoint(1_000);
        let goal = slot.claim().expect("a free slot is claimed");
        let (streaming_ns, free_ns) = (
            1_000 + drive_link::WINDOW_NS,
            1_000 + drive_link::WINDOW_NS + 1,
        );
        assert_eq!(
            kind(status.hold(streaming_ns, &slot, HOLDER)),
            Some(FailureKind::LeaderStreaming)
        );
        assert_eq!(
            status.hold(free_ns, &slot, HOLDER).err(),
            Some(Failure::new(FailureKind::PreconditionFailed, BASE_MOVES))
        );
        status.set_at_rest(true);
        assert_eq!(
            status.hold(free_ns, &slot, HOLDER).err(),
            Some(Failure::new(
                FailureKind::PreconditionFailed,
                BASE_GOAL_RUNS
            ))
        );
        assert!(
            slot.goal_holds(),
            "the refused hold leaves the goal's claim"
        );
        drop(goal);
        let other = slot.hold(OTHER).expect("a free slot is held");
        assert_eq!(
            status.hold(free_ns, &slot, HOLDER).err(),
            Some(Failure::new(FailureKind::PreconditionFailed, OTHER))
        );
        drop(other);
        let held = status
            .hold(free_ns, &slot, HOLDER)
            .expect("the base rests and its slot is free");
        assert_eq!(slot.held_by(), Some(HOLDER));
        assert_eq!(
            status.admit(Some(free_ns), REPORTED, &slot).err(),
            Some(Failure::new(FailureKind::PreconditionFailed, HOLDER))
        );
        drop(held);
        assert!(!slot.is_claimed(), "the dropped release frees the slot");
    }

    // The base comes to rest from an earlier goal while base_states already
    // reports it standing: a goal of base_motion is refused, and a hold holds
    // the base.
    #[test]
    fn a_base_coming_to_rest_from_a_goal_and_standing_is_held_and_refuses_a_goal() {
        let (status, slot) = (standing(), MoveSlot::default());
        status.set_resting(true);
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(FailureKind::PreconditionFailed, GOAL_RUNS))
        );
        let _held = status
            .hold(1_000, &slot, HOLDER)
            .expect("the base stands by base_states");
        assert_eq!(slot.held_by(), Some(HOLDER));
    }
}
