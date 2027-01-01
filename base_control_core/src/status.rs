//! What the goal handlers place and admit a goal on: the halt gate, which
//! the follow of the fleet and the handlers' checks of the daemon write;
//! whether the wheels report, the newest setpoint of drive_link,
//! whether the base comes to rest from an earlier goal and the odometry the
//! robot's tree places by, all written by the control loop; and the base's
//! move slot. A goal handler claims the slot when it admits a goal, at the
//! time the admission read; the goal releases it when it ends.

use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use control_core::drive_link;
use control_core::halt::HaltGate;
use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::sync::lock_ignoring_poison;

use crate::failure::{Failure, FailureKind};
use crate::follower::{Arrival, Follower};
use crate::port::WriterTurn;

const WHEELS_SILENT: &str = "the base's wheels are silent, or the base has no write access to them: retry once base_states reports, and after a `peppy node free` of the wheels restart the base's backbone first";
const NO_ODOMETRY: &str = "the base's odometry has no report yet: retry once base_states reports";
const WRITER_STREAMS: &str = "the writer of drive_link streams to the base: stop the writer, or wait until 0.5 s pass after its last setpoint, then retry";
const GOAL_RUNS: &str =
    "the base runs another goal, or still comes to rest from one: wait for it to end, then retry";

struct BaseStatusState<T> {
    wheels_report: bool,
    stationary: bool,
    driving: bool,
    measured_ns: Option<i64>,
    interlock: Option<Failure>,
    interrupted_drive: bool,
    // A hold can start and end between two steps of the limiter.
    pending_hold: Option<String>,
    writer_generation: u64,
    motion_epoch: u64,
    /// The newest setpoint of drive_link, followed or dropped.
    setpoint: Option<Arrival<T>>,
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

impl<T> BaseStatusState<T> {
    fn invalidate_motion(&mut self) {
        if self.stationary {
            self.driving = false;
        }
        self.writer_generation += 1;
        self.motion_epoch = self.motion_epoch.wrapping_add(1).max(1);
    }
}

impl<T: WriterTurn> BaseStatusState<T> {
    fn writer_streams_at(&self, now_ns: i64) -> bool {
        self.setpoint
            .as_ref()
            .is_some_and(|last| last.streams_at(now_ns))
    }
}

pub(crate) enum WheelMotion {
    Executing,
    Coasting,
    Paused,
    AtRest,
}

/// A setpoint may wait for a transform and a place in the control loop's queue.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SetpointPermit {
    Held,
    Following(u64),
}

/// The base's state as the goal handlers read it. Clones share it.
#[derive(Clone)]
pub struct BaseStatus<T> {
    state: Arc<Mutex<BaseStatusState<T>>>,
    gate: HaltGate,
}

impl<T: WriterTurn> BaseStatus<T> {
    /// The status of a base that `gate` holds in robot_stop's fleet hold.
    pub fn new(gate: HaltGate, motion_epoch: u64) -> Self {
        Self {
            state: Arc::new(Mutex::new(BaseStatusState {
                motion_epoch: motion_epoch.max(1),
                wheels_report: false,
                stationary: false,
                driving: false,
                measured_ns: None,
                interlock: None,
                interrupted_drive: false,
                pending_hold: None,
                writer_generation: 0,
                setpoint: None,
                odometry_start: None,
                resting: false,
            })),
            gate,
        }
    }

    /// The halt gate that holds the base in robot_stop's fleet hold.
    pub fn gate(&self) -> &HaltGate {
        &self.gate
    }

    // A goal check can clear the gate before the follow handles its entry.
    // Both paths read the gate under the same lock as a new goal's claim.
    pub fn remember_hold(&self) -> bool {
        let mut state = lock_ignoring_poison(&self.state);
        let Some(reason) = self.gate.state().hold_reason() else {
            return false;
        };
        state.pending_hold.get_or_insert(reason);
        state.invalidate_motion();
        true
    }

    pub(crate) fn take_hold(&self, unstarted: Option<&MoveSlot>) -> Option<String> {
        let mut state = lock_ignoring_poison(&self.state);
        let reason = state
            .pending_hold
            .take()
            .or_else(|| self.gate.state().hold_reason())?;
        if let Some(slot) = unstarted {
            slot.stop_unstarted(&reason);
        }
        Some(reason)
    }

    /// The odometry_start_timestamp of the odometry the robot's tree places
    /// by now. Read before a goal's placement, it names the odometry that
    /// placement used, or one before it.
    pub fn odometry_start(&self) -> Option<SystemTime> {
        lock_ignoring_poison(&self.state).odometry_start
    }

    /// Admit a goal at `now_ns` (`None` while the clock reads no time),
    /// placed by the odometry `placed_by` names
    /// ([`BaseStatus::odometry_start`]), and claim `slot` for it from then, or
    /// the refusal, in base_motion's order: the halt gate holds the base
    /// (`halted` while the stack is halted, `resource_unavailable` with no
    /// fleet listing), the wheels are silent, or base_states has reported
    /// none of their odometry yet (`resource_unavailable`), the writer
    /// streams, as drive_link defines it (`leader_streaming`), the base comes
    /// to rest from an earlier goal, or another goal holds the slot, running
    /// or coming to rest (`precondition_failed`).
    pub fn admit(
        &self,
        now_ns: Option<i64>,
        placed_by: Option<SystemTime>,
        slot: &MoveSlot,
    ) -> Result<Admitted, Failure> {
        let mut state = lock_ignoring_poison(&self.state);
        if let Some(refusal) = self.gate.state().refusal() {
            return Err(Failure::new(refusal.kind.into(), refusal.message));
        }
        let Some(now_ns) = now_ns.filter(|_| state.wheels_report) else {
            return Err(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT,
            ));
        };
        let Some(odometry_start) = placed_by else {
            return Err(Failure::new(FailureKind::ResourceUnavailable, NO_ODOMETRY));
        };
        if state.writer_streams_at(now_ns) {
            return Err(Failure::new(FailureKind::LeaderStreaming, WRITER_STREAMS));
        }
        if let Some(failure) = &state.interlock {
            return Err(failure.clone());
        }
        if state.resting {
            return Err(Failure::new(FailureKind::PreconditionFailed, GOAL_RUNS));
        }
        let Some(release) = slot.claim() else {
            return Err(Failure::new(FailureKind::PreconditionFailed, GOAL_RUNS));
        };
        // An admitted goal starts after every hold that has already cleared.
        state.pending_hold = None;
        state.writer_generation += 1;
        Ok(Admitted {
            _release: release,
            admitted_ns: now_ns,
            odometry_start,
        })
    }

    /// Check the base before planning a move that needs it to stand still.
    pub fn check_for_part(
        &self,
        slot: &MoveSlot,
        read_clock: impl FnOnce() -> Option<i64>,
    ) -> Result<(), Failure> {
        self.check_rest(&lock_ignoring_poison(&self.state), Some(slot), read_clock)
    }

    /// A setpoint dropped during the hold counts toward stream ownership,
    /// but cannot interrupt a move that already owns the base.
    pub fn check_held(&self, read_clock: impl FnOnce() -> Option<i64>) -> Result<(), Failure> {
        self.check_rest(&lock_ignoring_poison(&self.state), None, read_clock)
    }

    fn check_rest(
        &self,
        state: &BaseStatusState<T>,
        admission: Option<&MoveSlot>,
        read_clock: impl FnOnce() -> Option<i64>,
    ) -> Result<(), Failure> {
        if let Some(refusal) = self.gate.state().refusal() {
            return Err(Failure::new(refusal.kind.into(), refusal.message));
        }
        // Read the clock under the status lock so a newer wheel report
        // cannot overtake the reading.
        let Some(now_ns) = read_clock().filter(|&now| {
            state.wheels_report
                && state
                    .measured_ns
                    .is_some_and(|at| crate::control::fresh_at(at, now))
        }) else {
            return Err(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT,
            ));
        };
        if admission.is_some() && state.writer_streams_at(now_ns) {
            return Err(Failure::new(FailureKind::LeaderStreaming, WRITER_STREAMS));
        }
        if admission.is_some_and(MoveSlot::is_claimed) || state.resting || !state.stationary {
            return Err(Failure::new(
                FailureKind::PreconditionFailed,
                "wait for the base goal to end and base_states to report standing",
            ));
        }
        Ok(())
    }

    /// Claim the hold under the lock that accepts a drive goal or writer setpoint.
    pub fn hold_for_part(
        &self,
        slot: &MoveSlot,
        read_clock: impl FnOnce() -> Option<i64>,
    ) -> Result<(), Failure> {
        let mut state = lock_ignoring_poison(&self.state);
        self.check_rest(&state, Some(slot), read_clock)?;
        state.writer_generation += 1;
        state.interlock = Some(Failure::new(
            FailureKind::PreconditionFailed,
            "another part holds the base. Wait for its move to end",
        ));
        Ok(())
    }

    pub fn set_interlock(&self, failure: Option<Failure>) {
        let mut state = lock_ignoring_poison(&self.state);
        // A lost prerequisite can recover between wheel commands. Keep the
        // first failure until the limiter sees it.
        if state.interrupted_drive {
            return;
        }
        if state.interlock.is_none() && failure.is_some() {
            state.interrupted_drive = state.driving;
            state.writer_generation += 1;
            state.driving = false;
        }
        state.interlock = failure;
    }

    /// From the first executed command through braking and pauses in the
    /// same drive stream. A zero command alone cannot start a drive.
    pub fn driving_at(&self, now_ns: i64) -> bool {
        let state = lock_ignoring_poison(&self.state);
        state.driving && (!state.stationary || state.writer_streams_at(now_ns))
    }

    pub(crate) fn report_motion(&self, measured_ns: Option<i64>, motion: WheelMotion) {
        let mut state = lock_ignoring_poison(&self.state);
        state.measured_ns = measured_ns;
        state.stationary = matches!(motion, WheelMotion::AtRest | WheelMotion::Paused);
        state.driving = state.wheels_report
            && state.interlock.is_none()
            && match motion {
                WheelMotion::Executing => true,
                WheelMotion::Coasting | WheelMotion::Paused => state.driving,
                WheelMotion::AtRest => false,
            };
    }

    pub(crate) fn interlock_for_step(&self) -> Option<Failure> {
        let mut state = lock_ignoring_poison(&self.state);
        state.interrupted_drive = false;
        state.interlock.clone()
    }

    /// The robot's tree took the transform odom to base_footprint of the
    /// odometry whose odometry_start_timestamp is `start`.
    pub(crate) fn set_odometry_start(&self, start: SystemTime) {
        lock_ignoring_poison(&self.state).odometry_start = Some(start);
    }

    /// The new wheel angles anchor a stopped base. Only a fresh setpoint
    /// can move it from rest.
    pub(crate) fn start_epoch(&self) {
        let mut state = lock_ignoring_poison(&self.state);
        state.resting = false;
        state.measured_ns = None;
        state.stationary = false;
        state.driving = false;
        state.interrupted_drive = false;
        state.invalidate_motion();
    }

    pub(crate) fn set_wheels_report(&self, report: bool) {
        let mut state = lock_ignoring_poison(&self.state);
        if state.wheels_report && !report {
            state.driving = false;
            state.writer_generation += 1;
        }
        state.wheels_report = report;
    }

    /// Keep the epoch fixed while reading the hold. A halt between two
    /// separate reads could pair a new epoch with an earlier clear state.
    pub(crate) fn drive_state(
        &self,
        follower: &Follower<T>,
        now_ns: i64,
        slot: &MoveSlot,
    ) -> (drive_link::FollowState, u64) {
        let state = lock_ignoring_poison(&self.state);
        let follow = follower.state(now_ns, state.interlock.is_some() || slot.is_claimed());
        let motion_epoch = if follow == drive_link::FollowState::FleetHold {
            0
        } else {
            state.motion_epoch
        };
        (follow, motion_epoch)
    }

    /// Every placed command during a fleet hold counts toward the stream.
    /// Once clear, an old epoch cannot claim the base or extend a lease.
    pub(crate) fn setpoint_permit(
        &self,
        slot: &MoveSlot,
        motion_epoch: u64,
    ) -> Option<SetpointPermit> {
        let state = lock_ignoring_poison(&self.state);
        if self.gate.holds() {
            return Some(SetpointPermit::Held);
        }
        if motion_epoch != state.motion_epoch {
            return None;
        }
        Some(
            if state.wheels_report && state.interlock.is_none() && !slot.is_claimed() {
                SetpointPermit::Following(state.writer_generation)
            } else {
                SetpointPermit::Held
            },
        )
    }

    /// A placed setpoint counts for the stream even if a hold invalidated it.
    pub(crate) fn note_setpoint(&self, setpoint: Arrival<T>, permit: SetpointPermit) -> bool {
        let mut state = lock_ignoring_poison(&self.state);
        if state.stationary && !state.writer_streams_at(setpoint.at_ns) {
            state.driving = false;
        }
        state.setpoint = Some(setpoint);
        state.interlock.is_none() && permit == SetpointPermit::Following(state.writer_generation)
    }

    /// The base's clock went back to `now_ns`: the writer's newest setpoint,
    /// when it came after it, takes `now_ns` as its time.
    pub(crate) fn clock_went_back(&self, now_ns: i64) {
        let mut state = lock_ignoring_poison(&self.state);
        state.driving = false;
        state.interrupted_drive = false;
        state.invalidate_motion();
        if let Some(setpoint) = &mut state.setpoint {
            setpoint.clock_went_back(now_ns);
        }
    }

    /// Whether the base comes to rest from an earlier goal.
    pub(crate) fn set_resting(&self, resting: bool) {
        lock_ignoring_poison(&self.state).resting = resting;
    }
}

/// An admitted goal: the release of the move slot it holds, which frees the
/// slot on every end of the goal and when the goal never reaches the control
/// loop, the time it was admitted at, and the odometry it was placed by.
pub struct Admitted {
    _release: SlotRelease,
    admitted_ns: i64,
    odometry_start: SystemTime,
}

impl Admitted {
    /// When the admission admitted the goal, on the node's clock (ns).
    pub(crate) fn admitted_ns(&self) -> i64 {
        self.admitted_ns
    }

    /// The odometry_start_timestamp of the odometry the goal was placed by.
    pub(crate) fn odometry_start(&self) -> SystemTime {
        self.odometry_start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_rig::Turn;
    use control_core::drive_link;
    use control_core::halt::{FeedEvent, HaltReading};
    type BaseStatus = super::BaseStatus<Turn>;

    use crate::test_rig::{active_turn, clear_gate};

    /// The odometry_start_timestamp of an odometry the base reported.
    const REPORTED: Option<SystemTime> = Some(SystemTime::UNIX_EPOCH);

    /// A setpoint that arrived at `at_ns`, of a writer whose turn goes on.
    fn at(at_ns: i64) -> Arrival<Turn> {
        Arrival {
            at_ns,
            turn: active_turn(),
        }
    }

    fn epoch_of(status: &BaseStatus) -> u64 {
        lock_ignoring_poison(&status.state).motion_epoch
    }

    fn permit(status: &BaseStatus, slot: &MoveSlot) -> SetpointPermit {
        status
            .setpoint_permit(slot, epoch_of(status))
            .expect("current epoch")
    }

    fn kind(admitted: Result<Admitted, Failure>) -> Option<FailureKind> {
        admitted.err().map(|failure| failure.kind)
    }

    #[test]
    fn a_part_hold_and_a_drive_claim_exclude_each_other_and_discard_queued_setpoints() {
        let status = BaseStatus::new(clear_gate(), 1);
        let slot = MoveSlot::default();
        let mut follower = Follower::new(status.gate().clone());
        follower.silence_ends();
        status.set_wheels_report(true);
        status.report_motion(Some(1), WheelMotion::AtRest);
        let goal = status.admit(Some(1), REPORTED, &slot).unwrap();
        assert_eq!(
            status.hold_for_part(&slot, || Some(1)).unwrap_err().kind,
            FailureKind::PreconditionFailed
        );
        drop(goal);
        status.check_for_part(&slot, || Some(1)).unwrap();
        let queued = permit(&status, &slot);
        assert_ne!(queued, SetpointPermit::Held);
        status.hold_for_part(&slot, || Some(1)).unwrap();
        assert_eq!(
            status.drive_state(&follower, 1, &slot).0,
            drive_link::FollowState::FollowerGoal
        );
        assert_eq!(
            kind(status.admit(Some(1), REPORTED, &slot)),
            Some(FailureKind::PreconditionFailed)
        );
        assert_eq!(permit(&status, &slot), SetpointPermit::Held);
        status.set_interlock(None);
        assert!(!status.note_setpoint(at(1), queued));
        assert_eq!(
            status.hold_for_part(&slot, || Some(1)).unwrap_err().kind,
            FailureKind::LeaderStreaming
        );
        status.check_held(|| Some(1)).unwrap();
    }

    #[test]
    fn a_wheel_report_cannot_overtake_the_clock_read_for_a_part() {
        let status = BaseStatus::new(clear_gate(), 1);
        let slot = MoveSlot::default();
        status.set_wheels_report(true);
        status.report_motion(Some(10), WheelMotion::AtRest);
        let read_clock = || {
            // Deliver the next wheel tick between the clock read and the
            // rest check whenever the status lock permits it.
            let now = 10;
            if status.state.try_lock().is_ok() {
                status.report_motion(Some(now + 1), WheelMotion::AtRest);
            }
            Some(now)
        };
        status.check_for_part(&slot, read_clock).unwrap();
        status.hold_for_part(&slot, read_clock).unwrap();
        status.check_held(read_clock).unwrap();
    }

    #[test]
    fn only_an_executed_drive_continues_through_braking() {
        let status = BaseStatus::new(clear_gate(), 1);
        status.set_wheels_report(true);
        status.report_motion(Some(1), WheelMotion::Coasting);
        assert!(!status.driving_at(1));
        status.report_motion(Some(2), WheelMotion::Executing);
        assert!(status.driving_at(2));
        let _ = status.gate().follow(FeedEvent::Change(HaltReading {
            revision: 2,
            halted_by: Some("operator".into()),
        }));
        assert!(status.remember_hold());
        assert!(status.driving_at(2));
        status.report_motion(Some(3), WheelMotion::Coasting);
        assert!(status.driving_at(3));
        status.report_motion(Some(4), WheelMotion::AtRest);
        assert!(!status.driving_at(4));

        status.report_motion(Some(5), WheelMotion::Executing);
        status.set_wheels_report(false);
        assert!(!status.driving_at(5));
        status.set_wheels_report(true);
        status.report_motion(Some(6), WheelMotion::Coasting);
        assert!(!status.driving_at(6));
        status.report_motion(Some(7), WheelMotion::Executing);
        status.start_epoch();
        assert!(!status.driving_at(7));
        status.report_motion(Some(8), WheelMotion::Executing);
        status.clock_went_back(0);
        assert!(!status.driving_at(8));
    }

    #[test]
    fn a_part_requires_fresh_wheel_rest_throughout_travel() {
        let status = BaseStatus::new(clear_gate(), 1);
        status.set_wheels_report(true);
        status.report_motion(Some(5), WheelMotion::Coasting);
        assert_eq!(
            status.check_held(|| Some(5)).unwrap_err().kind,
            FailureKind::PreconditionFailed
        );
        status.report_motion(Some(5), WheelMotion::AtRest);
        let last = 5 + crate::control::SILENT_AFTER_NS;
        status.check_held(|| Some(last)).unwrap();
        for now in [None, Some(4), Some(last + 1)] {
            assert_eq!(
                status.check_held(|| now).unwrap_err().kind,
                FailureKind::ResourceUnavailable
            );
        }
        status.set_wheels_report(false);
        assert_eq!(
            status.check_held(|| Some(5)).unwrap_err().kind,
            FailureKind::ResourceUnavailable
        );
    }

    /// The halt gate refuses a goal ahead of every other check, the wheels'
    /// silence among them: with `resource_unavailable` while the node has no
    /// fleet listing, and with `halted` while the stack is halted, each
    /// message saying why and until when.
    #[test]
    fn a_goal_is_refused_by_the_fleet_hold_ahead_of_every_other_check() {
        let gate = control_core::halt::HaltGate::default();
        let (status, slot) = (BaseStatus::new(gate.clone(), 1), MoveSlot::default());
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(
                FailureKind::ResourceUnavailable,
                control_core::halt::NO_LISTING_REASON
            ))
        );
        let reading = |revision, halted_by: Option<&str>| HaltReading {
            revision,
            halted_by: halted_by.map(str::to_string),
        };
        let _ = gate.follow(FeedEvent::Listing(reading(1, Some("mcp_inst"))));
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(
                FailureKind::Halted,
                control_core::halt::halt_reason("mcp_inst")
            ))
        );
        let _ = gate.follow(FeedEvent::Change(reading(2, None)));
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT
            )),
            "the wheels come next"
        );
        status.set_wheels_report(true);
        assert!(status.admit(Some(1_000), REPORTED, &slot).is_ok());
    }

    #[test]
    fn a_goal_is_refused_by_the_wheels_first_then_the_writer_then_the_goal() {
        let (status, slot) = (BaseStatus::new(clear_gate(), 1), MoveSlot::default());
        let (streaming_ns, free_ns) = (
            1_000 + drive_link::WINDOW_NS,
            1_000 + drive_link::WINDOW_NS + 1,
        );
        assert!(!status.note_setpoint(at(1_000), permit(&status, &slot)));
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
            "the writer streams until more than 0.5 s pass"
        );
        let claim = status
            .admit(Some(free_ns), REPORTED, &slot)
            .expect("the base is free");
        assert_eq!(claim.admitted_ns(), free_ns);
        assert!(slot.is_claimed(), "the admitted goal holds the slot");
        assert_eq!(
            kind(status.admit(Some(free_ns), REPORTED, &slot)),
            Some(FailureKind::PreconditionFailed)
        );
        drop(claim);
        assert!(!slot.is_claimed(), "the dropped release frees the slot");
    }

    // A goal placed before base_states reported an odometry, while the wheels
    // report, is refused for the odometry's missing report, and one on silent
    // wheels for their silence; an admitted goal names the odometry its
    // handler read before placing it, whatever odometry the tree places by at
    // its admission.
    #[test]
    fn a_goal_is_admitted_on_the_odometry_its_handler_read_before_placing_it() {
        let (status, slot) = (BaseStatus::new(clear_gate(), 1), MoveSlot::default());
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
    fn a_goal_is_admitted_once_the_turn_of_the_streaming_writer_ended() {
        let (status, slot) = (BaseStatus::new(clear_gate(), 1), MoveSlot::default());
        status.set_wheels_report(true);
        let writer = active_turn();
        let setpoint = Arrival {
            at_ns: 1_000,
            turn: writer.clone(),
        };
        assert!(status.note_setpoint(setpoint, permit(&status, &slot)));
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming)
        );
        writer.end();
        assert!(status.admit(Some(1_000), REPORTED, &slot).is_ok());
    }

    #[test]
    fn a_setpoint_after_a_clock_that_went_back_streams_from_the_new_time() {
        let (status, slot) = (BaseStatus::new(clear_gate(), 1), MoveSlot::default());
        status.set_wheels_report(true);
        assert!(status.note_setpoint(at(2_000), permit(&status, &slot)));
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
            "then the writer streams no more"
        );
    }

    #[test]
    fn a_halt_while_the_tree_places_a_setpoint_expires_it_even_after_clear() {
        let gate = clear_gate();
        let (status, slot) = (BaseStatus::new(gate.clone(), 1), MoveSlot::default());
        status.set_wheels_report(true);
        let epoch = epoch_of(&status);
        let before = status.setpoint_permit(&slot, epoch).expect("current epoch");
        let _ = gate.follow(FeedEvent::Change(HaltReading {
            revision: 2,
            halted_by: Some("operator".into()),
        }));
        assert!(status.remember_hold());
        let during = status
            .setpoint_permit(&slot, epoch)
            .expect("the hold counts it");
        let _ = gate.follow(FeedEvent::Change(HaltReading {
            revision: 3,
            halted_by: None,
        }));
        assert!(status.take_hold(Some(&slot)).is_some());
        assert!(!status.note_setpoint(at(1_000), before));
        assert!(!status.note_setpoint(at(1_000), during));
        assert!(status.setpoint_permit(&slot, epoch).is_none());
        assert!(status.setpoint_permit(&slot, 0).is_none());
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming)
        );
        assert!(status.note_setpoint(at(1_000), permit(&status, &slot)));
    }

    #[test]
    fn a_setpoint_held_for_placement_stays_dropped_after_a_goal_or_wheel_silence() {
        let (status, slot) = (BaseStatus::new(clear_gate(), 1), MoveSlot::default());
        status.set_wheels_report(true);
        let before = permit(&status, &slot);
        let goal = status.admit(Some(1_000), REPORTED, &slot).expect("free");
        let during = permit(&status, &slot);
        drop(goal);
        assert!(!status.note_setpoint(at(1_000), before));
        assert!(!status.note_setpoint(at(1_000), during));

        let queued = permit(&status, &slot);
        status.set_wheels_report(false);
        let silent = permit(&status, &slot);
        status.set_wheels_report(true);
        assert!(!status.note_setpoint(at(1_000), queued));
        assert!(!status.note_setpoint(at(1_000), silent));
        let queued = permit(&status, &slot);
        let epoch = epoch_of(&status);
        status.clock_went_back(0);
        assert!(status.setpoint_permit(&slot, epoch).is_none());
        assert!(!status.note_setpoint(at(0), queued));
    }

    #[test]
    fn a_wheel_reset_expires_a_setpoint_still_waiting_for_placement() {
        let (status, slot) = (BaseStatus::new(clear_gate(), 1), MoveSlot::default());
        status.set_wheels_report(true);
        let queued = permit(&status, &slot);
        let epoch = epoch_of(&status);
        status.start_epoch();
        assert!(status.setpoint_permit(&slot, epoch).is_none());
        assert!(!status.note_setpoint(at(1_000), queued));
        assert!(status.note_setpoint(at(1_001), permit(&status, &slot)));
    }

    #[test]
    fn a_base_coming_to_rest_from_an_earlier_goal_refuses_a_goal() {
        let (status, slot) = (BaseStatus::new(clear_gate(), 1), MoveSlot::default());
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
}
