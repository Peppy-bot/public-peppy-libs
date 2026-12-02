use super::*;

use std::cell::Cell;
use std::sync::Mutex;

use control_core::drive_link::FollowState;
use control_core::footprint::{PartsWithinFootprint, StampedFlags};
use control_core::node_clock::NodeClock;
use control_core::odometry::WheelSetpoint;
use control_core::port::PortError;
use control_core::stream_window::SILENT_AFTER_NS;
use control_core::sync::lock_ignoring_poison;

use crate::config::BaseParameters;
use crate::test_rig::{AXES, HOLDER, NoGoal, params};

thread_local! {
    /// The rig's node clock (ns), which each test sets on its own thread.
    static NOW_NS: Cell<i64> = const { Cell::new(0) };
}

/// The rig's node clock now.
fn rig_clock() -> Result<i64, String> {
    Ok(NOW_NS.get())
}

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
        let tree =
            RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0");
        let measured_by = TreePublisher {
            core_node: "core".to_string(),
            instance_id: "base".to_string(),
        };
        let (sent, status, slot) = (Sent::default(), BaseStatus::default(), MoveSlot::default());
        let base = Base::new(
            Arc::new(config),
            status.clone(),
            slot.clone(),
            parts,
            Publishers::new(sent.clone(), Arc::new(tree), measured_by),
            rig_clock,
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
        NOW_NS.set(at_ns);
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
        NOW_NS.set(at_ns);
        self.base
            .handle(Event::Setpoint {
                velocity,
                received_ns: at_ns,
            })
            .await;
    }

    /// The clock reads `now_ns`, and the loop runs every step due.
    async fn advance_to(&mut self, now_ns: i64) {
        NOW_NS.set(now_ns);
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
// deceleration limit, 0.1 m/s a step here, and once at rest the limiter gives
// nothing.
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
                if (slower - 0.1).abs() < 1e-12 && *rest == 0.0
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
    for (step, recorded) in (0..).zip([None, Some((0, false)), Some((0, true)), Some((1, false))]) {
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
