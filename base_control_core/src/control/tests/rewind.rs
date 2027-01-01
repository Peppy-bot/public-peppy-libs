//! Interruptions during goal delivery and execution.

use std::sync::OnceLock;

use control_core::drive_link::FollowState;
use frame_tree::MovingMessage;
use robot_description::TransformsError;

use super::*;
use crate::config::MotionLimits;
use crate::goal::{self, DriveGoal, Velocity};
use crate::test_rig::{Turn, botshare_sim_parameters, clear_gate, placer};

enum Rig {
    Idle,
    BlockDrive(BaseStatus<Turn>),
    CheckRest(BaseStatus<Turn>),
}

struct Drive(Arc<OnceLock<Outcome>>);

impl BasePort for Rig {
    type Turn = Turn;
    type Drive = Drive;
    type Move = Drive;

    fn now_ns() -> Option<i64> {
        Some(0)
    }

    fn refresh_interlock(&self) {
        if let Self::BlockDrive(status) = self {
            status.set_interlock(Some(Failure::new(
                FailureKind::PreconditionFailed,
                "the lift is moving",
            )));
        }
    }

    async fn wheels(&mut self, stamp: SystemTime, _: [f64; 2], _: [f64; 2]) {
        if let Self::CheckRest(status) = self {
            assert_eq!(
                status.check_held(|| ns_from_wire(stamp)).unwrap_err().kind,
                FailureKind::PreconditionFailed
            );
            *self = Self::Idle;
        }
    }
    async fn transforms(&mut self, message: Result<MovingMessage, TransformsError>) -> bool {
        message.is_ok()
    }
    async fn base_states(&mut self, _: BaseState) {}
    async fn drive_states(&mut self, _: BaseState, _: MotionLimits, _: FollowState, _: u64) {}
}

impl GoalContext for Drive {
    type Error = std::convert::Infallible;

    fn cancel_reason(&self) -> Option<String> {
        None
    }

    async fn finish(&self, outcome: Outcome, _: Located, _: f64) -> Result<(), Self::Error> {
        self.0.set(outcome).expect("one result per drive");
        Ok(())
    }
}

impl MoveContext for Drive {
    async fn publish_feedback(&self, _: f64, _: f64) -> Result<(), Self::Error> {
        unreachable!("the goal is a drive")
    }
}

async fn admitted_drive() -> (Base<Rig>, Event<Rig>, Arc<OnceLock<Outcome>>) {
    let config = Arc::new(
        botshare_sim_parameters()
            .configure("botshare_base", SystemTime::UNIX_EPOCH)
            .unwrap(),
    );
    let request = goal::drive(
        &DriveGoal {
            velocity: Velocity {
                frame: None,
                timestamp: None,
                linear_velocity: [0.2, 0.0, 0.0],
                angular_velocity: [0.0; 3],
            },
            hold_duration_s: 1.0,
            settle_timeout_s: 1.0,
        },
        &config,
        &placer(),
    )
    .unwrap();

    let status = BaseStatus::new(clear_gate(), 1);
    let mut base = Base::new(config, status.clone(), MoveSlot::default(), Rig::Idle);
    let wheels = WheelState::parse([0.0; 2], wire_from_ns(0), Some(0), 0).unwrap();
    base.handle(Event::Wheels(wheels)).await;
    base.advance(0, 0).await;
    let claim = status
        .admit(Some(0), status.odometry_start(), &base.slot)
        .unwrap();
    let result = Arc::new(OnceLock::new());
    let event = Event::Goal(AcceptedGoal::Drive {
        request,
        ctx: Box::new(Drive(result.clone())),
        claim,
    });
    (base, event, result)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hold_reaches_the_limiter_even_when_a_command_runs_the_steps() {
    let (mut base, event, result) = admitted_drive().await;
    let step = base.config.step_ns;
    base.handle(event).await;
    base.publishers = Rig::BlockDrive(base.status.clone());
    base.run_steps(2 * step, step).await;
    assert!(matches!(result.get(), Some(Outcome::Failed(failure))
        if failure.kind == FailureKind::PreconditionFailed && failure.message == "the lift is moving"));
    assert_eq!(base.velocity(), PlanarTwist::ZERO);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_rest_gate_sees_new_wheel_motion_before_the_setpoint_is_sent() {
    let (mut base, goal, _) = admitted_drive().await;
    drop(goal);
    base.status.check_for_part(&base.slot, Rig::now_ns).unwrap();
    let step = base.config.step_ns;
    let wheels = WheelState::parse([0.02; 2], wire_from_ns(step), Some(step), 0).unwrap();
    base.handle(Event::Wheels(wheels)).await;
    base.publishers = Rig::CheckRest(base.status.clone());
    base.limits.take_setpoint(PlanarTwist::ZERO, step);
    base.advance(step, 0).await;
    assert!(matches!(base.publishers, Rig::Idle));
}

fn assert_clock_failure(result: &OnceLock<Outcome>) {
    let Some(Outcome::Failed(failure)) = result.get() else {
        panic!("a rewind ends the drive");
    };
    assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
    assert_eq!(failure.message, CLOCK_WENT_BACK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reset_during_goal_delivery_fails_the_drive_and_keeps_an_earlier_stop() {
    for stopped in [false, true] {
        let (mut base, event, result) = admitted_drive().await;
        if stopped {
            assert_eq!(base.stop("operator"), [BASE_NAME]);
        }
        // The clock is back at admission time when the goal arrives.
        base.advance(0, 1).await;
        assert!(base.slot.is_claimed());
        base.handle(event).await;
        if stopped {
            assert!(matches!(
                result.get(),
                Some(Outcome::Ending(Ending::Cancelled(reason))) if reason == "stopped: operator"
            ));
        } else {
            assert_clock_failure(&result);
        }
        assert!(!base.slot.is_claimed());
        base.advance(base.config.step_ns, 1).await;
        assert_eq!(base.velocity(), PlanarTwist::ZERO);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_wall_clock_rewind_between_steps_fails_the_active_drive() {
    for caught_up in [false, true] {
        let (mut base, event, result) = admitted_drive().await;
        let step = base.config.step_ns;
        base.handle(event).await;
        base.advance(7 * step / 4, 0).await;
        assert!(base.slot.is_claimed() && base.velocity().linear_x() > 0.0);
        if caught_up {
            // The clock reads zero only while the loop checks a queued command.
            base.handle(Event::Setpoint(Setpoint {
                velocity: base.velocity(),
                stamp_ns: step,
                received_ns: step,
                permit: SetpointPermit::Held,
                turn: active_turn(),
            }))
            .await;
            base.advance(7 * step / 4, 0).await;
        } else {
            base.advance(3 * step / 2, 0).await;
        }
        assert_clock_failure(&result);
        assert!(!base.slot.is_claimed());
        assert_eq!(base.last_step_ns, Some(step));
        base.advance(2 * step, 0).await;
        assert_eq!(base.velocity(), PlanarTwist::ZERO);
    }
}

fn send(base: &mut Base<Rig>, turn: &Turn, velocity: PlanarTwist) {
    let permit = base
        .status
        .setpoint_permit(&base.slot, base.drive_state(0).1)
        .unwrap();
    base.take_setpoint(Setpoint {
        turn: turn.clone(),
        permit,
        received_ns: 0,
        stamp_ns: 0,
        velocity,
    });
}

async fn turning() -> (Base<Rig>, Turn) {
    let (mut base, goal, _) = admitted_drive().await;
    drop(goal);
    let turn = active_turn();
    send(&mut base, &turn, PlanarTwist::ZERO);
    base.report_rest(0);
    assert!(!base.status.driving_at(0));
    send(&mut base, &turn, PlanarTwist::new(0.0, 0.0, 0.08).unwrap());
    base.step(base.config.step_ns).await;
    assert!(base.status.driving_at(base.config.step_ns));
    (base, turn)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_drive_continues_through_a_pause_only_while_its_writer_streams() {
    let (mut base, turn) = turning().await;
    let at_rest = 2 * base.config.step_ns;
    send(&mut base, &turn, PlanarTwist::ZERO);
    base.step(at_rest).await;
    assert_eq!(base.stillness(at_rest), Stillness::AtRest);
    assert!(
        base.status.driving_at(at_rest),
        "the writer paused between turns"
    );
    assert!(base.status.driving_at(drive_link::WINDOW_NS));
    assert!(!base.status.driving_at(drive_link::WINDOW_NS + 1));
    turn.end();
    assert!(!base.status.driving_at(at_rest));
    send(&mut base, &active_turn(), PlanarTwist::ZERO);
    assert!(!base.status.driving_at(at_rest));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_new_writer_during_braking_cannot_inherit_a_drive() {
    let (mut base, turn) = turning().await;
    turn.end();
    let step = base.config.step_ns;
    send(&mut base, &active_turn(), PlanarTwist::ZERO);
    assert!(base.status.driving_at(step));
    base.step(2 * step).await;
    assert_eq!(base.stillness(2 * step), Stillness::AtRest);
    assert!(!base.status.driving_at(2 * step));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_fleet_hold_between_steps_ends_a_paused_drive() {
    use control_core::halt::{FeedEvent, HaltReading};
    let (mut base, turn) = turning().await;
    let step = base.config.step_ns;
    send(&mut base, &turn, PlanarTwist::ZERO);
    base.step(2 * step).await;
    assert!(base.status.driving_at(2 * step));
    let gate = base.status.gate();
    let _ = gate.follow(FeedEvent::Change(HaltReading {
        revision: 2,
        halted_by: Some("operator".into()),
    }));
    assert!(base.status.remember_hold());
    let _ = gate.follow(FeedEvent::Change(HaltReading {
        revision: 3,
        halted_by: None,
    }));
    base.step(3 * step).await;
    assert!(!base.status.driving_at(3 * step));
}
