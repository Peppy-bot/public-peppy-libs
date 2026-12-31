//! Wall time can go back and catch up before the next limiter step.

use std::sync::OnceLock;

use control_core::drive_link::FollowState;
use frame_tree::MovingMessage;
use robot_description::TransformsError;

use super::*;
use crate::config::MotionLimits;
use crate::goal::{self, DriveGoal, Velocity};
use crate::test_rig::{Turn, botshare_sim_parameters, clear_gate, placer};

struct Rig;

struct Drive(Arc<OnceLock<Outcome>>);

impl BasePort for Rig {
    type Turn = Turn;
    type Drive = Drive;
    type Move = Drive;

    fn now_ns() -> Option<i64> {
        Some(0)
    }

    async fn wheels(&mut self, _: SystemTime, _: [f64; 2], _: [f64; 2]) {}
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_wall_clock_rewind_between_steps_fails_the_active_drive() {
    let config = Arc::new(
        botshare_sim_parameters()
            .configure("botshare_base", SystemTime::UNIX_EPOCH)
            .unwrap(),
    );
    let step = config.step_ns;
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

    for caught_up in [false, true] {
        let status = BaseStatus::new(clear_gate(), 1);
        let slot = MoveSlot::default();
        let mut base = Base::new(config.clone(), status.clone(), slot.clone(), Rig);
        let wheels = WheelState::parse([0.0; 2], wire_from_ns(0), Some(0), 0).unwrap();
        base.handle(Event::Wheels(wheels)).await;
        base.advance(0, 0).await;
        let claim = status
            .admit(Some(0), status.odometry_start(), &slot)
            .unwrap();
        let result = Arc::new(OnceLock::new());
        base.handle(Event::Goal(AcceptedGoal::Drive {
            request,
            ctx: Box::new(Drive(result.clone())),
            claim,
        }))
        .await;
        base.advance(7 * step / 4, 0).await;
        assert!(slot.is_claimed() && base.velocity().linear_x() > 0.0);
        if caught_up {
            // The clock reads zero only while the loop checks a queued command.
            base.handle(Event::Setpoint(Setpoint {
                velocity: request.velocity(),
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
        let Some(Outcome::Failed(failure)) = result.get() else {
            panic!("a rewind ends the drive");
        };
        assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
        assert_eq!(failure.message, CLOCK_WENT_BACK);
        assert!(!slot.is_claimed());
        assert_eq!(base.last_step_ns, Some(step));
        base.advance(2 * step, 0).await;
        assert_eq!(base.velocity(), PlanarTwist::ZERO);
    }
}
