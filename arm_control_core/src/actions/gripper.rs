//! Gripper move-action admission: the `move_gripper` goals the backbone
//! takes. Mirrors the arm move admission exactly: validate the goal
//! (gripper_name, finiteness, the [0, 1] opening range, a non-negative effort
//! cap, a settle timeout from 0 to 60 s), refusing a value it does not take
//! with `rejected`, refuse it while the gripper's follower delivers no fresh
//! state or a leader streams the gripper, claim the arm's move slot, and
//! hand the accepted goal to the coordinator over its gripper goal channel.
//! The coordinator runs the motion through the same per-tick governing as
//! every other DOF, completes the goal once the jaws stand still after the
//! planned end of the commanded travel or at the goal's settle timeout, and
//! releases the move slot at the terminal.

use std::ops::ControlFlow;
use std::time::Duration;

use crate::robot::{ARMS, gripper_in};
use control_core::move_seconds::MoveSeconds;
use control_core::move_slot::{MoveSlot, SlotRelease};
use robot_description::{ArmId, PerArm};
use tokio::sync::mpsc;
use tracing::error;

use crate::actions::{GRIPPER_WORDS, admit_limb};
use crate::failure::{Failure, FailureKind};
use crate::gripper_move::{EffortCap, GripperGoal, GripperReply, MoveGripperContext};
use crate::liveness::SharedReadiness;
use crate::streams::Activity;

/// The fields of a `move_gripper` goal, field for field.
pub struct GripperGoalFields<'a> {
    pub gripper_name: &'a str,
    pub opening: f64,
    pub max_effort: f64,
    pub settle_timeout_s: f64,
}

/// A `move_gripper` goal parsed off the wire: the arm, a finite opening in
/// [0, 1], the effort cap (`None` for the wire's 0, no preference, which
/// leaves the follower's configured ceiling in charge), and the settle
/// timeout.
pub struct GripperGoalRequest {
    pub arm: ArmId,
    pub opening: f64,
    pub max_effort: Option<f64>,
    pub settle_timeout: Duration,
}

pub fn gripper_goal_request(
    d: &GripperGoalFields<'_>,
) -> std::result::Result<GripperGoalRequest, String> {
    let arm = gripper_in("gripper_name", d.gripper_name)?;
    if !d.opening.is_finite() {
        return Err("non-finite gripper opening".to_string());
    }
    if !(0.0..=1.0).contains(&d.opening) {
        return Err(format!("opening {} outside [0, 1]", d.opening));
    }
    if !d.max_effort.is_finite() || d.max_effort < 0.0 {
        return Err(format!(
            "max_effort {} is not a non-negative finite value",
            d.max_effort
        ));
    }
    let settle_timeout = MoveSeconds::from_wire("settle_timeout_s", d.settle_timeout_s)?.duration();
    Ok(GripperGoalRequest {
        arm,
        opening: d.opening,
        max_effort: (d.max_effort > 0.0).then_some(d.max_effort),
        settle_timeout,
    })
}

/// Admit a `move_gripper` goal of `fields`: its values parsed, a value it
/// does not take refused with `rejected`, then its gripper free and its arm's
/// move slot claimed ([`admit_limb`]), giving the request and the release of
/// its claim.
pub fn admit_gripper_move(
    fields: &GripperGoalFields<'_>,
    readiness: &PerArm<SharedReadiness, ARMS>,
    activity: &Activity,
    move_slots: &PerArm<MoveSlot, ARMS>,
) -> std::result::Result<(GripperGoalRequest, SlotRelease), Failure> {
    let request = gripper_goal_request(fields)
        .map_err(|reason| Failure::new(FailureKind::Rejected, reason))?;
    let arm = request.arm;
    let move_slot = admit_limb(
        &readiness[arm],
        &activity[arm],
        &move_slots[arm],
        &GRIPPER_WORDS,
    )?;
    Ok((request, move_slot))
}

/// Hand an admitted `move_gripper` goal to the coordinator over `goal_txs`,
/// with `ctx`, the goal's context, which the coordinator ends: `Break` once
/// the coordinator's channel is closed, which the handler's loop ends on.
pub async fn start_gripper_move(
    goal_txs: &PerArm<mpsc::Sender<GripperGoal>, ARMS>,
    (request, move_slot): (GripperGoalRequest, SlotRelease),
    ctx: Box<dyn MoveGripperContext>,
) -> ControlFlow<()> {
    let GripperGoalRequest {
        arm,
        opening,
        max_effort,
        settle_timeout,
    } = request;
    let goal = GripperGoal {
        opening,
        effort: EffortCap::Named(max_effort),
        settle_timeout,
        travel_timeout: None,
        reply: GripperReply::MoveGripper(ctx),
        move_slot,
    };
    if goal_txs[arm].send(goal).await.is_err() {
        error!("move_gripper: coordinator channel closed");
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

/// Declares a node's handler of limb_motion's `move_gripper` goals.
///
/// Input: the node's wrapper of a generated goal context and the generated
/// module of the action, as the node has `use`d it:
///
/// ```text
/// arm_control_core::gripper_move_handler! {
///     context: Generated,
///     move_gripper: move_gripper,
/// }
/// ```
///
/// Emits [`MoveGripperContext`] for `Generated<move_gripper::GoalContext>` and
/// `run_move_gripper`, which gives each goal's fields to the admission
/// ([`admit_gripper_move`]), answers a refusal in the member's failure kinds,
/// and hands an admitted goal to the coordinator ([`start_gripper_move`]),
/// returning once its handle stops or the coordinator's channel closes.
///
/// Needs: in the action's module, the generated `ActionHandle`,
/// `GoalContext`, `GoalDecision`, `FailureKind` and `GoalRequestData`; the
/// node's dependency `peppygen` under that name, as the path `::peppygen`
/// names it where the macro expands.
#[macro_export]
macro_rules! gripper_move_handler {
    (
        context: $context:ident,
        move_gripper: $gripper:ident $(,)?
    ) => {
        impl $crate::gripper_move::MoveGripperContext for $context<$gripper::GoalContext> {
            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }

            fn complete(
                &self,
                settled: bool,
                final_opening: f64,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete(settled, final_opening, action_time_s))
            }

            fn complete_cancelled(
                &self,
                reason: String,
                settled: bool,
                final_opening: f64,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete_cancelled(
                    reason,
                    settled,
                    final_opening,
                    action_time_s,
                ))
            }

            fn fail(&self, failure: $crate::failure::Failure) -> $crate::planner::GoalEnd<'_> {
                let (kind, message) = failure.for_member($gripper::FailureKind::parse);
                $crate::planner::goal_end(self.0.fail(kind, message))
            }
        }

        /// Expose `move_gripper`: validate + claim, then hand the goal to the
        /// coordinator with the release of its claim. The coordinator releases
        /// the move slot when the move ends.
        pub async fn run_move_gripper(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            goal_txs: $crate::__private::robot_description::PerArm<
                $crate::__private::tokio::sync::mpsc::Sender<$crate::gripper_move::GripperGoal>,
                { $crate::robot::ARMS },
            >,
            move_slots: $crate::__private::robot_description::PerArm<
                $crate::__private::control_core::move_slot::MoveSlot,
                { $crate::robot::ARMS },
            >,
            readiness: $crate::__private::robot_description::PerArm<
                $crate::liveness::SharedReadiness,
                { $crate::robot::ARMS },
            >,
            activity: $crate::streams::Activity,
        ) -> ::peppygen::Result<()> {
            let mut handle = $gripper::ActionHandle::expose(&runner).await?;
            loop {
                let accepted_goal = $crate::__private::control_core::serving::Accepted::default();
                let accepted = handle
                    .handle_goal_next_request(|req| {
                        let d = &req.data;
                        let fields = $crate::actions::gripper::GripperGoalFields {
                            gripper_name: &d.gripper_name,
                            opening: d.opening,
                            max_effort: d.max_effort,
                            settle_timeout_s: d.settle_timeout_s,
                        };
                        let admitted = $crate::actions::gripper::admit_gripper_move(
                            &fields,
                            &readiness,
                            &activity,
                            &move_slots,
                        )
                        .map_err(|f| f.for_member($gripper::FailureKind::parse));
                        Ok(accepted_goal.decide(
                            admitted,
                            $gripper::GoalDecision::accept,
                            $gripper::GoalDecision::refuse,
                        ))
                    })
                    .await?;
                let Some(ctx) = accepted else { return Ok(()) };
                let started = $crate::actions::gripper::start_gripper_move(
                    &goal_txs,
                    accepted_goal.take(),
                    ::std::boxed::Box::new($context(ctx)),
                )
                .await;
                if started.is_break() {
                    return Ok(());
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::liveness::Readiness;
    use crate::robot::gripper_name;
    use crate::streams::LeaderActivity;
    use crate::test_support::{LEFT, RIGHT, Witness, shared};

    /// The refusal of an admission that refuses.
    fn refusal<T, E>(admitted: std::result::Result<T, E>) -> E {
        match admitted {
            Ok(_) => panic!("the admission refuses the goal"),
            Err(refused) => refused,
        }
    }

    fn fields(gripper_name: &str, opening: f64) -> GripperGoalFields<'_> {
        GripperGoalFields {
            gripper_name,
            opening,
            max_effort: 0.0,
            settle_timeout_s: 1.0,
        }
    }

    // A gripper move is refused with `rejected` for a value it does not
    // take; an admitted move claims its arm's slot and starts on its arm's
    // goal channel, and a start whose coordinator is gone breaks the
    // handler's loop.
    #[tokio::test]
    async fn a_gripper_move_is_admitted_and_started_on_its_arm() {
        let readiness = PerArm::from_fn(|_| shared(Readiness::Fresh));
        let activity = PerArm::from_fn(|_| LeaderActivity::default());
        let move_slots = PerArm::from_fn(|_| MoveSlot::default());
        let refused = refusal(admit_gripper_move(
            &fields(gripper_name(LEFT), f64::NAN),
            &readiness,
            &activity,
            &move_slots,
        ));
        assert_eq!(
            refused,
            Failure::new(FailureKind::Rejected, "non-finite gripper opening")
        );
        let admitted = admit_gripper_move(
            &fields(gripper_name(RIGHT), 0.5),
            &readiness,
            &activity,
            &move_slots,
        )
        .expect("a free gripper");
        assert!(move_slots[RIGHT].is_claimed());
        let (open, mut goals) = mpsc::channel(1);
        let (closed, _) = mpsc::channel(1);
        let goal_txs = PerArm::new([closed, open]);
        let (witness, _) = Witness::of(&move_slots[RIGHT], None);
        let started = start_gripper_move(&goal_txs, admitted, Box::new(witness)).await;
        assert_eq!(started, ControlFlow::Continue(()));
        let goal = goals.recv().await.expect("the right arm's goal");
        assert_eq!(goal.opening, 0.5);
        drop(goal);
        let admitted = admit_gripper_move(
            &fields(gripper_name(LEFT), 0.5),
            &readiness,
            &activity,
            &move_slots,
        )
        .expect("a free gripper");
        let (witness, _) = Witness::of(&move_slots[LEFT], None);
        let started = start_gripper_move(&goal_txs, admitted, Box::new(witness)).await;
        assert_eq!(started, ControlFlow::Break(()));
    }
}
