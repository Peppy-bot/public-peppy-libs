//! The admission of a move_lift goal, in lift_motion's order
//! ([`admit_lift_move`]): the values it takes, the lift's limits and the time
//! of the move, the lift's and the base's sensing, each as its loop judged it
//! last ([`LiftStatus`], [`LiftBase::reports`]), the goals of the arms and
//! the grippers and the hold of the base, and the lift's own slot last, so
//! robot_stop marks only a goal admitted whole. An admitted goal carries
//! every hold it took and the claim of the lift's slot, the claim last, so it
//! frees last, and goes to the coordination loop ([`start_lift_move`]). A
//! node's handler, which [`lift_move_handler!`](crate::lift_move_handler)
//! declares, gives the admission its generated goal's fields, field for field
//! ([`LiftGoalFields`]).

use std::ops::ControlFlow;
use std::sync::Arc;

use control_core::move_seconds::{MAX_MOVE_DURATION_S, MoveSeconds};
use control_core::move_slot::{Busy, MoveSlot, SlotRelease};
use control_core::positive_finite::PositiveFinite;
use control_core::serving::hand_over;
use robot_description::{ArmId, PerArm};
use tokio::sync::{mpsc, watch};

use crate::actions::MoveSlots;
use crate::failure::{Failure, FailureKind};
use crate::lift::{
    LIFT_GOAL_RUNS, LiftBase, LiftContext, LiftGoal, LiftRequest, LiftState, LiftStatus,
};
use crate::robot::{ARMS, arm_name, gripper_name};
use crate::settle::Settle;

/// How far (m) a target may lie outside the lift's limits and run at the
/// nearer limit: lift_motion's margin, so a measured position sent back runs.
const LIMIT_MARGIN_M: f64 = 0.001;

/// The refusal while another goal of lift_motion runs.
const LIFT_GOAL_BUSY: &str =
    "another goal of lift_motion runs on the lift: wait for it to end, then retry";
/// The refusal while the lift's sensing is silent.
const LIFT_SILENT: &str = "the lift's position sensing is silent: retry once lift_states reports";
/// The refusal while the base's sensing is silent.
const BASE_SILENT: &str = "the base's motion sensing is silent: retry once base_states reports";

/// The fields of a `move_lift` goal, field for field.
pub struct LiftGoalFields {
    pub joint_position: f64,
    pub duration_s: f64,
    pub settle_tolerance_m: f64,
    pub settle_timeout_s: f64,
}

/// What a move_lift goal's admission reads: the lift the robot's model
/// describes, its measurements and its status, which the coordination loop
/// writes each tick, the lift's slot, the arms' and the grippers' slots, and
/// the base the lift stands on.
pub struct LiftAdmission<B> {
    pub lift: Arc<robot_description::Lift>,
    pub measured: watch::Receiver<Option<LiftState>>,
    pub lift_status: LiftStatus,
    pub lift_slot: MoveSlot,
    pub arm_slots: MoveSlots,
    pub gripper_slots: MoveSlots,
    pub base: B,
}

/// The refusal by the slot of `limb` that `busy` holds: in the limb's words
/// while a goal of its own holds it, and in the holder's words otherwise.
fn limb_busy(limb: &str, busy: Busy) -> Failure {
    let words =
        busy.words("a goal of limb_motion or postures runs on it: wait for it to end, then retry");
    Failure::new(FailureKind::PreconditionFailed, format!("{limb}: {words}"))
}

/// Hold the slot of the limb on each arm, `slots` the arms' or the grippers',
/// `name` the limb's name, in arm order, each by [`LIFT_GOAL_RUNS`].
fn hold_limbs(
    slots: &MoveSlots,
    name: fn(ArmId) -> &'static str,
) -> Result<Vec<SlotRelease>, Failure> {
    PerArm::<(), ARMS>::ids()
        .map(|arm| {
            slots[arm]
                .hold(LIFT_GOAL_RUNS)
                .map_err(|busy| limb_busy(name(arm), busy))
        })
        .collect()
}

/// Admit the move_lift goal of `fields` at `now_ns` on the runtime clock,
/// giving its request and the releases of every hold and claim it took, the
/// lift's claim last, or refuse it, in lift_motion's order:
/// 1. `rejected`: a duration or a settle timeout outside 0 to 60 s, a settle
///    tolerance that is not positive, a target that is not finite;
/// 2. a target up to [`LIMIT_MARGIN_M`] outside the lift's limits runs at the
///    nearer limit, and one farther out is `rejected`, naming it and both
///    limits;
/// 3. a move from the lift's newest measurement, fresh or not, that its
///    max_velocity cannot run within 60 s is `rejected`, giving its time;
/// 4. `resource_unavailable`: the runtime clock gives no time, the lift's
///    sensing is silent, as the coordination loop judged it on its last tick
///    and so before its first ([`LiftStatus::reports`]), the base's sensing is
///    silent ([`LiftBase::reports`]);
/// 5. `precondition_failed`: another goal of lift_motion runs, and a goal of
///    an arm, then of a gripper, holds its limb, naming the limb;
/// 6. the base's hold ([`LiftBase::hold`]): `leader_streaming` while a leader
///    streams the base, and `precondition_failed` while the base moves or a
///    goal of the base holds it;
/// 7. the claim of the lift's slot.
///
/// A refusal drops every hold it took.
pub fn admit_lift_move<B: LiftBase>(
    fields: &LiftGoalFields,
    admission: &LiftAdmission<B>,
    now_ns: Result<i64, String>,
) -> Result<(LiftRequest, Vec<SlotRelease>), Failure> {
    let rejected = |message: String| Failure::new(FailureKind::Rejected, message);
    let duration = MoveSeconds::from_wire("duration_s", fields.duration_s).map_err(rejected)?;
    let settle_timeout =
        MoveSeconds::from_wire("settle_timeout_s", fields.settle_timeout_s).map_err(rejected)?;
    let tolerance = PositiveFinite::parse_field("settle_tolerance_m", fields.settle_tolerance_m)
        .map_err(rejected)?;
    let target = fields.joint_position;
    if !target.is_finite() {
        return Err(rejected(format!(
            "joint_position must be a finite number of meters, got {target}"
        )));
    }
    let lift = &admission.lift;
    let (lower, upper) = (lift.lower, lift.upper);
    if target < lower - LIMIT_MARGIN_M || target > upper + LIMIT_MARGIN_M {
        return Err(rejected(format!(
            "joint_position {target} m lies outside the lift's limits, {lower} to {upper} m"
        )));
    }
    let target = target.clamp(lower, upper);
    let newest = *admission.measured.borrow();
    if let Some(newest) = newest {
        let time_s = (target - newest.position).abs() / lift.max_velocity;
        if time_s > MAX_MOVE_DURATION_S {
            return Err(rejected(format!(
                "the move from {} m to {target} m takes {time_s} s at the lift's max_velocity of \
                 {} m/s, over {MAX_MOVE_DURATION_S} s",
                newest.position, lift.max_velocity
            )));
        }
    }
    let unavailable = |message: &str| Failure::new(FailureKind::ResourceUnavailable, message);
    let now_ns = now_ns.map_err(|why| unavailable(&why))?;
    if !admission.lift_status.reports() {
        return Err(unavailable(LIFT_SILENT));
    }
    if !admission.base.reports() {
        return Err(unavailable(BASE_SILENT));
    }
    let lift_busy = || Failure::new(FailureKind::PreconditionFailed, LIFT_GOAL_BUSY);
    if admission.lift_slot.is_claimed() {
        return Err(lift_busy());
    }
    let mut claims = hold_limbs(&admission.arm_slots, arm_name)?;
    claims.extend(hold_limbs(&admission.gripper_slots, gripper_name)?);
    claims.push(admission.base.hold(now_ns, LIFT_GOAL_RUNS)?);
    claims.push(admission.lift_slot.claim().map_err(|_| lift_busy())?);
    let request = LiftRequest {
        target,
        duration: duration.duration(),
        settle: Settle {
            tolerance: tolerance.get(),
            timeout: settle_timeout.duration(),
        },
    };
    Ok((request, claims))
}

/// Hand an admitted move_lift goal to the coordination loop over `goals`,
/// with `ctx`, the goal's context, which the run of the lift's goals ends:
/// `Break` once the loop has ended, which the handler's serving ends on.
pub async fn start_lift_move(
    goals: &mpsc::Sender<LiftGoal>,
    (request, claims): (LiftRequest, Vec<SlotRelease>),
    ctx: Box<dyn LiftContext>,
) -> ControlFlow<()> {
    let goal = LiftGoal {
        request,
        ctx,
        claims,
    };
    hand_over(
        goals,
        goal,
        "move_lift: the coordination loop is not running",
    )
    .await
}

/// Declares a node's handler of lift_motion's `move_lift` goals.
///
/// Input: the node's wrapper of a generated goal context, the node's clock,
/// and the generated module of the action, as the node has `use`d them:
///
/// ```text
/// arm_control_core::lift_move_handler! {
///     context: Generated,
///     clock: clock::now_ns,
///     move_lift: move_lift,
/// }
/// ```
///
/// Emits [`LiftContext`] for `Generated<move_lift::GoalContext>` and
/// `run_move_lift`, which exposes the action, gives each goal's fields to the
/// admission at the time the node's clock reads ([`admit_lift_move`]),
/// answers a refusal in the action's failure kinds, and hands an admitted
/// goal to the coordination loop ([`start_lift_move`]), one goal at a time,
/// returning once its handle stops or the coordination loop has ended.
///
/// Needs: in the action's module, the generated `ActionHandle`,
/// `GoalContext`, `GoalDecision`, `FailureKind` and `GoalRequestData`; the
/// clock a [`RuntimeClock`](control_core::node_clock::RuntimeClock); the
/// node's dependency `peppygen` under that name, as the path `::peppygen`
/// names it where the macro expands.
#[macro_export]
macro_rules! lift_move_handler {
    (
        context: $context:ident,
        clock: $clock:path,
        move_lift: $lift:ident $(,)?
    ) => {
        impl $crate::lift::LiftContext for $context<$lift::GoalContext> {
            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }

            fn complete(
                &self,
                final_position: f64,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete(final_position, action_time_s))
            }

            fn complete_cancelled(
                &self,
                reason: String,
                final_position: f64,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete_cancelled(
                    reason,
                    final_position,
                    action_time_s,
                ))
            }

            fn fail(&self, failure: $crate::failure::PathFailure) -> $crate::planner::GoalEnd<'_> {
                let (kind, message) = failure.for_member($lift::FailureKind::parse);
                $crate::planner::goal_end(self.0.fail(kind, message))
            }
        }

        /// Expose `move_lift`: admit each goal on `admission` at the time the
        /// node's clock reads, one goal at a time, and hand it to the
        /// coordination loop on `goals` with the releases of every hold and
        /// claim its admission took. Returns once the action's handle stops or
        /// the coordination loop has ended.
        pub(crate) async fn run_move_lift<B: $crate::lift::LiftBase>(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            admission: $crate::actions::lift::LiftAdmission<B>,
            goals: $crate::__private::tokio::sync::mpsc::Sender<$crate::lift::LiftGoal>,
        ) -> ::peppygen::Result<()> {
            let mut handle = $lift::ActionHandle::expose(&runner).await?;
            $crate::__private::control_core::serving::serve_goals(
                async move |accepted_goal| {
                    handle
                        .handle_goal_next_request(|req| {
                            let d = &req.data;
                            let fields = $crate::actions::lift::LiftGoalFields {
                                joint_position: d.joint_position,
                                duration_s: d.duration_s,
                                settle_tolerance_m: d.settle_tolerance_m,
                                settle_timeout_s: d.settle_timeout_s,
                            };
                            let admitted = $crate::actions::lift::admit_lift_move(
                                &fields,
                                &admission,
                                $clock(),
                            )
                            .map_err(|f| f.for_member($lift::FailureKind::parse));
                            Ok(accepted_goal.decide(
                                admitted,
                                $lift::GoalDecision::accept,
                                $lift::GoalDecision::refuse,
                            ))
                        })
                        .await
                },
                async move |goal, ctx| {
                    $crate::actions::lift::start_lift_move(
                        &goals,
                        goal,
                        ::std::boxed::Box::new($context(ctx)),
                    )
                    .await
                },
            )
            .await
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::{Duration, SystemTime};

    use crate::test_support::{TestBase, lift_status};
    use arm_fixtures::platform_lift;

    /// The time the tests read on the runtime clock (ns).
    const NOW_NS: i64 = 2_000_000_000;

    /// A stamp 10 s ahead of [`NOW_NS`] (ns).
    const AHEAD_NS: i64 = NOW_NS + 10_000_000_000;

    /// The admission of the platform's lift that measured `measured` at
    /// `stamp_ns` and whose status the loop wrote `lift_reports`, on a base
    /// whose sensing has not reported.
    fn admission(measured: Option<(f64, i64)>, lift_reports: bool) -> LiftAdmission<TestBase> {
        let state = measured.map(|(position, stamp_ns)| LiftState {
            position,
            velocity: 0.0,
            timestamp: SystemTime::UNIX_EPOCH
                + Duration::from_nanos(u64::try_from(stamp_ns).expect("a stamp after the epoch")),
        });
        let base = TestBase::resting();
        base.set_reports(false);
        LiftAdmission {
            lift: Arc::new(platform_lift()),
            measured: watch::channel(state).1,
            lift_status: lift_status(lift_reports),
            lift_slot: MoveSlot::default(),
            arm_slots: PerArm::from_fn(|_| MoveSlot::default()),
            gripper_slots: PerArm::from_fn(|_| MoveSlot::default()),
            base,
        }
    }

    fn goal(joint_position: f64) -> LiftGoalFields {
        LiftGoalFields {
            joint_position,
            duration_s: 0.0,
            settle_tolerance_m: 0.001,
            settle_timeout_s: 11.1,
        }
    }

    /// The kind and the message of the refusal of `fields`, admitted at
    /// [`NOW_NS`] on `admission`.
    fn refusal(
        fields: LiftGoalFields,
        admission: &LiftAdmission<TestBase>,
    ) -> (FailureKind, String) {
        let refused = admit_lift_move(&fields, admission, Ok(NOW_NS))
            .err()
            .expect("the goal is refused");
        (refused.kind, refused.message)
    }

    // A value the goal does not take is rejected, each by its field.
    #[test]
    fn a_value_the_goal_does_not_take_is_rejected() {
        let reporting = admission(Some((0.1, NOW_NS)), true);
        for (fields, field) in [
            (
                LiftGoalFields {
                    duration_s: 61.0,
                    ..goal(0.2)
                },
                "duration_s",
            ),
            (
                LiftGoalFields {
                    settle_timeout_s: -1.0,
                    ..goal(0.2)
                },
                "settle_timeout_s",
            ),
            (
                LiftGoalFields {
                    settle_tolerance_m: 0.0,
                    ..goal(0.2)
                },
                "settle_tolerance_m",
            ),
            (goal(f64::NAN), "joint_position"),
        ] {
            let (kind, message) = refusal(fields, &reporting);
            assert_eq!(kind, FailureKind::Rejected, "{field}");
            assert!(message.contains(field), "{field}: {message}");
        }
    }

    // A target past lift_motion's margin is rejected naming it and both
    // limits.
    #[test]
    fn a_target_past_the_margin_is_rejected_naming_the_limits() {
        assert_eq!(
            refusal(goal(0.352), &admission(Some((0.1, NOW_NS)), true)),
            (
                FailureKind::Rejected,
                "joint_position 0.352 m lies outside the lift's limits, 0 to 0.35 m".to_string()
            )
        );
    }

    // The runtime clock with no time, the lift's silence and the base's are
    // each resource_unavailable, in that order, and a target within the
    // margin passes the checks of values before them. The lift is silent as
    // its status reads: with its newest measurement stamped 10 s ahead of the
    // clock, and with none.
    #[test]
    fn the_clock_then_the_lifts_silence_then_the_bases_are_unavailable() {
        let reporting = admission(Some((0.1, NOW_NS)), true);
        let no_time = admit_lift_move(&goal(0.3505), &reporting, Err("no time".to_string()))
            .err()
            .expect("a clock of no time");
        assert_eq!(
            (no_time.kind, no_time.message.as_str()),
            (FailureKind::ResourceUnavailable, "no time")
        );
        for silent in [
            admission(Some((0.1, AHEAD_NS)), false),
            admission(None, false),
        ] {
            assert_eq!(
                refusal(goal(0.2), &silent),
                (FailureKind::ResourceUnavailable, LIFT_SILENT.to_string())
            );
        }
        assert_eq!(
            refusal(goal(0.3505), &reporting),
            (FailureKind::ResourceUnavailable, BASE_SILENT.to_string())
        );
        assert!(
            !reporting.lift_slot.is_claimed(),
            "a refusal claims nothing"
        );
        assert!(
            reporting.arm_slots.iter().all(|slot| !slot.is_claimed()),
            "a refusal holds no arm"
        );
    }
}
