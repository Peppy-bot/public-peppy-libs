//! Arm move-action admission: the `move_arm_joints` and `move_arm` goals the
//! backbone takes from the commander, and the `check_arm_move` requests that
//! ask whether a Cartesian goal has a plan without moving. Each validates
//! the goal (arm_name, finiteness, duration, the settle it asks for, and
//! joint limits for joint moves), refusing a value it does not take with
//! `rejected`; a Cartesian goal or check then has its target placed in the
//! robot frame by the robot's tree ([`Placer`]), refused with the failure of
//! the lookup when the tree cannot place it. Each refuses it while the arm's
//! follower delivers no fresh state or a leader streams the arm
//! ([`admit_limb`]); a move claims the target arm's move slot, then hands
//! the accepted goal, its target as placed, to that arm's planner over its
//! goal channel. The planner runs the motion - governed against the other
//! arm - settles it, ends the goal, and releases the move slot at the
//! terminal. The check claims nothing: the coordinator asks the planner and
//! answers whether a plan exists, or the refusal a goal would get, as an
//! error reply.

use std::ops::ControlFlow;
use std::time::{Duration, SystemTime};

use crate::robot::{ARMS, arm_in};
use control_core::asking::ask_loop;
use control_core::geometry::{PoseTarget, Stamped};
use control_core::move_seconds::MoveSeconds;
use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{Placer, Unplaced};
use control_core::sync::wait_for;
use robot_description::{ArmId, PerArm};
use srs_model::ARM_DOF;
use srs_model::{JointVec, Limit, take_targets};
use tokio::sync::{mpsc, oneshot};
use tracing::error;

use crate::actions::{
    ARM_WORDS, COORDINATOR, COORDINATOR_REPLY_TIMEOUT, admit_limb, check_limb_free,
    contact_gap_from_wire,
};
use crate::coordinator::CoordinatorRequest;
use crate::failure::{Failure, FailureKind, TargetFailure};
use crate::liveness::SharedReadiness;
use crate::planner::{
    ArmMoveRequest, Goal, JointReply, MoveArmContext, MoveArmJointsContext, PlanCheck,
};
use crate::settle::{ContactGap, PoseTolerance, Settle};
use crate::streams::Activity;

/// Parse the wire pair of the `settle_position_tolerance_m` and
/// `settle_orientation_tolerance_rad` fields, each a positive finite number, or the
/// refusal naming the field.
fn settle_tolerance_from_wire(
    position_m: f64,
    orientation_rad: f64,
) -> std::result::Result<PoseTolerance, String> {
    Ok(PoseTolerance {
        position_m: PositiveFinite::parse_field("settle_position_tolerance_m", position_m)?.get(),
        orientation_rad: PositiveFinite::parse_field(
            "settle_orientation_tolerance_rad",
            orientation_rad,
        )?
        .get(),
    })
}

/// Parse the per-joint settle tolerances off the wire, one per joint in the
/// arm's joint order: each a positive finite number, or the refusal of the
/// first that is not, in the words of [`PositiveFinite::parse_field`].
pub(crate) fn joint_tolerances_from_wire(
    tolerances: JointVec,
) -> std::result::Result<JointVec, String> {
    tolerances.iter().try_for_each(|&tolerance| {
        PositiveFinite::parse_field("each settle_tolerances_rad entry", tolerance).map(|_| ())
    })?;
    Ok(tolerances)
}

/// The target of a `move_arm` goal or a `check_arm_move` request, field for
/// field: each member generates a type of its own. `frame` is the target's
/// frame, the robot frame for a target that names none
/// ([`Placer::frame_of`]).
pub struct TargetFields<'a> {
    pub frame: &'a str,
    pub timestamp: Option<SystemTime>,
    pub position: [f64; 3],
    pub orientation: Option<[f64; 4]>,
}

/// A refusal of a value the backbone does not take.
fn rejected(reason: String) -> Failure {
    Failure::new(FailureKind::Rejected, reason)
}

/// The fields `move_arm` and `check_arm_move` share, parsed off the wire:
/// the arm, the target in its frame at its timestamp, and the duration.
pub struct ArmMoveFields {
    arm: ArmId,
    target: Stamped<PoseTarget>,
    duration: Duration,
}

/// Parse the fields `move_arm` and `check_arm_move` share, or the refusal
/// both give with `rejected` for a value the backbone does not take.
pub fn arm_move_fields(
    arm_name: &str,
    target: TargetFields<'_>,
    duration_s: f64,
) -> std::result::Result<ArmMoveFields, Failure> {
    let arm = arm_in("arm_name", arm_name).map_err(rejected)?;
    let target = PoseTarget::parse(target.position, target.orientation)
        .and_then(|value| Stamped::parse(target.frame, target.timestamp, value))
        .map_err(|e| rejected(format!("the target: {e}")))?;
    let duration = MoveSeconds::from_wire("duration_s", duration_s)
        .map_err(rejected)?
        .duration();
    Ok(ArmMoveFields {
        arm,
        target,
        duration,
    })
}

/// The [`ArmMoveRequest`] of `fields`, its target placed in the robot frame
/// by `placer`, or the failure of the lookup.
pub fn placed_request(
    placer: &Placer,
    fields: ArmMoveFields,
) -> std::result::Result<ArmMoveRequest, Unplaced> {
    let target = placer
        .place_now(&fields.target)
        .map_err(|e| Unplaced::of("the target", &e))?
        .value;
    Ok(ArmMoveRequest {
        arm: fields.arm,
        position: target.position().into(),
        orientation: target.orientation().map(Into::into),
        duration: fields.duration,
    })
}

/// The fields of a `move_arm` goal, field for field, its target as
/// [`TargetFields`].
pub struct MoveArmFields<'a> {
    pub arm_name: &'a str,
    pub target: TargetFields<'a>,
    pub duration_s: f64,
    pub settle_position_tolerance_m: f64,
    pub settle_orientation_tolerance_rad: f64,
    pub settle_timeout_s: f64,
    pub contact_gap_m: f64,
}

/// A `move_arm` goal parsed off the wire: the move to plan, its target
/// placed in the robot frame, the settle it asks for, and its contact gap.
pub struct MoveArmGoal {
    pub request: ArmMoveRequest,
    pub settle: Settle<PoseTolerance>,
    pub contact: ContactGap,
}

/// Parse a `move_arm` goal, every value first, then place its target, or
/// the refusal: `rejected` for a value the backbone does not take, then the
/// failure of the lookup.
pub fn move_arm_goal(
    placer: &Placer,
    d: MoveArmFields<'_>,
) -> std::result::Result<MoveArmGoal, TargetFailure> {
    let fields = arm_move_fields(d.arm_name, d.target, d.duration_s)?;
    let tolerance = settle_tolerance_from_wire(
        d.settle_position_tolerance_m,
        d.settle_orientation_tolerance_rad,
    )
    .map_err(rejected)?;
    let timeout = MoveSeconds::from_wire("settle_timeout_s", d.settle_timeout_s)
        .map_err(rejected)?
        .duration();
    let contact = contact_gap_from_wire(d.contact_gap_m).map_err(rejected)?;
    Ok(MoveArmGoal {
        request: placed_request(placer, fields)?,
        settle: Settle { tolerance, timeout },
        contact,
    })
}

/// The fields of a `move_arm_joints` goal, field for field.
pub struct JointMoveFields<'a> {
    pub arm_name: &'a str,
    pub joint_positions: JointVec,
    pub duration_s: f64,
    pub settle_tolerances_rad: JointVec,
    pub settle_timeout_s: f64,
    pub contact_gap_m: f64,
}

/// A `move_arm_joints` goal parsed off the wire: a finite target inside the
/// arm's joint limits ([`take_targets`]), the duration, the settle it asks
/// for, and its contact gap.
pub struct JointMoveRequest {
    pub arm: ArmId,
    pub target: JointVec,
    pub duration: Duration,
    pub settle: Settle<JointVec>,
    pub contact: ContactGap,
}

pub fn joint_move_request(
    d: &JointMoveFields<'_>,
    limits: &PerArm<[Limit; ARM_DOF], ARMS>,
) -> std::result::Result<JointMoveRequest, String> {
    let arm = arm_in("arm_name", d.arm_name)?;
    if !d.joint_positions.iter().all(|v| v.is_finite()) {
        return Err("non-finite joint target".to_string());
    }
    let duration = MoveSeconds::from_wire("duration_s", d.duration_s)?.duration();
    let target = take_targets(&limits[arm], &d.joint_positions)
        .map_err(|outside| format!("the target puts {outside}"))?;
    let settle = Settle {
        tolerance: joint_tolerances_from_wire(d.settle_tolerances_rad)?,
        timeout: MoveSeconds::from_wire("settle_timeout_s", d.settle_timeout_s)?.duration(),
    };
    Ok(JointMoveRequest {
        arm,
        target,
        duration,
        settle,
        contact: contact_gap_from_wire(d.contact_gap_m)?,
    })
}

/// Admit a `move_arm_joints` goal of `fields`: its values parsed against
/// `limits`, a value it does not take refused with `rejected`, then its arm
/// free and claimed ([`admit_limb`]), giving the request and the release of
/// its claim.
pub fn admit_joint_move(
    fields: &JointMoveFields<'_>,
    limits: &PerArm<[Limit; ARM_DOF], ARMS>,
    readiness: &PerArm<SharedReadiness, ARMS>,
    activity: &Activity,
    move_slots: &PerArm<MoveSlot, ARMS>,
) -> std::result::Result<(JointMoveRequest, SlotRelease), Failure> {
    let request = joint_move_request(fields, limits)
        .map_err(|reason| Failure::new(FailureKind::Rejected, reason))?;
    let arm = request.arm;
    let move_slot = admit_limb(
        &readiness[arm],
        &activity[arm],
        &move_slots[arm],
        &ARM_WORDS,
    )?;
    Ok((request, move_slot))
}

/// Hand an admitted `move_arm_joints` goal to its arm's planner over
/// `goal_txs`, with `ctx`, the goal's context, which the planner ends: `Break`
/// once the coordinator's channel is closed, which the handler's loop ends on.
pub async fn start_joint_move(
    goal_txs: &PerArm<mpsc::Sender<Goal>, ARMS>,
    (request, move_slot): (JointMoveRequest, SlotRelease),
    ctx: Box<dyn MoveArmJointsContext>,
) -> ControlFlow<()> {
    let goal = Goal::Joint {
        target: request.target,
        duration: request.duration,
        reply: JointReply::MoveArmJoints {
            ctx,
            settle: request.settle,
            contact: request.contact,
        },
        move_slot,
    };
    if goal_txs[request.arm].send(goal).await.is_err() {
        error!("move_arm_joints: coordinator channel closed");
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

/// Admit a `move_arm` goal of `fields`: parsed and its target placed by
/// `placer` ([`move_arm_goal`]), then its arm free and claimed
/// ([`admit_limb`]), giving the goal and the release of its claim.
pub fn admit_move_arm(
    placer: &Placer,
    fields: MoveArmFields<'_>,
    readiness: &PerArm<SharedReadiness, ARMS>,
    activity: &Activity,
    move_slots: &PerArm<MoveSlot, ARMS>,
) -> std::result::Result<(MoveArmGoal, SlotRelease), TargetFailure> {
    let goal = move_arm_goal(placer, fields)?;
    let arm = goal.request.arm;
    let move_slot = admit_limb(
        &readiness[arm],
        &activity[arm],
        &move_slots[arm],
        &ARM_WORDS,
    )?;
    Ok((goal, move_slot))
}

/// Hand an admitted `move_arm` goal to its arm's planner over `goal_txs`,
/// its target as admitted, with `ctx`, the goal's context, which the planner
/// ends: `Break` once the coordinator's channel is closed, as
/// [`start_joint_move`].
pub async fn start_move_arm(
    goal_txs: &PerArm<mpsc::Sender<Goal>, ARMS>,
    (goal, move_slot): (MoveArmGoal, SlotRelease),
    ctx: Box<dyn MoveArmContext>,
) -> ControlFlow<()> {
    let MoveArmGoal {
        request,
        settle,
        contact,
    } = goal;
    let goal = Goal::Cartesian {
        request,
        settle,
        contact,
        ctx,
        move_slot,
    };
    if goal_txs[request.arm].send(goal).await.is_err() {
        error!("move_arm: coordinator channel closed");
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

/// Whether a `move_arm` goal of these fields has a plan: its fields parsed and
/// its target placed as `move_arm`'s, its arm free ([`check_limb_free`]),
/// then the coordinator asked over `requests`, which asks the arm's planner
/// for a plan from the held setpoint and moves nothing. A coordinator that
/// does not answer gives `attempt_failed`, logged.
pub fn check_arm_move(
    placer: &Placer,
    requests: &mpsc::Sender<CoordinatorRequest>,
    readiness: &PerArm<SharedReadiness, ARMS>,
    activity: &Activity,
    arm_name: &str,
    target: TargetFields<'_>,
    duration_s: f64,
) -> std::result::Result<PlanCheck, TargetFailure> {
    let request = placed_request(placer, arm_move_fields(arm_name, target, duration_s)?)?;
    let arm = request.arm;
    check_limb_free(readiness[arm].get(), activity[arm].streaming(), &ARM_WORDS)?;
    let (reply, answer) = oneshot::channel();
    let checked = wait_for(ask_loop(
        COORDINATOR,
        requests,
        CoordinatorRequest::CheckArmMove { request, reply },
        answer,
        COORDINATOR_REPLY_TIMEOUT,
    ))
    .map_err(|reason| {
        error!("check_arm_move: {reason}");
        Failure::new(FailureKind::AttemptFailed, reason)
    })??;
    Ok(checked)
}

/// Declares a node's handlers of limb_motion's `move_arm_joints` and
/// `move_arm` goals and of its `check_arm_move` service.
///
/// Input: the node's wrapper of a generated goal context and the generated
/// modules of the two actions and the service, as the node has `use`d them:
///
/// ```text
/// arm_control_core::arm_move_handlers! {
///     context: Generated,
///     move_arm_joints: move_arm_joints,
///     move_arm: move_arm,
///     check_arm_move: check_arm_move,
/// }
/// ```
///
/// Emits [`MoveArmJointsContext`] for `Generated<move_arm_joints::GoalContext>`
/// and [`MoveArmContext`] for `Generated<move_arm::GoalContext>`, and
/// `run_move_arm_joints`, `run_move_arm` and `run_check_arm_move`. Each
/// handler gives its request's fields to the admission ([`admit_joint_move`],
/// [`admit_move_arm`], [`check_arm_move`]), answers a refusal in its member's
/// failure kinds, and hands an admitted goal to its arm's planner
/// ([`start_joint_move`], [`start_move_arm`]) or answers the plan check; an
/// action's handler returns once its handle stops or the coordinator's
/// channel closes, and the service serves until its token cancels.
///
/// Needs: in each action's module, the generated `ActionHandle`,
/// `GoalContext`, `GoalDecision`, `FailureKind` and `GoalRequestData`, and in
/// `move_arm`'s, `MoveArmResultFinalPose`; in the service's,
/// `handle_requests`, `RequestData`, `Response` and `Failure`; the node's
/// dependencies `peppygen` and `peppylib` under those names, as the paths
/// `::peppygen` and `::peppylib` name them where the macro expands.
#[macro_export]
macro_rules! arm_move_handlers {
    (
        context: $context:ident,
        move_arm_joints: $joints:ident,
        move_arm: $cartesian:ident,
        check_arm_move: $check:ident $(,)?
    ) => {
        impl $crate::planner::MoveArmJointsContext for $context<$joints::GoalContext> {
            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }

            fn complete(
                &self,
                final_joint_positions: $crate::__private::srs_model::JointVec,
                ended_on_contact: bool,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete(
                    final_joint_positions,
                    ended_on_contact,
                    action_time_s,
                ))
            }

            fn complete_cancelled(
                &self,
                reason: String,
                final_joint_positions: $crate::__private::srs_model::JointVec,
                ended_on_contact: bool,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete_cancelled(
                    reason,
                    final_joint_positions,
                    ended_on_contact,
                    action_time_s,
                ))
            }

            fn fail(&self, failure: $crate::failure::Failure) -> $crate::planner::GoalEnd<'_> {
                let (kind, message) = failure.for_member($joints::FailureKind::parse);
                $crate::planner::goal_end(self.0.fail(kind, message))
            }
        }

        /// A result's final pose, field for field.
        fn final_pose_of(pose: $crate::planner::FinalPose) -> $cartesian::MoveArmResultFinalPose {
            $cartesian::MoveArmResultFinalPose {
                frame: pose.frame,
                timestamp: pose.timestamp,
                position: pose.position,
                orientation: pose.orientation,
            }
        }

        impl $crate::planner::MoveArmContext for $context<$cartesian::GoalContext> {
            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }

            fn complete(
                &self,
                final_pose: $crate::planner::FinalPose,
                ended_on_contact: bool,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete(
                    final_pose_of(final_pose),
                    ended_on_contact,
                    action_time_s,
                ))
            }

            fn complete_cancelled(
                &self,
                reason: String,
                final_pose: $crate::planner::FinalPose,
                ended_on_contact: bool,
                action_time_s: f64,
            ) -> $crate::planner::GoalEnd<'_> {
                $crate::planner::goal_end(self.0.complete_cancelled(
                    reason,
                    final_pose_of(final_pose),
                    ended_on_contact,
                    action_time_s,
                ))
            }

            fn fail(&self, failure: $crate::failure::PathFailure) -> $crate::planner::GoalEnd<'_> {
                let (kind, message) = failure.for_member($cartesian::FailureKind::parse);
                $crate::planner::goal_end(self.0.fail(kind, message))
            }
        }

        /// Expose `move_arm_joints`: validate + claim, then hand the goal to
        /// the arm's planner with the release of its claim. The planner
        /// releases the move slot when the move ends.
        pub async fn run_move_arm_joints(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            goal_txs: $crate::__private::robot_description::PerArm<
                $crate::__private::tokio::sync::mpsc::Sender<$crate::planner::Goal>,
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
            limits: $crate::__private::robot_description::PerArm<
                [$crate::__private::srs_model::Limit; $crate::__private::srs_model::ARM_DOF],
                { $crate::robot::ARMS },
            >,
        ) -> ::peppygen::Result<()> {
            let mut handle = $joints::ActionHandle::expose(&runner).await?;
            loop {
                let accepted_goal = $crate::__private::control_core::serving::Accepted::default();
                let accepted = handle
                    .handle_goal_next_request(|req| {
                        let d = &req.data;
                        let fields = $crate::actions::arm::JointMoveFields {
                            arm_name: &d.arm_name,
                            joint_positions: d.joint_positions,
                            duration_s: d.duration_s,
                            settle_tolerances_rad: d.settle_tolerances_rad,
                            settle_timeout_s: d.settle_timeout_s,
                            contact_gap_m: d.contact_gap_m,
                        };
                        let admitted = $crate::actions::arm::admit_joint_move(
                            &fields,
                            &limits,
                            &readiness,
                            &activity,
                            &move_slots,
                        )
                        .map_err(|f| f.for_member($joints::FailureKind::parse));
                        Ok(accepted_goal.decide(
                            admitted,
                            $joints::GoalDecision::accept,
                            $joints::GoalDecision::refuse,
                        ))
                    })
                    .await?;
                let Some(ctx) = accepted else { return Ok(()) };
                let started = $crate::actions::arm::start_joint_move(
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

        /// Expose `move_arm` (Cartesian): validate, place its target + claim,
        /// then hand the goal to the arm's planner, which plans IK along the
        /// path and runs it governed. The goal carries its target as the
        /// decider placed it, the tree placing a target once, when the
        /// backbone accepts its goal, and the release of its claim.
        pub async fn run_move_arm(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            placer: ::std::sync::Arc<$crate::__private::control_core::robot_tree::Placer>,
            goal_txs: $crate::__private::robot_description::PerArm<
                $crate::__private::tokio::sync::mpsc::Sender<$crate::planner::Goal>,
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
            let mut handle = $cartesian::ActionHandle::expose(&runner).await?;
            loop {
                let accepted_goal = $crate::__private::control_core::serving::Accepted::default();
                let accepted = handle
                    .handle_goal_next_request(|req| {
                        let d = &req.data;
                        let fields = $crate::actions::arm::MoveArmFields {
                            arm_name: &d.arm_name,
                            target: $crate::actions::arm::TargetFields {
                                frame: placer.frame_of(d.target.frame.as_deref()),
                                timestamp: d.target.timestamp,
                                position: d.target.position,
                                orientation: d.target.orientation,
                            },
                            duration_s: d.duration_s,
                            settle_position_tolerance_m: d.settle_position_tolerance_m,
                            settle_orientation_tolerance_rad: d.settle_orientation_tolerance_rad,
                            settle_timeout_s: d.settle_timeout_s,
                            contact_gap_m: d.contact_gap_m,
                        };
                        let admitted = $crate::actions::arm::admit_move_arm(
                            &placer,
                            fields,
                            &readiness,
                            &activity,
                            &move_slots,
                        )
                        .map_err(|f| f.for_member($cartesian::FailureKind::parse));
                        Ok(accepted_goal.decide(
                            admitted,
                            $cartesian::GoalDecision::accept,
                            $cartesian::GoalDecision::refuse,
                        ))
                    })
                    .await?;
                let Some(ctx) = accepted else { return Ok(()) };
                let started = $crate::actions::arm::start_move_arm(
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

        /// Expose `check_arm_move`: validate its fields as `move_arm` does,
        /// give an error reply where `move_arm` refuses (a value it does not
        /// take, no fresh follower state, a streaming leader, the arm busy
        /// with a move or, on a robot with a lift, held by a goal of
        /// lift_motion), then ask the coordinator, which asks the arm's
        /// planner for a plan from the held setpoint and moves nothing. The
        /// answer is whether a plan exists: the time the move would take, or
        /// the words of the `move_arm` failure. A coordinator that does not
        /// answer gives `attempt_failed`. Serves until `token` cancels.
        pub async fn run_check_arm_move(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            token: ::peppylib::runtime::CancellationToken,
            placer: ::std::sync::Arc<$crate::__private::control_core::robot_tree::Placer>,
            requests: $crate::__private::tokio::sync::mpsc::Sender<
                $crate::coordinator::CoordinatorRequest,
            >,
            readiness: $crate::__private::robot_description::PerArm<
                $crate::liveness::SharedReadiness,
                { $crate::robot::ARMS },
            >,
            activity: $crate::streams::Activity,
        ) {
            $crate::__private::control_core::serving::serve(
                "check_arm_move",
                token.cancelled(),
                || {
                    $check::handle_requests(&runner, |req| {
                        let d = &req.data;
                        let target = $crate::actions::arm::TargetFields {
                            frame: placer.frame_of(d.target.frame.as_deref()),
                            timestamp: d.target.timestamp,
                            position: d.target.position,
                            orientation: d.target.orientation,
                        };
                        $crate::actions::arm::check_arm_move(
                            &placer,
                            &requests,
                            &readiness,
                            &activity,
                            &d.arm_name,
                            target,
                            d.duration_s,
                        )
                        .map(|checked| {
                            let (reachable, reason, duration_s) = checked.answer();
                            $check::Response::new(reachable, reason, duration_s)
                        })
                        .map_err(|f| {
                            let (kind, message) = f.for_member($check::FailureKind::parse);
                            $check::Failure::new(kind, message)
                        })
                    })
                },
            )
            .await;
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use control_core::geometry::GeometryError;
    use robot_description::states;
    use srs_model::TARGET_SLACK;

    use crate::robot::arm_name;
    use crate::test_support::{LEFT, RIGHT, V2, postures};

    use hegel::TestCase;
    use hegel::generators as gs;

    // Per-joint tolerances are accepted exactly when every entry is a
    // positive finite value, kept in order; a refusal names the first entry
    // that is not, as the goal's other tolerances are named.
    #[hegel::test]
    fn joint_tolerances_need_a_positive_value_per_joint(tc: TestCase) {
        let values: JointVec = tc.draw(gs::arrays(gs::floats()));
        let first_refused = values.iter().find(|v| !(v.is_finite() && **v > 0.0));
        match joint_tolerances_from_wire(values) {
            Ok(parsed) => {
                assert!(first_refused.is_none(), "{values:?} was accepted");
                assert_eq!(parsed, values);
            }
            Err(refusal) => {
                let first = first_refused.unwrap_or_else(|| panic!("{values:?} was refused"));
                assert_eq!(
                    refusal,
                    format!(
                        "each settle_tolerances_rad entry must be a positive finite number, got \
                         {first}"
                    )
                );
            }
        }
    }

    /// An elbow measured a hair under its lower limit, as a world saved with
    /// the arm straight can hold it, is taken at its limit; one farther under
    /// it is refused with the joint, its position and its limits.
    #[test]
    fn a_joint_target_a_hair_outside_its_limits_is_taken_at_the_limit_and_one_farther_out_refused()
    {
        let limits = PerArm::from_fn(|arm| crate::test_support::bundled_arm(V2, arm).limits());
        let elbow = limits[LEFT][3];
        let mut goal = JointMoveFields {
            arm_name: arm_name(LEFT),
            joint_positions: postures(V2, states::HOME)[LEFT],
            duration_s: 1.0,
            settle_tolerances_rad: [0.01; ARM_DOF],
            settle_timeout_s: 1.0,
            contact_gap_m: 0.0,
        };
        let farther_out = elbow.lo - 1.1 * TARGET_SLACK;
        goal.joint_positions[3] = farther_out;
        assert_eq!(
            joint_move_request(&goal, &limits).err(),
            Some(format!(
                "the target puts joint 4 at {farther_out} rad, outside its limits [{}, {}]",
                elbow.lo, elbow.hi
            ))
        );
        for position in [
            elbow.lo - TARGET_SLACK / 2.0,
            elbow.lo,
            elbow.lo - 0.9 * TARGET_SLACK,
        ] {
            goal.joint_positions[3] = position;
            let taken = joint_move_request(&goal, &limits).unwrap().target;
            assert_eq!(taken[3], elbow.lo, "{position}");
        }
        let inside = (elbow.lo + elbow.hi) / 2.0;
        goal.joint_positions[3] = inside;
        assert_eq!(
            joint_move_request(&goal, &limits).unwrap().target[3],
            inside
        );
    }

    /// A target in the robot frame at the latest time, as a caller gives one.
    fn target(position: [f64; 3], orientation: Option<[f64; 4]>) -> TargetFields<'static> {
        TargetFields {
            frame: "base_link",
            timestamp: None,
            position,
            orientation,
        }
    }

    // A target is parsed before the tree places it: a unit quaternion,
    // normalized, or none; one whose squared norm lies 0.01 or more from 1, or
    // with no frame, is refused with `rejected`, the message naming the target
    // and what to send.
    #[test]
    fn a_target_no_contract_takes_is_refused_before_it_is_placed() {
        let fields = arm_move_fields("left_arm", target([0.3, 0.1, 0.2], None), 1.0)
            .expect("a position alone");
        assert_eq!(fields.target.value().orientation(), None);
        let typed = arm_move_fields(
            "left_arm",
            target([0.3, 0.1, 0.2], Some([0.0, 0.0, 0.0, 1.004])),
            1.0,
        )
        .expect("a quaternion within tf2's tolerance");
        let [_, _, _, w] = typed.target.value().orientation().expect("one").to_xyzw();
        assert!((w - 1.0).abs() < 1e-15, "normalized: {w}");
        let off_unit = arm_move_fields(
            "left_arm",
            target([0.3, 0.1, 0.2], Some([0.0, 0.0, 0.0, 1.02])),
            1.0,
        )
        .err()
        .expect("a target no contract takes");
        assert_eq!(off_unit.kind, FailureKind::Rejected);
        assert!(
            off_unit
                .message
                .starts_with("the target: the orientation [0, 0, 0, 1.02] has a squared norm"),
            "{}",
            off_unit.message
        );
        let nowhere = TargetFields {
            frame: "",
            ..target([0.3, 0.1, 0.2], None)
        };
        let refused = arm_move_fields("left_arm", nowhere, 1.0)
            .err()
            .expect("a target with no frame");
        assert_eq!(
            refused,
            Failure::new(
                FailureKind::Rejected,
                format!("the target: {}", GeometryError::NoFrame)
            )
        );
    }

    #[test]
    fn a_settle_tolerance_names_the_axis_it_refuses() {
        assert_eq!(
            settle_tolerance_from_wire(0.0, 0.1).unwrap_err(),
            "settle_position_tolerance_m must be a positive finite number, got 0"
        );
        assert_eq!(
            settle_tolerance_from_wire(0.01, -1.0).unwrap_err(),
            "settle_orientation_tolerance_rad must be a positive finite number, got -1"
        );
        assert_eq!(
            settle_tolerance_from_wire(0.005, 0.087),
            Ok(PoseTolerance {
                position_m: 0.005,
                orientation_rad: 0.087,
            })
        );
    }

    /// The refusal of an admission that refuses.
    fn refusal<T, E>(admitted: std::result::Result<T, E>) -> E {
        match admitted {
            Ok(_) => panic!("the admission refuses the goal"),
            Err(refused) => refused,
        }
    }

    /// Both arms ready to move: fresh, no leader streaming, their move slots
    /// free.
    struct Admission {
        readiness: PerArm<SharedReadiness, ARMS>,
        activity: Activity,
        move_slots: PerArm<MoveSlot, ARMS>,
    }

    impl Admission {
        fn ready() -> Self {
            Self {
                readiness: PerArm::from_fn(|_| {
                    crate::test_support::shared(crate::liveness::Readiness::Fresh)
                }),
                activity: PerArm::from_fn(|_| crate::streams::LeaderActivity::default()),
                move_slots: PerArm::from_fn(|_| MoveSlot::default()),
            }
        }
    }

    fn limits() -> PerArm<[Limit; ARM_DOF], ARMS> {
        PerArm::from_fn(|arm| crate::test_support::bundled_arm(V2, arm).limits())
    }

    fn joint_move(arm_name: &str, joint_positions: JointVec) -> JointMoveFields<'_> {
        JointMoveFields {
            arm_name,
            joint_positions,
            duration_s: 1.0,
            settle_tolerances_rad: [0.03; ARM_DOF],
            settle_timeout_s: 0.5,
            contact_gap_m: 0.0,
        }
    }

    // A joint move is refused with `rejected` for a value it does not take,
    // as its arm's readiness refuses it on a stale arm, and as a busy arm
    // when the move slot is taken; an admitted move claims its arm's slot.
    #[test]
    fn a_joint_move_is_admitted_on_a_free_arm_and_refused_otherwise() {
        let admission = Admission::ready();
        let limits = limits();
        let admit = |fields: &JointMoveFields<'_>, admission: &Admission| {
            admit_joint_move(
                fields,
                &limits,
                &admission.readiness,
                &admission.activity,
                &admission.move_slots,
            )
        };
        let refused = refusal(admit(
            &joint_move(arm_name(LEFT), [f64::NAN; ARM_DOF]),
            &admission,
        ));
        assert_eq!(
            refused,
            Failure::new(FailureKind::Rejected, "non-finite joint target")
        );
        admission.readiness[LEFT].set(crate::liveness::Readiness::Stale);
        let stale = refusal(admit(
            &joint_move(arm_name(LEFT), [0.1; ARM_DOF]),
            &admission,
        ));
        assert_eq!(
            Err(stale),
            check_limb_free(crate::liveness::Readiness::Stale, false, &ARM_WORDS)
        );
        let (request, _claim) =
            admit(&joint_move(arm_name(RIGHT), [0.1; ARM_DOF]), &admission).expect("a free arm");
        assert_eq!(request.arm, RIGHT);
        assert!(admission.move_slots[RIGHT].is_claimed());
        let busy = refusal(admit(
            &joint_move(arm_name(RIGHT), [0.1; ARM_DOF]),
            &admission,
        ));
        assert_eq!(busy.kind, FailureKind::PreconditionFailed);
    }

    // A move whose coordinator is gone breaks its handler's loop; one the
    // coordinator takes continues it.
    #[tokio::test]
    async fn a_start_breaks_the_handlers_loop_once_the_coordinator_is_gone() {
        let admission = Admission::ready();
        let limits = limits();
        let admitted = || {
            admit_joint_move(
                &joint_move(arm_name(LEFT), [0.1; ARM_DOF]),
                &limits,
                &admission.readiness,
                &admission.activity,
                &admission.move_slots,
            )
            .expect("a free arm")
        };
        let context = |slot: &MoveSlot| {
            let (witness, _) = crate::test_support::Witness::of(slot, None);
            Box::new(witness)
        };
        let (open, mut goals) = mpsc::channel(1);
        let goal_txs = PerArm::from_fn(|_| open.clone());
        let started = start_joint_move(&goal_txs, admitted(), context(&admission.move_slots[LEFT]));
        assert_eq!(started.await, ControlFlow::Continue(()));
        assert!(matches!(goals.recv().await, Some(Goal::Joint { .. })));
        drop(goals);
        let started = start_joint_move(&goal_txs, admitted(), context(&admission.move_slots[LEFT]));
        assert_eq!(started.await, ControlFlow::Break(()));
    }

    // A plan check of a free arm is the coordinator's answer; a coordinator
    // that is gone gives `attempt_failed`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_plan_check_answers_what_the_coordinator_answers() {
        let admission = Admission::ready();
        let placer = crate::test_support::placer_waiting(Duration::ZERO);
        let target = || TargetFields {
            frame: "base_link",
            timestamp: None,
            position: [0.3, 0.2, 0.4],
            orientation: None,
        };
        let (requests, mut asked) = mpsc::channel(1);
        tokio::spawn(async move {
            if let Some(CoordinatorRequest::CheckArmMove { reply, .. }) = asked.recv().await {
                let _ = reply.send(Ok(PlanCheck::Reachable(Duration::from_secs(2))));
            }
        });
        let check = |requests: &mpsc::Sender<CoordinatorRequest>| {
            check_arm_move(
                &placer,
                requests,
                &admission.readiness,
                &admission.activity,
                arm_name(LEFT),
                target(),
                1.0,
            )
        };
        let answered = tokio::task::block_in_place(|| check(&requests));
        assert_eq!(answered, Ok(PlanCheck::Reachable(Duration::from_secs(2))));
        let (gone, _) = mpsc::channel(1);
        let failed = tokio::task::block_in_place(|| check(&gone)).expect_err("no coordinator");
        assert!(matches!(
            failed,
            TargetFailure::Failed(Failure {
                kind: FailureKind::AttemptFailed,
                ..
            })
        ));
    }
}
