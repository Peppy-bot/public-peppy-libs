//! Admission and placement for joint and Cartesian moves, and Cartesian plan checks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use control_core::asking::ask_loop;
use control_core::geometry::{PoseTarget, Stamped};
use control_core::halt::HaltState;
use control_core::move_seconds::MoveSeconds;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{Placer, Unplaced};
use control_core::sync::wait_for;
use robot_description::{ArmId, PerArm};
use srs_model::{ARM_DOF, JointVec, Limit, take_targets};
use tokio::sync::{mpsc, oneshot};
use tracing::error;

use crate::actions::{
    ARM_WORDS, Admission, Admitted, COORDINATOR, COORDINATOR_REPLY_TIMEOUT, check_fleet_hold,
    check_limb_free, contact_gap_from_wire,
};
use crate::coordinator::CoordinatorRequest;
use crate::failure::{Failure, FailureKind, PathFailure, TargetFailure};
use crate::goal_queue::{ArmResult, FinalPose, Reply};
use crate::placement::{NODE_STOPS, place_until};
use crate::planner::{ArmMoveRequest, Goal, JointReply, PlanCheck};
use crate::robot::{ARMS, arm_in};
use crate::settle::{ContactGap, PoseTolerance, Settle};
use crate::streams::Leaders;

/// Parse the wire pair of the `settle_position_tolerance_m` and
/// `settle_orientation_tolerance_rad` fields, each a positive finite number, or the
/// refusal naming the field.
fn settle_tolerance_from_wire(
    position_m: f64,
    orientation_rad: f64,
) -> Result<PoseTolerance, String> {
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
pub(super) fn joint_tolerances_from_wire(tolerances: JointVec) -> Result<JointVec, String> {
    tolerances.iter().try_for_each(|&tolerance| {
        PositiveFinite::parse_field("each settle_tolerances_rad entry", tolerance).map(|_| ())
    })?;
    Ok(tolerances)
}

/// The target of a `move_arm` goal or a `check_arm_move` request, field for
/// field: each member generates a type of its own.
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
struct ArmMoveFields {
    arm: ArmId,
    target: Stamped<PoseTarget>,
    duration: Duration,
}

/// Parse the fields `move_arm` and `check_arm_move` share, or the refusal
/// both give with `rejected` for a value the backbone does not take.
fn arm_move_fields(
    arm_name: &str,
    target: TargetFields<'_>,
    duration_s: f64,
) -> Result<ArmMoveFields, Failure> {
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
/// by `placer`, or the failure of the lookup, which `stopped` ends
/// ([`place_until`]).
fn placed_request(
    stopped: impl Future<Output = ()>,
    placer: &Placer,
    fields: ArmMoveFields,
) -> Result<ArmMoveRequest, TargetFailure> {
    let target = place_until(stopped, placer, &fields.target)
        .ok_or_else(|| Failure::new(FailureKind::AttemptFailed, NODE_STOPS))?
        .map_err(|e| Unplaced::of("the target", &e))?
        .value;
    Ok(ArmMoveRequest {
        arm: fields.arm,
        position: target.position().into(),
        orientation: target.orientation().map(Into::into),
        duration: fields.duration,
    })
}

/// A `move_arm` goal parsed off the wire: the move to plan, its target
/// placed in the robot frame, the settle it asks for, and its contact gap.
pub struct MoveArmGoal {
    request: ArmMoveRequest,
    settle: Settle<PoseTolerance>,
    contact: ContactGap,
}

/// Fields of a Cartesian move in the frame the caller names.
pub struct CartesianFields<'a> {
    pub plan: PlanFields<'a>,
    pub settle_position_tolerance_m: f64,
    pub settle_orientation_tolerance_rad: f64,
    pub settle_timeout_s: f64,
    pub contact_gap_m: Option<f64>,
}

/// Check the fields and place the target before confirming the fleet hold
/// and claiming the arm.
pub fn admit_cartesian(
    d: CartesianFields<'_>,
    stopped: impl Future<Output = ()>,
    placer: &Placer,
    hold: impl FnOnce() -> HaltState,
    limbs: Admission<'_>,
) -> Result<Admitted<MoveArmGoal>, TargetFailure> {
    let fields = arm_move_fields(d.plan.arm_name, d.plan.target, d.plan.duration_s)?;
    let tolerance = settle_tolerance_from_wire(
        d.settle_position_tolerance_m,
        d.settle_orientation_tolerance_rad,
    )
    .map_err(rejected)?;
    let timeout = MoveSeconds::from_wire("settle_timeout_s", d.settle_timeout_s)
        .map_err(rejected)?
        .duration();
    let contact = contact_gap_from_wire(d.contact_gap_m).map_err(rejected)?;
    let request = placed_request(stopped, placer, fields)?;
    Ok(Admitted {
        move_slot: limbs.claim(request.arm, hold(), &ARM_WORDS)?,
        request: MoveArmGoal {
            request,
            settle: Settle { tolerance, timeout },
            contact,
        },
    })
}

/// A `move_arm_joints` goal parsed off the wire: a finite target inside the
/// arm's joint limits ([`take_targets`]), the duration, the settle it asks
/// for, and its contact gap.
pub struct JointMoveRequest {
    arm: ArmId,
    target: JointVec,
    duration: Duration,
    settle: Settle<JointVec>,
    contact: ContactGap,
}

/// A joint move in the arm's joint order.
pub struct JointFields<'a> {
    pub arm_name: &'a str,
    pub joint_positions: JointVec,
    pub duration_s: f64,
    pub settle_tolerances_rad: JointVec,
    pub settle_timeout_s: f64,
    pub contact_gap_m: Option<f64>,
}

fn joint_move_request(
    d: &JointFields<'_>,
    limits: &PerArm<[Limit; ARM_DOF], ARMS>,
) -> Result<JointMoveRequest, String> {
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

pub fn admit_joints(
    d: JointFields<'_>,
    limits: &PerArm<[Limit; ARM_DOF], ARMS>,
    hold: impl FnOnce() -> HaltState,
    limbs: Admission<'_>,
) -> Result<Admitted<JointMoveRequest>, Failure> {
    let request = joint_move_request(&d, limits).map_err(rejected)?;
    Ok(Admitted {
        move_slot: limbs.claim(request.arm, hold(), &ARM_WORDS)?,
        request,
    })
}

impl Admitted<JointMoveRequest> {
    pub fn into_goal(self, ctx: impl Reply<ArmResult<JointVec>> + 'static) -> (ArmId, Goal) {
        let request = self.request;
        (
            request.arm,
            Goal::Joint {
                target: request.target,
                duration: request.duration,
                reply: JointReply::MoveArmJoints {
                    ctx: Box::new(ctx),
                    settle: request.settle,
                    contact: request.contact,
                },
                move_slot: self.move_slot,
            },
        )
    }
}

impl Admitted<MoveArmGoal> {
    pub fn into_goal(
        self,
        ctx: impl Reply<ArmResult<FinalPose>, PathFailure> + 'static,
    ) -> (ArmId, Goal) {
        let MoveArmGoal {
            request,
            settle,
            contact,
        } = self.request;
        (
            request.arm,
            Goal::Cartesian {
                request,
                settle,
                contact,
                ctx: Box::new(ctx),
                move_slot: self.move_slot,
            },
        )
    }
}

/// The target and duration shared by a plan check and a Cartesian move.
pub struct PlanFields<'a> {
    pub arm_name: &'a str,
    pub target: TargetFields<'a>,
    pub duration_s: f64,
}

/// Ask the coordinator for a plan after the same placement and readiness
/// checks a Cartesian move uses. A check leaves the move slot free.
pub fn check_plan(
    d: PlanFields<'_>,
    stopped: impl Future<Output = ()>,
    hold: impl FnOnce() -> HaltState,
    placer: &Placer,
    requests: &mpsc::Sender<CoordinatorRequest>,
    fresh: &PerArm<Arc<AtomicBool>, ARMS>,
    leaders: &Leaders,
) -> Result<PlanCheck, TargetFailure> {
    let fields = arm_move_fields(d.arm_name, d.target, d.duration_s)?;
    let request = placed_request(stopped, placer, fields)?;
    let arm = request.arm;
    check_fleet_hold(&hold())?;
    check_limb_free(
        fresh[arm].load(Ordering::Acquire),
        leaders.activity[arm].streaming(leaders.clock.monotonic()),
        &ARM_WORDS,
    )?;
    let (reply, answer) = oneshot::channel();
    wait_for(ask_loop(
        COORDINATOR,
        requests,
        CoordinatorRequest::CheckArmMove { request, reply },
        answer,
        COORDINATOR_REPLY_TIMEOUT,
    ))
    .map_err(|reason| {
        error!("check_arm_move: {reason}");
        Failure::new(FailureKind::AttemptFailed, reason)
    })?
    .map_err(TargetFailure::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use control_core::geometry::GeometryError;
    use robot_description::states;
    use srs_model::TARGET_SLACK;

    use crate::robot::LIMBS;
    use crate::test_support::{LEFT, V2, postures};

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
        let mut goal = JointFields {
            arm_name: LIMBS.arm_name(LEFT),
            joint_positions: postures(V2, states::HOME)[LEFT],
            duration_s: 1.0,
            settle_tolerances_rad: [0.01; ARM_DOF],
            settle_timeout_s: 1.0,
            contact_gap_m: None,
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
}
