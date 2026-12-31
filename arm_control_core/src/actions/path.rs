//! Joint paths claim their arms together. The coordinator starts the path on
//! every participating arm at once, and each arm reports its share. The
//! result lists the arms in the caller's order.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use control_core::halt::HaltState;
use control_core::move_seconds::MoveSeconds;
use control_core::move_slot::{MoveSlot, SlotRelease};
use robot_description::{ArmId, PerArm};
use srs_model::ARM_DOF;
use srs_model::{JointVec, Limit, take_targets};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::actions::arm::joint_tolerances_from_wire;
use crate::actions::{
    ARM_WORDS, Admission, check_fleet_hold, check_limb_free, claim_slots, collect_ends,
    contact_gap_from_wire, relaying_cancel,
};
use crate::arm_order::ArmOrder;
use crate::coordinator::{CoordinatorRequest, PathStart};
use crate::failure::{Failure, FailureKind, PathFailure};
use crate::goal_queue::Cancellable;
use crate::planner::{
    JointPath, Outcome, PathGoal, PathOrder, ShareReply, ShareReport, cancelled_reason,
};
use crate::robot::{ARMS, LIMBS};
use crate::settle::{ContactGap, Settle};
use crate::streams::LeaderActivity;

/// A joint path in caller order. A node can project positions directly
/// from its generated waypoints with a slice iterator.
pub struct PathFields<'a, W> {
    pub arms: Vec<PathArm<'a, W>>,
    pub duration_s: f64,
    pub settle_timeout_s: f64,
    pub contact_gap_m: Option<f64>,
}

pub struct PathArm<'a, W> {
    pub arm_name: &'a str,
    pub waypoints: W,
    pub expected_start_joint_positions: Option<&'a [f64]>,
    pub settle_tolerances_rad: JointVec,
}

/// An `execute_joint_path` goal parsed off the wire: the path, the expected
/// start of each arm and the settle each arm's share ends by, these two in
/// the order of the path's arms, and the goal's contact gap.
struct ExecuteJointPathGoal {
    path: JointPath,
    expected_starts: Vec<Option<JointVec>>,
    settle: Settle<Vec<f64>>,
    contact: ContactGap,
}

/// An `execute_joint_path` goal as the path of its arms, in the order of
/// its `arms`: each named once, every arm through as many waypoints, each
/// waypoint finite and inside its arm's joint limits, each expected start
/// absent or a finite position of each joint, each settle tolerance
/// positive; the duration, and the settle timeout.
fn execute_joint_path_goal<W>(
    mut d: PathFields<'_, W>,
    limits: &PerArm<[Limit; ARM_DOF], ARMS>,
) -> Result<ExecuteJointPathGoal, String>
where
    W: ExactSizeIterator<Item = JointVec>,
{
    let names: Vec<&str> = d.arms.iter().map(|arm| arm.arm_name).collect();
    let order = ArmOrder::parse(&names)?;
    let counts: Vec<_> = d.arms.iter().map(|arm| arm.waypoints.len()).collect();
    let count = order.waypoint_count(&counts)?;
    let taken = order
        .ids()
        .iter()
        .copied()
        .zip(&mut d.arms)
        .map(|(arm, item)| {
            item.waypoints
                .by_ref()
                .enumerate()
                .map(|(k, waypoint)| waypoint_within_limits(arm, k, &waypoint, &limits[arm]))
                .collect::<Result<Vec<JointVec>, String>>()
        })
        .collect::<Result<Vec<_>, String>>()?;
    let waypoints = (0..count)
        .map(|k| taken.iter().flat_map(|arm| arm[k]).collect())
        .collect();
    let arms = order.ids().iter().copied().zip(&d.arms);
    let expected_starts = arms
        .clone()
        .map(|(arm, item)| expected_start(arm, item.expected_start_joint_positions))
        .collect::<Result<Vec<Option<JointVec>>, String>>()?;
    let tolerance = arms
        .map(|(arm, item)| {
            joint_tolerances_from_wire(item.settle_tolerances_rad)
                .map_err(|reason| format!("{}: {reason}", LIMBS.arm_name(arm)))
        })
        .collect::<Result<Vec<JointVec>, String>>()?
        .concat();
    Ok(ExecuteJointPathGoal {
        path: JointPath {
            arms: order,
            waypoints,
            duration: MoveSeconds::from_wire("duration_s", d.duration_s)?.duration(),
        },
        expected_starts,
        settle: Settle {
            tolerance,
            timeout: MoveSeconds::from_wire("settle_timeout_s", d.settle_timeout_s)?.duration(),
        },
        contact: contact_gap_from_wire(d.contact_gap_m)?,
    })
}

/// `q`, waypoint `k` (from 0) of the arm `arm`, inside `limits`
/// ([`take_targets`]), or its refusal where it is not finite or puts a
/// joint outside `limits`, naming the waypoint and the joint.
fn waypoint_within_limits(
    arm: ArmId,
    k: usize,
    q: &JointVec,
    limits: &[Limit; ARM_DOF],
) -> Result<JointVec, String> {
    let waypoint = format!("waypoint {} of {}", k + 1, LIMBS.arm_name(arm));
    if !q.iter().all(|v| v.is_finite()) {
        return Err(format!("{waypoint} holds a non-finite value"));
    }
    take_targets(limits, q).map_err(|outside| format!("{waypoint} puts {outside}"))
}

/// The expected start of the arm `arm` off the wire: none when `joints` is
/// absent, else a finite position of each joint, or the refusal naming the
/// arm, the empty placeholder among them.
fn expected_start(arm: ArmId, joints: Option<&[f64]>) -> Result<Option<JointVec>, String> {
    let Some(joints) = joints else {
        return Ok(None);
    };
    let field = format!("expected_start_joint_positions of {}", LIMBS.arm_name(arm));
    let start: JointVec = joints.try_into().map_err(|_| {
        format!(
            "{field} holds {} values, where the arm has {ARM_DOF} joints: give one per joint, or \
             leave it out for no start check",
            joints.len()
        )
    })?;
    if !start.iter().all(|v| v.is_finite()) {
        return Err(format!("{field} holds a non-finite value"));
    }
    Ok(Some(start))
}

/// Admit a goal on the arms `arms` names at `now`: let through by the fleet
/// hold, `hold` its state ([`check_fleet_hold`]), then each arm free in the
/// goal's order ([`check_limb_free`]), then each claimed ([`claim_slots`]),
/// giving the release of each claim in the goal's order, or refused with
/// `precondition_failed` for the first busy arm. On a goal of both arms a
/// refusal of an arm names the arm ([`PathOrder::failure_of`]).
fn admit_arms(
    arms: &ArmOrder,
    hold: &HaltState,
    fresh: &PerArm<Arc<AtomicBool>, ARMS>,
    activity: &PerArm<LeaderActivity, ARMS>,
    move_slots: &PerArm<MoveSlot, ARMS>,
    now: Instant,
) -> Result<Vec<SlotRelease>, Failure> {
    check_fleet_hold(hold)?;
    for &arm in arms.ids() {
        check_limb_free(
            fresh[arm].load(Ordering::Acquire),
            activity[arm].streaming(now),
            &ARM_WORDS,
        )
        .map_err(|refusal| arms.failure_of(arm, refusal))?;
    }
    claim_slots(arms.ids(), move_slots).map_err(|busy| {
        let refusal = Failure::new(FailureKind::PreconditionFailed, ARM_WORDS.busy);
        arms.failure_of(busy, refusal)
    })
}

/// How an execute_joint_path goal ends: completed or cancelled for a reason,
/// with the share report of each arm in the order of the goal's arms, or
/// failed.
#[derive(Debug, PartialEq)]
enum PathEnd {
    Completed(Vec<ShareReport>),
    Cancelled(String, Vec<ShareReport>),
    Failed(PathFailure),
}

/// Judge the end of a goal of the arms `arms` names from the share reports
/// in the order they came back, and `cancel`, the reason of the goal's own
/// cancel. A goal whose every arm reported ends cancelled for its own cancel
/// whatever the shares say, then cancelled for the stop's reason when the
/// stop ended a share; otherwise it completes when every share completed or
/// ended on a contact, and fails with the failure that came back first. A share that fails
/// reports before the shares its failure ends, so that failure is the one
/// that ended the path. A goal one of whose arms never reported fails as a
/// planner that dropped the move. A goal that completes or ends cancelled
/// gives the reports in the order of `arms`.
fn summarize(arms: &ArmOrder, reports: Vec<ShareReport>, cancel: Option<String>) -> PathEnd {
    if reports.len() < arms.ids().len() {
        return PathEnd::Failed(
            Failure::new(FailureKind::AttemptFailed, "a planner dropped the move").into(),
        );
    }
    let failure = reports.iter().find_map(|report| match &report.outcome {
        Outcome::Failed(failure) => Some(failure.clone()),
        _ => None,
    });
    let mut reports = reports;
    reports.sort_by_key(|report| arms.ids().iter().position(|&arm| arm == report.arm));
    let stop = reports.iter().find_map(|report| match &report.outcome {
        Outcome::Cancelled(reason) => Some(reason.clone()),
        _ => None,
    });
    if let Some(reason) = cancel.or(stop) {
        return PathEnd::Cancelled(reason, reports);
    }
    match failure {
        Some(failure) => PathEnd::Failed(failure),
        None => PathEnd::Completed(reports),
    }
}

/// Each arm reports in the order the caller named the arms.
pub struct PathArmResult {
    pub arm_name: String,
    pub final_joint_positions: JointVec,
    pub ended_on_contact: bool,
}

pub struct PathResult {
    pub cancelled: Option<String>,
    pub arms: Vec<PathArmResult>,
    pub action_time: f64,
}

/// The result of a goal that completes or ends cancelled with `reports`: each
/// arm's joints in their order with whether its own contact ended the move,
/// and the time since the path started.
fn path_result(reports: &[ShareReport]) -> (Vec<PathArmResult>, f64) {
    let arms = reports
        .iter()
        .map(|report| PathArmResult {
            arm_name: LIMBS.arm_name(report.arm).to_string(),
            final_joint_positions: report.joints,
            ended_on_contact: report.outcome.ended_on_contact(),
        })
        .collect();
    let action_time = reports
        .iter()
        .map(|report| report.elapsed_s)
        .fold(0.0, f64::max);
    (arms, action_time)
}

/// The result of a goal that ends cancelled with `reports`: as
/// [`path_result`] gives it, and with no arm on contact, as limb_motion has a
/// cancelled move say.
fn cancelled_path_result(reports: &[ShareReport]) -> (Vec<PathArmResult>, f64) {
    let (arms, action_time) = path_result(reports);
    let arms = arms
        .into_iter()
        .map(|arm| PathArmResult {
            ended_on_contact: false,
            ..arm
        })
        .collect();
    (arms, action_time)
}

/// The reason a cancelled goal ends with: `reason`, with the note that the
/// result comes from the joints commanded last when an arm of `reports` had
/// no fresh measurement ([`cancelled_reason`]).
fn path_cancel_reason(reason: String, reports: &[ShareReport]) -> String {
    let unmeasured = reports.iter().find(|report| report.measured.is_err());
    match unmeasured {
        Some(report) => cancelled_reason(reason, &report.measured),
        None => reason,
    }
}

/// Hand `goal`, with `move_slots`, the releases of the claims its admission
/// made on its arms in the order of its arms, to the coordinator, waiting for
/// it however long the coordinator takes, and give how the goal ends: the
/// coordinator's failure when it does not start the path, else as
/// [`summarize`] judges the share reports and the cancel of `ctx`, the goal.
async fn run_path(
    requests: &mpsc::Sender<CoordinatorRequest>,
    goal: ExecuteJointPathGoal,
    move_slots: Vec<SlotRelease>,
    ctx: &impl Cancellable,
) -> PathEnd {
    let ExecuteJointPathGoal {
        path,
        expected_starts,
        settle,
        contact,
    } = goal;
    let arms = path.arms.clone();
    let shares = arms.ids().len();
    let cancelled = CancellationToken::new();
    let (done_tx, mut done_rx) = mpsc::channel(shares);
    let goal = PathGoal {
        move_slots,
        path,
        expected_starts,
        settle,
        contact,
        reply: ShareReply {
            done_tx,
            cancelled: cancelled.clone(),
            failed: Arc::new(AtomicBool::new(false)),
        },
    };
    let (started, answer) = oneshot::channel();
    let gone = || Failure::new(FailureKind::AttemptFailed, "the coordinator is not running");
    if requests
        .send(CoordinatorRequest::StartPath(PathStart { goal, started }))
        .await
        .is_err()
    {
        return PathEnd::Failed(gone().into());
    }
    let ends = async {
        answer.await.unwrap_or_else(|_| Err(gone()))?;
        Ok(collect_ends(shares, &mut done_rx).await)
    };
    match relaying_cancel(ctx, &cancelled, ends).await {
        Ok(reports) => summarize(&arms, reports, ctx.cancel_reason()),
        Err(failure) => PathEnd::Failed(Failure::into(failure)),
    }
}

/// A path and the claims of all of its arms, in the same order.
pub struct AdmittedPath {
    goal: ExecuteJointPathGoal,
    claims: Vec<SlotRelease>,
}

pub fn admit_path<W>(
    fields: PathFields<'_, W>,
    limits: &PerArm<[Limit; ARM_DOF], ARMS>,
    hold: impl FnOnce() -> HaltState,
    limbs: Admission<'_>,
) -> Result<AdmittedPath, Failure>
where
    W: ExactSizeIterator<Item = JointVec>,
{
    let goal = execute_joint_path_goal(fields, limits)
        .map_err(|reason| Failure::new(FailureKind::Rejected, reason))?;
    let claims = admit_arms(
        &goal.path.arms,
        &hold(),
        limbs.fresh,
        &limbs.leaders.activity,
        limbs.move_slots,
        limbs.leaders.clock.monotonic(),
    )?;
    Ok(AdmittedPath { goal, claims })
}

impl AdmittedPath {
    pub async fn run(
        self,
        requests: &mpsc::Sender<CoordinatorRequest>,
        ctx: &impl Cancellable,
    ) -> Result<PathResult, PathFailure> {
        let (cancelled, (arms, action_time)) =
            match run_path(requests, self.goal, self.claims, ctx).await {
                PathEnd::Failed(failure) => return Err(failure),
                PathEnd::Completed(reports) => (None, path_result(&reports)),
                PathEnd::Cancelled(reason, reports) => (
                    Some(path_cancel_reason(reason, &reports)),
                    cancelled_path_result(&reports),
                ),
            };
        Ok(PathResult {
            cancelled,
            arms,
            action_time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{LEFT, RIGHT, active_turn};
    use std::vec::IntoIter;

    use control_core::positive_finite::PositiveFinite;

    use crate::failure::stale_failure;
    use crate::planner::OTHER_SHARE_FAILED;
    use srs_model::TARGET_SLACK;

    use crate::robot::arm_in;
    use crate::test_support::{V1, bundled_arm, contact_gap_refusal, standing_at};

    /// Both arms' joints, the left arm's `left` in every joint and the right
    /// arm's `right`. From 0.05 to 0.17 rad, every joint of [`V1`] lies within
    /// its limits on both arms.
    fn joints(left: f64, right: f64) -> PerArm<JointVec, ARMS> {
        PerArm::new([[left; ARM_DOF], [right; ARM_DOF]])
    }

    /// v1's joint limits of both arms.
    fn limits() -> PerArm<[Limit; ARM_DOF], ARMS> {
        PerArm::from_fn(|arm| bundled_arm(V1, arm).limits())
    }

    /// The goal of the arm `arm_name` through `waypoints`, expecting its
    /// start at `expected_start` when given, its settle tolerances 0.03 rad
    /// on every joint. An arm name of no arm takes the left arm's joints.
    fn arm<'a>(
        arm_name: &'a str,
        waypoints: &[PerArm<JointVec, ARMS>],
        expected_start: Option<&'a PerArm<JointVec, ARMS>>,
    ) -> PathArm<'a, IntoIter<JointVec>> {
        let arm = arm_in("arm_name", arm_name).unwrap_or(LEFT);
        PathArm {
            arm_name,
            waypoints: waypoints
                .iter()
                .map(|joints| joints[arm])
                .collect::<Vec<_>>()
                .into_iter(),
            expected_start_joint_positions: expected_start.map(|joints| joints[arm].as_slice()),
            settle_tolerances_rad: [0.03; ARM_DOF],
        }
    }

    /// A goal of the arms `arm_names` names, in that order, each through
    /// `waypoints` (see [`arm`]).
    fn goal<'a>(
        arm_names: &[&'a str],
        waypoints: &[PerArm<JointVec, ARMS>],
        expected_start: Option<&'a PerArm<JointVec, ARMS>>,
    ) -> PathFields<'a, IntoIter<JointVec>> {
        PathFields {
            arms: arm_names
                .iter()
                .map(|name| arm(name, waypoints, expected_start))
                .collect(),
            duration_s: 1.0,
            settle_timeout_s: 0.5,
            contact_gap_m: None,
        }
    }

    /// A path of the arms in the order the goal's arms name them: named right
    /// first, each waypoint, the expected starts and the settle give each arm
    /// its own part of the goal.
    #[test]
    fn each_arm_gives_its_part_of_the_path_in_the_order_of_the_goals_arms() {
        let waypoints = [joints(0.10, 0.12), joints(0.14, 0.16)];
        let start = joints(0.06, 0.08);
        for names in [["left_arm", "right_arm"], ["right_arm", "left_arm"]] {
            let request = goal(&names, &waypoints, Some(&start));
            let parsed =
                execute_joint_path_goal(request, &limits()).expect("a goal within the limits");
            let arms = &parsed.path.arms;
            let named = names.map(|name| arm_in("arm_name", name).expect("an arm"));
            assert_eq!(arms.ids(), named);
            for (parsed, sent) in parsed.path.waypoints.iter().zip(&waypoints) {
                let in_order: Vec<f64> = named.iter().flat_map(|&arm| sent[arm]).collect();
                assert_eq!(*parsed, in_order);
            }
            assert_eq!(parsed.expected_starts, named.map(|arm| Some(start[arm])));
            assert_eq!(parsed.settle.tolerance, vec![0.03; 2 * ARM_DOF]);
        }
    }

    /// A waypoint whose elbow lies a hair under its lower limit, as a
    /// measured pose of the straight arm can, runs at the limit; its other
    /// joints run as sent.
    #[test]
    fn a_waypoint_a_hair_outside_its_limits_runs_at_the_limit() {
        let elbow = limits()[LEFT][3];
        let mut waypoints = [joints(0.10, 0.12)];
        waypoints[0][LEFT][3] = elbow.lo - TARGET_SLACK / 2.0;
        let request = goal(&["left_arm"], &waypoints, None);
        let parsed = execute_joint_path_goal(request, &limits()).expect("a goal at the limits");
        let mut expected = [0.10; ARM_DOF];
        expected[3] = elbow.lo;
        assert_eq!(parsed.path.waypoints, [expected.to_vec()]);
    }

    /// A goal of one arm moves that arm alone, and an arm with no expected
    /// start is not checked while another arm gives one.
    #[test]
    fn a_goal_of_one_arm_moves_it_alone_and_an_absent_expected_start_checks_nothing() {
        let request = goal(&["right_arm"], &[joints(0.10, 0.12)], None);
        let parsed = execute_joint_path_goal(request, &limits()).expect("a goal of the right arm");
        assert_eq!(parsed.path.arms.ids(), [RIGHT]);
        assert_eq!(parsed.path.waypoints, [vec![0.12; ARM_DOF]]);
        assert_eq!(parsed.expected_starts, [None]);

        let mut both = goal(&["left_arm", "right_arm"], &[joints(0.10, 0.12)], None);
        let start = joints(0.0, 0.07);
        both.arms[1] = arm("right_arm", &[joints(0.10, 0.12)], Some(&start));
        let parsed = execute_joint_path_goal(both, &limits()).expect("a goal of both arms");
        assert_eq!(parsed.expected_starts, [None, Some([0.07; ARM_DOF])]);
    }

    /// Each value the goal does not take is refused, naming what to change:
    /// no arm, an arm of no robot, an arm named twice, no waypoint, arms
    /// through different numbers of waypoints, a non-finite value, a joint
    /// past its limit, an expected start of the wrong length, a tolerance
    /// that is not positive, and a time past the ceiling.
    #[test]
    fn a_goal_the_backbone_does_not_take_is_refused_naming_its_field() {
        let waypoints = [joints(0.10, 0.12), joints(0.14, 0.16)];
        let both = ["left_arm", "right_arm"];
        let refusal = |goal: PathFields<'_, IntoIter<JointVec>>| {
            execute_joint_path_goal(goal, &limits())
                .err()
                .expect("the goal is refused")
        };
        assert!(refusal(goal(&[], &waypoints, None)).starts_with("arms holds no arm"));
        assert_eq!(
            refusal(goal(&["left_arm", "left_arm"], &waypoints, None)),
            "arms names \"left_arm\" twice: name each arm once"
        );
        assert!(refusal(goal(&["left_arm", "head"], &waypoints, None)).contains("\"head\""));
        assert_eq!(
            refusal(goal(&both, &[], None)),
            "left_arm holds no waypoint: a joint path passes through one or more"
        );

        let mut uneven = goal(&both, &waypoints, None);
        assert!(uneven.arms[1].waypoints.next_back().is_some());
        assert_eq!(
            refusal(uneven),
            "right_arm holds 1 waypoints, where left_arm holds 2: every arm passes through as \
             many"
        );

        let mut not_finite = goal(&both, &waypoints, None);
        not_finite.arms[1].waypoints.as_mut_slice()[0][3] = f64::NAN;
        assert_eq!(
            refusal(not_finite),
            "waypoint 1 of right_arm holds a non-finite value"
        );
        // v1's right shoulder and both elbows stop above -1 rad.
        let past_right = [waypoints[0], joints(0.14, -1.0)];
        let refused = refusal(goal(&["right_arm", "left_arm"], &past_right, None));
        assert!(
            refused.starts_with("waypoint 2 of right_arm puts joint ")
                && refused.contains(" at -1 rad, outside its limits ["),
            "{refused}"
        );

        let mut short_start = goal(&both, &waypoints, None);
        short_start.arms[0].expected_start_joint_positions = Some(&[0.1; ARM_DOF - 1]);
        assert_eq!(
            refusal(short_start),
            "expected_start_joint_positions of left_arm holds 6 values, where the arm has 7 \
             joints: give one per joint, or leave it out for no start check"
        );
        let mut placeholder_start = goal(&both, &waypoints, None);
        placeholder_start.arms[1].expected_start_joint_positions = Some(&[]);
        assert_eq!(
            refusal(placeholder_start),
            "expected_start_joint_positions of right_arm holds 0 values, where the arm has 7 \
             joints: give one per joint, or leave it out for no start check"
        );
        let mut start_not_finite = goal(&both, &waypoints, None);
        start_not_finite.arms[1].expected_start_joint_positions = Some(&[f64::INFINITY; ARM_DOF]);
        assert_eq!(
            refusal(start_not_finite),
            "expected_start_joint_positions of right_arm holds a non-finite value"
        );

        let mut zero_tolerance = goal(&both, &waypoints, None);
        zero_tolerance.arms[1].settle_tolerances_rad[2] = 0.0;
        assert_eq!(
            refusal(zero_tolerance),
            "right_arm: each settle_tolerances_rad entry must be a positive finite number, got 0"
        );
        let mut slow = goal(&both, &waypoints, None);
        slow.duration_s = 61.0;
        assert!(refusal(slow).starts_with("duration_s must be"));
        let mut late = goal(&both, &waypoints, None);
        late.settle_timeout_s = -1.0;
        assert!(refusal(late).starts_with("settle_timeout_s must be"));
        for gap in [-0.005, 0.0] {
            let mut no_gap = goal(&both, &waypoints, None);
            no_gap.contact_gap_m = Some(gap);
            assert_eq!(refusal(no_gap), contact_gap_refusal(gap), "gap {gap}");
        }
    }

    /// The goal's contact gap is the gap of every arm of its path, and an
    /// absent gap asks for no contact check.
    #[test]
    fn the_contact_gap_of_a_goal_is_parsed_off_its_one_field() {
        let both = ["left_arm", "right_arm"];
        let parsed = |gap| {
            let mut request = goal(&both, &[joints(0.10, 0.12)], None);
            request.contact_gap_m = gap;
            execute_joint_path_goal(request, &limits()).expect("a goal within the limits")
        };
        assert_eq!(parsed(None).contact, ContactGap::NONE);
        let gap = PositiveFinite::parse(0.005).expect("a positive gap");
        assert_eq!(parsed(Some(0.005)).contact, ContactGap::of(gap));
    }

    /// The fleet hold refuses a goal of both arms once, ahead of the checks
    /// of its arms, naming no arm, and the goal claims no arm.
    #[test]
    fn the_fleet_hold_refuses_a_goal_of_both_arms_naming_no_arm() {
        let both = ArmOrder::parse(&["left_arm", "right_arm"]).expect("both arms");
        let move_slots = PerArm::from_fn(|_| MoveSlot::default());
        let now = Instant::now();
        let stale = PerArm::from_fn(|_| Arc::new(AtomicBool::new(false)));
        let idle = PerArm::from_fn(|_| LeaderActivity::default());
        let halted = HaltState::Halted {
            by: "mcp_inst".to_string(),
        };
        assert_eq!(
            admit_arms(&both, &halted, &stale, &idle, &move_slots, now).err(),
            Some(Failure::new(
                FailureKind::Halted,
                "the stack is halted by mcp_inst until peppy stack clear-halt"
            ))
        );
        assert!(move_slots.iter().all(|slot| !slot.is_claimed()));
    }

    /// A goal on an arm whose follower is stale, that a leader streams, or
    /// that runs another move is refused, naming the arm on a goal of both
    /// arms and in the words of one arm on a goal of that arm alone, and
    /// leaves every slot as it found it; a goal of free arms claims them.
    #[test]
    fn a_goal_on_an_arm_that_is_not_free_is_refused_naming_the_arm() {
        let both = ArmOrder::parse(&["left_arm", "right_arm"]).expect("both arms");
        let right = ArmOrder::parse(&["right_arm"]).expect("the right arm");
        let move_slots = PerArm::from_fn(|_| MoveSlot::default());
        let fresh = PerArm::from_fn(|_| Arc::new(AtomicBool::new(true)));
        let idle = PerArm::from_fn(|_| LeaderActivity::default());
        let now = Instant::now();

        let right_stale = PerArm::new([
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicBool::new(false)),
        ]);
        let stale = Failure::new(FailureKind::ResourceUnavailable, ARM_WORDS.no_fresh_state);
        assert_eq!(
            admit_arms(
                &both,
                &HaltState::Clear,
                &right_stale,
                &idle,
                &move_slots,
                now
            )
            .err(),
            Some(stale.clone().labelled(LIMBS.arm_name(RIGHT)))
        );
        assert_eq!(
            admit_arms(
                &right,
                &HaltState::Clear,
                &right_stale,
                &idle,
                &move_slots,
                now
            )
            .err(),
            Some(stale)
        );

        let left_streamed = PerArm::from_fn(|_| LeaderActivity::default());
        left_streamed[LEFT].note(now, active_turn());
        assert_eq!(
            admit_arms(
                &both,
                &HaltState::Clear,
                &fresh,
                &left_streamed,
                &move_slots,
                now
            )
            .err(),
            Some(
                Failure::new(FailureKind::LeaderStreaming, ARM_WORDS.leader_streaming)
                    .labelled(LIMBS.arm_name(LEFT))
            )
        );
        assert!(
            move_slots.iter().all(|slot| !slot.is_claimed()),
            "a refused goal claims no arm"
        );

        let right_busy = PerArm::from_fn(|_| MoveSlot::default());
        let _other = right_busy[RIGHT]
            .claim()
            .expect("another move holds the right arm");
        assert_eq!(
            admit_arms(&both, &HaltState::Clear, &fresh, &idle, &right_busy, now).err(),
            Some(Failure::new(
                FailureKind::PreconditionFailed,
                "right_arm: arm is already executing a motion"
            ))
        );
        assert!(
            !right_busy[LEFT].is_claimed(),
            "the refusal releases the left arm it claimed"
        );
        assert_eq!(
            admit_arms(&right, &HaltState::Clear, &fresh, &idle, &right_busy, now).err(),
            Some(Failure::new(
                FailureKind::PreconditionFailed,
                ARM_WORDS.busy
            ))
        );

        let claims = admit_arms(&both, &HaltState::Clear, &fresh, &idle, &move_slots, now)
            .expect("free arms");
        assert_eq!(claims.len(), 2);
        assert!(move_slots.iter().all(MoveSlot::is_claimed));
        drop(claims);
        assert!(
            move_slots.iter().all(|slot| !slot.is_claimed()),
            "the claims free the arms"
        );
    }

    /// A report of the arm `arm` ending on `outcome`, `elapsed_s` after
    /// its path started, measured at `joints` when `fresh`.
    fn report(arm: ArmId, outcome: Outcome, joints: JointVec, fresh: bool) -> ShareReport {
        ShareReport {
            arm,
            outcome: outcome.map_failure(PathFailure::from),
            joints,
            measured: if fresh {
                Ok(standing_at(joints))
            } else {
                Err(crate::planner::Unmeasured::Stale)
            },
            elapsed_s: 1.5,
        }
    }

    /// A goal of both arms whose right follower goes stale fails with the
    /// stale arm's failure, which comes back before the failure it causes on
    /// the left arm's share, though the goal names the left arm first.
    #[test]
    fn a_goal_fails_with_the_failure_that_ended_its_path() {
        let arms = ArmOrder::parse(&["left_arm", "right_arm"]).expect("both arms");
        let stale = stale_failure().labelled(LIMBS.arm_name(RIGHT));
        let caused = Failure::new(FailureKind::AttemptFailed, OTHER_SHARE_FAILED)
            .labelled(LIMBS.arm_name(LEFT));
        let arrived = vec![
            report(RIGHT, Outcome::Failed(stale.clone()), [0.2; ARM_DOF], false),
            report(LEFT, Outcome::Failed(caused), [0.1; ARM_DOF], true),
        ];
        assert_eq!(
            summarize(&arms, arrived, None),
            PathEnd::Failed(stale.into())
        );
    }

    /// The goal of both arms completes once both shares complete, its
    /// result in the order of the goal's arms whatever order the shares
    /// ended in; a share the stop ended ends it cancelled for the stop's
    /// reason; the goal's own cancel wins over every share; a failure fails
    /// it; and a share that never reported fails it as a planner that
    /// dropped the move.
    #[test]
    fn a_goal_ends_as_its_shares_report_it_in_the_order_of_its_arms() {
        let right_first = ArmOrder::parse(&["right_arm", "left_arm"]).expect("both arms");
        let (left, right) = ([0.1; ARM_DOF], [0.2; ARM_DOF]);
        let completed = vec![
            report(LEFT, Outcome::Complete, left, true),
            report(RIGHT, Outcome::Complete, right, true),
        ];
        let PathEnd::Completed(reports) = summarize(&right_first, completed.clone(), None) else {
            panic!("both shares completed");
        };
        let named: Vec<(String, JointVec)> = path_result(&reports)
            .0
            .into_iter()
            .map(|arm| (arm.arm_name, arm.final_joint_positions))
            .collect();
        assert_eq!(
            named,
            [
                ("right_arm".to_string(), right),
                ("left_arm".to_string(), left)
            ]
        );
        assert_eq!(path_result(&reports).1, 1.5);

        let stopped = "stopped: operator".to_string();
        let stopped_reports = vec![
            report(LEFT, Outcome::Cancelled(stopped.clone()), left, true),
            report(RIGHT, Outcome::Cancelled(stopped.clone()), right, false),
        ];
        let PathEnd::Cancelled(reason, reports) =
            summarize(&right_first, stopped_reports.clone(), None)
        else {
            panic!("the stop ended both shares");
        };
        assert_eq!(reason, stopped);
        assert_eq!(
            path_cancel_reason(reason, &reports),
            "stopped: operator; the result comes from the joints commanded last"
        );
        let caller = "cancelled by its caller".to_string();
        assert!(matches!(
            summarize(&right_first, stopped_reports, Some(caller.clone())),
            PathEnd::Cancelled(reason, _) if reason == caller
        ));

        // The left arm's contact completes the goal for both arms, and the
        // result says whose contact it was.
        let contact_reports = vec![
            report(LEFT, Outcome::Contact { this_arm: true }, left, true),
            report(RIGHT, Outcome::Contact { this_arm: false }, right, true),
        ];
        let PathEnd::Completed(reports) = summarize(&right_first, contact_reports.clone(), None)
        else {
            panic!("a contact completes the goal");
        };
        let on_contact: Vec<(String, bool)> = path_result(&reports)
            .0
            .into_iter()
            .map(|arm| (arm.arm_name, arm.ended_on_contact))
            .collect();
        assert_eq!(
            on_contact,
            [
                ("right_arm".to_string(), false),
                ("left_arm".to_string(), true)
            ]
        );
        assert!(
            path_result(&completed)
                .0
                .iter()
                .all(|arm| !arm.ended_on_contact),
            "a path that settled ended on no contact"
        );
        // The goal's own cancel wins over the shares, and a cancelled goal
        // says no arm ended on contact.
        let PathEnd::Cancelled(_, reports) =
            summarize(&right_first, contact_reports, Some(caller.clone()))
        else {
            panic!("the goal's own cancel ends it cancelled");
        };
        assert!(
            cancelled_path_result(&reports)
                .0
                .iter()
                .all(|arm| !arm.ended_on_contact),
            "a cancelled goal ended on no contact"
        );

        let failure = Failure::new(FailureKind::Timeout, "left_arm: still short");
        let one_failed = vec![
            report(LEFT, Outcome::Failed(failure.clone()), left, true),
            report(RIGHT, Outcome::Complete, right, true),
        ];
        assert_eq!(
            summarize(&right_first, one_failed, None),
            PathEnd::Failed(failure.into())
        );
        assert_eq!(
            summarize(&right_first, completed[..1].to_vec(), None),
            PathEnd::Failed(
                Failure::new(FailureKind::AttemptFailed, "a planner dropped the move").into()
            )
        );
    }
}
