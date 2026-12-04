//! What the unit tests of this crate and of the nodes on it share, behind the
//! `testing` feature for a node's: the arms by their places, the bundled
//! descriptions, the arms and the postures built from them, the arms'
//! parameters of a launch and their parse, the planner config and the planners
//! of the tests, the poses the tests hold the arms at, an arm's joint state
//! measured standing still at a time of its own, each arm measured where its
//! planner holds it, how far a point stands from a segment, a placer over a
//! tree of one fixed frame and a pose setpoint it places, a placer over a tree
//! whose frame rises between two times, the limbs of one kind with the queues
//! of their goals, move slots claimed as at a goal's admission, the one goal
//! context of every goal, which sees whether its slot is free when each end is
//! built and reads and waits for a cancel its test raises, a goal of the lift,
//! a measurement of it and the base it stands on, the goals of joint paths and
//! where their shares report, a path guard that lets every path through and
//! one that holds every path short, the guard the tests judge paths against,
//! the stop of a judgment that runs to its end, and the paths of a step no
//! joint path moves.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, SystemTime};

use control_core::loop_time::{Instants, LoopTime};
use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::node_clock::NodeClock;
use control_core::path_timing::RoundedPath;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{Placer, RobotTree};
use frame_tree::{FrameName, MovingMessage, Publisher, StaticMessage, TransformRecord};
use robot_description::{ArmId, Body, Driven, NodeArms, PerArm, RobotDescription};
use srs_model::{ARM_DOF, Arm, BaseFrame, JointVec, Limit};
use tokio::sync::{mpsc, watch};

use crate::actions::MoveSlots;
use crate::actions::path::{JointPathContext, PathArmResult};
use crate::actions::postures::{ArmPoses, Limbs, PostureContext};
use crate::arm_order::ArmOrder;
use crate::config::{ArmLaunch, ArmParams};
use crate::failure::{Failure, FailureKind, PathFailure};
use crate::governor::{GovState, GuardAt, NearestPair, PathArms, PathBlocked};
use crate::gripper_move::MoveGripperContext;
use crate::lift::{LiftBase, LiftContext, LiftGoal, LiftRequest, LiftState, LiftStatus};
use crate::liveness::{Readiness, SharedReadiness};
use crate::planner::{
    Admitted, FinalPose, GoalEnd, JointPath, Measurement, MoveArmContext, MoveArmJointsContext,
    PathGoal, PathGuard, PlanConfig, Planner, ShareReply, ShareReport,
};
use crate::robot::{self, ARMS, Posture};
use crate::settle::{ContactGap, Settle};
use crate::streams::{ArmState, LeaderActivity, PoseSetpoint};

/// The per-joint acceleration limits of the test planners: above the node's
/// default (peppy.json5), so a move a test plays takes few ticks.
const A_MAX: JointVec = [5.0; ARM_DOF];

/// The control period of the test planners.
const TEST_PERIOD: Duration = Duration::from_millis(10);

/// The arms, in place order: the arm [`robot::LIMB_NAMES`] names first, then the second.
pub const LEFT: ArmId = ArmId::new(0);
pub const RIGHT: ArmId = ArmId::new(1);

/// The models the tests drive, by their robot_identity model ids: the two
/// OpenArms, and botshare's platform, whose lift carries an OpenArm v2.
pub const V1: &str = "openarm_v1";
pub const V2: &str = "openarm_v2";
pub const PLATFORM: &str = "botshare_openarm_v2";

/// The backbone's arms on a fixed body, as an OpenArm's stand.
const FIXED_ARMS: NodeArms<ARM_DOF, ARMS> = NodeArms::new(robot::LIMB_NAMES, &[Body::Fixed]);

/// The backbone's arms on a lift on a differential base, as botshare's
/// platform carries them.
const LIFTED_ARMS: NodeArms<ARM_DOF, ARMS> =
    NodeArms::new(robot::LIMB_NAMES, &[Body::LiftOnDifferentialBase]);

/// [`V1`] and [`V2`] on a fixed body and [`PLATFORM`] on its lift, each held to
/// the backbone's arms, read once per test binary.
static DRIVEN: LazyLock<[Driven<ARM_DOF, ARMS>; 3]> = LazyLock::new(|| {
    [
        (V1, &FIXED_ARMS),
        (V2, &FIXED_ARMS),
        (PLATFORM, &LIFTED_ARMS),
    ]
    .map(|(model, arms)| arms.model(model).expect("the backbone drives the model"))
});

/// `model`, one of [`V1`], [`V2`] and [`PLATFORM`], held to the backbone's arms.
pub fn driven(model: &str) -> &'static Driven<ARM_DOF, ARMS> {
    DRIVEN
        .iter()
        .find(|driven| driven.model().id() == model)
        .expect("the tests drive V1, V2 and the platform")
}

/// The collision meshes of [`PLATFORM`], written once per test binary into a
/// directory of their own: the directory.
pub fn platform_meshes() -> &'static str {
    static DIR: LazyLock<tempfile::TempDir> = LazyLock::new(|| {
        let dir = tempfile::tempdir().expect("a scratch dir for the meshes");
        driven(PLATFORM)
            .model()
            .write_meshes_to(dir.path())
            .expect("the platform's meshes written");
        dir
    });
    DIR.path().to_str().expect("a UTF-8 path")
}

/// The lift of [`PLATFORM`].
pub fn platform_lift() -> robot_description::Lift {
    description(PLATFORM)
        .lift()
        .expect("the platform's lift reads")
        .expect("the platform has a lift")
}

/// The bundled description of `model`, one of [`V1`], [`V2`] and [`PLATFORM`].
pub fn description(model: &str) -> &'static RobotDescription {
    driven(model).description()
}

/// The arm `arm` of `model`, built from its bundled description.
pub fn bundled_arm(model: &str, arm: ArmId) -> Arm {
    let description = description(model);
    Arm::from_description(description, &description.arms()[arm.place()])
        .expect("build the arm from the bundled URDF")
}

/// Where an OpenArm arm's base stands: fixed joints alone carry it, so its frame takes
/// no mount positions.
pub fn fixed_base(model: &Arm) -> BaseFrame {
    model
        .base_frame_at(&[])
        .expect("an OpenArm's arms stand on fixed joints")
}

/// Each arm's posture in the state `state` of `model`'s description.
pub fn postures(model: &str, state: &'static str) -> Posture {
    robot::postures_of(driven(model), state).expect("each arm's posture")
}

/// The arms' parameters of the tests: openarm_backbone's test launch, a
/// 50 Hz loop and followers, the joint velocity caps of its manifest, and
/// the governor's band of 5 mm to 20 mm.
pub fn arm_params() -> ArmParams {
    ArmParams {
        control_rate_hz: 50,
        follower_state_rate_hz: 50,
        max_joint_velocity_rad_s: [
            16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946,
        ],
        max_joint_acceleration_rad_s2: [5.0; ARM_DOF],
        max_stream_ee_velocity_m_s: 2.0,
        start_tolerance_rad: 0.01,
        stop_answer_timeout_s: 5.0,
        velocity_filter_cutoff_hz: 15.0,
        upstream_mode: "joints".to_string(),
        d_stop_m: 0.005,
        d_safe_m: 0.02,
        max_gripper_rate_frac_s: 6.0,
        collision_governor_enabled: true,
        cache_window_s: 10.0,
        lookup_timeout_s: 1.0,
    }
}

/// [`arm_params`], parsed.
pub fn arm_launch() -> ArmLaunch {
    ArmLaunch::parse(&arm_params()).expect("the tests' launch")
}

/// The planner config of the tests: a 10 ms period, 10 rad/s on every
/// joint, [`A_MAX`], a 1 m/s stream cap, joint limits of +-10 rad, a start
/// tolerance of 0.01 rad, and the host's time with a runtime clock that
/// gives no time, as the tests bind none.
pub fn plan_config() -> PlanConfig {
    PlanConfig {
        cycle_period: TEST_PERIOD,
        max_joint_velocity_rad_s: [10.0; ARM_DOF],
        max_joint_acceleration_rad_s2: A_MAX,
        stream_ee_velocity_m_s: 1.0,
        limits: [Limit {
            lo: -10.0,
            hi: 10.0,
        }; ARM_DOF],
        start_tolerance_rad: 0.01,
        robot_frame: description(V1).root_link(),
        time: LoopTime::host(|| Err("clock not ready: the tests bind no clock".to_string())),
    }
}

/// An in-limit pose of v1's left arm, its elbow bent.
pub const POSE_TEST_Q: JointVec = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];

/// Where both arms stand in the path tests: [`POSE_TEST_Q`], the right arm's
/// mirrored into its limits, whose second joint runs the other way.
pub const BOTH_HELD: PerArm<JointVec, ARMS> =
    PerArm::new([POSE_TEST_Q, [0.0, 0.8, 0.0, 1.2, 0.0, 0.0, 0.0]]);

/// A planner of the arm `arm` of [`V1`], within the arm's own joint limits,
/// holding `held`.
pub fn planner_holding(arm: ArmId, held: JointVec) -> Planner {
    let model = bundled_arm(V1, arm);
    let base = fixed_base(&model);
    let cfg = PlanConfig {
        limits: model.limits(),
        ..plan_config()
    };
    let mut planner = Planner::new(arm, model, &base, cfg);
    planner.commit(held);
    planner
}

/// When the arms of the unit tests are measured: a time of its own, apart
/// from the node's clock.
pub fn measured_at() -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000)
}

/// The joint state of an arm standing still at `positions`, measured at
/// [`measured_at`].
pub fn standing_at(positions: JointVec) -> ArmState {
    ArmState {
        positions,
        velocities: [0.0; ARM_DOF],
        timestamp: measured_at(),
    }
}

/// Each arm measured where its planner holds it.
pub fn measured_at_setpoints(planners: &PerArm<Planner, ARMS>) -> PerArm<Measurement, ARMS> {
    PerArm::from_fn(|arm| Ok(standing_at(planners[arm].setpoint())))
}

/// How far `q` stands from the segment from `a` to `b`.
pub fn distance_to_segment(q: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let run: Vec<f64> = a.iter().zip(b).map(|(a, b)| b - a).collect();
    let length_sq: f64 = run.iter().map(|d| d * d).sum();
    let t = if length_sq == 0.0 {
        0.0
    } else {
        let along: f64 = q
            .iter()
            .zip(a)
            .zip(&run)
            .map(|((q, a), r)| (q - a) * r)
            .sum();
        (along / length_sq).clamp(0.0, 1.0)
    };
    q.iter()
        .zip(a)
        .zip(&run)
        .map(|((q, a), r)| (q - a - t * r).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// A placer on the wall clock whose tree holds the frame `mount` fixed 1 m
/// above the robot frame, `base_link`, and that waits `wait` for the tree.
pub fn placer_waiting(wait: Duration) -> Placer {
    let tree = RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window");
    let fixed = StaticMessage {
        transforms: vec![TransformRecord {
            frame: "base_link".to_string(),
            child_frame: "mount".to_string(),
            position: [0.0, 0.0, 1.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
        }],
    };
    let initializer = Publisher {
        core_node: "core".to_string(),
        instance_id: "init_inst".to_string(),
    };
    tree.take_static(&initializer, &fixed)
        .expect("a fixed transform");
    Placer::new(
        Arc::new(tree),
        FrameName::parse("base_link").expect("a frame name"),
        wait,
    )
}

/// A placer on a node's clock that reads 1 s after [`measured_at`], whose tree
/// holds the frame `mount` above the robot frame, `base_link`: 1 m above it at
/// [`measured_at`], and 1.5 m above it at the clock's reading, the latest time
/// it holds. It waits for nothing.
pub fn placer_on_a_moving_mount() -> Placer {
    let then = measured_at();
    let now = then + Duration::from_secs(1);
    let (clock, feed) = NodeClock::simulation();
    let now_ns = now
        .duration_since(SystemTime::UNIX_EPOCH)
        .expect("a time after the epoch")
        .as_nanos();
    feed.tick(u64::try_from(now_ns).expect("a time within u64 nanoseconds"));
    let tree = RobotTree::new(Duration::from_secs(10), clock).expect("a window");
    let lift = Publisher {
        core_node: "core".to_string(),
        instance_id: "lift_inst".to_string(),
    };
    for (timestamp, height) in [(then, 1.0), (now, 1.5)] {
        let measured = MovingMessage {
            timestamp,
            transforms: vec![TransformRecord {
                frame: "base_link".to_string(),
                child_frame: "mount".to_string(),
                position: [0.0, 0.0, height],
                orientation: [0.0, 0.0, 0.0, 1.0],
            }],
            start_timestamp: then,
        };
        tree.take_moving(&lift, &measured)
            .expect("a transform of the mount");
    }
    Placer::new(
        Arc::new(tree),
        FrameName::parse("base_link").expect("a frame name"),
        Duration::ZERO,
    )
}

/// The limbs of one kind, each with no leader and a free move slot, and the
/// queues that take their goals.
pub fn limbs<G>() -> (Limbs<G>, PerArm<mpsc::Receiver<G>, ARMS>) {
    let (goal_txs, queues) = PerArm::from_fn(|_| mpsc::channel(1)).unzip();
    let limbs = Limbs {
        goal_txs,
        move_slots: PerArm::from_fn(|_| MoveSlot::default()),
        activity: PerArm::from_fn(|_| LeaderActivity::on(Instants::Host)),
    };
    (limbs, queues)
}

/// A pose setpoint in `frame` at `timestamp`, or at the latest time for
/// none, at `position` with `orientation`.
pub fn pose_setpoint(
    frame: &str,
    timestamp: Option<SystemTime>,
    position: [f64; 3],
    orientation: [f64; 4],
) -> PoseSetpoint {
    PoseSetpoint {
        frame: Some(frame.to_string()),
        timestamp,
        position,
        orientation,
    }
}

/// A move slot claimed as an action handler claims it when it admits a goal,
/// and the claim, which the goal carries.
pub fn claimed_move_slot() -> (MoveSlot, Admitted) {
    let move_slot = MoveSlot::default();
    let claim = Admitted::claim(&move_slot).expect("a new slot is free");
    (move_slot, claim)
}

/// The move slots of both arms, those of `arms` claimed as the action's
/// admission claims them, and the claims in the order of
/// `arms`.
pub fn claimed(arms: &ArmOrder) -> (MoveSlots, Vec<Admitted>) {
    let move_slots = PerArm::from_fn(|_| MoveSlot::default());
    let claims = arms
        .ids()
        .iter()
        .map(|&arm| Admitted::claim(&move_slots[arm]).expect("a new slot is free"))
        .collect();
    (move_slots, claims)
}

/// The end a goal got, as a [`Witness`] saw it: a failure with the failure
/// the goal ended with, and an end of a goal of the postures, of a joint path
/// or of the lift with what its result gives.
#[derive(Clone, Debug, PartialEq)]
pub enum WitnessedEnd {
    Completed,
    Cancelled,
    Failed(PathFailure),
    /// A goal of the postures completed in `frame`, with the grasp poses of
    /// the arms `arm_names` names.
    PostureCompleted {
        frame: String,
        arm_names: Vec<String>,
    },
    /// A goal of the postures ended cancelled for `reason` in `frame`, with
    /// the grasp poses of the arms `arm_names` names.
    PostureCancelled {
        reason: String,
        frame: String,
        arm_names: Vec<String>,
    },
    /// A joint path completed with the result of each arm `arm_names` names,
    /// `action_time_s` after the path started.
    PathCompleted {
        arm_names: Vec<String>,
        action_time_s: f64,
    },
    /// A joint path ended cancelled for `reason` with the result of each arm
    /// `arm_names` names, `action_time_s` after the path started.
    PathCancelled {
        reason: String,
        arm_names: Vec<String>,
        action_time_s: f64,
    },
    /// A goal of the lift completed, the lift measured at `final_position`.
    LiftCompleted {
        final_position: f64,
    },
    /// A goal of the lift ended cancelled for `reason`, the lift measured at
    /// `final_position`.
    LiftCancelled {
        reason: String,
        final_position: f64,
    },
}

/// Each end a [`Witness`] saw, in order, with whether the goal's slot was
/// still claimed when the end was built.
pub type Witnessed = Arc<Mutex<Vec<(WitnessedEnd, bool)>>>;

/// The cancel of a goal's caller, which a test raises at any point of the
/// goal and the goal's [`Witness`] reads and waits for. Clones share it.
#[derive(Clone)]
pub struct CallerCancel(Arc<watch::Sender<Option<String>>>);

impl Default for CallerCancel {
    /// A cancel the caller has not raised.
    fn default() -> Self {
        Self(Arc::new(watch::Sender::new(None)))
    }
}

impl CallerCancel {
    /// The caller cancels the goal for `reason`.
    pub fn raise(&self, reason: &str) {
        self.0.send_replace(Some(reason.to_owned()));
    }

    /// The reason of the caller's cancel, `None` before one.
    fn reason(&self) -> Option<String> {
        self.0.borrow().clone()
    }

    /// Resolves once the caller cancels the goal.
    async fn raised(&self) {
        let mut cancel = self.0.subscribe();
        cancel
            .wait_for(Option::is_some)
            .await
            .expect("the cancel outlives each wait for it");
    }
}

/// A goal context of an arm move, a gripper move, a goal of the postures, a
/// joint path or a lift move that ends nothing on a wire: it notes each end
/// its goal gets, with whether `slot`, the slot the goal claimed, was still
/// claimed when the end was built, and reads and waits for its caller's
/// cancel on `cancel`.
pub struct Witness {
    slot: MoveSlot,
    cancel: CallerCancel,
    seen: Witnessed,
}

impl Witness {
    /// The context of a goal that claimed `slot`, its caller's cancel
    /// `cancel`, and what it sees.
    pub fn of(slot: &MoveSlot, cancel: Option<&str>) -> (Self, Witnessed) {
        let (caller, seen) = (CallerCancel::default(), Witnessed::default());
        if let Some(reason) = cancel {
            caller.raise(reason);
        }
        (Self::sharing(slot, &caller, &seen), seen)
    }

    /// The context of a goal that claimed `slot`, which reads its caller's
    /// cancel on `cancel` and notes each end it gets on `seen`, both shared
    /// with the test and with the other goals it hands them to.
    pub fn sharing(slot: &MoveSlot, cancel: &CallerCancel, seen: &Witnessed) -> Self {
        Self {
            slot: slot.clone(),
            cancel: cancel.clone(),
            seen: seen.clone(),
        }
    }

    /// Note `end`, built now, and end on it.
    fn saw(&self, end: WitnessedEnd) -> GoalEnd<'_> {
        self.seen
            .lock()
            .expect("no panic while noting")
            .push((end, self.slot.is_claimed()));
        Box::pin(std::future::ready(Ok(())))
    }
}

impl MoveArmJointsContext for Witness {
    fn cancel_reason(&self) -> Option<String> {
        self.cancel.reason()
    }

    fn complete(&self, _: JointVec, _: bool, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Completed)
    }

    fn complete_cancelled(&self, _: String, _: JointVec, _: bool, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Cancelled)
    }

    fn fail(&self, failure: Failure) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Failed(failure.into()))
    }
}

impl MoveArmContext for Witness {
    fn cancel_reason(&self) -> Option<String> {
        self.cancel.reason()
    }

    fn complete(&self, _: FinalPose, _: bool, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Completed)
    }

    fn complete_cancelled(&self, _: String, _: FinalPose, _: bool, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Cancelled)
    }

    fn fail(&self, failure: PathFailure) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Failed(failure))
    }
}

impl MoveGripperContext for Witness {
    fn cancel_reason(&self) -> Option<String> {
        self.cancel.reason()
    }

    fn complete(&self, _: bool, _: f64, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Completed)
    }

    fn complete_cancelled(&self, _: String, _: bool, _: f64, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Cancelled)
    }

    fn fail(&self, failure: Failure) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Failed(failure.into()))
    }
}

impl LiftContext for Witness {
    fn cancel_reason(&self) -> Option<String> {
        self.cancel.reason()
    }

    fn complete(&self, final_position: f64, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::LiftCompleted { final_position })
    }

    fn complete_cancelled(&self, reason: String, final_position: f64, _: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::LiftCancelled {
            reason,
            final_position,
        })
    }

    fn fail(&self, failure: PathFailure) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Failed(failure))
    }
}

impl PostureContext for Witness {
    fn cancel_signal(&self) -> impl Future<Output = ()> {
        self.cancel.raised()
    }

    fn cancel_reason(&self) -> Option<String> {
        self.cancel.reason()
    }

    fn complete(&self, frame: String, poses: ArmPoses) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::PostureCompleted {
            frame,
            arm_names: poses.arm_names,
        })
    }

    fn complete_cancelled(&self, reason: String, frame: String, poses: ArmPoses) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::PostureCancelled {
            reason,
            frame,
            arm_names: poses.arm_names,
        })
    }

    fn fail(&self, failure: Failure) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Failed(failure.into()))
    }
}

/// The names of the arms of a joint path's results, in their order.
fn path_arm_names(arms: Vec<PathArmResult>) -> Vec<String> {
    arms.into_iter().map(|arm| arm.arm_name).collect()
}

impl JointPathContext for Witness {
    fn cancel_signal(&self) -> impl Future<Output = ()> + Send + '_ {
        self.cancel.raised()
    }

    fn cancel_reason(&self) -> Option<String> {
        self.cancel.reason()
    }

    fn complete(&self, arms: Vec<PathArmResult>, action_time_s: f64) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::PathCompleted {
            arm_names: path_arm_names(arms),
            action_time_s,
        })
    }

    fn complete_cancelled(
        &self,
        reason: String,
        arms: Vec<PathArmResult>,
        action_time_s: f64,
    ) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::PathCancelled {
            reason,
            arm_names: path_arm_names(arms),
            action_time_s,
        })
    }

    fn fail(&self, failure: PathFailure) -> GoalEnd<'_> {
        self.saw(WitnessedEnd::Failed(failure))
    }
}

/// A move_lift goal to `target` that `witness` sees end, holding `claims`.
pub fn lift_goal(target: f64, witness: Witness, claims: Vec<SlotRelease>) -> LiftGoal {
    LiftGoal {
        request: LiftRequest {
            target,
            duration: Duration::ZERO,
            settle: Settle {
                tolerance: 0.001,
                timeout: Duration::from_secs(1),
            },
        },
        ctx: Box::new(witness),
        claims,
    }
}

/// The lift standing still at `position`, measured at `timestamp`.
pub fn lift_at(position: f64, timestamp: SystemTime) -> LiftState {
    LiftState {
        position,
        velocity: 0.0,
        timestamp,
    }
}

/// The base a lift of the tests stands on: whether its motion sensing
/// reports and whether it rests, which a test sets, when a goal of the lift
/// last asked to hold it, and its move slot, which that goal holds. Clones
/// share it.
#[derive(Clone)]
pub struct TestBase {
    reports: Arc<AtomicBool>,
    at_rest: Arc<AtomicBool>,
    held_at: Arc<Mutex<Option<i64>>>,
    pub slot: MoveSlot,
}

impl TestBase {
    /// A base whose sensing reports, standing at rest, its slot free.
    pub fn resting() -> Self {
        Self {
            reports: Arc::new(AtomicBool::new(true)),
            at_rest: Arc::new(AtomicBool::new(true)),
            held_at: Arc::default(),
            slot: MoveSlot::default(),
        }
    }

    /// When a goal of the lift last asked to hold the base, on the runtime
    /// clock (ns).
    pub fn held_at(&self) -> Option<i64> {
        *self.held_at.lock().expect("no panic while noting")
    }

    /// Whether the base's sensing reports.
    pub fn set_reports(&self, reports: bool) {
        self.reports.store(reports, Ordering::SeqCst);
    }

    /// Whether the base rests.
    pub fn set_at_rest(&self, at_rest: bool) {
        self.at_rest.store(at_rest, Ordering::SeqCst);
    }
}

impl LiftBase for TestBase {
    fn reports(&self) -> bool {
        self.reports.load(Ordering::SeqCst)
    }

    fn at_rest(&self) -> bool {
        self.at_rest.load(Ordering::SeqCst)
    }

    /// The base's slot held by `holder` at `now_ns`, which the base notes,
    /// or `precondition_failed` while another holds it.
    fn hold(&self, now_ns: i64, holder: &'static str) -> Result<SlotRelease, Failure> {
        *self.held_at.lock().expect("no panic while noting") = Some(now_ns);
        self.slot.hold(holder).map_err(|busy| {
            Failure::new(
                FailureKind::PreconditionFailed,
                busy.words("a goal runs on the base"),
            )
        })
    }
}

/// What `seen` saw.
pub fn seen(seen: &Witnessed) -> Vec<(WitnessedEnd, bool)> {
    seen.lock().expect("no panic while noting").clone()
}

/// Whether `end`, a future that ends a goal by sending on a channel the test
/// filled, stands at that send with `slot` free: polled once, it waits for
/// room on the channel, and by then the goal has freed its claim.
pub async fn frees_before_it_reports(
    end: impl std::future::Future<Output = ()>,
    slot: &MoveSlot,
) -> bool {
    let mut end = std::pin::pin!(end);
    tokio::select! {
        biased;
        () = &mut end => panic!("the end sent on a full channel"),
        () = std::future::ready(()) => {}
    }
    !slot.is_claimed()
}

/// Where the shares of a test path report, flagging the goal's cancel on
/// `cancelled`, and the reports they send.
pub fn share_reply(cancelled: &Arc<AtomicBool>) -> (ShareReply, mpsc::Receiver<ShareReport>) {
    let (done_tx, done_rx) = mpsc::channel(ARMS);
    let reply = ShareReply {
        done_tx,
        cancelled: cancelled.clone(),
        failed: Arc::new(AtomicBool::new(false)),
    };
    (reply, done_rx)
}

/// The settle of the joint moves of the tests, for `arms`: within 0.01 rad
/// in a second.
pub fn test_settle(arms: &ArmOrder) -> Settle<Vec<f64>> {
    Settle {
        tolerance: vec![0.01; arms.ids().len() * ARM_DOF],
        timeout: Duration::from_secs(1),
    }
}

/// The array in the order of `arms` of each named arm's joints in
/// `joints`.
fn array_of(arms: &ArmOrder, joints: &PerArm<JointVec, ARMS>) -> Vec<f64> {
    arms.ids().iter().flat_map(|&arm| joints[arm]).collect()
}

/// A goal of a path of `arms` through `waypoints` over `duration` at least,
/// with no expected start and no contact check, settling under `settle`,
/// reporting on `reply`, holding `claims`, the claims on its
/// arms in the order of `arms`.
pub fn path_goal_through(
    arms: &ArmOrder,
    waypoints: &[PerArm<JointVec, ARMS>],
    duration: Duration,
    settle: Settle<Vec<f64>>,
    reply: ShareReply,
    claims: Vec<Admitted>,
) -> PathGoal {
    PathGoal {
        path: JointPath {
            arms: arms.clone(),
            waypoints: waypoints.iter().map(|w| array_of(arms, w)).collect(),
            duration,
        },
        expected_starts: vec![None; arms.ids().len()],
        settle,
        contact: ContactGap::NONE,
        reply,
        move_slots: claims,
    }
}

/// A guard that lets every path and every move of the lift through: the
/// governor's own tests check them against the robot's body.
pub struct OpenGuard;

impl PathGuard for OpenGuard {
    fn check(
        &mut self,
        _arms: PathArms,
        _guard: &GuardAt,
        _path: &RoundedPath,
        _stop: &AtomicBool,
    ) -> Result<(), String> {
        Ok(())
    }

    fn check_lift(
        &mut self,
        _guard: &GuardAt,
        _from: f64,
        _to: f64,
        _spacing: PositiveFinite,
        _stop: &AtomicBool,
    ) -> Result<(), PathBlocked> {
        Ok(())
    }
}

/// The words of every failure of [`Refusing`].
pub const ARMS_WOULD_MEET: &str = "the arms would meet";

/// A guard that holds every path short, in the words of [`ARMS_WOULD_MEET`],
/// and every move of the lift short with the arms' grasp links touching.
pub struct Refusing;

impl PathGuard for Refusing {
    fn check(
        &mut self,
        _arms: PathArms,
        _guard: &GuardAt,
        _path: &RoundedPath,
        _stop: &AtomicBool,
    ) -> Result<(), String> {
        Err(ARMS_WOULD_MEET.to_string())
    }

    fn check_lift(
        &mut self,
        _guard: &GuardAt,
        _from: f64,
        _to: f64,
        _spacing: PositiveFinite,
        _stop: &AtomicBool,
    ) -> Result<(), PathBlocked> {
        Err(PathBlocked::UnderStop {
            pair: NearestPair {
                distance: 0.0,
                link_a: "left_link7".to_string(),
                link_b: "right_link7".to_string(),
            },
            d_stop: 0.005,
        })
    }
}

/// The guard the paths of the tests are judged against: where the arms are
/// held, the grippers open, and the guard disabled; the checkers of the tests
/// judge the path alone.
pub fn test_guard(planners: &PerArm<Planner, ARMS>) -> GuardAt {
    GuardAt::disabled(GovState::new(
        PerArm::from_fn(|arm| planners[arm].setpoint()),
        PerArm::new([1.0, 1.0]),
    ))
}

/// The stop of a judgment no test raises: the judgment runs to its end.
pub static NO_STOP: AtomicBool = AtomicBool::new(false);

/// The paths of a governed step that no arm takes along a joint path: the
/// governor shapes and holds each of its DOF on its own.
pub const NO_PATHS: &[PathArms] = &[];

/// A limb's readiness as the loop shares it, written `readiness`.
pub fn shared(readiness: Readiness) -> SharedReadiness {
    let shared = SharedReadiness::default();
    shared.set(readiness);
    shared
}

/// The lift's status as the loop shares it, written `reports`.
pub fn lift_status(reports: bool) -> LiftStatus {
    let status = LiftStatus::default();
    status.set_reports(reports);
    status
}

/// The positions of the mount of an OpenArm's arms, which fixed joints alone
/// carry: none.
pub const FIXED_MOUNT: &[f64] = &[];
