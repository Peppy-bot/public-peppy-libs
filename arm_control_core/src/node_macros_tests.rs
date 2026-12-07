//! The macros a node expands over its generated crate, each expanded against stand-ins of the
//! generated items it names: the function of arm_params! gives each generated parameter in the
//! field of its name; the port of arm_port! sends each output of the coordination loop on
//! its own slot, built by that slot's build, the arms', the grippers' and limb_states' messages
//! field for field and the governor's readout on its slot, and names each output in the log of
//! its refused declare, as the port of lift_port! does the lift's command and lift_states; the
//! listeners of arm_listeners! and lift_listener! hand the loop each stream of both arms, the
//! governor controls and the lift's measured state field for field; the contexts of
//! arm_move_handlers!, gripper_move_handler!, joint_path_handler!, posture_handlers! and
//! lift_move_handler! end a goal through the generated context, each field of its result and its
//! failure kind mapped; their handlers answer a goal on a limb with no fresh state, or on a
//! lift that does not report, in their action's failure kinds and hand an admitted goal on field
//! for field; and the service of limb_names_handler! answers the limb tables. The macros name
//! the node's crates by the paths `::peppygen` and `::peppylib`, so in the unit tests' build
//! the crate root stands in for both under those names and holds the items the macros name,
//! from this module, which takes the stand-ins every such test shares from node_test_support.
//! It takes this crate's test code (test_support's TestBase, arm_params, plan_config, limbs,
//! lift_status and placer_on_a_moving_mount), so it is a unit test.

use node_test_support::generated::{BOUND_CORE_NODE, BOUND_INSTANCE_ID, Decisions};
pub use node_test_support::generated::{
    CancelCause, CancellationToken, Error, GoalDecision, GoalRequest, QueuedGoals, Record, Result,
    Seen, Subscription,
};

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use arm_fixtures::{BOTH_HELD, LEFT, RIGHT, V2, driven, measured_at, platform_lift};
use control_core::geometry::pose_arrays;
use control_core::loop_time::{Instants, LoopTime};
use control_core::move_slot::MoveSlot;
use control_core::node_clock::{NodeClock, wire_from_ns};
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{RobotTree, measured_by};
use frame_tree::arithmetic::IDENTITY;
use frame_tree::{FrameName, LookupTime, MovingMessage};
use node_test_support::generated::take_queued;
use node_test_support::{
    Logged, NANOS_PER_MILLI, RUNTIME_NS, SharedRuntimeClock, ns, runtime_clock, within,
};
use robot_description::PerArm;
use srs_model::nalgebra::Isometry3;
use srs_model::{ARM_DOF, JointVec};
use tokio::sync::{mpsc, watch};

use crate::actions::lift::LiftAdmission;
use crate::actions::path::{JointPathContext as _, PathArmResult};
use crate::actions::postures::{ArmPoses, Limbs, PostureContext as _};
use crate::actions::{ARM_WORDS, GRIPPER_WORDS, LimbWords, check_limb_free};
use crate::bringup::{Bringup, bringup};
use crate::config::{ArmLaunch, ArmParams};
use crate::coordinator::{self, CoordinatorRequest};
use crate::failure::{Failure, FailureKind, PathFailure};
use crate::gripper_move::{EffortCap, GripperGoal, GripperReply, MoveGripperContext as _};
use crate::lift::{
    Lift, LiftContext as _, LiftGoal, LiftOutputs as _, LiftRequest, LiftState, NoLift,
};
use crate::liveness::{ArmReadiness, Readiness, SharedReadiness};
use crate::outputs::{Output, Publishers, Stamping};
use crate::planner::{
    Admitted, FinalPose, Goal, JointReply, MoveArmContext as _, MoveArmJointsContext as _, Outcome,
    PathGoal, PlanCheck, Unmeasured,
};
use crate::robot::{ARMS, JointLimits, arm_name, gripper_name};
use crate::settle::{ContactGap, PoseTolerance, Settle};
use crate::streams::{
    ArmState, GovernorConfig, GripperCommand, GripperState, Latest, LeaderActivity,
};
use crate::test_support::{
    TestBase, arm_params, lift_status, limbs, placer_on_a_moving_mount, plan_config,
};
use crate::transforms::JointTransforms;
use crate::upstream::Upstream;

/// A message as its topic's build builds it, field for field.
#[derive(Debug, PartialEq)]
pub enum Message {
    Joints {
        timestamp: SystemTime,
        positions: Vec<f64>,
        velocities: Vec<f64>,
        efforts: Vec<f64>,
    },
    Opening {
        timestamp: SystemTime,
        opening: f64,
        max_effort: f64,
    },
    Aperture {
        timestamp: SystemTime,
        opening: f64,
        effort: f64,
        max_effort: f64,
    },
    Pose {
        frame: String,
        timestamp: SystemTime,
        position: [f64; 3],
        orientation: [f64; 4],
    },
    Status {
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttled: bool,
        stopped: bool,
    },
    LimbStates {
        frame: String,
        timestamp: SystemTime,
        arm_names: Vec<String>,
        joints_per_arm: Vec<u32>,
        joint_positions: Vec<f64>,
        grasp_points: Vec<GraspPoint>,
        gripper_names: Vec<String>,
        gripper_openings: Vec<f64>,
    },
    Transforms(MovingMessage),
    LiftSetpoint {
        timestamp: SystemTime,
        positions: [f64; 1],
        velocities: [f64; 1],
        efforts: Vec<f64>,
    },
    LiftStates {
        timestamp: SystemTime,
        joint_position: f64,
        joint_velocity: f64,
    },
}

/// A grasp point as each generated item of grasp points holds it.
#[derive(Debug, PartialEq)]
pub struct GraspPoint {
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// A message, and the topic whose build built it.
#[derive(Debug)]
pub struct Payload {
    built_by: &'static str,
    message: Message,
}

pub type TopicPublisher = node_test_support::generated::TopicPublisher<Payload>;

/// The members of a node whose subscriptions carry the messages queued on them, each once, and
/// whose actions and service decide the goals and the requests queued on them, once each, each
/// recording how it decided and how each goal it accepted ended.
#[derive(Default)]
pub struct Members {
    left_joint_commands: Mutex<Vec<leader_left_arm::joint_setpoints::Message>>,
    right_joint_commands: Mutex<Vec<leader_right_arm::joint_setpoints::Message>>,
    left_pose_commands: Mutex<Vec<leader_left_arm_pose::pose_setpoints::Message>>,
    right_pose_commands: Mutex<Vec<leader_right_arm_pose::pose_setpoints::Message>>,
    left_gripper_commands: Mutex<Vec<leader_left_gripper::gripper_setpoints::Message>>,
    right_gripper_commands: Mutex<Vec<leader_right_gripper::gripper_setpoints::Message>>,
    left_joint_states: Mutex<Vec<left_arm::joint_states::Message>>,
    right_joint_states: Mutex<Vec<right_arm::joint_states::Message>>,
    left_gripper_states: Mutex<Vec<left_gripper::gripper_states::Message>>,
    right_gripper_states: Mutex<Vec<right_gripper::gripper_states::Message>>,
    governor_controls: Mutex<Vec<governor_control::Message>>,
    lift_joint_states: Mutex<Vec<lift::joint_states::Message>>,
    joint_move_goals: Mutex<Vec<move_arm_joints::GoalRequestData>>,
    joint_move_decisions: Decisions<move_arm_joints::FailureKind>,
    joint_move_ends: move_arm_joints::Ends,
    arm_move_goals: Mutex<Vec<move_arm::GoalRequestData>>,
    arm_move_decisions: Decisions<move_arm::FailureKind>,
    arm_move_ends: move_arm::Ends,
    gripper_move_goals: Mutex<Vec<move_gripper::GoalRequestData>>,
    gripper_move_decisions: Decisions<move_gripper::FailureKind>,
    gripper_move_ends: move_gripper::Ends,
    path_goals: Mutex<Vec<execute_joint_path::GoalRequestData>>,
    path_decisions: Decisions<execute_joint_path::FailureKind>,
    path_ends: execute_joint_path::Ends,
    ready_goals: Mutex<Vec<move_to_ready::GoalRequestData>>,
    ready_decisions: Decisions<move_to_ready::FailureKind>,
    ready_ends: move_to_ready::Ends,
    home_goals: Mutex<Vec<move_to_home::GoalRequestData>>,
    home_decisions: Decisions<move_to_home::FailureKind>,
    home_ends: move_to_home::Ends,
    lift_goals: Mutex<Vec<move_lift::GoalRequestData>>,
    lift_decisions: Decisions<move_lift::FailureKind>,
    lift_ends: move_lift::Ends,
    plan_checks: Mutex<Vec<check_arm_move::RequestData>>,
    plan_check_answers: check_arm_move::Answers,
    limb_name_asks: Mutex<Vec<get_limb_names::Request>>,
    limb_name_answers: Record<get_limb_names::Response>,
}

pub type NodeRunner = node_test_support::generated::NodeRunner<Members, Payload>;

/// The first message published on `topic` through `runner`, taken, which `topic`'s own build
/// built.
fn first_on(runner: &NodeRunner, topic: &str) -> Message {
    let mut published = runner.published.lock().expect("an unpoisoned lock");
    let at = published
        .iter()
        .position(|(on, _)| *on == topic)
        .unwrap_or_else(|| panic!("a message on {topic}"));
    let (_, Payload { built_by, message }) = published.remove(at);
    assert_eq!(built_by, topic, "the build of the slot it goes out on");
    message
}

/// A topic the node publishes on: its build of a message of `$field`s, the `$variant` of
/// [`Message`], and its publisher; and its `$item`s.
macro_rules! emitted {
    ($topic:ident ($($field:ident: $type:ty),*) => $variant:ident $(, $item:item)*) => {
        pub mod $topic {
            use crate::node_macros_tests::{Message, NodeRunner, Payload, Result, TopicPublisher};

            pub const TOPIC: &str = module_path!();

            $($item)*

            #[allow(clippy::too_many_arguments)]
            pub fn build_message($($field: $type),*) -> Result<Payload> {
                Ok(Payload {
                    built_by: TOPIC,
                    message: Message::$variant { $($field),* },
                })
            }

            pub async fn declare_publisher(runner: &NodeRunner) -> Result<TopicPublisher> {
                runner.declared(TOPIC)
            }
        }
    };
}

/// A topic the node subscribes to: the fields of its message, and its subscription to the
/// messages the runner queues on `$queued`, held open after them, as a slot whose peer stopped
/// sending.
macro_rules! subscribed {
    ($topic:ident: $queued:ident { $($field:ident: $type:ty),* $(,)? }) => {
        pub mod $topic {
            use crate::node_macros_tests::{NodeRunner, Result, Subscription};

            pub struct Message {
                $(pub $field: $type),*
            }

            pub async fn subscribe(runner: &NodeRunner) -> Result<Subscription<(), Message>> {
                Ok(Subscription::held_open(&runner.members.$queued))
            }
        }
    };
}

/// The pairing slots of one kind, each a module of its own: the topic it publishes on, and the
/// topic it subscribes to, whose messages the runner queues on `$queued`.
macro_rules! slots {
    ($($slot:ident: $queued:ident),* => $emitted:ident $fields:tt => $variant:ident, $subscribed:ident $message:tt) => {
        $(pub mod $slot {
            emitted!($emitted $fields => $variant);
            subscribed!($subscribed: $queued $message);
        })*
    };
}

slots! {
    left_arm: left_joint_states, right_arm: right_joint_states =>
    joint_setpoints (
        timestamp: std::time::SystemTime,
        positions: Vec<f64>,
        velocities: Vec<f64>,
        efforts: Vec<f64>
    ) => Joints,
    joint_states {
        timestamp: std::time::SystemTime,
        positions: Vec<f64>,
        velocities: Vec<f64>,
    }
}

slots! {
    left_gripper: left_gripper_states, right_gripper: right_gripper_states =>
    gripper_setpoints (timestamp: std::time::SystemTime, opening: f64, max_effort: f64) => Opening,
    gripper_states { opening: f64, effort: f64, max_effort: f64 }
}

slots! {
    leader_left_arm: left_joint_commands, leader_right_arm: right_joint_commands =>
    joint_states (
        timestamp: std::time::SystemTime,
        positions: Vec<f64>,
        velocities: Vec<f64>,
        efforts: Vec<f64>
    ) => Joints,
    joint_setpoints { positions: Vec<f64> }
}

slots! {
    leader_left_gripper: left_gripper_commands, leader_right_gripper: right_gripper_commands =>
    gripper_states (
        timestamp: std::time::SystemTime,
        opening: f64,
        effort: f64,
        max_effort: f64
    ) => Aperture,
    gripper_setpoints { opening: f64, max_effort: f64 }
}

slots! {
    leader_left_arm_pose: left_pose_commands, leader_right_arm_pose: right_pose_commands =>
    pose_states (
        frame: String,
        timestamp: std::time::SystemTime,
        position: [f64; 3],
        orientation: [f64; 4]
    ) => Pose,
    pose_setpoints {
        frame: Option<String>,
        timestamp: Option<std::time::SystemTime>,
        position: [f64; 3],
        orientation: [f64; 4],
    }
}

emitted! {
    collision_status (
        timestamp: std::time::SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttled: bool,
        stopped: bool
    ) => Status
}

emitted! {
    limb_states (
        frame: String,
        timestamp: std::time::SystemTime,
        arm_names: Vec<String>,
        joints_per_arm: Vec<u32>,
        joint_positions: Vec<f64>,
        grasp_points: Vec<MessageGraspPointsItem>,
        gripper_names: Vec<String>,
        gripper_openings: Vec<f64>
    ) => LimbStates,
    pub use crate::node_macros_tests::GraspPoint as MessageGraspPointsItem;
}

subscribed! {
    governor_control: governor_controls {
        collision_governor_enabled: bool,
        d_stop: f64,
        d_safe: f64,
        max_stream_ee_velocity_m_s: f64,
        max_gripper_rate_frac_s: f64,
    }
}

/// The lift's pairing slot: its command, which names the slot's link id, and its measured
/// state.
pub mod lift {
    emitted!(joint_setpoints (
        timestamp: std::time::SystemTime,
        positions: [f64; 1],
        velocities: [f64; 1],
        efforts: Vec<f64>
    ) => LiftSetpoint, pub const LINK_ID: &str = "lift";);

    subscribed!(joint_states: lift_joint_states {
        timestamp: std::time::SystemTime,
        positions: [f64; 1],
        velocities: [f64; 1],
    });
}

emitted! {
    lift_states (
        timestamp: std::time::SystemTime,
        joint_position: f64,
        joint_velocity: f64
    ) => LiftStates
}

/// The node's payload of a message of transforms, and the topic of its publisher.
pub mod transforms {
    use crate::node_macros_tests::{Message, Payload, Result};

    pub const TOPIC: &str = module_path!();

    pub fn payload(message: frame_tree::MovingMessage) -> Result<Payload> {
        Ok(Payload {
            built_by: TOPIC,
            message: Message::Transforms(message),
        })
    }
}

/// The failure kinds of a member the tests answer in, each by the name peppy or its contract
/// gives it.
macro_rules! failure_kinds {
    () => {
        #[derive(Debug, PartialEq)]
        pub enum FailureKind {
            Rejected,
            PreconditionFailed,
            ResourceUnavailable,
            AttemptFailed,
            Timeout,
            LeaderStreaming,
            Unreachable,
        }

        impl FailureKind {
            pub fn parse(name: &str) -> Option<Self> {
                [
                    ("rejected", Self::Rejected),
                    ("precondition_failed", Self::PreconditionFailed),
                    ("resource_unavailable", Self::ResourceUnavailable),
                    ("attempt_failed", Self::AttemptFailed),
                    ("timeout", Self::Timeout),
                    ("leader_streaming", Self::LeaderStreaming),
                    ("unreachable", Self::Unreachable),
                ]
                .into_iter()
                .find_map(|(kind_name, kind)| (kind_name == name).then_some(kind))
            }
        }
    };
}

/// An action the node exposes: its goals' requests and the items of its result (`$item`s), its
/// failure kinds, the result a goal ends with (`$field`s), the context of a goal, which records
/// how the goal ends, and its handle, which decides each goal the runner queues on `$queued`
/// once, recording each decision on `$decided` and how each goal it accepts ends on `$ended`.
macro_rules! action {
    (
        $action:ident,
        $queued:ident,
        $decided:ident,
        $ended:ident,
        { $($item:item)* }
        result { $($field:ident: $type:ty),* $(,)? }
    ) => {
        pub mod $action {
            use std::sync::Arc;

            use crate::node_macros_tests::{CancelCause, NodeRunner, QueuedGoals, Record, Result, Seen};

            $($item)*

            failure_kinds!();

            /// The result a goal ends with, field for field.
            #[derive(Debug, PartialEq)]
            pub struct GoalResult {
                $(pub $field: $type),*
            }

            /// How each goal of the action ended.
            pub type Ends = Record<Seen<GoalResult, FailureKind>>;

            pub type GoalRequest = crate::node_macros_tests::GoalRequest<GoalRequestData>;

            pub type GoalDecision = crate::node_macros_tests::GoalDecision<FailureKind>;

            #[derive(Default)]
            pub struct GoalContext {
                pub cancel: Option<String>,
                pub ends: Ends,
            }

            impl GoalContext {
                fn saw(&self, end: Seen<GoalResult, FailureKind>) -> Result<()> {
                    self.ends.lock().expect("an unpoisoned lock").push(end);
                    Ok(())
                }

                pub fn cancel_cause(&self) -> Option<CancelCause> {
                    self.cancel.clone().map(CancelCause)
                }

                pub async fn complete(&self, $($field: $type),*) -> Result<()> {
                    self.saw(Seen::Completed(GoalResult { $($field),* }))
                }

                pub async fn complete_cancelled(
                    &self,
                    reason: impl Into<String>,
                    $($field: $type),*
                ) -> Result<()> {
                    self.saw(Seen::Cancelled(reason.into(), GoalResult { $($field),* }))
                }

                pub async fn fail(&self, kind: FailureKind, message: impl Into<String>) -> Result<()> {
                    self.saw(Seen::Failed(kind, message.into()))
                }
            }

            pub struct ActionHandle {
                goals: QueuedGoals<GoalRequestData, FailureKind>,
                ends: Ends,
            }

            impl ActionHandle {
                pub async fn expose(runner: &NodeRunner) -> Result<Self> {
                    Ok(Self {
                        goals: QueuedGoals::new(&runner.members.$queued, &runner.members.$decided),
                        ends: Arc::clone(&runner.members.$ended),
                    })
                }

                /// The context of the next goal the decider accepts, deciding each queued goal
                /// in turn; none once every queued goal is decided.
                pub async fn handle_goal_next_request<F>(
                    &mut self,
                    decider: F,
                ) -> Result<Option<GoalContext>>
                where
                    F: Fn(&GoalRequest) -> Result<GoalDecision>,
                {
                    let accepted = self.goals.decide_next(decider)?;
                    Ok(accepted.then(|| GoalContext {
                        cancel: None,
                        ends: Arc::clone(&self.ends),
                    }))
                }
            }
        }
    };
}

action!(move_arm_joints, joint_move_goals, joint_move_decisions, joint_move_ends, {
    pub struct GoalRequestData {
        pub arm_name: String,
        pub joint_positions: [f64; 7],
        pub duration_s: f64,
        pub settle_tolerances_rad: [f64; 7],
        pub settle_timeout_s: f64,
        pub contact_gap_m: f64,
    }
} result { final_joint_positions: [f64; 7], ended_on_contact: bool, action_time: f64 });

action!(move_arm, arm_move_goals, arm_move_decisions, arm_move_ends, {
    pub struct GoalTarget {
        pub frame: Option<String>,
        pub timestamp: Option<std::time::SystemTime>,
        pub position: [f64; 3],
        pub orientation: Option<[f64; 4]>,
    }

    pub struct GoalRequestData {
        pub arm_name: String,
        pub target: GoalTarget,
        pub duration_s: f64,
        pub settle_position_tolerance_m: f64,
        pub settle_orientation_tolerance_rad: f64,
        pub settle_timeout_s: f64,
        pub contact_gap_m: f64,
    }

    #[derive(Debug, PartialEq)]
    pub struct MoveArmResultFinalPose {
        pub frame: String,
        pub timestamp: std::time::SystemTime,
        pub position: [f64; 3],
        pub orientation: [f64; 4],
    }
} result { final_pose: MoveArmResultFinalPose, ended_on_contact: bool, action_time: f64 });

action!(move_gripper, gripper_move_goals, gripper_move_decisions, gripper_move_ends, {
    pub struct GoalRequestData {
        pub gripper_name: String,
        pub opening: f64,
        pub max_effort: f64,
        pub settle_timeout_s: f64,
    }
} result { settled: bool, final_opening: f64, action_time: f64 });

action!(execute_joint_path, path_goals, path_decisions, path_ends, {
    pub struct GoalArmsItemWaypointsItem {
        pub joint_positions: [f64; 7],
    }

    pub struct GoalArmsItem {
        pub arm_name: String,
        pub waypoints: Vec<GoalArmsItemWaypointsItem>,
        pub expected_start_joint_positions: Vec<f64>,
        pub settle_tolerances_rad: [f64; 7],
    }

    pub struct GoalRequestData {
        pub arms: Vec<GoalArmsItem>,
        pub duration_s: f64,
        pub settle_timeout_s: f64,
        pub contact_gap_m: f64,
    }

    #[derive(Debug, PartialEq)]
    pub struct ExecuteJointPathResultArmsItem {
        pub arm_name: String,
        pub final_joint_positions: [f64; 7],
        pub ended_on_contact: bool,
    }
} result { arms: Vec<ExecuteJointPathResultArmsItem>, action_time: f64 });

action!(move_to_ready, ready_goals, ready_decisions, ready_ends, {
    pub struct GoalRequestData {
        pub duration_s: f64,
    }

    pub use crate::node_macros_tests::GraspPoint as MoveToReadyResultGraspPointsItem;
} result {
    frame: String,
    timestamp: std::time::SystemTime,
    arm_names: Vec<String>,
    grasp_points: Vec<MoveToReadyResultGraspPointsItem>,
});

action!(move_to_home, home_goals, home_decisions, home_ends, {
    pub struct GoalRequestData {
        pub duration_s: f64,
    }

    pub use crate::node_macros_tests::GraspPoint as MoveToHomeResultGraspPointsItem;
} result {
    frame: String,
    timestamp: std::time::SystemTime,
    arm_names: Vec<String>,
    grasp_points: Vec<MoveToHomeResultGraspPointsItem>,
});

action!(move_lift, lift_goals, lift_decisions, lift_ends, {
    pub struct GoalRequestData {
        pub joint_position: f64,
        pub duration_s: f64,
        pub settle_tolerance_m: f64,
        pub settle_timeout_s: f64,
    }
} result { final_joint_position: f64, action_time: f64 });

/// The cancel signal of each goal context of the `$action`s, whose handlers await their caller's
/// cancel: it resolves once the caller has cancelled the goal, and never before.
macro_rules! awaits_cancel {
    ($($action:ident),*) => {
        $(impl $action::GoalContext {
            pub async fn cancel_signal(&self) {
                if self.cancel.is_none() {
                    std::future::pending::<()>().await;
                }
            }
        })*
    };
}

awaits_cancel!(execute_joint_path, move_to_ready, move_to_home);

/// limb_motion's check_arm_move: its requests' fields, its response and its error reply; it
/// answers each request the runner queues on `plan_checks`, recording each answer on
/// `plan_check_answers`, then the node stops.
pub mod check_arm_move {
    use crate::node_macros_tests::{NodeRunner, Record, Result, take_queued};

    failure_kinds!();

    pub struct CheckArmMoveTarget {
        pub frame: Option<String>,
        pub timestamp: Option<std::time::SystemTime>,
        pub position: [f64; 3],
        pub orientation: Option<[f64; 4]>,
    }

    pub struct RequestData {
        pub arm_name: String,
        pub target: CheckArmMoveTarget,
        pub duration_s: f64,
    }

    pub struct Request {
        pub data: RequestData,
    }

    #[derive(Debug, PartialEq)]
    pub struct Response {
        reachable: bool,
        reason: String,
        duration_s: f64,
    }

    impl Response {
        pub fn new(reachable: bool, reason: String, duration_s: f64) -> Self {
            Self {
                reachable,
                reason,
                duration_s,
            }
        }
    }

    #[derive(Debug, PartialEq)]
    pub struct Failure {
        kind: FailureKind,
        message: String,
    }

    impl Failure {
        pub fn new(kind: FailureKind, message: impl Into<String>) -> Self {
            Self {
                kind,
                message: message.into(),
            }
        }
    }

    /// The answer of each request, in order.
    pub type Answers = Record<std::result::Result<Response, Failure>>;

    pub async fn handle_requests<F>(runner: &NodeRunner, handler: F) -> Result<()>
    where
        F: Fn(Request) -> std::result::Result<Response, Failure>,
    {
        for data in take_queued(&runner.members.plan_checks) {
            let answer = handler(Request { data });
            runner
                .members
                .plan_check_answers
                .lock()
                .expect("an unpoisoned lock")
                .push(answer);
        }
        runner.stopped.cancel();
        Ok(())
    }
}

/// limb_state's get_limb_names: its response; it answers each request the runner queues on
/// `limb_name_asks`, recording each answer on `limb_name_answers`, then the node stops.
pub mod get_limb_names {
    use crate::node_macros_tests::{NodeRunner, Result, take_queued};

    pub struct Request;

    #[derive(Debug, PartialEq)]
    pub struct Response {
        pub arm_names: Vec<String>,
        pub joints_per_arm: Vec<u32>,
        pub gripper_names: Vec<String>,
    }

    impl Response {
        pub fn new(
            arm_names: Vec<String>,
            joints_per_arm: Vec<u32>,
            gripper_names: Vec<String>,
        ) -> Self {
            Self {
                arm_names,
                joints_per_arm,
                gripper_names,
            }
        }
    }

    pub struct Failure;

    pub async fn handle_requests<F>(runner: &NodeRunner, handler: F) -> Result<()>
    where
        F: Fn(Request) -> std::result::Result<Response, Failure>,
    {
        for request in take_queued(&runner.members.limb_name_asks) {
            if let Ok(answer) = handler(request) {
                runner
                    .members
                    .limb_name_answers
                    .lock()
                    .expect("an unpoisoned lock")
                    .push(answer);
            }
        }
        runner.stopped.cancel();
        Ok(())
    }
}

pub mod runtime {
    pub use super::CancellationToken;
}

/// A node's generated parameters: the fields arm_params! reads.
pub struct Parameters {
    pub control_rate_hz: u32,
    pub follower_state_rate_hz: u32,
    pub max_joint_velocity_rad_s_1: f64,
    pub max_joint_velocity_rad_s_2: f64,
    pub max_joint_velocity_rad_s_3: f64,
    pub max_joint_velocity_rad_s_4: f64,
    pub max_joint_velocity_rad_s_5: f64,
    pub max_joint_velocity_rad_s_6: f64,
    pub max_joint_velocity_rad_s_7: f64,
    pub max_joint_acceleration_rad_s2_1: f64,
    pub max_joint_acceleration_rad_s2_2: f64,
    pub max_joint_acceleration_rad_s2_3: f64,
    pub max_joint_acceleration_rad_s2_4: f64,
    pub max_joint_acceleration_rad_s2_5: f64,
    pub max_joint_acceleration_rad_s2_6: f64,
    pub max_joint_acceleration_rad_s2_7: f64,
    pub max_stream_ee_velocity_m_s: f64,
    pub start_tolerance_rad: f64,
    pub stop_answer_timeout_s: f64,
    pub velocity_filter_cutoff_hz: f64,
    pub upstream_mode: String,
    pub d_stop_m: f64,
    pub d_safe_m: f64,
    pub max_gripper_rate_frac_s: f64,
    pub collision_governor_enabled: bool,
    pub cache_window_s: f64,
    pub lookup_timeout_s: f64,
}

/// The node's wrapper of a generated goal context.
pub struct Generated<C>(pub C);

mod config {
    crate::arm_params!();
}

mod port {
    use super::{
        collision_status, leader_left_arm, leader_left_arm_pose, leader_left_gripper,
        leader_right_arm, leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper,
        limb_states, right_arm, right_gripper, transforms,
    };

    control_core::messaging!(Peppy);

    crate::arm_port! {
        messaging: Peppy,
        arm_setpoints: [left_arm::joint_setpoints, right_arm::joint_setpoints],
        gripper_setpoints: [left_gripper::gripper_setpoints, right_gripper::gripper_setpoints],
        arm_states: [leader_left_arm::joint_states, leader_right_arm::joint_states],
        gripper_states: [leader_left_gripper::gripper_states, leader_right_gripper::gripper_states],
        arm_pose_states: [leader_left_arm_pose::pose_states, leader_right_arm_pose::pose_states],
        status: collision_status,
        limb_states: limb_states,
        transforms: transforms::payload,
    }
}

mod streams {
    use super::{
        governor_control, leader_left_arm, leader_left_arm_pose, leader_left_gripper,
        leader_right_arm, leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper,
        lift, right_arm, right_gripper,
    };

    crate::arm_listeners! {
        joint_commands: [leader_left_arm::joint_setpoints, leader_right_arm::joint_setpoints],
        pose_commands: [leader_left_arm_pose::pose_setpoints, leader_right_arm_pose::pose_setpoints],
        gripper_commands: [
            leader_left_gripper::gripper_setpoints,
            leader_right_gripper::gripper_setpoints,
        ],
        joint_states: [left_arm::joint_states, right_arm::joint_states],
        gripper_states: [left_gripper::gripper_states, right_gripper::gripper_states],
        governor_controls: governor_control,
    }

    crate::lift_listener! {
        joint_states: lift::joint_states,
    }
}

mod lift_port {
    use super::{lift, lift_states};

    use super::port::Peppy;

    crate::lift_port! {
        messaging: Peppy,
        setpoints: lift::joint_setpoints,
        states: lift_states,
    }
}

mod actions {
    use super::{
        check_arm_move, execute_joint_path, move_arm, move_arm_joints, move_gripper, move_lift,
        move_to_home, move_to_ready,
    };

    use super::Generated;

    crate::arm_move_handlers! {
        context: Generated,
        move_arm_joints: move_arm_joints,
        move_arm: move_arm,
        check_arm_move: check_arm_move,
    }

    crate::gripper_move_handler! {
        context: Generated,
        move_gripper: move_gripper,
    }

    crate::joint_path_handler! {
        context: Generated,
        execute_joint_path: execute_joint_path,
    }

    crate::posture_handlers! {
        context: Generated,
        clock: node_test_support::shared_runtime_clock,
        move_to_ready: [move_to_ready, MoveToReadyResultGraspPointsItem],
        move_to_home: [move_to_home, MoveToHomeResultGraspPointsItem],
    }

    crate::lift_move_handler! {
        context: Generated,
        clock: node_test_support::runtime_clock,
        move_lift: move_lift,
    }
}

mod services {
    use super::get_limb_names;

    crate::limb_names_handler! {
        get_limb_names: get_limb_names,
    }
}

// get_limb_names answers the arms' names, the joints of each arm and the grippers' names, in
// place order.
#[tokio::test]
async fn get_limb_names_answers_the_limb_tables_in_place_order() {
    let runner = Arc::new(NodeRunner::default());
    runner
        .members
        .limb_name_asks
        .lock()
        .expect("an unpoisoned lock")
        .push(get_limb_names::Request);
    services::serve_limb_names(Arc::clone(&runner)).await;
    assert_eq!(
        *runner
            .members
            .limb_name_answers
            .lock()
            .expect("an unpoisoned lock"),
        [get_limb_names::Response {
            arm_names: vec!["left_arm".to_owned(), "right_arm".to_owned()],
            joints_per_arm: vec![7, 7],
            gripper_names: vec!["left_gripper".to_owned(), "right_gripper".to_owned()],
        }]
    );
}

/// The robot frame of the handlers' tests: the robot frame of [`placer_on_a_moving_mount`]'s
/// tree, which holds the frame `mount` 1 m above it at [`measured_at`] and 1.5 m above it at the
/// latest time it holds.
const ROBOT_FRAME: &str = "base_link";

/// Each arm's slots of the port, by topic, the left arm's first: its setpoint, its measured
/// joints, its grasp pose, its gripper's setpoint and its gripper's measured state.
const ARM_SLOTS: PerArm<[&str; 5], ARMS> = PerArm::new([
    [
        left_arm::joint_setpoints::TOPIC,
        leader_left_arm::joint_states::TOPIC,
        leader_left_arm_pose::pose_states::TOPIC,
        left_gripper::gripper_setpoints::TOPIC,
        leader_left_gripper::gripper_states::TOPIC,
    ],
    [
        right_arm::joint_setpoints::TOPIC,
        leader_right_arm::joint_states::TOPIC,
        leader_right_arm_pose::pose_states::TOPIC,
        right_gripper::gripper_setpoints::TOPIC,
        leader_right_gripper::gripper_states::TOPIC,
    ],
]);

/// The orientation [x, y, z, w] of a half turn about +z.
const HALF_TURN: [f64; 4] = [0.0, 0.0, 1.0, 0.0];

/// Each arm's joint velocities as the tests measure them.
const VELOCITIES: PerArm<JointVec, ARMS> = PerArm::new([[0.01; ARM_DOF], [0.02; ARM_DOF]]);

/// Each gripper's state as the tests measure it, each field a value of its own.
const GRIPPERS: PerArm<GripperState, ARMS> = PerArm::new([
    GripperState {
        fraction: 0.5,
        effort: 3.0,
        max_effort: 40.0,
    },
    GripperState {
        fraction: 0.625,
        effort: 4.0,
        max_effort: 50.0,
    },
]);

/// Settle tolerances of a joint goal, one value per joint.
const TOLERANCES: JointVec = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];

/// The reason a goal's caller cancelled it, and the reason a goal ended cancelled.
const CANCEL: &str = "the caller cancelled";
const STOPPED: &str = "the robot stop ended the move";

/// The words of a plan that reaches no target.
const UNREACHABLE: &str = "no plan reaches the target";

// Each parameter, of a value no other parameter of its type holds, lands
// in the field of its name, and each joint's caps in its place in joint
// order.
#[test]
fn each_generated_parameter_lands_in_the_field_of_its_name() {
    let given = Parameters {
        control_rate_hz: 1,
        follower_state_rate_hz: 2,
        max_joint_velocity_rad_s_1: 3.0,
        max_joint_velocity_rad_s_2: 4.0,
        max_joint_velocity_rad_s_3: 5.0,
        max_joint_velocity_rad_s_4: 6.0,
        max_joint_velocity_rad_s_5: 7.0,
        max_joint_velocity_rad_s_6: 8.0,
        max_joint_velocity_rad_s_7: 9.0,
        max_joint_acceleration_rad_s2_1: 10.0,
        max_joint_acceleration_rad_s2_2: 11.0,
        max_joint_acceleration_rad_s2_3: 12.0,
        max_joint_acceleration_rad_s2_4: 13.0,
        max_joint_acceleration_rad_s2_5: 14.0,
        max_joint_acceleration_rad_s2_6: 15.0,
        max_joint_acceleration_rad_s2_7: 16.0,
        max_stream_ee_velocity_m_s: 17.0,
        start_tolerance_rad: 18.0,
        stop_answer_timeout_s: 19.0,
        velocity_filter_cutoff_hz: 20.0,
        upstream_mode: "pose".to_string(),
        d_stop_m: 21.0,
        d_safe_m: 22.0,
        max_gripper_rate_frac_s: 23.0,
        collision_governor_enabled: true,
        cache_window_s: 24.0,
        lookup_timeout_s: 25.0,
    };
    let ArmParams {
        control_rate_hz,
        follower_state_rate_hz,
        max_joint_velocity_rad_s,
        max_joint_acceleration_rad_s2,
        max_stream_ee_velocity_m_s,
        start_tolerance_rad,
        stop_answer_timeout_s,
        velocity_filter_cutoff_hz,
        upstream_mode,
        d_stop_m,
        d_safe_m,
        max_gripper_rate_frac_s,
        collision_governor_enabled,
        cache_window_s,
        lookup_timeout_s,
    } = config::arm_params(&given);
    assert_eq!([control_rate_hz, follower_state_rate_hz], [1, 2]);
    assert_eq!(
        max_joint_velocity_rad_s,
        [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    );
    assert_eq!(
        max_joint_acceleration_rad_s2,
        [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    );
    assert_eq!(
        [
            max_stream_ee_velocity_m_s,
            start_tolerance_rad,
            stop_answer_timeout_s,
            velocity_filter_cutoff_hz,
            d_stop_m,
            d_safe_m,
            max_gripper_rate_frac_s,
            cache_window_s,
            lookup_timeout_s,
        ],
        [17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0]
    );
    assert_eq!(upstream_mode, "pose");
    assert!(collision_governor_enabled);
}

fn secs(seconds: f64) -> Duration {
    Duration::from_secs_f64(seconds)
}

/// The contact gap of `gap_m` meters.
fn gap(gap_m: f64) -> ContactGap {
    ContactGap::of(PositiveFinite::parse(gap_m).expect("a gap above 0"))
}

// The port sends each output of the coordination loop on its own slot, the left arm's on the
// left slot and the right arm's on the right, each message built by its slot's build: in pose
// mode, with both arms measured at their poses and both grippers measured, each gripper moved by
// a goal, the loop's ticks on the node's clock send each arm's held setpoint and its measured
// joints, its grasp pose in the robot frame at the time of its joints, each gripper's setpoint
// and its measured state, the governor's readout, limb_states with each field of the snapshot,
// and the transforms of the joints, which the robot's tree takes as the instance the processor
// names publishes them.
#[tokio::test(start_paused = true)]
async fn the_port_sends_each_output_of_the_loop_on_its_slot_field_for_field() {
    const TARGETS: [f64; ARMS] = [0.4375, 0.5625];
    const CAPS: [f64; ARMS] = [20.0, 30.0];
    let now_ns = ns(measured_at()) + 20 * NANOS_PER_MILLI;
    RUNTIME_NS.set(now_ns);
    let (ticks, feed) = NodeClock::simulation();
    feed.tick(u64::try_from(now_ns).expect("a time after the epoch"));
    let launch = ArmLaunch::parse(&ArmParams {
        upstream_mode: "pose".to_owned(),
        ..arm_params()
    })
    .expect("the tests' launch in pose mode");
    let period_ns = i64::try_from(launch.cycle_period.as_nanos()).expect("a period in i64 ns");
    let Bringup {
        governor,
        planners,
        channels,
        requests,
        path_checks,
        governor_config,
        run_config,
        stamping,
        meshes: _meshes,
        ends,
        ..
    } = bringup(
        driven(V2),
        &launch,
        LoopTime::node(runtime_clock, ticks),
        UNIX_EPOCH,
    )
    .expect("v2 brings up");
    for arm in PerArm::<(), ARMS>::ids() {
        ends.measured[arm].send_replace(Some(ArmState {
            positions: BOTH_HELD[arm],
            velocities: VELOCITIES[arm],
            timestamp: measured_at(),
        }));
        ends.gripper_states[arm].send_replace(Some(GRIPPERS[arm]));
    }
    // Once the loop waits after its first tick, the gripper goals are queued and both clocks step
    // one period on: the loop takes the goals on its second tick.
    let move_grippers = async {
        tokio::time::sleep(launch.cycle_period / 2).await;
        for arm in PerArm::<(), ARMS>::ids() {
            let goal = GripperGoal {
                opening: TARGETS[arm.place()],
                effort: EffortCap::Named(Some(CAPS[arm.place()])),
                settle_timeout: secs(5.0),
                travel_timeout: None,
                reply: GripperReply::MoveGripper(Box::new(Generated(
                    move_gripper::GoalContext::default(),
                ))),
                move_slot: Admitted::claim(&ends.gripper_move_slots[arm]).expect("a free gripper"),
            };
            ends.gripper_goals[arm]
                .try_send(goal)
                .unwrap_or_else(|_| panic!("room for the goal of {}", arm_name(arm)));
        }
        RUNTIME_NS.set(now_ns + period_ns);
        feed.tick(u64::try_from(now_ns + period_ns).expect("a time after the epoch"));
    };
    let runner = NodeRunner::default();
    let tree = Arc::new(
        RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0"),
    );
    let publishers: Publishers<port::Port> = port::publishers(
        &runner,
        stamping,
        Arc::clone(&tree),
        runner.publisher(transforms::TOPIC),
    )
    .await
    .expect("the port's publishers");
    tokio::join!(
        coordinator::run(
            publishers,
            governor,
            planners,
            channels,
            None::<Lift<NoLift>>,
            requests,
            path_checks,
            governor_config,
            run_config,
            tokio::time::sleep(launch.cycle_period * 3 / 2),
        ),
        move_grippers,
    );

    let now = wire_from_ns(now_ns);
    let robot_frame = driven(V2).description().root_link();
    let Message::LimbStates {
        frame,
        timestamp,
        arm_names,
        joints_per_arm,
        joint_positions,
        grasp_points,
        gripper_names,
        gripper_openings,
    } = first_on(&runner, limb_states::TOPIC)
    else {
        panic!("limb_states");
    };
    assert_eq!((frame.as_str(), timestamp), (robot_frame, measured_at()));
    assert_eq!(arm_names, ["left_arm", "right_arm"]);
    assert_eq!(joints_per_arm, [ARM_DOF as u32; ARMS]);
    assert_eq!(
        joint_positions,
        [BOTH_HELD[LEFT], BOTH_HELD[RIGHT]].concat()
    );
    assert_eq!(gripper_names, ["left_gripper", "right_gripper"]);
    assert_eq!(
        gripper_openings,
        [GRIPPERS[LEFT].fraction, GRIPPERS[RIGHT].fraction]
    );
    for arm in [LEFT, RIGHT] {
        let [setpoints, states, poses, gripper_setpoints, gripper_states] = ARM_SLOTS[arm];
        let joints = |velocities: JointVec| Message::Joints {
            timestamp: now,
            positions: BOTH_HELD[arm].to_vec(),
            velocities: velocities.to_vec(),
            efforts: Vec::new(),
        };
        assert_eq!(first_on(&runner, setpoints), joints([0.0; ARM_DOF]));
        assert_eq!(first_on(&runner, states), joints(VELOCITIES[arm]));
        let grasp = &grasp_points[arm.place()];
        assert_eq!(
            first_on(&runner, poses),
            Message::Pose {
                frame: robot_frame.to_owned(),
                timestamp: measured_at(),
                position: grasp.position,
                orientation: grasp.orientation,
            }
        );
        assert_eq!(
            first_on(&runner, gripper_setpoints),
            Message::Opening {
                timestamp: wire_from_ns(now_ns + period_ns),
                opening: TARGETS[arm.place()],
                max_effort: CAPS[arm.place()],
            }
        );
        let GripperState {
            fraction,
            effort,
            max_effort,
        } = GRIPPERS[arm];
        assert_eq!(
            first_on(&runner, gripper_states),
            Message::Aperture {
                timestamp: now,
                opening: fraction,
                effort,
                max_effort,
            }
        );
    }
    let Message::Status {
        timestamp,
        distance,
        link_a,
        link_b,
        throttled,
        stopped,
    } = first_on(&runner, collision_status::TOPIC)
    else {
        panic!("collision_status");
    };
    assert_eq!((timestamp, throttled, stopped), (now, false, false));
    assert!(
        distance > 0.0 && !link_a.is_empty() && !link_b.is_empty(),
        "{distance} m between {link_a:?} and {link_b:?}"
    );
    let Message::Transforms(moved) = first_on(&runner, transforms::TOPIC) else {
        panic!("transforms");
    };
    assert_eq!(moved.timestamp, measured_at());
    assert!(!moved.transforms.is_empty(), "the transforms of the joints");
    let later = MovingMessage {
        timestamp: measured_at() + Duration::from_millis(1),
        ..moved.clone()
    };
    tree.take_moving(&measured_by(BOUND_CORE_NODE, BOUND_INSTANCE_ID), &later)
        .expect("the tree takes the instance's next transforms");
    for record in &moved.transforms {
        let frame = |name: &str| FrameName::parse(name).expect("a frame name");
        tree.lookup_within(
            &frame(&record.frame),
            &frame(&record.child_frame),
            LookupTime::Latest,
            Duration::ZERO,
        )
        .await
        .expect("one publisher of each transform, the instance");
    }
}

// The port declares each slot's publisher under its own output's name: a port whose declare of
// one slot's publisher the runtime refuses gives no publishers, and logs that one declare under
// the name of the slot's output.
#[tokio::test]
async fn a_refused_declare_is_logged_under_its_outputs_name() {
    let arm_slots = [LEFT, RIGHT].into_iter().flat_map(|arm| {
        ARM_SLOTS[arm].into_iter().zip([
            Output::ArmSetpoints(arm),
            Output::ArmStates(arm),
            Output::ArmPoses(arm),
            Output::GripperSetpoints(arm),
            Output::GripperStates(arm),
        ])
    });
    let slots = arm_slots.chain([
        (collision_status::TOPIC, Output::Status),
        (limb_states::TOPIC, Output::LimbStates),
    ]);
    for (topic, output) in slots {
        let (logged, _capture) = Logged::capture();
        let runner = NodeRunner {
            refused: Some(topic),
            ..Default::default()
        };
        let tree = RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window");
        let stamping = Stamping::new(
            runtime_clock,
            JointTransforms::new(driven(V2).description(), None, UNIX_EPOCH),
        );
        let declared = port::publishers(
            &runner,
            stamping,
            Arc::new(tree),
            runner.publisher(transforms::TOPIC),
        )
        .await;
        assert!(declared.is_err(), "the refused declare of {topic}");
        let name = output.name();
        assert_eq!(
            logged.lines_holding(&format!("declare {name} publisher")),
            1,
            "{topic}"
        );
    }
}

// The lift's port sends the lift's command on its pairing slot, its one position and the velocity
// of the step to it with no efforts, and lift_states the lift's measured position and velocity,
// each message built by its slot's build under the timestamp the loop gives it.
#[tokio::test]
async fn the_lift_port_sends_its_command_and_its_state_on_their_slots_field_for_field() {
    let runner = NodeRunner::default();
    let port = lift_port::publishers(&runner)
        .await
        .expect("the lift's publishers");
    let commanded_at = measured_at() + Duration::from_millis(20);
    port.send_lift_setpoint(commanded_at, 0.25, 0.0125)
        .await
        .expect("sent");
    port.send_lift_states(measured_at(), 0.3125, -0.0625)
        .await
        .expect("sent");
    assert_eq!(
        first_on(&runner, lift::joint_setpoints::TOPIC),
        Message::LiftSetpoint {
            timestamp: commanded_at,
            positions: [0.25],
            velocities: [0.0125],
            efforts: Vec::new(),
        }
    );
    assert_eq!(
        first_on(&runner, lift_states::TOPIC),
        Message::LiftStates {
            timestamp: measured_at(),
            joint_position: 0.3125,
            joint_velocity: -0.0625,
        }
    );
}

// The lift's port declares each publisher under its own output's name: a port whose declare of
// one publisher the runtime refuses gives no publishers, and logs that one declare under the name
// of its output, the slot's link id and topic or lift_states.
#[tokio::test]
async fn a_refused_declare_of_the_lift_is_logged_under_its_outputs_name() {
    for (topic, output) in [
        (lift::joint_setpoints::TOPIC, "lift joint_setpoints"),
        (lift_states::TOPIC, "lift_states"),
    ] {
        let (logged, _capture) = Logged::capture();
        let runner = NodeRunner {
            refused: Some(topic),
            ..Default::default()
        };
        assert!(
            lift_port::publishers(&runner).await.is_err(),
            "the refused declare of {topic}"
        );
        assert_eq!(
            logged.lines_holding(&format!("declare {output} publisher")),
            1,
            "{topic}"
        );
    }
}

// Each listener hands the loop each stream of both arms field for field, the left slot's message
// to the first arm and the right slot's to the second: a leader's joint commands, its pose
// commands placed from their frame at their time in the robot frame and its gripper commands,
// each arm's and each gripper's measured state, and the governor controls; and the lift's
// measured state, a measurement of a value that is not finite dropped and logged. On paused time
// the clock moves only once every listener waits on its drained slots.
#[tokio::test(start_paused = true)]
async fn the_listeners_hand_each_stream_to_the_loop_field_for_field() {
    const SETTLE: Duration = Duration::from_secs(1);
    let (logged, _capture) = Logged::capture();
    fn latest<T>() -> Latest<T> {
        PerArm::from_fn(|_| watch::channel(None).0)
    }
    let [
        (left_opening, left_effort, left_max),
        (right_opening, right_effort, right_max),
    ] = GRIPPERS
        .map(|_, state| (state.fraction, state.effort, state.max_effort))
        .into_array();
    let runner = Arc::new(NodeRunner::with_members(Members {
        left_joint_commands: Mutex::new(vec![leader_left_arm::joint_setpoints::Message {
            positions: BOTH_HELD[LEFT].to_vec(),
        }]),
        right_joint_commands: Mutex::new(vec![leader_right_arm::joint_setpoints::Message {
            positions: BOTH_HELD[RIGHT].to_vec(),
        }]),
        left_pose_commands: Mutex::new(vec![leader_left_arm_pose::pose_setpoints::Message {
            frame: Some("mount".to_owned()),
            timestamp: Some(measured_at()),
            position: [0.25, 0.5, 0.125],
            orientation: HALF_TURN,
        }]),
        right_pose_commands: Mutex::new(vec![leader_right_arm_pose::pose_setpoints::Message {
            frame: Some("mount".to_owned()),
            timestamp: Some(measured_at()),
            position: [0.5, 0.25, 0.375],
            orientation: IDENTITY,
        }]),
        left_gripper_commands: Mutex::new(vec![leader_left_gripper::gripper_setpoints::Message {
            opening: 0.25,
            max_effort: 20.0,
        }]),
        right_gripper_commands: Mutex::new(vec![
            leader_right_gripper::gripper_setpoints::Message {
                opening: 0.75,
                max_effort: 30.0,
            },
        ]),
        left_joint_states: Mutex::new(vec![left_arm::joint_states::Message {
            timestamp: measured_at(),
            positions: BOTH_HELD[LEFT].to_vec(),
            velocities: VELOCITIES[LEFT].to_vec(),
        }]),
        right_joint_states: Mutex::new(vec![right_arm::joint_states::Message {
            timestamp: measured_at() + Duration::from_millis(1),
            positions: BOTH_HELD[RIGHT].to_vec(),
            velocities: VELOCITIES[RIGHT].to_vec(),
        }]),
        left_gripper_states: Mutex::new(vec![left_gripper::gripper_states::Message {
            opening: left_opening,
            effort: left_effort,
            max_effort: left_max,
        }]),
        right_gripper_states: Mutex::new(vec![right_gripper::gripper_states::Message {
            opening: right_opening,
            effort: right_effort,
            max_effort: right_max,
        }]),
        governor_controls: Mutex::new(vec![governor_control::Message {
            collision_governor_enabled: false,
            d_stop: 0.004,
            d_safe: 0.03,
            max_stream_ee_velocity_m_s: 1.5,
            max_gripper_rate_frac_s: 5.0,
        }]),
        lift_joint_states: Mutex::new(vec![
            lift::joint_states::Message {
                timestamp: measured_at() + Duration::from_millis(2),
                positions: [0.3125],
                velocities: [-0.0625],
            },
            lift::joint_states::Message {
                timestamp: measured_at() + Duration::from_millis(3),
                positions: [f64::NAN],
                velocities: [0.0],
            },
        ]),
        ..Members::default()
    }));
    let (joint_commands, pose_commands, gripper_commands, joint_states, gripper_states) =
        (latest(), latest(), latest(), latest(), latest());
    let lift_state = watch::channel(None).0;
    let activity = PerArm::from_fn(|_| LeaderActivity::on(Instants::Host));
    let (governor, _) = watch::channel(GovernorConfig {
        enabled: true,
        d_stop: 0.0,
        d_safe: 0.0,
        max_stream_ee_velocity_m_s: 0.0,
        max_gripper_rate_frac_s: 0.0,
    });
    let listening = async {
        tokio::join!(
            streams::run_joint_command_listener(
                Arc::clone(&runner),
                joint_commands.clone(),
                activity.clone(),
            ),
            streams::run_pose_command_listener(
                Arc::clone(&runner),
                Arc::new(placer_on_a_moving_mount()),
                pose_commands.clone(),
                activity.clone(),
            ),
            streams::run_gripper_command_listener(
                Arc::clone(&runner),
                gripper_commands.clone(),
                activity.clone(),
            ),
            streams::run_joint_state_listener(Arc::clone(&runner), joint_states.clone()),
            streams::run_gripper_state_listener(Arc::clone(&runner), gripper_states.clone()),
            streams::run_governor_config_listener(Arc::clone(&runner), governor.clone()),
            streams::run_lift_state_listener(Arc::clone(&runner), lift_state.clone()),
        )
    };
    assert!(
        tokio::time::timeout(SETTLE, listening).await.is_err(),
        "the listeners follow their streams until the node stops"
    );

    for arm in [LEFT, RIGHT] {
        assert_eq!(
            *joint_commands[arm].borrow(),
            Some(Upstream::Joints(BOTH_HELD[arm]))
        );
    }
    let placed = |arm| match *pose_commands[arm].borrow() {
        Some(Upstream::Pose(pose)) => pose_arrays(&pose),
        _ => panic!("the pose command of {}", arm_name(arm)),
    };
    assert_eq!(placed(LEFT), ([0.25, 0.5, 1.125], HALF_TURN));
    assert_eq!(placed(RIGHT), ([0.5, 0.25, 1.375], IDENTITY));
    assert_eq!(
        [
            *gripper_commands[LEFT].borrow(),
            *gripper_commands[RIGHT].borrow()
        ],
        [
            Some(GripperCommand {
                opening: 0.25,
                max_effort: Some(20.0),
            }),
            Some(GripperCommand {
                opening: 0.75,
                max_effort: Some(30.0),
            }),
        ]
    );
    assert_eq!(
        [*joint_states[LEFT].borrow(), *joint_states[RIGHT].borrow()],
        [
            Some(ArmState {
                positions: BOTH_HELD[LEFT],
                velocities: VELOCITIES[LEFT],
                timestamp: measured_at(),
            }),
            Some(ArmState {
                positions: BOTH_HELD[RIGHT],
                velocities: VELOCITIES[RIGHT],
                timestamp: measured_at() + Duration::from_millis(1),
            }),
        ]
    );
    assert_eq!(
        [
            *gripper_states[LEFT].borrow(),
            *gripper_states[RIGHT].borrow()
        ],
        [Some(GRIPPERS[LEFT]), Some(GRIPPERS[RIGHT])]
    );
    let controls = *governor.borrow();
    assert_eq!(
        (
            controls.enabled,
            controls.d_stop,
            controls.d_safe,
            controls.max_stream_ee_velocity_m_s,
            controls.max_gripper_rate_frac_s,
        ),
        (false, 0.004, 0.03, 1.5, 5.0)
    );
    assert_eq!(
        *lift_state.borrow(),
        Some(LiftState {
            position: 0.3125,
            velocity: -0.0625,
            timestamp: measured_at() + Duration::from_millis(2),
        })
    );
    assert_eq!(
        logged.lines_holding("lift joint_states: dropping a measurement of non-finite values"),
        1
    );
}

/// The context of a goal of `$action` whose caller cancelled it for [`CANCEL`].
macro_rules! cancelled {
    ($action:ident) => {
        Generated($action::GoalContext {
            cancel: Some(CANCEL.to_owned()),
            ..Default::default()
        })
    };
}

/// Assert that `ends` records the goal completed with `completed`, ended cancelled for
/// [`STOPPED`] with `cancelled`, then failed in `kind` with `message`.
fn assert_ended<R: fmt::Debug + PartialEq, K: fmt::Debug + PartialEq>(
    ends: &Record<Seen<R, K>>,
    completed: R,
    cancelled: R,
    (kind, message): (K, &str),
) {
    assert_eq!(
        *ends.lock().expect("an unpoisoned lock"),
        [
            Seen::Completed(completed),
            Seen::Cancelled(STOPPED.to_owned(), cancelled),
            Seen::Failed(kind, message.to_owned()),
        ]
    );
}

// Each goal context reads its caller's cancel and ends its goal through the generated one:
// completed and cancelled with each field of its result mapped, and failed in its action's kind
// of the failure's name.
#[tokio::test]
async fn each_goal_context_ends_its_goal_through_the_generated_one_field_for_field() {
    let joints = cancelled!(move_arm_joints);
    assert_eq!(joints.cancel_reason().as_deref(), Some(CANCEL));
    joints
        .complete(BOTH_HELD[LEFT], true, 1.5)
        .await
        .expect("sent");
    joints
        .complete_cancelled(STOPPED.to_owned(), BOTH_HELD[RIGHT], false, 2.5)
        .await
        .expect("sent");
    joints
        .fail(Failure::new(FailureKind::Timeout, "the arm did not settle"))
        .await
        .expect("sent");
    let result =
        |final_joint_positions, ended_on_contact, action_time| move_arm_joints::GoalResult {
            final_joint_positions,
            ended_on_contact,
            action_time,
        };
    assert_ended(
        &joints.0.ends,
        result(BOTH_HELD[LEFT], true, 1.5),
        result(BOTH_HELD[RIGHT], false, 2.5),
        (
            move_arm_joints::FailureKind::Timeout,
            "the arm did not settle",
        ),
    );

    let cartesian = cancelled!(move_arm);
    let final_pose = || FinalPose {
        frame: ROBOT_FRAME.to_owned(),
        timestamp: measured_at(),
        position: [0.25, 0.5, 0.125],
        orientation: HALF_TURN,
    };
    assert_eq!(cartesian.cancel_reason().as_deref(), Some(CANCEL));
    cartesian
        .complete(final_pose(), true, 1.5)
        .await
        .expect("sent");
    cartesian
        .complete_cancelled(STOPPED.to_owned(), final_pose(), false, 2.5)
        .await
        .expect("sent");
    cartesian
        .fail(PathFailure::Unreachable(UNREACHABLE.to_owned()))
        .await
        .expect("sent");
    let FinalPose {
        frame,
        timestamp,
        position,
        orientation,
    } = final_pose();
    let result = |ended_on_contact, action_time| move_arm::GoalResult {
        final_pose: move_arm::MoveArmResultFinalPose {
            frame: frame.clone(),
            timestamp,
            position,
            orientation,
        },
        ended_on_contact,
        action_time,
    };
    assert_ended(
        &cartesian.0.ends,
        result(true, 1.5),
        result(false, 2.5),
        (move_arm::FailureKind::Unreachable, UNREACHABLE),
    );

    let gripper = cancelled!(move_gripper);
    assert_eq!(gripper.cancel_reason().as_deref(), Some(CANCEL));
    gripper.complete(true, 0.25, 1.5).await.expect("sent");
    gripper
        .complete_cancelled(STOPPED.to_owned(), false, 0.75, 2.5)
        .await
        .expect("sent");
    gripper
        .fail(Failure::new(
            FailureKind::LeaderStreaming,
            "a leader streams the gripper",
        ))
        .await
        .expect("sent");
    let result = |settled, final_opening, action_time| move_gripper::GoalResult {
        settled,
        final_opening,
        action_time,
    };
    assert_ended(
        &gripper.0.ends,
        result(true, 0.25, 1.5),
        result(false, 0.75, 2.5),
        (
            move_gripper::FailureKind::LeaderStreaming,
            "a leader streams the gripper",
        ),
    );

    let path = cancelled!(execute_joint_path);
    let arms = |right_on_contact| {
        vec![
            PathArmResult {
                arm_name: "left_arm".to_owned(),
                final_joint_positions: BOTH_HELD[LEFT],
                ended_on_contact: false,
            },
            PathArmResult {
                arm_name: "right_arm".to_owned(),
                final_joint_positions: BOTH_HELD[RIGHT],
                ended_on_contact: right_on_contact,
            },
        ]
    };
    assert_eq!(path.cancel_reason().as_deref(), Some(CANCEL));
    within("the joint path's cancel signal", path.cancel_signal()).await;
    path.complete(arms(true), 1.5).await.expect("sent");
    path.complete_cancelled(STOPPED.to_owned(), arms(false), 2.5)
        .await
        .expect("sent");
    path.fail(PathFailure::Failed(Failure::new(
        FailureKind::PreconditionFailed,
        "the arm stands off the path's start",
    )))
    .await
    .expect("sent");
    let result = |right_on_contact, action_time| execute_joint_path::GoalResult {
        arms: vec![
            execute_joint_path::ExecuteJointPathResultArmsItem {
                arm_name: "left_arm".to_owned(),
                final_joint_positions: BOTH_HELD[LEFT],
                ended_on_contact: false,
            },
            execute_joint_path::ExecuteJointPathResultArmsItem {
                arm_name: "right_arm".to_owned(),
                final_joint_positions: BOTH_HELD[RIGHT],
                ended_on_contact: right_on_contact,
            },
        ],
        action_time,
    };
    assert_ended(
        &path.0.ends,
        result(true, 1.5),
        result(false, 2.5),
        (
            execute_joint_path::FailureKind::PreconditionFailed,
            "the arm stands off the path's start",
        ),
    );

    let lift = cancelled!(move_lift);
    assert_eq!(lift.cancel_reason().as_deref(), Some(CANCEL));
    lift.complete(0.25, 1.5).await.expect("sent");
    lift.complete_cancelled(STOPPED.to_owned(), 0.125, 2.5)
        .await
        .expect("sent");
    lift.fail(PathFailure::Unreachable(UNREACHABLE.to_owned()))
        .await
        .expect("sent");
    let result = |final_joint_position, action_time| move_lift::GoalResult {
        final_joint_position,
        action_time,
    };
    assert_ended(
        &lift.0.ends,
        result(0.25, 1.5),
        result(0.125, 2.5),
        (move_lift::FailureKind::Unreachable, UNREACHABLE),
    );

    let arm_names = || vec!["left_arm".to_owned(), "right_arm".to_owned()];
    let grasp_points = || {
        vec![
            GraspPoint {
                position: [0.25, 0.5, 0.125],
                orientation: HALF_TURN,
            },
            GraspPoint {
                position: [0.5, 0.25, 0.375],
                orientation: IDENTITY,
            },
        ]
    };
    let poses = || ArmPoses {
        timestamp: measured_at(),
        arm_names: arm_names(),
        grasp_points: grasp_points()
            .into_iter()
            .map(|point| (point.position, point.orientation))
            .collect(),
    };
    let dropped = "a planner dropped the move";
    // Each posture action's context, which the one arm of posture_handlers! expands for each.
    macro_rules! assert_posture_context_ends {
        ($action:ident) => {
            let posture = cancelled!($action);
            assert_eq!(posture.cancel_reason().as_deref(), Some(CANCEL));
            within(
                concat!(stringify!($action), "'s cancel signal"),
                posture.cancel_signal(),
            )
            .await;
            posture
                .complete(ROBOT_FRAME.to_owned(), poses())
                .await
                .expect("sent");
            posture
                .complete_cancelled(STOPPED.to_owned(), ROBOT_FRAME.to_owned(), poses())
                .await
                .expect("sent");
            posture
                .fail(Failure::new(FailureKind::AttemptFailed, dropped))
                .await
                .expect("sent");
            let result = || $action::GoalResult {
                frame: ROBOT_FRAME.to_owned(),
                timestamp: measured_at(),
                arm_names: arm_names(),
                grasp_points: grasp_points(),
            };
            assert_ended(
                &posture.0.ends,
                result(),
                result(),
                ($action::FailureKind::AttemptFailed, dropped),
            );
        };
    }
    assert_posture_context_ends!(move_to_ready);
    assert_posture_context_ends!(move_to_home);
}

/// The arms and the grippers the handlers of a test admit goals on, each limb as ready as the
/// test makes it, and the queue of the coordinator's requests.
struct Rig {
    arms: Limbs<Goal>,
    grippers: Limbs<GripperGoal>,
    readiness: ArmReadiness,
    requests: mpsc::Sender<CoordinatorRequest>,
}

/// Where the handlers of a [`Rig`] hand what they admit: each arm's planner, each gripper's
/// queue, and the coordinator.
struct Handed {
    arms: PerArm<mpsc::Receiver<Goal>, ARMS>,
    grippers: PerArm<mpsc::Receiver<GripperGoal>, ARMS>,
    coordinator: mpsc::Receiver<CoordinatorRequest>,
}

impl Rig {
    /// A rig whose every limb is `readiness`.
    fn new(readiness: Readiness) -> (Self, Handed) {
        let (arms, arm_goals) = limbs();
        let (grippers, gripper_goals) = limbs();
        let (requests, coordinator) = mpsc::channel(1);
        let limbs_readiness = PerArm::from_fn(|_| SharedReadiness::default());
        limbs_readiness.iter().for_each(|limb| limb.set(readiness));
        let rig = Self {
            arms,
            grippers,
            readiness: limbs_readiness,
            requests,
        };
        let handed = Handed {
            arms: arm_goals,
            grippers: gripper_goals,
            coordinator,
        };
        (rig, handed)
    }

    /// Each arm's joint limits: plan_config's.
    fn limits() -> JointLimits {
        PerArm::from_fn(|_| plan_config().limits)
    }

    async fn serve_joint_moves(&self, runner: &Arc<NodeRunner>) {
        actions::run_move_arm_joints(
            Arc::clone(runner),
            self.arms.goal_txs.clone(),
            self.arms.move_slots.clone(),
            self.readiness.clone(),
            self.arms.activity.clone(),
            Self::limits(),
        )
        .await
        .expect("the handler serves its goals");
    }

    async fn serve_arm_moves(&self, runner: &Arc<NodeRunner>) {
        actions::run_move_arm(
            Arc::clone(runner),
            Arc::new(placer_on_a_moving_mount()),
            self.arms.goal_txs.clone(),
            self.arms.move_slots.clone(),
            self.readiness.clone(),
            self.arms.activity.clone(),
        )
        .await
        .expect("the handler serves its goals");
    }

    async fn serve_plan_checks(&self, runner: &Arc<NodeRunner>) {
        actions::run_check_arm_move(
            Arc::clone(runner),
            runner.cancellation_token().clone(),
            Arc::new(placer_on_a_moving_mount()),
            self.requests.clone(),
            self.readiness.clone(),
            self.arms.activity.clone(),
        )
        .await;
    }

    async fn serve_gripper_moves(&self, runner: &Arc<NodeRunner>) {
        actions::run_move_gripper(
            Arc::clone(runner),
            self.grippers.goal_txs.clone(),
            self.grippers.move_slots.clone(),
            self.readiness.clone(),
            self.grippers.activity.clone(),
        )
        .await
        .expect("the handler serves its goals");
    }

    async fn serve_joint_paths(&self, runner: &Arc<NodeRunner>) {
        actions::run_execute_joint_path(
            Arc::clone(runner),
            self.arms.move_slots.clone(),
            self.readiness.clone(),
            self.arms.activity.clone(),
            Self::limits(),
            self.requests.clone(),
        )
        .await
        .expect("the handler serves its goals");
    }

    /// Both posture handlers, each arm's posture its pose of [`BOTH_HELD`], move_to_home
    /// closing the grippers first.
    async fn serve_postures(&self, runner: &Arc<NodeRunner>) {
        actions::run_move_to_ready(
            Arc::clone(runner),
            self.arms.clone(),
            BOTH_HELD,
            self.readiness.clone(),
            None,
            self.requests.clone(),
            ROBOT_FRAME,
        )
        .await
        .expect("the handler serves its goals");
        actions::run_move_to_home(
            Arc::clone(runner),
            self.arms.clone(),
            BOTH_HELD,
            self.readiness.clone(),
            Some(self.grippers.clone()),
            self.requests.clone(),
            ROBOT_FRAME,
        )
        .await
        .expect("the handler serves its goals");
    }
}

/// A move_arm_joints goal of the right arm, each field a value of its own.
fn joint_goal() -> move_arm_joints::GoalRequestData {
    move_arm_joints::GoalRequestData {
        arm_name: "right_arm".to_owned(),
        joint_positions: BOTH_HELD[RIGHT],
        duration_s: 2.0,
        settle_tolerances_rad: TOLERANCES,
        settle_timeout_s: 3.0,
        contact_gap_m: 0.004,
    }
}

/// A move_arm goal of the left arm to a target in `mount` at [`measured_at`], each field a value
/// of its own.
fn arm_goal() -> move_arm::GoalRequestData {
    move_arm::GoalRequestData {
        arm_name: "left_arm".to_owned(),
        target: move_arm::GoalTarget {
            frame: Some("mount".to_owned()),
            timestamp: Some(measured_at()),
            position: [0.25, 0.5, 0.125],
            orientation: Some(HALF_TURN),
        },
        duration_s: 2.5,
        settle_position_tolerance_m: 0.01,
        settle_orientation_tolerance_rad: 0.05,
        settle_timeout_s: 3.5,
        contact_gap_m: 0.006,
    }
}

/// A check_arm_move request of the right arm to a pose in `mount` at [`measured_at`].
fn plan_check() -> check_arm_move::RequestData {
    check_arm_move::RequestData {
        arm_name: "right_arm".to_owned(),
        target: check_arm_move::CheckArmMoveTarget {
            frame: Some("mount".to_owned()),
            timestamp: Some(measured_at()),
            position: [0.5, 0.25, 0.375],
            orientation: Some(HALF_TURN),
        },
        duration_s: 1.5,
    }
}

/// A move_gripper goal of the left gripper, each field a value of its own.
fn gripper_goal() -> move_gripper::GoalRequestData {
    move_gripper::GoalRequestData {
        gripper_name: "left_gripper".to_owned(),
        opening: 0.25,
        max_effort: 30.0,
        settle_timeout_s: 1.5,
    }
}

/// An execute_joint_path goal of the right arm through two waypoints, each field a value of its
/// own.
fn path_goal() -> execute_joint_path::GoalRequestData {
    execute_joint_path::GoalRequestData {
        arms: vec![execute_joint_path::GoalArmsItem {
            arm_name: "right_arm".to_owned(),
            waypoints: [BOTH_HELD[RIGHT], BOTH_HELD[LEFT]]
                .map(
                    |joint_positions| execute_joint_path::GoalArmsItemWaypointsItem {
                        joint_positions,
                    },
                )
                .into(),
            expected_start_joint_positions: TOLERANCES.to_vec(),
            settle_tolerances_rad: TOLERANCES,
        }],
        duration_s: 2.0,
        settle_timeout_s: 3.0,
        contact_gap_m: 0.004,
    }
}

/// How a member that `parse` parses the failure kinds of answers a goal on a limb whose follower
/// delivers no fresh state, in `words`, as the admission refuses it.
fn stale_refusal<K>(words: &LimbWords, parse: impl FnOnce(&str) -> Option<K>) -> (K, String) {
    check_limb_free(Readiness::Stale, false, words)
        .expect_err("a limb with no fresh state is refused")
        .for_member(parse)
}

/// Assert that `decisions` records one goal, refused in the kind that `parse` parses, as a limb
/// whose follower delivers no fresh state is refused in `words`.
fn assert_refused_stale<K: fmt::Debug + PartialEq>(
    decisions: &Decisions<K>,
    words: &LimbWords,
    parse: impl FnOnce(&str) -> Option<K>,
) {
    let (kind, message) = stale_refusal(words, parse);
    assert_eq!(
        *decisions.lock().expect("an unpoisoned lock"),
        [GoalDecision::Refuse(kind, message)]
    );
}

// Each handler answers a goal on a limb whose follower delivers no fresh state in its action's
// failure kinds, as a limb whose follower delivers no fresh state is refused: the moves of an arm
// and of a gripper, the plan check's error reply, a joint path and both postures. The placement
// of a target waits on the runtime as the generated decider's does, on a multi-thread runtime.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_goal_on_a_limb_with_no_fresh_state_is_refused_in_its_actions_failure_kinds() {
    let runner = Arc::new(NodeRunner::with_members(Members {
        joint_move_goals: Mutex::new(vec![joint_goal()]),
        arm_move_goals: Mutex::new(vec![arm_goal()]),
        plan_checks: Mutex::new(vec![plan_check()]),
        gripper_move_goals: Mutex::new(vec![gripper_goal()]),
        path_goals: Mutex::new(vec![path_goal()]),
        ready_goals: Mutex::new(vec![move_to_ready::GoalRequestData { duration_s: 2.5 }]),
        home_goals: Mutex::new(vec![move_to_home::GoalRequestData { duration_s: 2.5 }]),
        ..Members::default()
    }));
    let (rig, _handed) = Rig::new(Readiness::Stale);
    rig.serve_joint_moves(&runner).await;
    rig.serve_arm_moves(&runner).await;
    rig.serve_plan_checks(&runner).await;
    rig.serve_gripper_moves(&runner).await;
    rig.serve_joint_paths(&runner).await;
    rig.serve_postures(&runner).await;

    assert_refused_stale(
        &runner.members.joint_move_decisions,
        &ARM_WORDS,
        move_arm_joints::FailureKind::parse,
    );
    assert_refused_stale(
        &runner.members.arm_move_decisions,
        &ARM_WORDS,
        move_arm::FailureKind::parse,
    );
    assert_refused_stale(
        &runner.members.gripper_move_decisions,
        &GRIPPER_WORDS,
        move_gripper::FailureKind::parse,
    );
    assert_refused_stale(
        &runner.members.path_decisions,
        &ARM_WORDS,
        execute_joint_path::FailureKind::parse,
    );
    assert_refused_stale(
        &runner.members.ready_decisions,
        &ARM_WORDS,
        move_to_ready::FailureKind::parse,
    );
    assert_refused_stale(
        &runner.members.home_decisions,
        &ARM_WORDS,
        move_to_home::FailureKind::parse,
    );
    let (kind, message) = stale_refusal(&ARM_WORDS, check_arm_move::FailureKind::parse);
    assert_eq!(
        *runner
            .members
            .plan_check_answers
            .lock()
            .expect("an unpoisoned lock"),
        [Err(check_arm_move::Failure::new(kind, message))]
    );
}

// Each handler gives the admission each field of its goal, each a value of its own, and hands
// the admitted goal on: a joint move and a Cartesian move, its target placed from `mount` at its
// time in the robot frame, to their arm's planner, a gripper move to its gripper, and a joint
// path to the coordinator; the plan check asks the coordinator, its target placed as the move's,
// and answers what the coordinator says. The placement of a target waits on the runtime as the
// generated decider's does, on a multi-thread runtime.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_admitted_goal_is_handed_on_field_for_field() {
    let runner = Arc::new(NodeRunner::with_members(Members {
        joint_move_goals: Mutex::new(vec![joint_goal()]),
        arm_move_goals: Mutex::new(vec![arm_goal()]),
        gripper_move_goals: Mutex::new(vec![gripper_goal()]),
        path_goals: Mutex::new(vec![path_goal()]),
        plan_checks: Mutex::new(vec![plan_check(), plan_check()]),
        ..Members::default()
    }));
    let (rig, mut handed) = Rig::new(Readiness::Fresh);

    rig.serve_joint_moves(&runner).await;
    let Ok(Goal::Joint {
        target,
        duration,
        reply: JointReply::MoveArmJoints {
            settle, contact, ..
        },
        ..
    }) = handed.arms[RIGHT].try_recv()
    else {
        panic!("the joint move reaches the right arm's planner");
    };
    assert_eq!(
        (target, duration, settle, contact),
        (
            BOTH_HELD[RIGHT],
            secs(2.0),
            Settle {
                tolerance: TOLERANCES,
                timeout: secs(3.0),
            },
            gap(0.004)
        )
    );

    rig.serve_arm_moves(&runner).await;
    let Ok(Goal::Cartesian {
        request,
        settle,
        contact,
        ..
    }) = handed.arms[LEFT].try_recv()
    else {
        panic!("the Cartesian move reaches the left arm's planner");
    };
    let orientation = request.orientation.expect("the target's orientation");
    assert_eq!(request.arm, LEFT);
    assert_eq!(
        pose_arrays(&Isometry3::from_parts(request.position, orientation)),
        ([0.25, 0.5, 1.125], HALF_TURN)
    );
    assert_eq!(
        (request.duration, settle, contact),
        (
            secs(2.5),
            Settle {
                tolerance: PoseTolerance {
                    position_m: 0.01,
                    orientation_rad: 0.05,
                },
                timeout: secs(3.5),
            },
            gap(0.006)
        )
    );

    rig.serve_gripper_moves(&runner).await;
    let Ok(GripperGoal {
        opening,
        effort,
        settle_timeout,
        travel_timeout,
        ..
    }) = handed.grippers[LEFT].try_recv()
    else {
        panic!("the gripper move reaches the left gripper");
    };
    assert_eq!(
        (opening, effort, settle_timeout, travel_timeout),
        (0.25, EffortCap::Named(Some(30.0)), secs(1.5), None)
    );

    rig.serve_joint_paths(&runner).await;
    let Some(CoordinatorRequest::StartPath {
        goal:
            PathGoal {
                path,
                expected_starts,
                settle,
                contact,
                move_slots,
                ..
            },
        ..
    }) = within("the joint path's start", handed.coordinator.recv()).await
    else {
        panic!("the joint path reaches the coordinator");
    };
    assert_eq!(path.arms.ids(), [RIGHT]);
    assert_eq!(
        (path.waypoints, path.duration, move_slots.len()),
        (
            vec![BOTH_HELD[RIGHT].to_vec(), BOTH_HELD[LEFT].to_vec()],
            secs(2.0),
            1
        )
    );
    assert_eq!(
        (expected_starts, settle, contact),
        (
            vec![Some(TOLERANCES)],
            Settle {
                tolerance: TOLERANCES.to_vec(),
                timeout: secs(3.0),
            },
            gap(0.004)
        )
    );

    let mut coordinator = handed.coordinator;
    let answering = tokio::spawn(async move {
        let mut checked = Vec::new();
        for answer in [
            PlanCheck::Reachable(secs(1.25)),
            PlanCheck::Unreachable(UNREACHABLE.to_owned()),
        ] {
            let Some(CoordinatorRequest::CheckArmMove { request, reply }) =
                within("a plan check", coordinator.recv()).await
            else {
                panic!("the plan check reaches the coordinator");
            };
            let _ = reply.send(Ok(answer));
            checked.push(request);
        }
        checked
    });
    rig.serve_plan_checks(&runner).await;
    let checked = within("the coordinator's answers", answering)
        .await
        .expect("the coordinator answers");
    for request in checked {
        let orientation = request.orientation.expect("the target's orientation");
        assert_eq!((request.arm, request.duration), (RIGHT, secs(1.5)));
        assert_eq!(
            pose_arrays(&Isometry3::from_parts(request.position, orientation)),
            ([0.5, 0.25, 1.375], HALF_TURN)
        );
    }
    assert_eq!(
        *runner
            .members
            .plan_check_answers
            .lock()
            .expect("an unpoisoned lock"),
        [
            Ok(check_arm_move::Response::new(true, String::new(), 1.25)),
            Ok(check_arm_move::Response::new(
                false,
                UNREACHABLE.to_owned(),
                0.0
            )),
        ]
    );
}

// The posture handler of move_to_home gives the admission its goal's duration and the grippers it
// closes, and runs the goal: each gripper closes, then each arm moves to its posture over that
// duration and, once both arms' shares complete, the goal completes in the robot frame, at the
// time on the node's clock that its result's check of the arms read, a check that found no arm
// measured.
#[tokio::test]
async fn a_posture_goal_closes_the_grippers_then_moves_each_arm_and_completes_in_the_robot_frame() {
    const CHECKED_NS: i64 = 3_000 * NANOS_PER_MILLI;
    let _clock = SharedRuntimeClock::hold(CHECKED_NS);
    let runner = Arc::new(NodeRunner::with_members(Members {
        home_goals: Mutex::new(vec![move_to_home::GoalRequestData { duration_s: 2.5 }]),
        ..Members::default()
    }));
    let (rig, mut handed) = Rig::new(Readiness::Fresh);
    let coordinator = async {
        for arm in [LEFT, RIGHT] {
            let Some(GripperGoal {
                reply: GripperReply::Close { share, .. },
                ..
            }) = within("a gripper's close", handed.grippers[arm].recv()).await
            else {
                panic!("the close of {}", gripper_name(arm));
            };
            share.report(gripper_name(arm), Outcome::Complete).await;
        }
        for arm in [LEFT, RIGHT] {
            let Some(Goal::Joint {
                target,
                duration,
                reply: JointReply::Posture(share),
                ..
            }) = within("an arm's share", handed.arms[arm].recv()).await
            else {
                panic!("the posture's share of {}", arm_name(arm));
            };
            assert_eq!((target, duration), (BOTH_HELD[arm], secs(2.5)));
            share.report(arm_name(arm), Outcome::Complete).await;
        }
        let Some(CoordinatorRequest::MeasureGrasps { reply }) =
            within("the result's check of the arms", handed.coordinator.recv()).await
        else {
            panic!("the result's check of the arms reaches the coordinator");
        };
        let _ = reply.send(PerArm::from_fn(|_| Err(Unmeasured::NotYet)));
    };
    within("the posture goal", async {
        tokio::join!(rig.serve_postures(&runner), coordinator)
    })
    .await;
    assert_eq!(
        *runner.members.home_ends.lock().expect("an unpoisoned lock"),
        [Seen::Completed(move_to_home::GoalResult {
            frame: ROBOT_FRAME.to_owned(),
            timestamp: wire_from_ns(CHECKED_NS),
            arm_names: Vec::new(),
            grasp_points: Vec::new(),
        })]
    );
}

/// The admission of a goal of the platform's lift, which measured itself standing at 0.1 m and
/// whose sensing the loop judged `lift_reports`, on a base that rests, every limb free.
fn lift_admission(lift_reports: bool) -> LiftAdmission<TestBase> {
    LiftAdmission {
        lift: Arc::new(platform_lift()),
        measured: watch::channel(Some(LiftState {
            position: 0.1,
            velocity: 0.0,
            timestamp: measured_at(),
        }))
        .1,
        lift_status: lift_status(lift_reports),
        lift_slot: MoveSlot::default(),
        arm_slots: PerArm::from_fn(|_| MoveSlot::default()),
        gripper_slots: PerArm::from_fn(|_| MoveSlot::default()),
        base: TestBase::resting(),
    }
}

/// A move_lift goal to `joint_position`, each other field a value of its own.
fn lift_goal(joint_position: f64) -> move_lift::GoalRequestData {
    move_lift::GoalRequestData {
        joint_position,
        duration_s: 2.0,
        settle_tolerance_m: 0.002,
        settle_timeout_s: 3.0,
    }
}

// The lift's handler answers a goal of a target that is not finite, and a goal on a lift whose
// sensing does not report, in its action's failure kinds.
#[tokio::test]
async fn a_goal_of_the_lift_is_refused_in_its_actions_failure_kinds() {
    let runner = Arc::new(NodeRunner::with_members(Members {
        lift_goals: Mutex::new(vec![lift_goal(f64::NAN), lift_goal(0.25)]),
        ..Members::default()
    }));
    let (goals, _loop) = mpsc::channel(1);
    actions::run_move_lift(Arc::clone(&runner), lift_admission(false), goals)
        .await
        .expect("the handler serves its goals");
    assert_eq!(
        *runner
            .members
            .lift_decisions
            .lock()
            .expect("an unpoisoned lock"),
        [
            GoalDecision::Refuse(
                move_lift::FailureKind::Rejected,
                "joint_position must be a finite number of meters, got NaN".to_owned()
            ),
            GoalDecision::Refuse(
                move_lift::FailureKind::ResourceUnavailable,
                "the lift's position sensing is silent: retry once lift_states reports".to_owned()
            ),
        ]
    );
}

// The lift's handler gives the admission each field of its goal, each a value of its own, at the
// time the node's clock reads, and hands the admitted goal to the coordination loop: its request
// field for field, with the holds of both arms, both grippers and the base, the base held at that
// time, and the claim of the lift's slot.
#[tokio::test]
async fn an_admitted_goal_of_the_lift_is_handed_to_the_loop_field_for_field() {
    const HELD_NS: i64 = 4_000 * NANOS_PER_MILLI;
    RUNTIME_NS.set(HELD_NS);
    let runner = Arc::new(NodeRunner::with_members(Members {
        lift_goals: Mutex::new(vec![lift_goal(0.25)]),
        ..Members::default()
    }));
    let admission = lift_admission(true);
    let base = admission.base.clone();
    let slots: Vec<MoveSlot> = admission
        .arm_slots
        .iter()
        .chain(admission.gripper_slots.iter())
        .chain([&base.slot, &admission.lift_slot])
        .cloned()
        .collect();
    let (goals, mut handed) = mpsc::channel(1);
    actions::run_move_lift(Arc::clone(&runner), admission, goals)
        .await
        .expect("the handler serves its goals");
    assert_eq!(
        *runner
            .members
            .lift_decisions
            .lock()
            .expect("an unpoisoned lock"),
        [GoalDecision::Accept]
    );
    let Ok(LiftGoal {
        request:
            LiftRequest {
                target,
                duration,
                settle,
            },
        claims,
        ..
    }) = handed.try_recv()
    else {
        panic!("the goal reaches the coordination loop");
    };
    assert_eq!(
        (target, duration, settle),
        (
            0.25,
            secs(2.0),
            Settle {
                tolerance: 0.002,
                timeout: secs(3.0),
            }
        )
    );
    assert_eq!(base.held_at(), Some(HELD_NS));
    assert_eq!(claims.len(), slots.len());
    assert!(slots.iter().all(MoveSlot::is_claimed), "every slot held");
}
