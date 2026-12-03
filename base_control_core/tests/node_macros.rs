//! The macros a node expands over its generated crate, each expanded against stand-ins of the
//! generated items it names: the port of base_port! sends each message of the base's control
//! loop field for field, the contexts of base_goal_contexts! end a goal and give its feedback
//! through the generated context, its final pose and its failure kind mapped, the handlers of
//! base_motion_handlers! answer a refused goal in its action's failure kinds, and the listeners
//! of base_listeners! hand the control loop each wheel measurement and each leader setpoint
//! field for field; and the port names each topic in the log of its refused declare. The macros
//! name the node's crates by the paths `::peppygen` and `::peppylib`, so this crate stands in for
//! both under those names, its root holding the items of each, those every such test shares from
//! control_core's test_support.

extern crate self as peppygen;
extern crate self as peppylib;

pub use control_core::test_support::generated::{
    CancelCause, CancellationToken, Decided, Error, IDENTITY, NANOS_PER_MILLI, Processor, Result,
};

use std::collections::VecDeque;
use std::f64::consts::FRAC_PI_2;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base_control_core::config::{AxisSpec, BaseConfig, BaseParameters, BaseParams};
use base_control_core::control::{self, AcceptedGoal, Base, Event, Output, WheelState};
use base_control_core::failure::{Failure, FailureKind as BaseFailureKind};
use base_control_core::goal::{DriveGoal, GoalTarget, GoalVelocity, MoveGoal};
use base_control_core::port::{FinalPose, GoalContext as _, MoveFeedback as _};
use base_control_core::status::BaseStatus;
use base_control_core::transforms::{ODOMETRY_FRAME, ROBOT_FRAME, robot_frame};
use control_core::drive_link::FollowState;
use control_core::footprint::PartsWithinFootprint;
use control_core::move_slot::MoveSlot;
use control_core::node_clock::{NodeClock, wire_from_ns};
use control_core::robot_tree::{Placer, RobotTree};
use control_core::test_support::{
    Logged, RUNTIME_NS, SharedRuntimeClock, runtime_clock, shared_runtime_clock, within,
};
use frame_tree::arithmetic::quaternion_of_yaw;
use frame_tree::{MovingMessage, Publisher, StaticMessage, TransformRecord};
use tokio::sync::{mpsc, oneshot};

/// The pose of a message of base_state's topics.
#[derive(Clone, Debug, PartialEq)]
pub struct MessagePose {
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// The twist of a message of base_state's topics.
#[derive(Clone, Debug, PartialEq)]
pub struct MessageTwist {
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
}

/// drive_states' linear limits.
#[derive(Clone, Debug, PartialEq)]
pub struct MessageLinearLimits {
    pub min_velocity: [f64; 2],
    pub max_velocity: [f64; 2],
    pub max_acceleration: [f64; 2],
    pub max_deceleration: [f64; 2],
    pub deadband: [f64; 2],
    pub rest_velocity: [f64; 2],
}

/// drive_states' angular limits.
#[derive(Clone, Debug, PartialEq)]
pub struct MessageAngularLimits {
    pub min_rate: f64,
    pub max_rate: f64,
    pub max_acceleration: f64,
    pub max_deceleration: f64,
    pub deadband: f64,
    pub rest_rate: f64,
}

/// The fields base_states and drive_states share, as their builds take them.
#[derive(Clone, Debug, PartialEq)]
pub struct StateMessage {
    timestamp: SystemTime,
    odometry_start_timestamp: SystemTime,
    frame: String,
    child_frame: String,
    pose: MessagePose,
    twist: MessageTwist,
    mode: String,
    parts_within_footprint: bool,
}

/// A message as its topic's build builds it.
#[derive(Debug, PartialEq)]
pub enum Payload {
    WheelSetpoint {
        timestamp: SystemTime,
        positions: [f64; 2],
        velocities: [f64; 2],
        efforts: Vec<f64>,
    },
    BaseState(StateMessage),
    DriveState(
        StateMessage,
        MessageLinearLimits,
        MessageAngularLimits,
        String,
    ),
    Transforms(MovingMessage),
}

/// What the node's publishers published, in order.
type Published = Arc<Mutex<Vec<Payload>>>;

/// A publisher that records each payload it publishes.
pub struct TopicPublisher(Published);

impl TopicPublisher {
    pub async fn publish(&self, payload: Payload) -> Result<()> {
        self.0.lock().expect("an unpoisoned lock").push(payload);
        Ok(())
    }
}

/// The peer that sent a message.
pub struct PeerInfo {
    pub producer: Producer,
}

/// A peer's instance.
pub struct Producer {
    pub instance_id: String,
}

/// A held subscription: the messages its topic carries, in order, then its end.
pub struct Subscription<M>(VecDeque<(PeerInfo, M)>);

impl<M> Subscription<M> {
    /// The subscription to the messages `carried`, which it takes.
    fn of(carried: &Mutex<Vec<(PeerInfo, M)>>) -> Self {
        Self(std::mem::take(&mut *carried.lock().expect("an unpoisoned lock")).into())
    }

    pub async fn next(&mut self) -> Result<Option<(PeerInfo, M)>> {
        Ok(self.0.pop_front())
    }
}

/// The decisions of an action's handler, in order.
pub type Decisions<K> = Arc<Mutex<Vec<Decided<K>>>>;

/// A node whose publishers record what they publish, which refuses the declare of the publisher
/// of `refused`, whose streams carry the messages queued on them, each once, and whose actions
/// decide the goals queued on them, once each.
#[derive(Default)]
pub struct NodeRunner {
    published: Published,
    refused: Option<&'static str>,
    stopped: CancellationToken,
    wheels: Mutex<Vec<(PeerInfo, joint_states::Message)>>,
    setpoints: Mutex<Vec<(PeerInfo, drive_setpoints::Message)>>,
    drive_goals: Mutex<Vec<drive_base::GoalRequestData>>,
    move_goals: Mutex<Vec<move_base::GoalRequestData>>,
    drive_decisions: Decisions<drive_base::FailureKind>,
    move_decisions: Decisions<move_base::FailureKind>,
}

impl NodeRunner {
    pub fn processor(&self) -> Processor {
        Processor
    }

    pub fn cancellation_token(&self) -> &CancellationToken {
        &self.stopped
    }

    /// The publisher of a topic.
    fn publisher(&self) -> TopicPublisher {
        TopicPublisher(Arc::clone(&self.published))
    }

    /// The publisher of `topic` as its declare gives it: the runtime refuses `refused`.
    fn declared(&self, topic: &'static str) -> Result<TopicPublisher> {
        if self.refused == Some(topic) {
            return Err(Error::Refused(topic.to_owned()));
        }
        Ok(self.publisher())
    }
}

/// A topic the base publishes on, its message built from its fields.
macro_rules! emitted_topic {
    ($topic:ident ($($field:ident: $type:ty),*) => $build:expr) => {
        pub mod $topic {
            pub use crate::{MessageAngularLimits, MessageLinearLimits, MessagePose, MessageTwist};
            use crate::{NodeRunner, Payload, Result, TopicPublisher};

            pub const TOPIC: &str = module_path!();

            #[allow(clippy::too_many_arguments)]
            pub fn build_message($($field: $type),*) -> Result<Payload> {
                Ok($build)
            }

            pub async fn declare_publisher(runner: &NodeRunner) -> Result<TopicPublisher> {
                runner.declared(TOPIC)
            }
        }
    };
}

emitted_topic!(joint_setpoints (
    timestamp: std::time::SystemTime,
    positions: [f64; 2],
    velocities: [f64; 2],
    efforts: Vec<f64>
) => Payload::WheelSetpoint { timestamp, positions, velocities, efforts });

emitted_topic!(base_states (
    timestamp: std::time::SystemTime,
    odometry_start_timestamp: std::time::SystemTime,
    frame: String,
    child_frame: String,
    pose: MessagePose,
    twist: MessageTwist,
    mode: String,
    parts_within_footprint: bool
) => Payload::BaseState(crate::StateMessage {
    timestamp,
    odometry_start_timestamp,
    frame,
    child_frame,
    pose,
    twist,
    mode,
    parts_within_footprint,
}));

emitted_topic!(drive_states (
    timestamp: std::time::SystemTime,
    odometry_start_timestamp: std::time::SystemTime,
    frame: String,
    child_frame: String,
    pose: MessagePose,
    twist: MessageTwist,
    mode: String,
    parts_within_footprint: bool,
    linear_limits: MessageLinearLimits,
    angular_limits: MessageAngularLimits,
    follow_state: String
) => Payload::DriveState(
    crate::StateMessage {
        timestamp,
        odometry_start_timestamp,
        frame,
        child_frame,
        pose,
        twist,
        mode,
        parts_within_footprint,
    },
    linear_limits,
    angular_limits,
    follow_state,
));

/// The node's payload of a message of transforms.
pub mod transforms {
    use crate::{Payload, Result};

    pub fn payload(message: frame_tree::MovingMessage) -> Result<Payload> {
        Ok(Payload::Transforms(message))
    }
}

/// The wheels' joint_states on the `base` pair.
pub mod joint_states {
    use crate::{NodeRunner, Result, Subscription};

    pub struct Message {
        pub timestamp: std::time::SystemTime,
        pub positions: [f64; 2],
        pub velocities: Vec<f64>,
        pub efforts: Vec<f64>,
    }

    pub async fn subscribe(runner: &NodeRunner) -> Result<Subscription<Message>> {
        Ok(Subscription::of(&runner.wheels))
    }
}

/// The leader's drive_setpoints on the `leader_base` pair.
pub mod drive_setpoints {
    use crate::{NodeRunner, Result, Subscription};

    pub struct Message {
        pub frame: Option<String>,
        pub timestamp: Option<std::time::SystemTime>,
        pub linear_velocity: [f64; 3],
        pub angular_velocity: [f64; 3],
    }

    pub async fn subscribe(runner: &NodeRunner) -> Result<Subscription<Message>> {
        Ok(Subscription::of(&runner.setpoints))
    }
}

/// How a goal of an action ended through its generated context, and each feedback it got.
#[derive(Debug, PartialEq)]
pub enum Seen<Pose, Kind> {
    Completed(Pose, f64),
    Cancelled(String, Pose, f64),
    Failed(Kind, String),
    Feedback(f64, f64),
}

/// An action of base_motion: the item of its result's final pose, its failure kinds, its goals'
/// requests (`$data`), which the runner queues on `$queued` and whose decisions go to
/// `$decided`, and the context of an accepted goal, which records how the goal ends.
macro_rules! action {
    ($action:ident, $final_pose:ident, $queued:ident, $decided:ident, { $($data:item)* }) => {
        pub mod $action {
            use std::sync::{Arc, Mutex};
            use std::time::SystemTime;

            use crate::{CancelCause, Decided, Decisions, NodeRunner, Result, Seen};

            #[derive(Clone, Debug, PartialEq)]
            pub struct $final_pose {
                pub frame: String,
                pub timestamp: SystemTime,
                pub position: [f64; 3],
                pub orientation: [f64; 4],
            }

            #[derive(Clone, Copy, Debug, PartialEq)]
            pub enum FailureKind {
                Rejected,
                PreconditionFailed,
                ResourceUnavailable,
                Timeout,
                LeaderStreaming,
            }

            impl FailureKind {
                pub fn parse(name: &str) -> Option<Self> {
                    [
                        ("rejected", Self::Rejected),
                        ("precondition_failed", Self::PreconditionFailed),
                        ("resource_unavailable", Self::ResourceUnavailable),
                        ("timeout", Self::Timeout),
                        ("leader_streaming", Self::LeaderStreaming),
                    ]
                    .into_iter()
                    .find_map(|(kind_name, kind)| (kind_name == name).then_some(kind))
                }
            }

            $($data)*

            pub struct GoalRequest {
                pub data: GoalRequestData,
            }

            pub enum GoalDecision {
                Accept,
                Refuse(FailureKind, String),
            }

            impl GoalDecision {
                pub fn accept() -> Self {
                    Self::Accept
                }

                pub fn refuse(kind: FailureKind, message: impl Into<String>) -> Self {
                    Self::Refuse(kind, message.into())
                }
            }

            /// What a goal of the action saw.
            pub type Ends = Arc<Mutex<Vec<Seen<$final_pose, FailureKind>>>>;

            /// The context of an accepted goal: its caller's cancel, and where it records how
            /// it ends.
            pub struct GoalContext {
                pub cancel: Option<String>,
                pub ends: Ends,
            }

            impl GoalContext {
                fn saw(&self, end: Seen<$final_pose, FailureKind>) -> Result<()> {
                    self.ends.lock().expect("an unpoisoned lock").push(end);
                    Ok(())
                }

                pub fn cancel_cause(&self) -> Option<CancelCause> {
                    self.cancel.clone().map(CancelCause)
                }

                pub async fn complete(&self, final_pose: $final_pose, action_time: f64) -> Result<()> {
                    self.saw(Seen::Completed(final_pose, action_time))
                }

                pub async fn complete_cancelled(
                    &self,
                    reason: impl Into<String>,
                    final_pose: $final_pose,
                    action_time: f64,
                ) -> Result<()> {
                    self.saw(Seen::Cancelled(reason.into(), final_pose, action_time))
                }

                pub async fn fail(&self, kind: FailureKind, message: impl Into<String>) -> Result<()> {
                    self.saw(Seen::Failed(kind, message.into()))
                }

                pub async fn publish_feedback(
                    &self,
                    distance_remaining_m: f64,
                    angle_remaining_rad: f64,
                ) -> Result<()> {
                    self.saw(Seen::Feedback(distance_remaining_m, angle_remaining_rad))
                }
            }

            /// The action, exposed: the goals the runner queued, each decided once, and where
            /// the decisions go.
            pub struct ActionHandle {
                requests: std::vec::IntoIter<GoalRequestData>,
                decisions: Decisions<FailureKind>,
            }

            impl ActionHandle {
                pub async fn expose(runner: &NodeRunner) -> Result<Self> {
                    let queued = std::mem::take(&mut *runner.$queued.lock().expect("an unpoisoned lock"));
                    Ok(Self {
                        requests: queued.into_iter(),
                        decisions: Arc::clone(&runner.$decided),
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
                    for data in self.requests.by_ref() {
                        let decided = match decider(&GoalRequest { data })? {
                            GoalDecision::Accept => Decided::Accepted,
                            GoalDecision::Refuse(kind, message) => Decided::Refused(kind, message),
                        };
                        let accepted = decided == Decided::Accepted;
                        self.decisions.lock().expect("an unpoisoned lock").push(decided);
                        if accepted {
                            return Ok(Some(GoalContext {
                                cancel: None,
                                ends: Ends::default(),
                            }));
                        }
                    }
                    Ok(None)
                }
            }
        }
    };
}

action!(
    drive_base,
    DriveBaseResultFinalPose,
    drive_goals,
    drive_decisions,
    {
        #[derive(Clone)]
        pub struct GoalVelocity {
            pub frame: Option<String>,
            pub timestamp: Option<SystemTime>,
            pub linear_velocity: [f64; 3],
            pub angular_velocity: [f64; 3],
        }

        #[derive(Clone)]
        pub struct GoalRequestData {
            pub velocity: GoalVelocity,
            pub hold_duration_s: f64,
            pub settle_timeout_s: f64,
        }
    }
);

action!(
    move_base,
    MoveBaseResultFinalPose,
    move_goals,
    move_decisions,
    {
        #[derive(Clone)]
        pub struct GoalTarget {
            pub frame: Option<String>,
            pub timestamp: Option<SystemTime>,
            pub position: [f64; 3],
            pub orientation: [f64; 4],
        }

        #[derive(Clone)]
        pub struct GoalRequestData {
            pub target: GoalTarget,
            pub duration_s: f64,
            pub settle_position_tolerance_m: f64,
            pub settle_orientation_tolerance_rad: f64,
            pub settle_timeout_s: f64,
        }
    }
);

/// The node's wrapper of a generated goal context.
pub struct Generated<C>(pub C);

mod port {
    use peppygen::{base_states, drive_base, drive_states, joint_setpoints, move_base};

    use crate::{Generated, transforms};

    control_core::messaging!(pub Peppy);

    base_control_core::base_port! {
        messaging: Peppy,
        context: Generated,
        drive_base: drive_base,
        move_base: move_base,
        wheels: joint_setpoints,
        base_states: base_states,
        drive_states: drive_states,
        transforms: transforms::payload,
    }

    base_control_core::base_goal_contexts! {
        context: Generated,
        drive_base: drive_base,
        move_base: move_base,
    }
}

mod actions {
    use peppygen::{drive_base, move_base};

    use crate::Generated;
    use crate::port::Port;

    base_control_core::base_motion_handlers! {
        context: Generated,
        port: Port,
        clock: control_core::test_support::shared_runtime_clock,
        drive_base: drive_base,
        move_base: move_base,
    }
}

mod streams {
    use peppygen::{drive_setpoints, joint_states};

    use crate::port::Port;

    base_control_core::base_listeners! {
        port: Port,
        clock: control_core::test_support::runtime_clock,
        wheel_joint_states: joint_states,
        drive_setpoints: drive_setpoints,
    }
}

/// The reading a test on a multi-thread runtime holds the shared runtime clock at
/// ([`SharedRuntimeClock`]), which its handlers and its control loop read on every thread.
const SHARED_NS: i64 = 1_000 * NANOS_PER_MILLI;

/// The parameters of the base of the tests: each of its limits a value of its own, so a
/// message that carried one limit in another's field shows it.
fn params() -> BaseParams {
    BaseParams {
        linear: AxisSpec {
            min_velocity: -0.5,
            max_velocity: 0.6,
            max_acceleration: 1.0,
            max_deceleration: 2.0,
            deadband: 0.005,
        },
        rest_velocity: 0.02,
        angular: AxisSpec {
            min_velocity: -1.5,
            max_velocity: 1.4,
            max_acceleration: 3.0,
            max_deceleration: 4.0,
            deadband: 0.01,
        },
        smoothing_frequency_hz: 20.0,
        velocity_rolling_window_size: 1,
        rotate_to_heading_min_angle_rad: 0.785,
        min_turn_rate_rad_s: 0.03,
        min_forward_speed_m_s: 0.02,
        min_backward_speed_m_s: 0.02,
        stop_answer_timeout_s: 1.5,
        cache_window_s: 10.0,
        lookup_timeout_s: 1.0,
    }
}

/// The base of the tests, botshare's.
fn config() -> BaseConfig {
    BaseParameters::parse(&params())
        .expect("the tests' parameters")
        .configure("botshare_base", UNIX_EPOCH)
        .expect("the bundled base")
}

/// A placer on a tree that holds `transforms` fixed.
fn placer_holding(transforms: Vec<TransformRecord>) -> Placer {
    let tree =
        RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0");
    let initializer = Publisher {
        core_node: "core".to_owned(),
        instance_id: "initializer".to_owned(),
    };
    tree.take_static(&initializer, &StaticMessage { transforms })
        .expect("the static transforms");
    Placer::new(Arc::new(tree), robot_frame(), Duration::ZERO)
}

/// The peer `instance_id`.
fn peer(instance_id: &str) -> PeerInfo {
    PeerInfo {
        producer: Producer {
            instance_id: instance_id.to_owned(),
        },
    }
}

// The port sends each message of the base's control loop field for field: the wheels' hold as
// the wheel setpoint of the epoch's first measurement, then, once the wheels moved the base
// ahead, base_states with the odometry's frame, the robot frame, the report's time, the
// odometry_start_timestamp the base reports, the pose, the twist, the mode and the parts flag,
// and drive_states with the same state, each limit describe_base answers in its field, and the
// follow_state.
#[tokio::test(start_paused = true)]
async fn the_port_sends_each_message_of_the_control_loop_field_for_field() {
    const FIRST_NS: i64 = 1_000 * NANOS_PER_MILLI;
    const MOVED_NS: i64 = FIRST_NS + 100 * NANOS_PER_MILLI;
    const FIRST_ANGLE: f64 = 0.3;
    const MOVED_ANGLE: f64 = 0.35;
    let runner = NodeRunner::default();
    let tree = Arc::new(
        RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0"),
    );
    let publishers = port::publishers(&runner, tree, runner.publisher())
        .await
        .expect("the port's publishers");
    let config = Arc::new(config());
    let status = BaseStatus::default();
    let base = Base::new(
        Arc::clone(&config),
        status.clone(),
        MoveSlot::default(),
        PartsWithinFootprint::NoLimbs,
        publishers,
        runtime_clock,
    );
    let (events, receiving) = mpsc::channel(8);
    let (stop, stopped) = oneshot::channel::<()>();
    let control_loop = tokio::spawn(control::run(base, receiving, async {
        let _ = stopped.await;
    }));
    for (at_ns, angle) in [(FIRST_NS, FIRST_ANGLE), (MOVED_NS, MOVED_ANGLE)] {
        RUNTIME_NS.set(at_ns);
        let measured = WheelState {
            positions: [angle; 2],
            timestamp_ns: at_ns,
            follower: "wheels".to_owned(),
        };
        events
            .send(Event::Wheels(measured))
            .await
            .expect("the control loop runs");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    stop.send(()).expect("the control loop runs");
    control_loop.await.expect("the control loop ends");

    let published = runner.published.lock().expect("an unpoisoned lock");
    let hold = published
        .iter()
        .find(|payload| matches!(payload, Payload::WheelSetpoint { .. }));
    assert_eq!(
        hold,
        Some(&Payload::WheelSetpoint {
            timestamp: wire_from_ns(FIRST_NS),
            positions: [FIRST_ANGLE; 2],
            velocities: [0.0; 2],
            efforts: Vec::new(),
        })
    );
    let state = published
        .iter()
        .rev()
        .find_map(|payload| match payload {
            Payload::BaseState(state) => Some(state),
            _ => None,
        })
        .expect("a base_states");
    let [x, y, z] = state.pose.position;
    let elapsed_s = Duration::from_nanos((MOVED_NS - FIRST_NS) as u64).as_secs_f64();
    assert!(x > 0.0 && y == 0.0 && z == 0.0, "{state:?}");
    assert_eq!(state.timestamp, wire_from_ns(MOVED_NS));
    assert_eq!(
        Some(state.odometry_start_timestamp),
        status.odometry_start()
    );
    assert_eq!(
        (state.frame.as_str(), state.child_frame.as_str()),
        (ODOMETRY_FRAME, ROBOT_FRAME)
    );
    assert_eq!(state.pose.orientation, IDENTITY);
    let [forward, sideways, up] = state.twist.linear_velocity;
    assert!((forward * elapsed_s - x).abs() < 1e-12, "{state:?}");
    assert_eq!((sideways, up), (0.0, 0.0));
    assert_eq!(state.twist.angular_velocity, [0.0; 3]);
    assert_eq!(state.mode, "moving");
    assert!(state.parts_within_footprint);
    let (drive_state, linear, angular, follow_state) = published
        .iter()
        .rev()
        .find_map(|payload| match payload {
            Payload::DriveState(state, linear, angular, follow_state) => {
                Some((state, linear, angular, follow_state))
            }
            _ => None,
        })
        .expect("a drive_states");
    assert_eq!(drive_state, state);
    let limits = config.motion_limits();
    assert_eq!(
        *linear,
        MessageLinearLimits {
            min_velocity: limits.linear.min_velocity,
            max_velocity: limits.linear.max_velocity,
            max_acceleration: limits.linear.max_acceleration,
            max_deceleration: limits.linear.max_deceleration,
            deadband: limits.linear.deadband,
            rest_velocity: limits.linear.rest_velocity,
        }
    );
    assert_eq!(
        *angular,
        MessageAngularLimits {
            min_rate: limits.angular.min_rate,
            max_rate: limits.angular.max_rate,
            max_acceleration: limits.angular.max_acceleration,
            max_deceleration: limits.angular.max_deceleration,
            deadband: limits.angular.deadband,
            rest_rate: limits.angular.rest_rate,
        }
    );
    assert_eq!(follow_state, FollowState::Following.as_str());
    assert!(
        published
            .iter()
            .any(|payload| matches!(payload, Payload::Transforms(_)))
    );
}

// The port declares each topic's publisher under its own output's name: a port whose declare of
// one topic's publisher the runtime refuses gives no publishers, and logs that one declare under
// the name of the topic's output.
#[tokio::test]
async fn a_refused_declare_is_logged_under_its_outputs_name() {
    let topics = [
        (joint_setpoints::TOPIC, Output::Wheels),
        (base_states::TOPIC, Output::BaseStates),
        (drive_states::TOPIC, Output::DriveStates),
    ];
    for (topic, output) in topics {
        let (logged, _capture) = Logged::capture();
        let runner = NodeRunner {
            refused: Some(topic),
            ..Default::default()
        };
        let tree =
            RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0");
        let declared = port::publishers(&runner, Arc::new(tree), runner.publisher()).await;
        assert!(declared.is_err(), "the refused declare of {topic}");
        assert_eq!(
            logged.lines_holding(&format!("declare {} publisher", output.name())),
            1,
            "{topic}"
        );
    }
}

/// A final pose of the tests.
fn final_pose() -> FinalPose {
    FinalPose {
        frame: ODOMETRY_FRAME,
        timestamp: UNIX_EPOCH + Duration::from_secs(3),
        position: [1.0, 2.0, 3.0],
        orientation: [0.0, 0.0, 0.6, 0.8],
    }
}

// A goal context reads its caller's cancel and ends the goal through the generated context:
// completed and cancelled with the final pose as its action's item, field for field, and the
// time it ran, and failed in its action's kind of the failure's name; move_base's gives its
// feedback through the generated one.
#[tokio::test]
async fn a_goal_context_ends_its_goal_through_the_generated_one_field_for_field() {
    let cancel = Some("the caller cancelled".to_owned());
    let drive = Generated(drive_base::GoalContext {
        cancel: cancel.clone(),
        ends: drive_base::Ends::default(),
    });
    let moving = Generated(move_base::GoalContext {
        cancel,
        ends: move_base::Ends::default(),
    });
    let streaming = || Failure::new(BaseFailureKind::LeaderStreaming, "a leader drives the base");
    assert_eq!(
        drive.cancel_reason().as_deref(),
        Some("the caller cancelled")
    );
    assert_eq!(
        moving.cancel_reason().as_deref(),
        Some("the caller cancelled")
    );
    drive.complete(final_pose(), 1.5).await.expect("sent");
    drive
        .complete_cancelled("stopped".to_owned(), final_pose(), 2.5)
        .await
        .expect("sent");
    drive.fail(streaming()).await.expect("sent");
    moving.complete(final_pose(), 1.5).await.expect("sent");
    moving.publish_feedback(0.75, 0.25).await.expect("sent");
    moving.fail(streaming()).await.expect("sent");
    let FinalPose {
        timestamp,
        position,
        orientation,
        ..
    } = final_pose();
    let drive_pose = drive_base::DriveBaseResultFinalPose {
        frame: ODOMETRY_FRAME.to_owned(),
        timestamp,
        position,
        orientation,
    };
    let move_pose = move_base::MoveBaseResultFinalPose {
        frame: ODOMETRY_FRAME.to_owned(),
        timestamp,
        position,
        orientation,
    };
    assert_eq!(
        *drive.0.ends.lock().expect("an unpoisoned lock"),
        [
            Seen::Completed(drive_pose.clone(), 1.5),
            Seen::Cancelled("stopped".to_owned(), drive_pose, 2.5),
            Seen::Failed(
                drive_base::FailureKind::LeaderStreaming,
                "a leader drives the base".to_owned()
            ),
        ]
    );
    assert_eq!(
        *moving.0.ends.lock().expect("an unpoisoned lock"),
        [
            Seen::Completed(move_pose, 1.5),
            Seen::Feedback(0.75, 0.25),
            Seen::Failed(
                move_base::FailureKind::LeaderStreaming,
                "a leader drives the base".to_owned()
            ),
        ]
    );
}

// Each handler gives its goal's fields to the admission, field for field, and answers a
// refusal in its action's failure kind of the refusal's name: a drive whose linear velocity is
// not finite is rejected, and a move placed ahead of the robot is refused while the wheels are
// silent, each as the admission refuses the same goal. The placement waits on the runtime as
// the generated decider's does, on a multi-thread runtime.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refused_goal_is_answered_in_its_actions_failure_kind() {
    let _clock = SharedRuntimeClock::hold(SHARED_NS);
    let runner = Arc::new(NodeRunner::default());
    let drive = drive_base::GoalRequestData {
        velocity: drive_base::GoalVelocity {
            frame: None,
            timestamp: None,
            linear_velocity: [f64::NAN, 0.0, 0.0],
            angular_velocity: [0.0; 3],
        },
        hold_duration_s: 1.0,
        settle_timeout_s: 2.0,
    };
    let moving = move_base::GoalRequestData {
        target: move_base::GoalTarget {
            frame: None,
            timestamp: None,
            position: [1.0, 0.0, 0.0],
            orientation: IDENTITY,
        },
        duration_s: 0.0,
        settle_position_tolerance_m: 0.05,
        settle_orientation_tolerance_rad: 0.1,
        settle_timeout_s: 2.0,
    };
    runner
        .drive_goals
        .lock()
        .expect("an unpoisoned lock")
        .push(drive.clone());
    runner
        .move_goals
        .lock()
        .expect("an unpoisoned lock")
        .push(moving.clone());
    let config = Arc::new(config());
    let placer = Arc::new(placer_holding(vec![TransformRecord::new(
        ODOMETRY_FRAME,
        ROBOT_FRAME,
        [0.0; 3],
        IDENTITY,
    )]));
    let (status, slot) = (BaseStatus::default(), MoveSlot::default());
    let (events, _receiving) = mpsc::channel(1);
    actions::run_drive_base(
        Arc::clone(&runner),
        Arc::clone(&config),
        Arc::clone(&placer),
        status.clone(),
        slot.clone(),
        events.clone(),
    )
    .await
    .expect("the handler serves its goals");
    actions::run_move_base(
        Arc::clone(&runner),
        Arc::clone(&config),
        Arc::clone(&placer),
        status.clone(),
        slot.clone(),
        events,
    )
    .await
    .expect("the handler serves its goals");

    let drive_goal = DriveGoal {
        velocity: GoalVelocity {
            frame: drive.velocity.frame,
            timestamp: drive.velocity.timestamp,
            linear_velocity: drive.velocity.linear_velocity,
            angular_velocity: drive.velocity.angular_velocity,
        },
        hold_duration_s: drive.hold_duration_s,
        settle_timeout_s: drive.settle_timeout_s,
    };
    let (kind, message) = base_control_core::goal::admit_drive(
        &drive_goal,
        &config,
        &placer,
        &status,
        &slot,
        shared_runtime_clock,
    )
    .err()
    .expect("a velocity that is not finite")
    .for_member(drive_base::FailureKind::parse);
    assert_eq!(kind, drive_base::FailureKind::Rejected);
    assert_eq!(
        *runner.drive_decisions.lock().expect("an unpoisoned lock"),
        [Decided::Refused(kind, message)]
    );
    let move_goal = MoveGoal {
        target: GoalTarget {
            frame: moving.target.frame,
            timestamp: moving.target.timestamp,
            position: moving.target.position,
            orientation: moving.target.orientation,
        },
        duration_s: moving.duration_s,
        settle_position_tolerance_m: moving.settle_position_tolerance_m,
        settle_orientation_tolerance_rad: moving.settle_orientation_tolerance_rad,
        settle_timeout_s: moving.settle_timeout_s,
    };
    let (kind, message) = base_control_core::goal::admit_move(
        &move_goal,
        &config,
        &placer,
        &status,
        &slot,
        shared_runtime_clock,
    )
    .err()
    .expect("silent wheels")
    .for_member(move_base::FailureKind::parse);
    assert_eq!(kind, move_base::FailureKind::ResourceUnavailable);
    assert_eq!(
        *runner.move_decisions.lock().expect("an unpoisoned lock"),
        [Decided::Refused(kind, message)]
    );
}

/// A base's status as its control loop writes it once its wheels measured it standing and a
/// base_states reported their odometry, and the hold on the runtime clock every thread reads,
/// at [`SHARED_NS`], for the test to keep: the loop runs on that clock, takes one measurement at
/// its reading, and answers a robot stop, which it takes after the measurement.
async fn reporting_status(config: &Arc<BaseConfig>) -> (BaseStatus, SharedRuntimeClock) {
    let clock = SharedRuntimeClock::hold(SHARED_NS);
    let runner = NodeRunner::default();
    let tree = Arc::new(
        RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0"),
    );
    let publishers = port::publishers(&runner, tree, runner.publisher())
        .await
        .expect("the port's publishers");
    let status = BaseStatus::default();
    let base = Base::new(
        Arc::clone(config),
        status.clone(),
        MoveSlot::default(),
        PartsWithinFootprint::NoLimbs,
        publishers,
        shared_runtime_clock,
    );
    let (events, receiving) = mpsc::channel(2);
    let control_loop = tokio::spawn(control::run(base, receiving, std::future::pending()));
    let measured = WheelState {
        positions: [0.0; 2],
        timestamp_ns: SHARED_NS,
        follower: "wheels".to_owned(),
    };
    events
        .send(Event::Wheels(measured))
        .await
        .expect("the control loop runs");
    let (reply, stopped) = oneshot::channel();
    events
        .send(Event::Stop {
            reason: "the test asked".to_owned(),
            reply,
        })
        .await
        .expect("the control loop runs");
    within("the control loop's answer to the stop", stopped)
        .await
        .expect("the control loop answers the stop");
    control_loop.abort();
    assert!(status.reports() && status.odometry_start().is_some());
    (status, clock)
}

// Each handler gives its goal's fields to the admission field for field, each a value of its
// own, and hands an admitted goal to the control loop: the drive_base and move_base requests
// on the loop's channel are those the admission gives the same goals, each in a frame turned
// a quarter turn about +z from the robot frame. The placement waits on the runtime as the
// generated decider's does, on a multi-thread runtime.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_admitted_goal_reaches_the_control_loop_field_for_field() {
    let config = Arc::new(config());
    let (status, _clock) = reporting_status(&config).await;
    let placer = Arc::new(placer_holding(vec![
        TransformRecord::new(ODOMETRY_FRAME, ROBOT_FRAME, [0.0; 3], IDENTITY),
        TransformRecord::new(
            ROBOT_FRAME,
            "turned",
            [0.2, 0.0, 0.0],
            quaternion_of_yaw(FRAC_PI_2),
        ),
    ]));
    let at = Some(UNIX_EPOCH + Duration::from_secs(1));
    let drive = drive_base::GoalRequestData {
        velocity: drive_base::GoalVelocity {
            frame: Some("turned".to_owned()),
            timestamp: at,
            linear_velocity: [0.0, -0.1, 0.0],
            angular_velocity: [0.0, 0.0, 0.3],
        },
        hold_duration_s: 1.25,
        settle_timeout_s: 2.5,
    };
    let moving = move_base::GoalRequestData {
        target: move_base::GoalTarget {
            frame: Some("turned".to_owned()),
            timestamp: at,
            position: [0.5, 0.25, 0.0],
            orientation: quaternion_of_yaw(0.4),
        },
        duration_s: 4.0,
        settle_position_tolerance_m: 0.05,
        settle_orientation_tolerance_rad: 0.1,
        settle_timeout_s: 2.25,
    };
    let runner = Arc::new(NodeRunner::default());
    runner
        .drive_goals
        .lock()
        .expect("an unpoisoned lock")
        .push(drive.clone());
    runner
        .move_goals
        .lock()
        .expect("an unpoisoned lock")
        .push(moving.clone());
    let (events, mut control_loop) = mpsc::channel(2);
    let admit = |slot: MoveSlot| {
        (
            Arc::clone(&config),
            Arc::clone(&placer),
            status.clone(),
            slot,
        )
    };
    let (config_of, placer_of, status_of, slot) = admit(MoveSlot::default());
    actions::run_drive_base(
        Arc::clone(&runner),
        config_of,
        placer_of,
        status_of,
        slot,
        events.clone(),
    )
    .await
    .expect("the handler serves its goals");
    let Some(Event::Goal(AcceptedGoal::Drive { request, .. })) =
        within("the drive_base goal", control_loop.recv()).await
    else {
        panic!("the drive_base goal reaches the control loop");
    };
    let drive_goal = DriveGoal {
        velocity: GoalVelocity {
            frame: drive.velocity.frame,
            timestamp: drive.velocity.timestamp,
            linear_velocity: drive.velocity.linear_velocity,
            angular_velocity: drive.velocity.angular_velocity,
        },
        hold_duration_s: drive.hold_duration_s,
        settle_timeout_s: drive.settle_timeout_s,
    };
    let Ok((admitted, _claim)) = base_control_core::goal::admit_drive(
        &drive_goal,
        &config,
        &placer,
        &status,
        &MoveSlot::default(),
        shared_runtime_clock,
    ) else {
        panic!("the same drive is admitted");
    };
    assert_eq!(request, admitted);

    let (config_of, placer_of, status_of, slot) = admit(MoveSlot::default());
    actions::run_move_base(
        Arc::clone(&runner),
        config_of,
        placer_of,
        status_of,
        slot,
        events,
    )
    .await
    .expect("the handler serves its goals");
    let Some(Event::Goal(AcceptedGoal::Move { request, .. })) =
        within("the move_base goal", control_loop.recv()).await
    else {
        panic!("the move_base goal reaches the control loop");
    };
    let move_goal = MoveGoal {
        target: GoalTarget {
            frame: moving.target.frame,
            timestamp: moving.target.timestamp,
            position: moving.target.position,
            orientation: moving.target.orientation,
        },
        duration_s: moving.duration_s,
        settle_position_tolerance_m: moving.settle_position_tolerance_m,
        settle_orientation_tolerance_rad: moving.settle_orientation_tolerance_rad,
        settle_timeout_s: moving.settle_timeout_s,
    };
    let Ok((admitted, _claim)) = base_control_core::goal::admit_move(
        &move_goal,
        &config,
        &placer,
        &status,
        &MoveSlot::default(),
        shared_runtime_clock,
    ) else {
        panic!("the same move is admitted");
    };
    assert_eq!(request, admitted);
}

// Each listener hands the control loop its stream's messages field for field: a wheel
// measurement as the wheels' state at its time on the node's clock (ns), with the instance of
// the peer that sent it, and a leader's setpoint placed from its frame in the robot frame,
// stamped with its arrival on the node's clock.
#[tokio::test]
async fn the_listeners_hand_each_message_to_the_control_loop_field_for_field() {
    const ARRIVAL_NS: i64 = 5_000 * NANOS_PER_MILLI;
    RUNTIME_NS.set(ARRIVAL_NS);
    let runner = Arc::new(NodeRunner::default());
    let measured_at = UNIX_EPOCH + Duration::from_secs(4);
    runner.wheels.lock().expect("an unpoisoned lock").push((
        peer("wheels"),
        joint_states::Message {
            timestamp: measured_at,
            positions: [0.25, -0.5],
            velocities: Vec::new(),
            efforts: Vec::new(),
        },
    ));
    runner.setpoints.lock().expect("an unpoisoned lock").push((
        peer("leader"),
        drive_setpoints::Message {
            frame: Some("turned".to_owned()),
            timestamp: Some(measured_at),
            linear_velocity: [0.0, -0.2, 0.0],
            angular_velocity: [0.0, 0.0, 0.4],
        },
    ));
    let placer = Arc::new(placer_holding(vec![TransformRecord::new(
        ROBOT_FRAME,
        "turned",
        [0.0; 3],
        quaternion_of_yaw(FRAC_PI_2),
    )]));
    let (events, mut receiving) = mpsc::channel(4);
    streams::run_wheel_listener(Arc::clone(&runner), events.clone()).await;
    streams::run_setpoint_listener(runner, placer, events).await;

    let Some(Event::Wheels(wheels)) = within("the wheels' state", receiving.recv()).await else {
        panic!("the wheels' state");
    };
    assert_eq!(
        (
            wheels.positions,
            wheels.timestamp_ns,
            wheels.follower.as_str()
        ),
        ([0.25, -0.5], 4_000 * NANOS_PER_MILLI, "wheels")
    );
    let Some(Event::Setpoint {
        velocity,
        received_ns,
    }) = within("the leader's setpoint", receiving.recv()).await
    else {
        panic!("the leader's setpoint");
    };
    assert_eq!(received_ns, ARRIVAL_NS);
    let placed = [
        velocity.linear_x(),
        velocity.linear_y(),
        velocity.angular_z(),
    ];
    assert!(
        placed
            .iter()
            .zip([0.2, 0.0, 0.4])
            .all(|(axis, expected)| (axis - expected).abs() < 1e-12),
        "{placed:?}"
    );
}
