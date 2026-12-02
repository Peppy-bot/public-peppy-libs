//! What the control loop sends through its node: each message of the base's streams, which the
//! node builds from its contracts' generated types and publishes ([`BasePort`]), and the end and
//! the feedback of each goal the node's action handlers accepted ([`GoalContext`],
//! [`MoveFeedback`]). The port over a node's messaging ([`BaseWirePort`]) holds each publisher with
//! its build, the build of base_states and drive_states taking the fields each carries
//! ([`BaseStatesWire`], [`DriveStatesWire`]); a node declares it with
//! [`base_port!`](crate::base_port).

use std::fmt::Display;
use std::future::Future;
use std::marker::PhantomData;
use std::time::SystemTime;

use control_core::drive_link::FollowState;
use control_core::odometry::WheelSetpoint;
use control_core::port::{Built, Messaging, Outbound, PortError, TransformsBuild};
use frame_tree::MovingMessage;

use crate::config::MotionLimits;
use crate::control::{Ending, Outcome};
use crate::failure::Failure;

/// base_states' mode: standing while the base rests by base_state's rule, moving otherwise.
#[derive(Clone, Copy, Debug)]
pub enum BaseMode {
    Standing,
    Moving,
}

impl BaseMode {
    /// The mode as base_state names it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Standing => "standing",
            Self::Moving => "moving",
        }
    }
}

/// One base_states, as base_state carries it: when the wheels measured it, the
/// odometry_start_timestamp of its odometry, the robot frame (`child_frame`) in the odometry
/// frame (`frame`) where the odometry places it, the velocity the odometry measures in the
/// robot frame, the mode, and whether every part of the robot stands within its footprint.
#[derive(Clone, Copy, Debug)]
pub struct BaseState {
    pub timestamp: SystemTime,
    pub odometry_start: SystemTime,
    pub frame: &'static str,
    pub child_frame: &'static str,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub mode: BaseMode,
    pub parts_within_footprint: bool,
}

/// One drive_states, as drive_link carries it to the leader: the base's state as base_states
/// carries it, the base's limits as describe_base answers them, and its follow_state.
pub struct DriveState {
    pub state: BaseState,
    pub limits: MotionLimits,
    pub follow_state: FollowState,
}

/// How a goal ends, as its result carries it: its outcome, where the robot frame stands in odom
/// at its end, and how long the goal ran (s).
#[derive(Debug)]
pub struct GoalEnd {
    pub outcome: Outcome,
    pub final_pose: FinalPose,
    pub action_time_s: f64,
}

/// base_motion's final_pose: the robot frame in `frame`, odom, where the odometry places it at
/// the newest wheel measurement, measured at `timestamp`.
#[derive(Debug)]
pub struct FinalPose {
    pub frame: &'static str,
    pub timestamp: SystemTime,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// An accepted goal of base_motion, as the node's action handler holds it: the node wraps the
/// generated goal context of each action in one. The first end of a goal ends it, and a later
/// one does nothing.
pub trait GoalContext: Send + Sync + 'static {
    /// The reason of the cancel the goal's caller sent, if it did.
    fn cancel_reason(&self) -> Option<String>;

    /// Completes the goal with its final pose and the time it ran (s), or says why the end did
    /// not reach the goal's caller.
    fn complete(
        &self,
        final_pose: FinalPose,
        action_time_s: f64,
    ) -> impl Future<Output = Result<(), String>> + Send;

    /// Ends the goal cancelled for `reason`, with its final pose and the time it ran (s), or says
    /// why the end did not reach the goal's caller.
    fn complete_cancelled(
        &self,
        reason: String,
        final_pose: FinalPose,
        action_time_s: f64,
    ) -> impl Future<Output = Result<(), String>> + Send;

    /// Fails the goal, or says why the end did not reach the goal's caller.
    fn fail(&self, failure: Failure) -> impl Future<Output = Result<(), String>> + Send;

    /// Ends the goal on `end`: completed or cancelled with its final pose and the time it ran,
    /// or failed; or says why the end did not reach the goal's caller.
    fn end(&self, end: GoalEnd) -> impl Future<Output = Result<(), String>> + Send {
        async move {
            let GoalEnd {
                outcome,
                final_pose,
                action_time_s,
            } = end;
            match outcome {
                Outcome::Ending(Ending::Completed) => {
                    self.complete(final_pose, action_time_s).await
                }
                Outcome::Ending(Ending::Cancelled(reason)) => {
                    self.complete_cancelled(reason, final_pose, action_time_s)
                        .await
                }
                Outcome::Failed(failure) => self.fail(failure).await,
            }
        }
    }
}

/// What a generated goal context's end or feedback `sent` gives, as [`GoalContext`] and
/// [`MoveFeedback`] give it: its error in words.
pub async fn error_in_words<E: Display>(
    sent: impl Future<Output = Result<(), E>>,
) -> Result<(), String> {
    sent.await.map_err(|e| e.to_string())
}

/// The feedback of an accepted move_base goal.
pub trait MoveFeedback {
    /// Sends how far (m) and how far a turn (rad) the base stands from the target, or says why
    /// it was not sent.
    fn publish_feedback(
        &self,
        distance_remaining_m: f64,
        angle_remaining_rad: f64,
    ) -> impl Future<Output = Result<(), String>> + Send;
}

/// Where the control loop sends what it publishes: the node implements it with the generated
/// publishers of its contracts, and wraps the generated goal context of drive_base in its
/// `DriveContext` and that of move_base in its `MoveContext`.
pub trait BasePort: Send + Sync + 'static {
    type DriveContext: GoalContext;
    type MoveContext: GoalContext + MoveFeedback;

    /// Sends `setpoint`, the wheel setpoint of the step at `timestamp`, on joint_link.
    fn send_wheel_setpoint(
        &self,
        timestamp: SystemTime,
        setpoint: WheelSetpoint,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Sends `state` on base_states.
    fn send_base_state(
        &self,
        state: BaseState,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Sends `state` to the leader on drive_link's drive_states.
    fn send_drive_state(
        &self,
        state: DriveState,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Sends `message` on transforms.
    fn send_transforms(
        &self,
        message: MovingMessage,
    ) -> impl Future<Output = Result<(), PortError>> + Send;
}

/// One base_states as its build takes it: the fields of a [`BaseState`], each frame and the mode
/// as base_state names them.
#[derive(Debug, PartialEq)]
pub struct BaseStatesWire {
    pub timestamp: SystemTime,
    pub odometry_start: SystemTime,
    pub frame: String,
    pub child_frame: String,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub mode: String,
    pub parts_within_footprint: bool,
}

impl BaseState {
    /// The state as base_states carries it.
    fn wire(&self) -> BaseStatesWire {
        BaseStatesWire {
            timestamp: self.timestamp,
            odometry_start: self.odometry_start,
            frame: self.frame.to_owned(),
            child_frame: self.child_frame.to_owned(),
            position: self.position,
            orientation: self.orientation,
            linear_velocity: self.linear_velocity,
            angular_velocity: self.angular_velocity,
            mode: self.mode.as_str().to_owned(),
            parts_within_footprint: self.parts_within_footprint,
        }
    }
}

/// One drive_states as its build takes it: the base's state as base_states carries it, the
/// base's limits, and the follow_state as drive_link names it.
pub struct DriveStatesWire {
    pub state: BaseStatesWire,
    pub limits: MotionLimits,
    pub follow_state: String,
}

impl DriveState {
    /// The drive state as drive_states carries it.
    fn wire(self) -> DriveStatesWire {
        DriveStatesWire {
            state: self.state.wire(),
            limits: self.limits,
            follow_state: self.follow_state.as_str().to_owned(),
        }
    }
}

/// The build of a wheel setpoint on joint_link: its time, each wheel's position and rate, and
/// the efforts, which ride empty.
pub type WheelSetpointBuild<M> = fn(SystemTime, [f64; 2], [f64; 2], Vec<f64>) -> Built<M>;

/// The build of a base_states.
pub type BaseStatesBuild<M> = fn(BaseStatesWire) -> Built<M>;

/// The build of a drive_states.
pub type DriveStatesBuild<M> = fn(DriveStatesWire) -> Built<M>;

/// The publishers of the topics the base's control loop publishes on, each with its build, over
/// the node's messaging `M`; `Drive` and `Move`, the node's goal contexts of drive_base and
/// move_base, are the contexts of the goals the loop ends ([`BasePort`]).
pub struct BaseWirePort<M: Messaging, Drive, Move> {
    wheels: Outbound<M, WheelSetpointBuild<M>>,
    base_states: Outbound<M, BaseStatesBuild<M>>,
    drive_states: Outbound<M, DriveStatesBuild<M>>,
    transforms: Outbound<M, TransformsBuild<M>>,
    contexts: PhantomData<fn() -> (Drive, Move)>,
}

impl<M: Messaging, Drive, Move> BaseWirePort<M, Drive, Move> {
    /// The port of these publishers.
    pub fn new(
        wheels: Outbound<M, WheelSetpointBuild<M>>,
        base_states: Outbound<M, BaseStatesBuild<M>>,
        drive_states: Outbound<M, DriveStatesBuild<M>>,
        transforms: Outbound<M, TransformsBuild<M>>,
    ) -> Self {
        Self {
            wheels,
            base_states,
            drive_states,
            transforms,
            contexts: PhantomData,
        }
    }
}

impl<M, Drive, Move> BasePort for BaseWirePort<M, Drive, Move>
where
    M: Messaging,
    Drive: GoalContext,
    Move: GoalContext + MoveFeedback,
{
    type DriveContext = Drive;
    type MoveContext = Move;

    /// The efforts ride empty: the base neither commands nor measures them, which the contract
    /// spells as an empty list.
    async fn send_wheel_setpoint(
        &self,
        timestamp: SystemTime,
        setpoint: WheelSetpoint,
    ) -> Result<(), PortError> {
        let build = self.wheels.build();
        self.wheels
            .send(build(
                timestamp,
                setpoint.positions,
                setpoint.rates,
                Vec::new(),
            ))
            .await
    }

    async fn send_base_state(&self, state: BaseState) -> Result<(), PortError> {
        let build = self.base_states.build();
        self.base_states.send(build(state.wire())).await
    }

    async fn send_drive_state(&self, state: DriveState) -> Result<(), PortError> {
        let build = self.drive_states.build();
        self.drive_states.send(build(state.wire())).await
    }

    async fn send_transforms(&self, message: MovingMessage) -> Result<(), PortError> {
        let build = self.transforms.build();
        self.transforms.send(build(message)).await
    }
}

/// Declares a node's port of the base's control loop: a [`BaseWirePort`] over the node's
/// messaging, each topic's publisher declared with its generated `build_message`.
///
/// Input: the node's messaging, its wrapper of a generated goal context, and the generated
/// module of each action and topic the node has `use`d, with its payload of a message of
/// transforms:
///
/// ```text
/// base_control_core::base_port! {
///     messaging: Peppy,
///     context: Generated,
///     drive_base: drive_base,
///     move_base: move_base,
///     wheels: joint_setpoints,
///     base_states: base_states,
///     drive_states: drive_states,
///     transforms: transforms::payload,
/// }
/// ```
///
/// Emits `pub type Port`, the port whose goal contexts are `Generated<drive_base::GoalContext>`
/// and `Generated<move_base::GoalContext>`, and `pub async fn publishers(runner: &NodeRunner,
/// tree: Arc<RobotTree>, transforms: <Peppy as Messaging>::Publisher) ->
/// peppygen::Result<Publishers<Port>>`: the base's control loop's topics, each publisher declared
/// on `runner` but `transforms`, the node's one publisher of transforms, each message of the
/// base's transforms taken into `tree` as this instance publishes it: its core node and its
/// instance id. A publisher that is not declared is logged naming its output
/// ([`Output::name`](crate::control::Output::name)) and is the node's startup error.
///
/// Needs: in each topic's module, the generated `declare_publisher` and `build_message`; in
/// `base_states` and `drive_states`, `MessagePose` and `MessageTwist`, and in `drive_states`,
/// `MessageLinearLimits` and `MessageAngularLimits`; in each action's module, `GoalContext`; the
/// node's dependency `peppygen` under that name, as the path `::peppygen` names it where the
/// macro expands.
///
/// [`Publishers`]: crate::control::Publishers
#[macro_export]
macro_rules! base_port {
    (
        messaging: $messaging:ty,
        context: $context:ident,
        drive_base: $drive:ident,
        move_base: $move:ident,
        wheels: $wheels:ident,
        base_states: $base_states:ident,
        drive_states: $drive_states:ident,
        transforms: $($payload:ident)::+ $(,)?
    ) => {
        /// The node's port of the base's control loop: the publishers of the topics the control
        /// loop publishes on.
        pub type Port = $crate::port::BaseWirePort<
            $messaging,
            $context<$drive::GoalContext>,
            $context<$move::GoalContext>,
        >;

        /// The base's control loop's topics, each publisher declared on `runner` but
        /// `transforms`, the node's one publisher of transforms; each message of the base's
        /// transforms taken into `tree` as this instance publishes it: its core node and its
        /// instance id.
        pub async fn publishers(
            runner: &::peppygen::NodeRunner,
            tree: ::std::sync::Arc<$crate::__private::control_core::robot_tree::RobotTree>,
            transforms: <$messaging as $crate::__private::control_core::port::Messaging>::Publisher,
        ) -> ::peppygen::Result<$crate::control::Publishers<Port>> {
            use $crate::__private::control_core::port::{Outbound, TransformsBuild};
            use $crate::control::Output;
            use $crate::port::{BaseStatesBuild, BaseStatesWire, DriveStatesBuild, DriveStatesWire,
                WheelSetpointBuild};

            let processor = runner.processor();
            let port = $crate::port::BaseWirePort::new(
                Outbound::<$messaging, _>::declare(
                    Output::Wheels.name(),
                    $wheels::declare_publisher(runner),
                    $wheels::build_message as WheelSetpointBuild<$messaging>,
                )
                .await?,
                Outbound::<$messaging, _>::declare(
                    Output::BaseStates.name(),
                    $base_states::declare_publisher(runner),
                    (|state: BaseStatesWire| {
                        $crate::base_port!(@base_state $base_states, state)
                    }) as BaseStatesBuild<$messaging>,
                )
                .await?,
                Outbound::<$messaging, _>::declare(
                    Output::DriveStates.name(),
                    $drive_states::declare_publisher(runner),
                    (|drive: DriveStatesWire| {
                        let (state, linear, angular) =
                            (drive.state, drive.limits.linear, drive.limits.angular);
                        $crate::base_port!(@base_state $drive_states, state,
                            $drive_states::MessageLinearLimits {
                                min_velocity: linear.min_velocity,
                                max_velocity: linear.max_velocity,
                                max_acceleration: linear.max_acceleration,
                                max_deceleration: linear.max_deceleration,
                                deadband: linear.deadband,
                                rest_velocity: linear.rest_velocity,
                            },
                            $drive_states::MessageAngularLimits {
                                min_rate: angular.min_rate,
                                max_rate: angular.max_rate,
                                max_acceleration: angular.max_acceleration,
                                max_deceleration: angular.max_deceleration,
                                deadband: angular.deadband,
                                rest_rate: angular.rest_rate,
                            },
                            drive.follow_state
                        )
                    }) as DriveStatesBuild<$messaging>,
                )
                .await?,
                Outbound::new(transforms, $($payload)::+ as TransformsBuild<$messaging>),
            );
            let measured_by = $crate::__private::control_core::robot_tree::measured_by(
                processor.bound_core_node(),
                processor.bound_instance_id(),
            );
            Ok($crate::control::Publishers::new(port, tree, measured_by))
        }
    };
    // The message `$topic`'s generated build makes of a base state: `$state`'s fields, then
    // `$more`, the fields that follow them on the topic.
    (@base_state $topic:ident, $state:ident $(, $more:expr)*) => {
        $topic::build_message(
            $state.timestamp,
            $state.odometry_start,
            $state.frame,
            $state.child_frame,
            $topic::MessagePose {
                position: $state.position,
                orientation: $state.orientation,
            },
            $topic::MessageTwist {
                linear_velocity: $state.linear_velocity,
                angular_velocity: $state.angular_velocity,
            },
            $state.mode,
            $state.parts_within_footprint,
            $($more),*
        )
    };
}

/// Declares a node's goal contexts of base_motion's drive_base and move_base: each generated
/// context behind [`GoalContext`], and move_base's behind [`MoveFeedback`].
///
/// Input: the node's wrapper of a generated goal context, and the generated module of each
/// action, as the node has `use`d them:
///
/// ```text
/// base_control_core::base_goal_contexts! {
///     context: Generated,
///     drive_base: drive_base,
///     move_base: move_base,
/// }
/// ```
///
/// Emits [`GoalContext`] for `Generated<drive_base::GoalContext>` and
/// `Generated<move_base::GoalContext>`, through which the control loop reads each accepted
/// goal's cancel and ends it, its final pose given as the action's item; and [`MoveFeedback`]
/// for `Generated<move_base::GoalContext>`. An end or a feedback that does not reach the goal's
/// caller gives its error in words. The two generated contexts carry distinct types with an
/// identical surface, and each gets the same [`GoalContext`].
///
/// Needs: in each action's module, the generated `GoalContext` and `FailureKind`, and the item of
/// its result's final pose, `DriveBaseResultFinalPose` in `drive_base`'s and
/// `MoveBaseResultFinalPose` in `move_base`'s; the node's wrapper a tuple struct of the context.
#[macro_export]
macro_rules! base_goal_contexts {
    (
        context: $context:ident,
        drive_base: $drive:ident,
        move_base: $move:ident $(,)?
    ) => {
        $crate::base_goal_contexts!(@context $context, $drive, DriveBaseResultFinalPose);
        $crate::base_goal_contexts!(@context $context, $move, MoveBaseResultFinalPose);

        impl $crate::port::MoveFeedback for $context<$move::GoalContext> {
            async fn publish_feedback(
                &self,
                distance_remaining_m: f64,
                angle_remaining_rad: f64,
            ) -> ::core::result::Result<(), String> {
                $crate::port::error_in_words(
                    self.0
                        .publish_feedback(distance_remaining_m, angle_remaining_rad),
                )
                .await
            }
        }
    };
    (@context $context:ident, $action:ident, $final_pose:ident) => {
        impl $crate::port::GoalContext for $context<$action::GoalContext> {
            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }

            async fn complete(
                &self,
                final_pose: $crate::port::FinalPose,
                action_time_s: f64,
            ) -> ::core::result::Result<(), String> {
                $crate::port::error_in_words(self.0.complete(
                    $crate::__final_pose!(final_pose => $action::$final_pose),
                    action_time_s,
                ))
                .await
            }

            async fn complete_cancelled(
                &self,
                reason: String,
                final_pose: $crate::port::FinalPose,
                action_time_s: f64,
            ) -> ::core::result::Result<(), String> {
                $crate::port::error_in_words(self.0.complete_cancelled(
                    reason,
                    $crate::__final_pose!(final_pose => $action::$final_pose),
                    action_time_s,
                ))
                .await
            }

            async fn fail(
                &self,
                failure: $crate::failure::Failure,
            ) -> ::core::result::Result<(), String> {
                let (kind, message) = failure.for_member($action::FailureKind::parse);
                $crate::port::error_in_words(self.0.fail(kind, message)).await
            }
        }
    };
}

/// The final pose `$final_pose` as `$item`, field for field: each action's result generates an
/// item type of its own.
#[doc(hidden)]
#[macro_export]
macro_rules! __final_pose {
    ($final_pose:expr => $($item:ident)::+) => {{
        let final_pose: $crate::port::FinalPose = $final_pose;
        $($item)::+ {
            frame: final_pose.frame.to_owned(),
            timestamp: final_pose.timestamp,
            position: final_pose.position,
            orientation: final_pose.orientation,
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::{Arc, Mutex};
    use std::time::{Duration, UNIX_EPOCH};

    use frame_tree::TransformRecord;

    use crate::config::{AngularLimits, LinearLimits};
    use crate::test_rig::NoGoal;

    /// A message as its topic's build builds it, field for field: a drive_states its base state,
    /// its limits in their contract order, and its follow_state.
    #[derive(Debug, PartialEq)]
    enum Message {
        Wheels(SystemTime, [f64; 2], [f64; 2], Vec<f64>),
        BaseStates(BaseStatesWire),
        DriveStates(BaseStatesWire, Vec<f64>, String),
        Transforms(MovingMessage),
    }

    /// What the port's publishers published, in order: each topic's name and its message.
    type Published = Arc<Mutex<Vec<(&'static str, Message)>>>;

    /// A messaging whose publishers record what they publish.
    struct Recording;

    /// A publisher of [`Recording`]: its topic's name and the record it adds to.
    struct Publisher {
        topic: &'static str,
        published: Published,
    }

    impl Messaging for Recording {
        type Publisher = Publisher;
        type Payload = Message;
        type Error = String;

        async fn publish(publisher: &Publisher, payload: Message) -> Result<(), String> {
            publisher
                .published
                .lock()
                .expect("no panic while publishing")
                .push((publisher.topic, payload));
            Ok(())
        }
    }

    fn wheels(
        timestamp: SystemTime,
        positions: [f64; 2],
        rates: [f64; 2],
        efforts: Vec<f64>,
    ) -> Built<Recording> {
        Ok(Message::Wheels(timestamp, positions, rates, efforts))
    }

    fn base_states(wire: BaseStatesWire) -> Built<Recording> {
        Ok(Message::BaseStates(wire))
    }

    fn drive_states(wire: DriveStatesWire) -> Built<Recording> {
        let (linear, angular) = (wire.limits.linear, wire.limits.angular);
        let limits = [
            linear.min_velocity,
            linear.max_velocity,
            linear.max_acceleration,
            linear.max_deceleration,
            linear.deadband,
            linear.rest_velocity,
        ]
        .concat()
        .into_iter()
        .chain([
            angular.min_rate,
            angular.max_rate,
            angular.max_acceleration,
            angular.max_deceleration,
            angular.deadband,
            angular.rest_rate,
        ])
        .collect();
        Ok(Message::DriveStates(wire.state, limits, wire.follow_state))
    }

    fn transforms(message: MovingMessage) -> Built<Recording> {
        Ok(Message::Transforms(message))
    }

    /// A port whose every topic records into `published` under its name.
    fn port(published: &Published) -> BaseWirePort<Recording, NoGoal, NoGoal> {
        let topic = |topic| Publisher {
            topic,
            published: Arc::clone(published),
        };
        BaseWirePort::new(
            Outbound::new(topic("wheels"), wheels),
            Outbound::new(topic("base_states"), base_states),
            Outbound::new(topic("drive_states"), drive_states),
            Outbound::new(topic("transforms"), transforms),
        )
    }

    // Each send goes out on its own topic, its message shaped field for field: a wheel
    // setpoint's efforts empty, base_states' frames and mode as base_state names them, and
    // drive_states' limits and follow_state as drive_link carries them.
    #[tokio::test]
    async fn each_send_builds_its_message_on_its_topic() {
        let published = Published::default();
        let port = port(&published);
        let at = UNIX_EPOCH + Duration::from_secs(20);
        let started = UNIX_EPOCH + Duration::from_secs(1);
        let state = BaseState {
            timestamp: at,
            odometry_start: started,
            frame: "odom",
            child_frame: "base_footprint",
            position: [1.0, 2.0, 0.0],
            orientation: [0.0, 0.0, 0.6, 0.8],
            linear_velocity: [0.3, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.2],
            mode: BaseMode::Moving,
            parts_within_footprint: true,
        };
        let limits = || MotionLimits {
            linear: LinearLimits {
                min_velocity: [1.0, 2.0],
                max_velocity: [3.0, 4.0],
                max_acceleration: [5.0, 6.0],
                max_deceleration: [7.0, 8.0],
                deadband: [9.0, 10.0],
                rest_velocity: [11.0, 12.0],
            },
            angular: AngularLimits {
                min_rate: 13.0,
                max_rate: 14.0,
                max_acceleration: 15.0,
                max_deceleration: 16.0,
                deadband: 17.0,
                rest_rate: 18.0,
            },
        };
        let moved = MovingMessage {
            timestamp: at,
            transforms: vec![TransformRecord::new(
                "odom",
                "base_footprint",
                [1.0, 2.0, 0.0],
                [0.0, 0.0, 0.6, 0.8],
            )],
            start_timestamp: started,
        };
        let setpoint = WheelSetpoint {
            positions: [1.5, 2.5],
            rates: [0.5, 0.25],
        };

        let sent = [
            port.send_wheel_setpoint(at, setpoint).await,
            port.send_base_state(state).await,
            port.send_drive_state(DriveState {
                state,
                limits: limits(),
                follow_state: FollowState::BaseMode,
            })
            .await,
            port.send_transforms(moved.clone()).await,
        ];

        assert!(sent.iter().all(Result::is_ok), "{sent:?}");
        let wire = || BaseStatesWire {
            timestamp: at,
            odometry_start: started,
            frame: "odom".to_string(),
            child_frame: "base_footprint".to_string(),
            position: [1.0, 2.0, 0.0],
            orientation: [0.0, 0.0, 0.6, 0.8],
            linear_velocity: [0.3, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.2],
            mode: "moving".to_string(),
            parts_within_footprint: true,
        };
        assert_eq!(
            *published.lock().expect("no panic while publishing"),
            [
                (
                    "wheels",
                    Message::Wheels(at, [1.5, 2.5], [0.5, 0.25], Vec::new())
                ),
                ("base_states", Message::BaseStates(wire())),
                (
                    "drive_states",
                    Message::DriveStates(
                        wire(),
                        (1..=18).map(f64::from).collect(),
                        "base_mode".to_string()
                    )
                ),
                ("transforms", Message::Transforms(moved)),
            ]
        );
    }

    /// A goal context that records each end it is asked for, in words, and reached its caller.
    #[derive(Default)]
    struct Ends(Mutex<Vec<String>>);

    impl Ends {
        fn note(&self, end: String) -> Result<(), String> {
            self.0.lock().expect("no panic while noting").push(end);
            Ok(())
        }
    }

    impl GoalContext for Ends {
        fn cancel_reason(&self) -> Option<String> {
            None
        }

        async fn complete(&self, pose: FinalPose, action_time_s: f64) -> Result<(), String> {
            self.note(format!(
                "completed at {:?} after {action_time_s} s",
                pose.position
            ))
        }

        async fn complete_cancelled(
            &self,
            reason: String,
            pose: FinalPose,
            action_time_s: f64,
        ) -> Result<(), String> {
            self.note(format!(
                "cancelled for {reason} at {:?} after {action_time_s} s",
                pose.position
            ))
        }

        async fn fail(&self, failure: Failure) -> Result<(), String> {
            self.note(format!("failed: {failure:?}"))
        }
    }

    // A goal ends on its outcome: completed or cancelled for its reason with its final pose
    // and the time it ran, or failed with its failure.
    #[tokio::test]
    async fn a_goal_ends_on_its_outcome() {
        let ends = Ends::default();
        let end = |outcome| GoalEnd {
            outcome,
            final_pose: FinalPose {
                frame: "odom",
                timestamp: UNIX_EPOCH,
                position: [1.0, 2.0, 0.0],
                orientation: [0.0, 0.0, 0.0, 1.0],
            },
            action_time_s: 3.5,
        };
        let failure = Failure::new(crate::failure::FailureKind::Timeout, "unsettled");
        for outcome in [
            Outcome::Ending(Ending::Completed),
            Outcome::Ending(Ending::Cancelled("stopped: operator".to_string())),
            Outcome::Failed(failure.clone()),
        ] {
            assert_eq!(ends.end(end(outcome)).await, Ok(()));
        }
        assert_eq!(
            *ends.0.lock().expect("no panic while noting"),
            [
                "completed at [1.0, 2.0, 0.0] after 3.5 s".to_string(),
                "cancelled for stopped: operator at [1.0, 2.0, 0.0] after 3.5 s".to_string(),
                format!("failed: {failure:?}"),
            ]
        );
    }
}
