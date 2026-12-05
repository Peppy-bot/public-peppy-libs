//! The output port of the coordination loop over a node's messaging
//! ([`ArmPort`]): every publisher of the arms' pairing slots and topics, each
//! message built under the timestamp the loop gives it by its slot's build and
//! published, or the reason it did not go out. A node declares its port with
//! [`arm_port!`](crate::arm_port), and on a robot with a lift, the lift's port
//! of its pairing slot and of lift_states ([`LiftPort`]) with
//! [`lift_port!`](crate::lift_port).
//!
//! Each pairing slot is its own generated module, so two slots carrying the
//! same schema expose two distinct `build_message` items. Holding each build
//! as a function pointer of its schema's alias ([`JointBuild`] and its
//! siblings) lets one [`Outbound`] type serve both arms of a pairing, and the
//! send path is written once for every slot.

use std::future::Future;
use std::time::SystemTime;

use control_core::geometry::pose_arrays;
use control_core::port::{Built, Messaging, Outbound, PortError, TransformsBuild};
use frame_tree::MovingMessage;
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;

use crate::lift::LiftOutputs;
use crate::outputs::{LimbStateSnapshot, LimbStatesWire, Output, Outputs};
use crate::robot::ARMS;
use crate::streams::GripperState;

/// A joint vector slot: `joint_setpoints` downstream and `joint_states`
/// upstream share this schema.
pub type JointBuild<M> = fn(SystemTime, Vec<f64>, Vec<f64>, Vec<f64>) -> Built<M>;

/// A commanded aperture: the opening fraction and the effort cap to relay.
pub type OpeningBuild<M> = fn(SystemTime, f64, f64) -> Built<M>;

/// A measured aperture: the opening fraction, the measured effort, and the
/// follower's effort ceiling.
pub type ApertureBuild<M> = fn(SystemTime, f64, f64, f64) -> Built<M>;

/// An end-effector pose in a frame: position and scalar-last quaternion.
pub type PoseBuild<M> = fn(String, SystemTime, [f64; 3], [f64; 4]) -> Built<M>;

/// The governor proximity readout: nearest-pair distance and links, plus the
/// disposition of the commanded motion.
pub type StatusBuild<M> = fn(SystemTime, f64, String, String, bool, bool) -> Built<M>;

/// The whole-robot state snapshot: its frame, the time it holds at, and its
/// fields as limb_states carries them.
pub type LimbStateBuild<M> = fn(String, SystemTime, LimbStatesWire) -> Built<M>;

/// Every publisher the coordination loop sends on, declared once at bringup.
pub struct ArmPort<M: Messaging> {
    /// The governed joint setpoints, one per paired arm.
    pub arm_setpoints: PerArm<Outbound<M, JointBuild<M>>, ARMS>,
    /// The governed gripper opening fractions, one per paired gripper.
    pub gripper_setpoints: PerArm<Outbound<M, OpeningBuild<M>>, ARMS>,
    /// Each arm's measured state, relayed up its leader slot so the leading
    /// node sees the same back-channel a follower gives the backbone.
    pub arm_states: PerArm<Outbound<M, JointBuild<M>>, ARMS>,
    /// Each gripper's measured state, relayed up its leader slot.
    pub gripper_states: PerArm<Outbound<M, ApertureBuild<M>>, ARMS>,
    /// Each arm's measured end-effector pose, relayed up its Cartesian leader
    /// slot in pose mode (an unpaired slot is a no-op).
    pub arm_pose_states: PerArm<Outbound<M, PoseBuild<M>>, ARMS>,
    /// The governor proximity readout, on its contract-backed topic.
    pub status: Outbound<M, StatusBuild<M>>,
    /// The whole-robot state snapshot, on its contract-backed topic.
    pub limb_states: Outbound<M, LimbStateBuild<M>>,
    /// The transforms of the joints each snapshot measures, on the node's one
    /// publisher of transforms.
    pub transforms: Outbound<M, TransformsBuild<M>>,
}

/// The slots of the output each arm sends on, `output` naming each: the left
/// arm's publisher declared by its future with its build, then the right
/// arm's, in the place order of [`TWO_ARM_LIMBS`](robot_description::TWO_ARM_LIMBS).
pub async fn declare_arms<M: Messaging, B>(
    output: fn(ArmId) -> Output,
    left: (impl Future<Output = Result<M::Publisher, M::Error>>, B),
    right: (impl Future<Output = Result<M::Publisher, M::Error>>, B),
) -> Result<PerArm<Outbound<M, B>, ARMS>, M::Error> {
    let (left_declaring, left_build) = left;
    let (right_declaring, right_build) = right;
    Ok(PerArm::new([
        Outbound::declare(&output(ArmId::new(0)).name(), left_declaring, left_build).await?,
        Outbound::declare(&output(ArmId::new(1)).name(), right_declaring, right_build).await?,
    ]))
}

/// Send one limb's joint vector on `slot`. Efforts ride empty: the backbone
/// neither commands nor measures them, which the contract spells as an empty
/// list.
async fn send_joints<M: Messaging>(
    slot: &Outbound<M, JointBuild<M>>,
    timestamp: SystemTime,
    positions: &JointVec,
    velocities: &JointVec,
) -> Result<(), PortError> {
    let build = slot.build();
    slot.send(build(
        timestamp,
        positions.to_vec(),
        velocities.to_vec(),
        Vec::new(),
    ))
    .await
}

impl<M: Messaging> Outputs for ArmPort<M> {
    async fn send_arm_setpoint(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> Result<(), PortError> {
        send_joints(&self.arm_setpoints[arm], timestamp, positions, velocities).await
    }

    /// The effort cap `None` rides as the wire's 0: no preference, leaving the
    /// follower's configured ceiling in charge.
    async fn send_gripper_setpoint(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        opening: f64,
        max_effort: Option<f64>,
    ) -> Result<(), PortError> {
        let slot = &self.gripper_setpoints[arm];
        let build = slot.build();
        slot.send(build(timestamp, opening, max_effort.unwrap_or(0.0)))
            .await
    }

    async fn relay_arm_state(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> Result<(), PortError> {
        send_joints(&self.arm_states[arm], timestamp, positions, velocities).await
    }

    /// The pose that lets a Cartesian leader hold no kinematics of its own.
    async fn relay_arm_pose(
        &self,
        arm: ArmId,
        frame: &str,
        timestamp: SystemTime,
        pose: &Isometry3<f64>,
    ) -> Result<(), PortError> {
        let slot = &self.arm_pose_states[arm];
        let build = slot.build();
        let (position, orientation) = pose_arrays(pose);
        slot.send(build(frame.to_owned(), timestamp, position, orientation))
            .await
    }

    /// The gripper's state as its follower reported it.
    async fn relay_gripper_state(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        measured: &GripperState,
    ) -> Result<(), PortError> {
        let slot = &self.gripper_states[arm];
        let build = slot.build();
        slot.send(build(
            timestamp,
            measured.fraction,
            measured.effort,
            measured.max_effort,
        ))
        .await
    }

    async fn send_status(
        &self,
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) -> Result<(), PortError> {
        let build = self.status.build();
        self.status
            .send(build(
                timestamp, distance, link_a, link_b, throttling, stopped,
            ))
            .await
    }

    async fn send_limb_states(
        &self,
        frame: &str,
        snapshot: &LimbStateSnapshot,
    ) -> Result<(), PortError> {
        let build = self.limb_states.build();
        self.limb_states
            .send(build(
                frame.to_owned(),
                snapshot.measured_at,
                snapshot.wire(),
            ))
            .await
    }

    async fn send_transforms(&self, message: MovingMessage) -> Result<(), PortError> {
        let build = self.transforms.build();
        self.transforms.send(build(message)).await
    }
}

/// The lift's command on its pairing slot: the position of its one joint, the
/// velocity of the step to it, and the joint's efforts.
pub type LiftSetpointBuild<M> = fn(SystemTime, [f64; 1], [f64; 1], Vec<f64>) -> Built<M>;

/// One lift_states: the lift's measured position and velocity.
pub type LiftStatesBuild<M> = fn(SystemTime, f64, f64) -> Built<M>;

/// The publishers the coordination loop sends the lift's command and state
/// on, declared once at setup.
pub struct LiftPort<M: Messaging> {
    /// The lift's command, on its pairing slot.
    pub setpoints: Outbound<M, LiftSetpointBuild<M>>,
    /// The lift's measured state, on its contract-backed topic.
    pub states: Outbound<M, LiftStatesBuild<M>>,
}

impl<M: Messaging> LiftOutputs for LiftPort<M> {
    /// Efforts ride empty: the backbone neither commands nor measures them,
    /// which the contract spells as an empty list.
    async fn send_lift_setpoint(
        &self,
        timestamp: SystemTime,
        position: f64,
        velocity: f64,
    ) -> Result<(), PortError> {
        let build = self.setpoints.build();
        self.setpoints
            .send(build(timestamp, [position], [velocity], Vec::new()))
            .await
    }

    async fn send_lift_states(
        &self,
        timestamp: SystemTime,
        position: f64,
        velocity: f64,
    ) -> Result<(), PortError> {
        let build = self.states.build();
        self.states.send(build(timestamp, position, velocity)).await
    }
}

/// Declares a node's port of the coordination loop: an [`ArmPort`] over the
/// node's messaging, each slot's publisher declared with its generated
/// `build_message`.
///
/// Input: the node's messaging, the generated module of each slot the node has
/// `use`d, the left arm's before the right arm's, and the node's payload of a
/// message of transforms:
///
/// ```text
/// arm_control_core::arm_port! {
///     messaging: Peppy,
///     arm_setpoints: [left_arm::joint_setpoints, right_arm::joint_setpoints],
///     gripper_setpoints: [left_gripper::gripper_setpoints, right_gripper::gripper_setpoints],
///     arm_states: [leader_left_arm::joint_states, leader_right_arm::joint_states],
///     gripper_states: [leader_left_gripper::gripper_states, leader_right_gripper::gripper_states],
///     arm_pose_states: [leader_left_arm_pose::pose_states, leader_right_arm_pose::pose_states],
///     status: collision_status,
///     limb_states: limb_states,
///     transforms: transforms::payload,
/// }
/// ```
///
/// Emits `pub(crate) type Port = ArmPort<Peppy>;` and `pub(crate) async fn publishers(runner:
/// &NodeRunner, stamping: Stamping, tree: Arc<RobotTree>, transforms:
/// <Peppy as Messaging>::Publisher) -> peppygen::Result<Publishers<Port>>`,
/// which declares each slot's publisher on `runner`, its failure logged naming
/// the slot ([`Output::name`]) and the node's startup error, sends the
/// transforms on `transforms`, and gives the loop's [`Publishers`] over the
/// port, its transforms taken into `tree` as this instance publishes them
/// ([`measured_by`](control_core::robot_tree::measured_by)).
///
/// Needs: in each slot's module, the generated `declare_publisher` and
/// `build_message` of the schema of its alias ([`JointBuild`],
/// [`OpeningBuild`], [`ApertureBuild`], [`PoseBuild`], [`StatusBuild`]); in
/// `limb_states`, `build_message` and `MessageGraspPointsItem`; the payload
/// a [`TransformsBuild`]; the node's dependency `peppygen` under that name, as
/// the path `::peppygen` names it where the macro expands.
///
/// [`Publishers`]: crate::outputs::Publishers
#[macro_export]
macro_rules! arm_port {
    (
        messaging: $messaging:ty,
        arm_setpoints: [
            $arm_left:ident :: $arm_left_topic:ident,
            $arm_right:ident :: $arm_right_topic:ident $(,)?
        ],
        gripper_setpoints: [
            $gripper_left:ident :: $gripper_left_topic:ident,
            $gripper_right:ident :: $gripper_right_topic:ident $(,)?
        ],
        arm_states: [
            $state_left:ident :: $state_left_topic:ident,
            $state_right:ident :: $state_right_topic:ident $(,)?
        ],
        gripper_states: [
            $aperture_left:ident :: $aperture_left_topic:ident,
            $aperture_right:ident :: $aperture_right_topic:ident $(,)?
        ],
        arm_pose_states: [
            $pose_left:ident :: $pose_left_topic:ident,
            $pose_right:ident :: $pose_right_topic:ident $(,)?
        ],
        status: $status:ident,
        limb_states: $limb_states:ident,
        transforms: $($payload:ident)::+ $(,)?
    ) => {
        /// The node's port of the coordination loop.
        pub(crate) type Port = $crate::port::ArmPort<$messaging>;

        /// The coordination loop's outputs, each publisher declared on
        /// `runner` but `transforms`, the node's one publisher of transforms;
        /// each message stamped and worked out as the arms' bringup gives in
        /// `stamping`, the transforms of each snapshot taken into `tree` as
        /// this instance publishes them: its core node and its instance id.
        pub(crate) async fn publishers(
            runner: &::peppygen::NodeRunner,
            stamping: $crate::outputs::Stamping,
            tree: ::std::sync::Arc<$crate::__private::control_core::robot_tree::RobotTree>,
            transforms: <$messaging as $crate::__private::control_core::port::Messaging>::Publisher,
        ) -> ::peppygen::Result<$crate::outputs::Publishers<Port>> {
            use $crate::__private::control_core::port::Outbound;
            use $crate::outputs::{LimbStatesWire, Output, Publishers};
            use $crate::port::{
                ApertureBuild, ArmPort, JointBuild, LimbStateBuild, OpeningBuild, PoseBuild,
                StatusBuild, declare_arms,
            };

            let processor = runner.processor();
            let port = ArmPort {
                arm_setpoints: declare_arms::<$messaging, _>(
                    Output::ArmSetpoints,
                    (
                        $arm_left::$arm_left_topic::declare_publisher(runner),
                        $arm_left::$arm_left_topic::build_message as JointBuild<$messaging>,
                    ),
                    (
                        $arm_right::$arm_right_topic::declare_publisher(runner),
                        $arm_right::$arm_right_topic::build_message as JointBuild<$messaging>,
                    ),
                )
                .await?,
                gripper_setpoints: declare_arms::<$messaging, _>(
                    Output::GripperSetpoints,
                    (
                        $gripper_left::$gripper_left_topic::declare_publisher(runner),
                        $gripper_left::$gripper_left_topic::build_message
                            as OpeningBuild<$messaging>,
                    ),
                    (
                        $gripper_right::$gripper_right_topic::declare_publisher(runner),
                        $gripper_right::$gripper_right_topic::build_message
                            as OpeningBuild<$messaging>,
                    ),
                )
                .await?,
                arm_states: declare_arms::<$messaging, _>(
                    Output::ArmStates,
                    (
                        $state_left::$state_left_topic::declare_publisher(runner),
                        $state_left::$state_left_topic::build_message as JointBuild<$messaging>,
                    ),
                    (
                        $state_right::$state_right_topic::declare_publisher(runner),
                        $state_right::$state_right_topic::build_message as JointBuild<$messaging>,
                    ),
                )
                .await?,
                gripper_states: declare_arms::<$messaging, _>(
                    Output::GripperStates,
                    (
                        $aperture_left::$aperture_left_topic::declare_publisher(runner),
                        $aperture_left::$aperture_left_topic::build_message
                            as ApertureBuild<$messaging>,
                    ),
                    (
                        $aperture_right::$aperture_right_topic::declare_publisher(runner),
                        $aperture_right::$aperture_right_topic::build_message
                            as ApertureBuild<$messaging>,
                    ),
                )
                .await?,
                arm_pose_states: declare_arms::<$messaging, _>(
                    Output::ArmPoses,
                    (
                        $pose_left::$pose_left_topic::declare_publisher(runner),
                        $pose_left::$pose_left_topic::build_message as PoseBuild<$messaging>,
                    ),
                    (
                        $pose_right::$pose_right_topic::declare_publisher(runner),
                        $pose_right::$pose_right_topic::build_message as PoseBuild<$messaging>,
                    ),
                )
                .await?,
                status: Outbound::<$messaging, _>::declare(
                    &Output::Status.name(),
                    $status::declare_publisher(runner),
                    $status::build_message as StatusBuild<$messaging>,
                )
                .await?,
                limb_states: Outbound::<$messaging, _>::declare(
                    &Output::LimbStates.name(),
                    $limb_states::declare_publisher(runner),
                    (|frame: ::std::string::String,
                      measured_at: ::std::time::SystemTime,
                      wire: LimbStatesWire| {
                        $limb_states::build_message(
                            frame,
                            measured_at,
                            wire.arm_names,
                            wire.joints_per_arm,
                            wire.joints,
                            $crate::__grasp_points!(
                                wire.grasp_points => $limb_states::MessageGraspPointsItem
                            ),
                            wire.gripper_names,
                            wire.openings,
                        )
                    }) as LimbStateBuild<$messaging>,
                )
                .await?,
                transforms: Outbound::new(
                    transforms,
                    $($payload)::+
                        as $crate::__private::control_core::port::TransformsBuild<$messaging>,
                ),
            };
            let measured_by = $crate::__private::control_core::robot_tree::measured_by(
                processor.bound_core_node(),
                processor.bound_instance_id(),
            );
            Ok(Publishers::new(port, stamping, tree, measured_by))
        }
    };
}

/// Declares a node's port of the lift's sends: a [`LiftPort`] over the node's
/// messaging, each publisher declared with its generated `build_message`.
///
/// Input: the node's messaging, the generated module of the lift's pairing
/// slot and of lift_states, as the node has `use`d them:
///
/// ```text
/// arm_control_core::lift_port! {
///     messaging: Peppy,
///     setpoints: lift::joint_setpoints,
///     states: lift_states,
/// }
/// ```
///
/// Emits `pub(crate) type Port = LiftPort<Peppy>;` and `pub(crate) async fn
/// publishers(runner: &NodeRunner) -> peppygen::Result<Port>`, which declares
/// each publisher on `runner`, its failure logged naming its output
/// ([`setpoints_output`](crate::lift::setpoints_output) of the slot's link id,
/// [`STATES_OUTPUT`](crate::lift::STATES_OUTPUT)) and the node's startup
/// error.
///
/// Needs: in the slot's module, the generated `LINK_ID`, `declare_publisher`
/// and `build_message` of a [`LiftSetpointBuild`]; in lift_states',
/// `declare_publisher` and `build_message` of a [`LiftStatesBuild`]; the
/// node's dependency `peppygen` under that name, as the path `::peppygen`
/// names it where the macro expands.
#[macro_export]
macro_rules! lift_port {
    (
        messaging: $messaging:ty,
        setpoints: $slot:ident :: $setpoints:ident,
        states: $states:ident $(,)?
    ) => {
        /// The node's port of the lift's sends.
        pub(crate) type Port = $crate::port::LiftPort<$messaging>;

        /// The lift's publishers of its command and its state, each declared
        /// on `runner`.
        pub(crate) async fn publishers(
            runner: &::peppygen::NodeRunner,
        ) -> ::peppygen::Result<Port> {
            use $crate::__private::control_core::port::Outbound;
            use $crate::port::{LiftPort, LiftSetpointBuild, LiftStatesBuild};

            Ok(LiftPort {
                setpoints: Outbound::<$messaging, _>::declare(
                    &$crate::lift::setpoints_output($slot::$setpoints::LINK_ID),
                    $slot::$setpoints::declare_publisher(runner),
                    $slot::$setpoints::build_message as LiftSetpointBuild<$messaging>,
                )
                .await?,
                states: Outbound::<$messaging, _>::declare(
                    $crate::lift::STATES_OUTPUT,
                    $states::declare_publisher(runner),
                    $states::build_message as LiftStatesBuild<$messaging>,
                )
                .await?,
            })
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use frame_tree::TransformRecord;
    use srs_model::nalgebra::{Translation3, UnitQuaternion};

    use arm_fixtures::{LEFT, RIGHT};

    /// A message as its slot's build builds it, field for field.
    #[derive(Debug, PartialEq)]
    enum Message {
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
            fraction: f64,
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
            throttling: bool,
            stopped: bool,
        },
        LimbStates {
            frame: String,
            measured_at: SystemTime,
            arm_names: Vec<String>,
            joints_per_arm: Vec<u32>,
            joints: Vec<f64>,
            grasp_points: Vec<([f64; 3], [f64; 4])>,
            gripper_names: Vec<String>,
            openings: Vec<f64>,
        },
        Transforms(MovingMessage),
    }

    /// What the port's publishers published, in order: each slot's name and
    /// its message.
    type Published = Arc<Mutex<Vec<(String, Message)>>>;

    /// A messaging whose publishers record what they publish.
    struct Recording;

    /// A publisher of [`Recording`]: its slot's name and the record it adds to.
    struct Publisher {
        slot: String,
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
                .push((publisher.slot.clone(), payload));
            Ok(())
        }
    }

    fn joints(
        timestamp: SystemTime,
        positions: Vec<f64>,
        velocities: Vec<f64>,
        efforts: Vec<f64>,
    ) -> Built<Recording> {
        Ok(Message::Joints {
            timestamp,
            positions,
            velocities,
            efforts,
        })
    }

    fn opening(timestamp: SystemTime, opening: f64, max_effort: f64) -> Built<Recording> {
        Ok(Message::Opening {
            timestamp,
            opening,
            max_effort,
        })
    }

    fn aperture(
        timestamp: SystemTime,
        fraction: f64,
        effort: f64,
        max_effort: f64,
    ) -> Built<Recording> {
        Ok(Message::Aperture {
            timestamp,
            fraction,
            effort,
            max_effort,
        })
    }

    fn pose(
        frame: String,
        timestamp: SystemTime,
        position: [f64; 3],
        orientation: [f64; 4],
    ) -> Built<Recording> {
        Ok(Message::Pose {
            frame,
            timestamp,
            position,
            orientation,
        })
    }

    fn status(
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) -> Built<Recording> {
        Ok(Message::Status {
            timestamp,
            distance,
            link_a,
            link_b,
            throttling,
            stopped,
        })
    }

    fn limb_states(
        frame: String,
        measured_at: SystemTime,
        wire: LimbStatesWire,
    ) -> Built<Recording> {
        Ok(Message::LimbStates {
            frame,
            measured_at,
            arm_names: wire.arm_names,
            joints_per_arm: wire.joints_per_arm,
            joints: wire.joints,
            grasp_points: wire.grasp_points,
            gripper_names: wire.gripper_names,
            openings: wire.openings,
        })
    }

    fn transforms(message: MovingMessage) -> Built<Recording> {
        Ok(Message::Transforms(message))
    }

    /// A port whose every slot records into `published` under its output's
    /// name.
    fn port(published: &Published) -> ArmPort<Recording> {
        let slot = |output: Output| Publisher {
            slot: output.name(),
            published: Arc::clone(published),
        };
        ArmPort {
            arm_setpoints: PerArm::from_fn(|arm| {
                Outbound::new(
                    slot(Output::ArmSetpoints(arm)),
                    joints as JointBuild<Recording>,
                )
            }),
            gripper_setpoints: PerArm::from_fn(|arm| {
                Outbound::new(
                    slot(Output::GripperSetpoints(arm)),
                    opening as OpeningBuild<Recording>,
                )
            }),
            arm_states: PerArm::from_fn(|arm| {
                Outbound::new(
                    slot(Output::ArmStates(arm)),
                    joints as JointBuild<Recording>,
                )
            }),
            gripper_states: PerArm::from_fn(|arm| {
                Outbound::new(
                    slot(Output::GripperStates(arm)),
                    aperture as ApertureBuild<Recording>,
                )
            }),
            arm_pose_states: PerArm::from_fn(|arm| {
                Outbound::new(slot(Output::ArmPoses(arm)), pose as PoseBuild<Recording>)
            }),
            status: Outbound::new(slot(Output::Status), status),
            limb_states: Outbound::new(slot(Output::LimbStates), limb_states),
            transforms: Outbound::new(slot(Output::Transforms), transforms),
        }
    }

    // Each send goes out on its own slot, of the arm it names, its message
    // shaped field for field: a joint vector's efforts empty, a gripper's
    // effort cap of None as 0, a pose's orientation scalar-last, and a
    // snapshot's joints concatenated in arm order under the name tables, one
    // grasp point per arm.
    #[tokio::test]
    async fn each_send_builds_its_message_on_its_slot_of_its_arm() {
        let published = Published::default();
        let port = port(&published);
        let at = SystemTime::UNIX_EPOCH + Duration::from_secs(20);
        let positions: JointVec = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let velocities: JointVec = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
        let grasp = Isometry3::from_parts(
            Translation3::new(0.1, 0.2, 0.3),
            UnitQuaternion::from_euler_angles(0.0, 0.0, 0.5),
        );
        let measured = GripperState {
            fraction: 0.25,
            effort: 3.0,
            max_effort: 40.0,
        };
        let snapshot = LimbStateSnapshot {
            joints: PerArm::new([positions, velocities]),
            poses: PerArm::new([grasp, Isometry3::identity()]),
            openings: PerArm::new([0.1, 0.9]),
            lift: None,
            measured_at: at,
        };
        let moved = MovingMessage {
            timestamp: at,
            transforms: vec![TransformRecord::new(
                "base_link",
                "arm",
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            )],
            start_timestamp: SystemTime::UNIX_EPOCH,
        };

        let sent = [
            port.send_arm_setpoint(RIGHT, at, &positions, &velocities)
                .await,
            port.send_gripper_setpoint(LEFT, at, 0.5, None).await,
            port.send_gripper_setpoint(RIGHT, at, 0.75, Some(30.0))
                .await,
            port.relay_arm_state(LEFT, at, &positions, &velocities)
                .await,
            port.relay_arm_pose(RIGHT, "base_link", at, &grasp).await,
            port.relay_gripper_state(LEFT, at, &measured).await,
            port.send_status(
                at,
                0.05,
                "left_link7".into(),
                "right_link7".into(),
                true,
                false,
            )
            .await,
            port.send_limb_states("base_link", &snapshot).await,
            port.send_transforms(moved.clone()).await,
        ];

        assert!(sent.iter().all(Result::is_ok), "{sent:?}");
        let (position, orientation) = pose_arrays(&grasp);
        let names = |names: [&str; 2]| names.map(str::to_owned).to_vec();
        let expected = vec![
            (
                "right_arm joint_setpoints",
                Message::Joints {
                    timestamp: at,
                    positions: positions.to_vec(),
                    velocities: velocities.to_vec(),
                    efforts: Vec::new(),
                },
            ),
            (
                "left_gripper gripper_setpoints",
                Message::Opening {
                    timestamp: at,
                    opening: 0.5,
                    max_effort: 0.0,
                },
            ),
            (
                "right_gripper gripper_setpoints",
                Message::Opening {
                    timestamp: at,
                    opening: 0.75,
                    max_effort: 30.0,
                },
            ),
            (
                "upstream left_arm joint_states",
                Message::Joints {
                    timestamp: at,
                    positions: positions.to_vec(),
                    velocities: velocities.to_vec(),
                    efforts: Vec::new(),
                },
            ),
            (
                "upstream right_arm pose_states",
                Message::Pose {
                    frame: "base_link".to_string(),
                    timestamp: at,
                    position,
                    orientation,
                },
            ),
            (
                "upstream left_gripper gripper_states",
                Message::Aperture {
                    timestamp: at,
                    fraction: 0.25,
                    effort: 3.0,
                    max_effort: 40.0,
                },
            ),
            (
                "collision_status",
                Message::Status {
                    timestamp: at,
                    distance: 0.05,
                    link_a: "left_link7".to_string(),
                    link_b: "right_link7".to_string(),
                    throttling: true,
                    stopped: false,
                },
            ),
            (
                "limb_states",
                Message::LimbStates {
                    frame: "base_link".to_string(),
                    measured_at: at,
                    arm_names: names(["left_arm", "right_arm"]),
                    joints_per_arm: vec![7, 7],
                    joints: [positions, velocities].concat(),
                    grasp_points: vec![
                        (position, orientation),
                        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
                    ],
                    gripper_names: names(["left_gripper", "right_gripper"]),
                    openings: vec![0.1, 0.9],
                },
            ),
            ("transforms", Message::Transforms(moved)),
        ]
        .into_iter()
        .map(|(slot, message)| (slot.to_string(), message))
        .collect::<Vec<_>>();
        assert_eq!(
            *published.lock().expect("no panic while publishing"),
            expected
        );
    }
}
