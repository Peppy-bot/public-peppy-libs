//! What the coordination loop sends each tick through the output port a node
//! implements over its publishers ([`Outputs`]): the governed setpoint of each
//! arm and of each gripper on its pairing slot, each limb's measured state
//! relayed up its leader slot, the governor's proximity readout, the
//! whole-robot state snapshot and the transforms of the joints it measures.
//! The loop stamps each message on the runtime clock, or at the measurement it
//! carries, takes its own transforms into the robot's tree, and logs a send
//! that did not go out once per window per output ([`Publishers`]), each
//! output by its name ([`Output`]); the node builds each message from its
//! generated types and publishes it, and the next tick sends again.

use std::future::Future;
use std::sync::Arc;
use std::time::SystemTime;

use control_core::geometry::pose_arrays;
use control_core::node_clock::RuntimeClock;
use control_core::port::{PortError, Slot};
use control_core::robot_tree::RobotTree;
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;
use tracing::error;

use crate::lift::LiftState;
use crate::planner::clock_now;
use crate::robot::{ARMS, arm_name, gripper_name};
use crate::streams::GripperState;
use crate::transforms::JointTransforms;
use crate::types::limb_names;

/// One whole-robot state snapshot, gathered by the coordinator at the readout
/// cadence: every limb's measured joints, grasp-point pose, and gripper
/// opening, in place order like every [`PerArm`], the lift's measurement on a
/// robot with a lift, the one each grasp-point pose stands on, and the time it
/// holds at, the newest of the arms' joint-state times.
pub struct LimbStateSnapshot {
    pub joints: PerArm<JointVec, ARMS>,
    pub poses: PerArm<Isometry3<f64>, ARMS>,
    pub openings: PerArm<f64, ARMS>,
    pub lift: Option<LiftState>,
    pub measured_at: SystemTime,
}

impl LimbStateSnapshot {
    /// The snapshot as limb_states carries it: the name tables labelling every
    /// index, the joint vectors concatenated in arm order, one grasp point per
    /// arm and each gripper's opening.
    pub fn wire(&self) -> LimbStatesWire {
        let names = limb_names();
        LimbStatesWire {
            arm_names: names.arm_names,
            joints_per_arm: names.joints_per_arm,
            joints: self.joints.into_array().concat(),
            grasp_points: self.poses.iter().map(pose_arrays).collect(),
            gripper_names: names.gripper_names,
            openings: self.openings.into_array().to_vec(),
        }
    }
}

/// A snapshot's fields as limb_states carries them, each grasp point its
/// position and its orientation [x, y, z, w].
pub struct LimbStatesWire {
    pub arm_names: Vec<String>,
    pub joints_per_arm: Vec<u32>,
    pub joints: Vec<f64>,
    pub grasp_points: Vec<([f64; 3], [f64; 4])>,
    pub gripper_names: Vec<String>,
    pub openings: Vec<f64>,
}

/// The grasp points of `$grasp_points`, each a position and an orientation
/// [x, y, z, w], as `$item`s, field for field: each generated topic or result
/// of grasp points generates an item type of its own.
#[doc(hidden)]
#[macro_export]
macro_rules! __grasp_points {
    ($grasp_points:expr => $($item:ident)::+) => {
        $grasp_points
            .into_iter()
            .map(|(position, orientation)| $($item)::+ { position, orientation })
            .collect()
    };
}

/// An output the loop sends on: one of each arm's, or one of the robot's.
pub enum Output {
    ArmSetpoints(ArmId),
    GripperSetpoints(ArmId),
    ArmStates(ArmId),
    GripperStates(ArmId),
    ArmPoses(ArmId),
    Status,
    LimbStates,
    Transforms,
}

impl Output {
    /// The name its declaration and its failure log give the output: its
    /// pairing slot and topic, the slots up a leader marked upstream, or its
    /// topic.
    pub fn name(self) -> String {
        match self {
            Self::ArmSetpoints(arm) => format!("{} joint_setpoints", arm_name(arm)),
            Self::GripperSetpoints(arm) => format!("{} gripper_setpoints", gripper_name(arm)),
            Self::ArmStates(arm) => format!("upstream {} joint_states", arm_name(arm)),
            Self::GripperStates(arm) => format!("upstream {} gripper_states", gripper_name(arm)),
            Self::ArmPoses(arm) => format!("upstream {} pose_states", arm_name(arm)),
            Self::Status => "collision_status".to_string(),
            Self::LimbStates => "limb_states".to_string(),
            Self::Transforms => "transforms".to_string(),
        }
    }
}

/// Where the coordination loop sends what it governs and measures: a node
/// implements it over the publishers of its pairing slots and its topics,
/// each send building its message under `timestamp` and publishing it, or
/// saying why it did not go out.
pub trait Outputs: Send + Sync {
    /// Send the governed setpoint of `arm` on its pairing slot: its joints,
    /// and the velocity of the step to them.
    fn send_arm_setpoint(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Send the governed opening of the gripper of `arm` on its pairing slot,
    /// and the effort cap to relay, `None` for no preference.
    fn send_gripper_setpoint(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        opening: f64,
        max_effort: Option<f64>,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Relay the joint state `arm` measured up its leader slot.
    fn relay_arm_state(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Relay the grasp point of `arm` up its Cartesian leader slot: `pose` in
    /// `frame`, the robot frame, under `timestamp`, the time of the joints it
    /// comes from.
    fn relay_arm_pose(
        &self,
        arm: ArmId,
        frame: &str,
        timestamp: SystemTime,
        pose: &Isometry3<f64>,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Relay the state the gripper of `arm` measured up its leader slot.
    fn relay_gripper_state(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        measured: &GripperState,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Send the governor's proximity readout: the nearest checked pair's
    /// signed distance and link names, and the governor's disposition of the
    /// commanded motion.
    fn send_status(
        &self,
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Send one whole-robot state snapshot, its poses in `frame`, the robot
    /// frame, under the time it holds at.
    fn send_limb_states(
        &self,
        frame: &str,
        snapshot: &LimbStateSnapshot,
    ) -> impl Future<Output = Result<(), PortError>> + Send;

    /// Send `message` on transforms.
    fn send_transforms(
        &self,
        message: MovingMessage,
    ) -> impl Future<Output = Result<(), PortError>> + Send;
}

/// What the loop's outputs stamp and work out each message from, as the
/// arms' bringup builds it: the runtime clock each message is stamped on, and
/// the transforms of the joints the loop measures.
pub struct Stamping {
    clock: RuntimeClock,
    joint_transforms: JointTransforms,
}

impl Stamping {
    /// Each message stamped on `clock`, the runtime clock, the transforms of
    /// each snapshot worked out by `joint_transforms`.
    pub fn new(clock: RuntimeClock, joint_transforms: JointTransforms) -> Self {
        Self {
            clock,
            joint_transforms,
        }
    }
}

/// Every output the loop sends on, through the node's port: each with the
/// throttled log of its failures, the runtime clock each message is stamped
/// on, and what the transforms of a snapshot are worked out from.
pub struct Publishers<O> {
    port: O,
    clock: RuntimeClock,
    arm_setpoints: PerArm<Slot, ARMS>,
    gripper_setpoints: PerArm<Slot, ARMS>,
    arm_states: PerArm<Slot, ARMS>,
    gripper_states: PerArm<Slot, ARMS>,
    arm_poses: PerArm<Slot, ARMS>,
    status: Slot,
    limb_states: Slot,
    transforms: Slot,
    joint_transforms: JointTransforms,
    /// The robot's tree, which takes each message of the transforms of a
    /// snapshot as it is published, under `measured_by`.
    tree: Arc<RobotTree>,
    /// This backbone as a publisher of the robot's tree: its core node and
    /// its instance id.
    measured_by: TreePublisher,
}

impl<O: Outputs> Publishers<O> {
    /// The outputs the node sends on through `port`, each message stamped and
    /// worked out as `stamping` gives, the transforms of each snapshot taken
    /// into `tree` as published by `measured_by`.
    pub fn new(
        port: O,
        stamping: Stamping,
        tree: Arc<RobotTree>,
        measured_by: TreePublisher,
    ) -> Self {
        let Stamping {
            clock,
            joint_transforms,
        } = stamping;
        let slots =
            |output: fn(ArmId) -> Output| PerArm::from_fn(|arm| Slot::new(output(arm).name()));
        Self {
            port,
            clock,
            arm_setpoints: slots(Output::ArmSetpoints),
            gripper_setpoints: slots(Output::GripperSetpoints),
            arm_states: slots(Output::ArmStates),
            gripper_states: slots(Output::GripperStates),
            arm_poses: slots(Output::ArmPoses),
            status: Slot::new(Output::Status.name()),
            limb_states: Slot::new(Output::LimbStates.name()),
            transforms: Slot::new(Output::Transforms.name()),
            joint_transforms,
            tree,
            measured_by,
        }
    }

    /// The runtime clock each message is stamped on.
    pub(crate) fn clock(&self) -> RuntimeClock {
        self.clock
    }

    /// The node's port the outputs send through.
    #[cfg(test)]
    pub(crate) fn port(&self) -> &O {
        &self.port
    }

    /// Now on `clock`, the runtime clock, or `None` with the log on `slot`'s
    /// output while the clock gives no time: the message is not built, and
    /// the next tick tries again.
    fn now(clock: RuntimeClock, slot: &mut Slot) -> Option<SystemTime> {
        clock_now(clock)
            .inspect_err(|e| slot.log_unsent(Err(PortError::Build(e.clone()))))
            .ok()
    }

    /// Send the governed setpoint of `arm`: its joints, and the velocity of
    /// the step to them.
    pub(crate) async fn arm_setpoint(
        &mut self,
        arm: ArmId,
        positions: &JointVec,
        velocities: &JointVec,
    ) {
        let Some(now) = Self::now(self.clock, &mut self.arm_setpoints[arm]) else {
            return;
        };
        let sent = self
            .port
            .send_arm_setpoint(arm, now, positions, velocities)
            .await;
        self.arm_setpoints[arm].log_unsent(sent);
    }

    /// Send the governed opening of the gripper of `arm`, and the effort cap
    /// to relay.
    pub(crate) async fn gripper_setpoint(
        &mut self,
        arm: ArmId,
        opening: f64,
        max_effort: Option<f64>,
    ) {
        let Some(now) = Self::now(self.clock, &mut self.gripper_setpoints[arm]) else {
            return;
        };
        let sent = self
            .port
            .send_gripper_setpoint(arm, now, opening, max_effort)
            .await;
        self.gripper_setpoints[arm].log_unsent(sent);
    }

    /// Relay the joint state `arm` measured.
    pub(crate) async fn arm_state(
        &mut self,
        arm: ArmId,
        positions: &JointVec,
        velocities: &JointVec,
    ) {
        let Some(now) = Self::now(self.clock, &mut self.arm_states[arm]) else {
            return;
        };
        let sent = self
            .port
            .relay_arm_state(arm, now, positions, velocities)
            .await;
        self.arm_states[arm].log_unsent(sent);
    }

    /// Relay the grasp point of `arm` at `measured_at`, the time of the
    /// joints it comes from.
    pub(crate) async fn arm_pose(
        &mut self,
        arm: ArmId,
        measured_at: SystemTime,
        pose: &Isometry3<f64>,
    ) {
        let frame = self.joint_transforms.robot_frame();
        let sent = self
            .port
            .relay_arm_pose(arm, frame, measured_at, pose)
            .await;
        self.arm_poses[arm].log_unsent(sent);
    }

    /// Relay the state the gripper of `arm` measured.
    pub(crate) async fn gripper_state(&mut self, arm: ArmId, measured: &GripperState) {
        let Some(now) = Self::now(self.clock, &mut self.gripper_states[arm]) else {
            return;
        };
        let sent = self.port.relay_gripper_state(arm, now, measured).await;
        self.gripper_states[arm].log_unsent(sent);
    }

    /// Send the governor's proximity readout.
    pub(crate) async fn status(
        &mut self,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) {
        let Some(now) = Self::now(self.clock, &mut self.status) else {
            return;
        };
        let sent = self
            .port
            .send_status(now, distance, link_a, link_b, throttling, stopped)
            .await;
        self.status.log_unsent(sent);
    }

    /// Send one whole-robot state snapshot, then the transforms of the joints
    /// it measures under the same timestamp, which the robot's tree takes as
    /// they are published, so a command in a link the backbone measures is
    /// placed by them.
    pub(crate) async fn limb_states(&mut self, snapshot: &LimbStateSnapshot) {
        let frame = self.joint_transforms.robot_frame();
        let sent = self.port.send_limb_states(frame, snapshot).await;
        self.limb_states.log_unsent(sent);
        let message = match self.joint_transforms.message_at(
            snapshot.measured_at,
            &snapshot.joints,
            &snapshot.openings,
            snapshot.lift.map(|lift| lift.position),
        ) {
            Ok(message) => message,
            Err(e) => {
                return self
                    .transforms
                    .log_throttled(|| error!("transforms build: {e}"));
            }
        };
        if let Err(e) = self.tree.take_moving(&self.measured_by, &message) {
            self.transforms
                .log_throttled(|| error!("the robot's tree refused the transforms: {e}"));
        }
        let sent = self.port.send_transforms(message).await;
        self.transforms.log_unsent(sent);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Mutex;
    use std::time::Duration;

    use control_core::node_clock::NodeClock;

    use crate::test_support::{LEFT, V2, description, measured_at};

    /// What a port was asked to send: the output and the message's stamp.
    type Sent = (&'static str, SystemTime);

    /// A port that publishes nothing and records each send.
    #[derive(Default)]
    struct Recording {
        sent: Mutex<Vec<Sent>>,
    }

    impl Recording {
        fn note(&self, output: &'static str, timestamp: SystemTime) -> Result<(), PortError> {
            self.sent
                .lock()
                .expect("no panic while recording")
                .push((output, timestamp));
            Ok(())
        }
    }

    impl Outputs for Recording {
        async fn send_arm_setpoint(
            &self,
            _: ArmId,
            timestamp: SystemTime,
            _: &JointVec,
            _: &JointVec,
        ) -> Result<(), PortError> {
            self.note("joint_setpoints", timestamp)
        }

        async fn send_gripper_setpoint(
            &self,
            _: ArmId,
            timestamp: SystemTime,
            _: f64,
            _: Option<f64>,
        ) -> Result<(), PortError> {
            self.note("gripper_setpoints", timestamp)
        }

        async fn relay_arm_state(
            &self,
            _: ArmId,
            timestamp: SystemTime,
            _: &JointVec,
            _: &JointVec,
        ) -> Result<(), PortError> {
            self.note("joint_states", timestamp)
        }

        async fn relay_arm_pose(
            &self,
            _: ArmId,
            _: &str,
            timestamp: SystemTime,
            _: &Isometry3<f64>,
        ) -> Result<(), PortError> {
            self.note("pose_states", timestamp)
        }

        async fn relay_gripper_state(
            &self,
            _: ArmId,
            timestamp: SystemTime,
            _: &GripperState,
        ) -> Result<(), PortError> {
            self.note("gripper_states", timestamp)
        }

        async fn send_status(
            &self,
            timestamp: SystemTime,
            _: f64,
            _: String,
            _: String,
            _: bool,
            _: bool,
        ) -> Result<(), PortError> {
            self.note("collision_status", timestamp)
        }

        async fn send_limb_states(
            &self,
            _: &str,
            snapshot: &LimbStateSnapshot,
        ) -> Result<(), PortError> {
            self.note("limb_states", snapshot.measured_at)
        }

        async fn send_transforms(&self, message: MovingMessage) -> Result<(), PortError> {
            self.note("transforms", message.timestamp)
        }
    }

    /// The outputs of the tests over a recording port, stamped on `clock`.
    fn publishers(clock: RuntimeClock) -> Publishers<Recording> {
        let tree = RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window");
        Publishers::new(
            Recording::default(),
            Stamping::new(
                clock,
                JointTransforms::new(description(V2), None, SystemTime::UNIX_EPOCH),
            ),
            Arc::new(tree),
            TreePublisher {
                core_node: "core".to_string(),
                instance_id: "backbone_inst".to_string(),
            },
        )
    }

    /// What `publishers` sent.
    fn sent(publishers: &Publishers<Recording>) -> Vec<Sent> {
        publishers.port.sent.lock().expect("no panic").clone()
    }

    // A message stamped on the runtime clock carries its time; one of a
    // measurement carries the measurement's.
    #[tokio::test]
    async fn each_message_is_stamped_on_the_runtime_clock_or_at_its_measurement() {
        let mut publishers = publishers(|| Ok(5_000_000_000));
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(5);
        publishers.arm_setpoint(LEFT, &[0.0; 7], &[0.0; 7]).await;
        publishers
            .arm_pose(LEFT, measured_at(), &Isometry3::identity())
            .await;
        let snapshot = LimbStateSnapshot {
            joints: PerArm::from_fn(|_| [0.0; 7]),
            poses: PerArm::from_fn(|_| Isometry3::identity()),
            openings: PerArm::from_fn(|_| 0.5),
            lift: None,
            measured_at: measured_at(),
        };
        publishers.limb_states(&snapshot).await;
        assert_eq!(
            sent(&publishers),
            [
                ("joint_setpoints", now),
                ("pose_states", measured_at()),
                ("limb_states", measured_at()),
                ("transforms", measured_at()),
            ]
        );
    }

    // While the runtime clock gives no time, nothing stamped on it goes out,
    // and a message of a measurement still does.
    #[tokio::test]
    async fn a_clock_with_no_time_holds_back_what_it_stamps_alone() {
        let mut publishers = publishers(|| Err("no tick yet".to_string()));
        publishers.arm_setpoint(LEFT, &[0.0; 7], &[0.0; 7]).await;
        publishers.gripper_setpoint(LEFT, 0.5, None).await;
        publishers.arm_state(LEFT, &[0.0; 7], &[0.0; 7]).await;
        publishers
            .gripper_state(
                LEFT,
                &GripperState {
                    fraction: 0.5,
                    effort: 0.0,
                    max_effort: 0.0,
                },
            )
            .await;
        publishers
            .status(0.1, "a".to_string(), "b".to_string(), false, false)
            .await;
        publishers
            .arm_pose(LEFT, measured_at(), &Isometry3::identity())
            .await;
        assert_eq!(sent(&publishers), [("pose_states", measured_at())]);
    }
}
