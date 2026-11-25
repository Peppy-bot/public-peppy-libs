//! What the coordination loop sends each tick through the output port a node
//! implements over its publishers ([`Outputs`]): the governed setpoint of each
//! arm and of each gripper on its pairing slot, each limb's measured state
//! relayed up its leader slot, the governor's proximity readout, and the
//! whole-robot state snapshot. Each send is the node's to stamp, build and
//! publish; a send that fails is the node's to report, and the next tick sends
//! again.

use std::future::Future;
use std::time::SystemTime;

use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;

use crate::robot::ARMS;
use crate::streams::GripperState;

/// One whole-robot state snapshot, gathered by the coordinator at the readout
/// cadence: every limb's measured joints, grasp-point pose, and gripper
/// opening, in place order like every [`PerArm`], and the time it holds at,
/// the newest of the arms' joint-state times.
pub struct LimbStateSnapshot {
    pub joints: PerArm<JointVec, ARMS>,
    pub poses: PerArm<Isometry3<f64>, ARMS>,
    pub openings: PerArm<f64, ARMS>,
    pub measured_at: SystemTime,
}

/// Where the coordination loop sends what it governs and measures: a node
/// implements it over the publishers of its pairing slots and its topics.
pub trait Outputs {
    /// Send the governed setpoint of `arm` on its pairing slot: its joints,
    /// and the velocity of the step to them.
    fn send_arm_setpoint(
        &self,
        arm: ArmId,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> impl Future<Output = ()> + Send;

    /// Send the governed opening of the gripper of `arm` on its pairing slot,
    /// and the effort cap to relay, `None` for no preference.
    fn send_gripper_setpoint(
        &self,
        arm: ArmId,
        opening: f64,
        max_effort: Option<f64>,
    ) -> impl Future<Output = ()> + Send;

    /// Relay the joint state `arm` measured up its leader slot.
    fn relay_arm_state(
        &self,
        arm: ArmId,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> impl Future<Output = ()> + Send;

    /// Relay the grasp point of `arm` up its Cartesian leader slot: `pose` in
    /// the robot frame, at `measured_at`, the time of the joints it comes
    /// from.
    fn relay_arm_pose(
        &self,
        arm: ArmId,
        measured_at: SystemTime,
        pose: &Isometry3<f64>,
    ) -> impl Future<Output = ()> + Send;

    /// Relay the state the gripper of `arm` measured up its leader slot.
    fn relay_gripper_state(
        &self,
        arm: ArmId,
        measured: &GripperState,
    ) -> impl Future<Output = ()> + Send;

    /// Send the governor's proximity readout: the nearest checked pair's
    /// signed distance and link names, and the governor's disposition of the
    /// commanded motion.
    fn send_status(
        &self,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) -> impl Future<Output = ()> + Send;

    /// Send one whole-robot state snapshot.
    fn send_limb_states(&self, snapshot: &LimbStateSnapshot) -> impl Future<Output = ()> + Send;
}
