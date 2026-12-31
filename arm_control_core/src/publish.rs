//! The outputs of the arm coordinator.
use crate::robot::ARMS;
use crate::streams::{ArmState, GripperState};
use control_core::positive_finite::PositiveFinite;
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;
use std::time::SystemTime;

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

/// The node delivers each command under the corresponding endpoint's writer turn.
pub trait ArmPort: Sync {
    fn arm_setpoint(
        &self,
        arm: ArmId,
        at: SystemTime,
        position: &JointVec,
        velocity: &JointVec,
    ) -> impl Future<Output = bool> + Send;
    fn gripper_setpoint(
        &self,
        arm: ArmId,
        at: SystemTime,
        opening: f64,
        effort: Option<PositiveFinite>,
    ) -> impl Future<Output = ()> + Send;
    fn relay_arm(
        &self,
        arm: ArmId,
        measured: &ArmState,
        pose: &Isometry3<f64>,
    ) -> impl Future<Output = ()> + Send;
    fn relay_gripper(&self, arm: ArmId, measured: &GripperState)
    -> impl Future<Output = ()> + Send;
    fn send_status(
        &self,
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) -> impl Future<Output = ()> + Send;
    fn send_limb_states(&self, snapshot: &LimbStateSnapshot) -> impl Future<Output = ()> + Send;
}
