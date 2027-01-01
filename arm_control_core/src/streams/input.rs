//! Parse follower measurements and leader setpoints for the arm coordinator.

use std::sync::Arc;
use std::time::{Instant, SystemTime};

use control_core::geometry::{Pose, Stamped};
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::Placer;
use srs_model::JointVec;

use super::{ArmState, GripperCommand, GripperState};
use crate::upstream::Upstream;

/// Read the positions and velocities of every joint in the arm.
pub fn parse_joint_state(
    received: Instant,
    timestamp: SystemTime,
    positions: Vec<f64>,
    velocities: Vec<f64>,
) -> Result<ArmState, &'static str> {
    let finite = positions
        .iter()
        .chain(velocities.iter())
        .all(|v| v.is_finite());
    let Ok(positions) = JointVec::try_from(positions) else {
        return Err("a non-arm joint count");
    };
    let Ok(velocities) = JointVec::try_from(velocities) else {
        return Err("a velocity count that does not match its joints");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(ArmState {
        positions,
        velocities,
        timestamp,
        received,
    })
}

/// Read a leader's joint targets. The planner shapes the arm's velocity.
pub fn parse_joint_command(positions: Vec<f64>) -> Result<Upstream, &'static str> {
    let finite = positions.iter().all(|v| v.is_finite());
    let Ok(positions) = JointVec::try_from(positions) else {
        return Err("a non-arm joint count");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(Upstream::Joints(positions))
}

/// A `pose_link` setpoint before placement in the robot frame.
pub struct PoseSetpoint {
    pub frame: Option<String>,
    pub timestamp: Option<SystemTime>,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// Validate the pose and place it in the robot frame at its timestamp.
pub async fn place_pose_command(
    placer: Arc<Placer>,
    setpoint: PoseSetpoint,
) -> Result<Upstream, String> {
    let stamped = Pose::parse(setpoint.position, setpoint.orientation)
        .and_then(|pose| {
            let frame = placer.frame_of(setpoint.frame.as_deref());
            Stamped::parse(frame, setpoint.timestamp, pose)
        })
        .map_err(|e| format!("a pose no contract takes: {e}"))?;
    let placed = placer
        .place(&stamped)
        .await
        .map_err(|e| format!("a pose the robot's tree cannot place: {e}"))?;
    Ok(Upstream::Pose(placed.value.into()))
}

/// A zero effort cap leaves effort to the follower. The coordinator limits the opening.
pub fn parse_gripper_command(
    opening: f64,
    max_effort: f64,
) -> Result<GripperCommand, &'static str> {
    if !opening.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative max_effort");
    }
    Ok(GripperCommand {
        opening,
        max_effort: PositiveFinite::parse(max_effort).ok(),
    })
}

/// Clamp the measured opening to the gripper contract's `[0, 1]` range.
pub fn parse_gripper_state(
    received: Instant,
    timestamp: SystemTime,
    opening: f64,
    effort: f64,
    max_effort: f64,
) -> Result<GripperState, &'static str> {
    if !opening.is_finite() || !effort.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative effort ceiling");
    }
    Ok(GripperState {
        fraction: opening.clamp(0.0, 1.0),
        effort,
        max_effort,
        timestamp,
        received,
    })
}
