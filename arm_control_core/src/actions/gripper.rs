//! Gripper move-action admission: the `move_gripper` goals the backbone
//! takes. Mirrors the arm move admission exactly: validate the goal
//! (gripper_name, finiteness, the [0, 1] opening range, a non-negative effort
//! cap, a settle timeout from 0 to 60 s), refusing a value it does not take
//! with `rejected`, refuse it while the gripper's follower delivers no fresh
//! state or a leader streams the gripper, claim the arm's move slot, and
//! hand the accepted goal to the coordinator over its gripper goal channel.
//! The coordinator runs the motion through the same per-tick governing as
//! every other DOF, completes the goal once the jaws stand still after the
//! planned end of the commanded travel or at the goal's settle timeout, and
//! releases the move slot at the terminal.

use std::time::Duration;

use crate::robot::gripper_in;
use control_core::move_seconds::MoveSeconds;
use robot_description::ArmId;

/// The fields of a `move_gripper` goal, field for field.
pub struct GripperGoalFields<'a> {
    pub gripper_name: &'a str,
    pub opening: f64,
    pub max_effort: f64,
    pub settle_timeout_s: f64,
}

/// A `move_gripper` goal parsed off the wire: the arm, a finite opening in
/// [0, 1], the effort cap (`None` for the wire's 0, no preference, which
/// leaves the follower's configured ceiling in charge), and the settle
/// timeout.
pub struct GripperGoalRequest {
    pub arm: ArmId,
    pub opening: f64,
    pub max_effort: Option<f64>,
    pub settle_timeout: Duration,
}

pub fn gripper_goal_request(
    d: &GripperGoalFields<'_>,
) -> std::result::Result<GripperGoalRequest, String> {
    let arm = gripper_in("gripper_name", d.gripper_name)?;
    if !d.opening.is_finite() {
        return Err("non-finite gripper opening".to_string());
    }
    if !(0.0..=1.0).contains(&d.opening) {
        return Err(format!("opening {} outside [0, 1]", d.opening));
    }
    if !d.max_effort.is_finite() || d.max_effort < 0.0 {
        return Err(format!(
            "max_effort {} is not a non-negative finite value",
            d.max_effort
        ));
    }
    let settle_timeout = MoveSeconds::from_wire("settle_timeout_s", d.settle_timeout_s)?.duration();
    Ok(GripperGoalRequest {
        arm,
        opening: d.opening,
        max_effort: (d.max_effort > 0.0).then_some(d.max_effort),
        settle_timeout,
    })
}
