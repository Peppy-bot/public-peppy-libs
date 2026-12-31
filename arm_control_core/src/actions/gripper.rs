//! Gripper goal admission and handoff to the coordinator.

use std::time::Duration;

use control_core::halt::HaltState;
use control_core::move_seconds::MoveSeconds;
use control_core::positive_finite::PositiveFinite;
use robot_description::ArmId;

use crate::actions::{Admission, Admitted, GRIPPER_WORDS};
use crate::failure::{Failure, FailureKind};
use crate::goal_queue::{GripperResult, Reply};
pub use crate::gripper_move::GripperGoal;
use crate::gripper_move::{EffortCap, GripperReply};
use crate::robot::gripper_in;

pub struct GripperFields<'a> {
    pub gripper_name: &'a str,
    pub opening: f64,
    pub max_effort: Option<f64>,
    pub settle_timeout_s: f64,
}

/// A `move_gripper` goal parsed off the wire: the arm, a finite opening in
/// [0, 1], the effort cap (`None` when the goal gives none, which leaves the
/// follower's configured ceiling in charge), and the settle timeout.
pub struct GripperGoalRequest {
    arm: ArmId,
    opening: f64,
    max_effort: Option<PositiveFinite>,
    settle_timeout: Duration,
}

fn gripper_goal_request(d: &GripperFields<'_>) -> Result<GripperGoalRequest, String> {
    let arm = gripper_in("gripper_name", d.gripper_name)?;
    if !d.opening.is_finite() {
        return Err("non-finite gripper opening".to_string());
    }
    if !(0.0..=1.0).contains(&d.opening) {
        return Err(format!("opening {} outside [0, 1]", d.opening));
    }
    let max_effort =
        PositiveFinite::parse_optional_field("max_effort", d.max_effort, "the configured ceiling")?;
    let settle_timeout = MoveSeconds::from_wire("settle_timeout_s", d.settle_timeout_s)?.duration();
    Ok(GripperGoalRequest {
        arm,
        opening: d.opening,
        max_effort,
        settle_timeout,
    })
}

pub fn admit_gripper(
    d: GripperFields<'_>,
    hold: impl FnOnce() -> HaltState,
    limbs: Admission<'_>,
) -> Result<Admitted<GripperGoalRequest>, Failure> {
    let request =
        gripper_goal_request(&d).map_err(|reason| Failure::new(FailureKind::Rejected, reason))?;
    Ok(Admitted {
        move_slot: limbs.claim(request.arm, hold(), &GRIPPER_WORDS)?,
        request,
    })
}

impl Admitted<GripperGoalRequest> {
    pub fn into_goal(self, ctx: impl Reply<GripperResult> + 'static) -> (ArmId, GripperGoal) {
        let request = self.request;
        (
            request.arm,
            GripperGoal {
                opening: request.opening,
                effort: EffortCap::Named(request.max_effort),
                settle_timeout: request.settle_timeout,
                travel_timeout: None,
                reply: GripperReply::MoveGripper(Box::new(ctx)),
                move_slot: self.move_slot,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A goal for the left gripper, half open, with the effort cap
    /// `max_effort`.
    fn goal(max_effort: Option<f64>) -> GripperFields<'static> {
        GripperFields {
            gripper_name: "left_gripper",
            opening: 0.5,
            max_effort,
            settle_timeout_s: 1.0,
        }
    }

    /// An absent effort cap leaves the configured ceiling in charge, a
    /// positive one is the goal's cap, and the placeholder 0 is refused with
    /// the words that say to leave it out, as every cap that is not positive
    /// and finite is.
    #[test]
    fn an_absent_effort_cap_leaves_the_ceiling_and_its_placeholder_is_refused() {
        let cap = |max_effort| {
            gripper_goal_request(&goal(max_effort)).map(|g| g.max_effort.map(PositiveFinite::get))
        };
        assert_eq!(cap(None), Ok(None));
        assert_eq!(cap(Some(1.5)), Ok(Some(1.5)));
        assert_eq!(
            cap(Some(0.0)),
            Err(
                "`max_effort` must be above 0, got 0: leave it out for the configured ceiling"
                    .to_string()
            )
        );
        for bad in [-0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(cap(Some(bad)).is_err(), "cap {bad} must be refused");
        }
    }
}
