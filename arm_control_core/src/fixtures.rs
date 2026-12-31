//! Arm models and postures shared by the library and node tests.

use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use robot_description::{ArmId, Driven, PerArm, RobotDescription};
use srs_model::{ARM_DOF, Arm, JointVec};

use crate::robot::{self, ARMS};

/// The arms, in place order: the arm [`robot::LIMBS`] names first, then the second.
pub const LEFT: ArmId = ArmId::new(0);
pub const RIGHT: ArmId = ArmId::new(1);

/// The models the tests drive, by their robot_identity model ids.
pub const V1: &str = "openarm_v1";
pub const V2: &str = "openarm_v2";

/// Two OpenArm v2 arms on the mobile base.
pub const MOBILE: &str = "botshare_openarm_v2";

static DRIVEN: LazyLock<[Driven<ARM_DOF, ARMS>; 3]> = LazyLock::new(|| {
    [V1, V2, MOBILE].map(|model| {
        robot::LIMBS
            .model(model)
            .expect("this node drives the model")
    })
});

/// `model`, one of the bundled test robots, held to this node's arms.
pub fn driven(model: &str) -> &'static Driven<ARM_DOF, ARMS> {
    DRIVEN
        .iter()
        .find(|driven| driven.model().id() == model)
        .expect("one of the bundled test robots")
}

/// The bundled description of `model`, one of the bundled test robots.
pub fn description(model: &str) -> &'static RobotDescription {
    driven(model).description()
}

/// The arm `arm` of `model`, built from its bundled description.
pub fn bundled_arm(model: &str, arm: ArmId) -> Arm {
    let description = description(model);
    Arm::from_description(description, &description.arms()[arm.place()])
        .expect("build the arm from the bundled URDF")
}

/// Each arm's posture in the state `state` of `model`'s description.
pub fn postures(model: &str, state: &'static str) -> PerArm<JointVec, ARMS> {
    robot::postures_of(driven(model), state).expect("each arm's posture")
}

/// When the arms of the unit tests are measured: a time of its own, apart
/// from the node's clock.
pub fn measured_at() -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000)
}

pub use crate::gripper_move::{CommandedOpening, MeasuredOpening, service_gripper_move};

/// A queued gripper move with a node's action reply and a claim on its move slot.
pub fn gripper_goal(
    opening: f64,
    settle_timeout: Duration,
    reply: impl crate::goal_queue::Reply<crate::goal_queue::GripperResult> + 'static,
    move_slot: control_core::move_slot::SlotRelease,
) -> crate::actions::gripper::GripperGoal {
    use crate::gripper_move::{EffortCap, GripperGoal, GripperReply};
    GripperGoal {
        opening,
        effort: EffortCap::Named(None),
        settle_timeout,
        travel_timeout: None,
        reply: GripperReply::MoveGripper(Box::new(reply)),
        move_slot,
    }
}
