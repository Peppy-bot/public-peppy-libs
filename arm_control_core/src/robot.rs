//! The robot a backbone on this crate is built for: [`ARMS`] arms of [`ARM_DOF`] joints,
//! each with a gripper, named as the pairing slots the backbone serves them on
//! ([`LIMB_NAMES`]). A node declares the bodies it runs them on, as robot_description's
//! `NodeArms` of these names, and a model's description drives it only when its arms are
//! these on one of those bodies.

use control_core::requested_arms::{place_of_arm, place_of_gripper};
use robot_description::{ArmId, Driven, PerArm, UndrivenModel};
use srs_model::{ARM_DOF, JointVec, Limit};

/// The arms a backbone on this crate drives.
pub const ARMS: usize = 2;

/// Each arm's joint limits, in joint order, the arms in place order.
pub type JointLimits = PerArm<[Limit; ARM_DOF], ARMS>;

/// A posture of the robot: each arm's joint targets, the arms in place order.
pub type Posture = PerArm<JointVec, ARMS>;

/// Every arm's joints, in place order.
pub const DUAL_DOF: usize = ARMS * ARM_DOF;

/// The backbone's arms, in place order, each by the link ids of the pairing slots it
/// serves the arm and its gripper on: the names the wire carries.
pub const LIMB_NAMES: [(&str, &str); ARMS] =
    [("left_arm", "left_gripper"), ("right_arm", "right_gripper")];

/// The name of `arm`.
pub fn arm_name(arm: ArmId) -> &'static str {
    LIMB_NAMES[arm.place()].0
}

/// The name of `arm`'s gripper.
pub fn gripper_name(arm: ArmId) -> &'static str {
    LIMB_NAMES[arm.place()].1
}

/// The names of the arms, in place order.
pub fn arm_names() -> [&'static str; ARMS] {
    LIMB_NAMES.map(|(arm, _)| arm)
}

/// The names of the grippers, in place order.
pub fn gripper_names() -> [&'static str; ARMS] {
    LIMB_NAMES.map(|(_, gripper)| gripper)
}

/// The arm a request's `field` names by `name`, or the refusal that names the
/// arms of this robot.
pub fn arm_in(field: &str, name: &str) -> Result<ArmId, String> {
    place_of_arm(field, name, &arm_names()).map(ArmId::new)
}

/// The arm whose gripper a request's `field` names by `name`, or the refusal
/// that names the grippers of this robot.
pub fn gripper_in(field: &str, name: &str) -> Result<ArmId, String> {
    place_of_gripper(field, name, &gripper_names()).map(ArmId::new)
}

/// A model whose description the backbone does not drive.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Undriven(#[from] UndrivenModel),

    #[error("model {model} gives its arm {arm} no {state} posture")]
    NoPosture {
        model: &'static str,
        arm: &'static str,
        state: &'static str,
    },
}

/// Each arm's posture in the state `state` of the description of `driven`: refused when
/// the description gives an arm none.
pub fn postures_of(
    driven: &Driven<ARM_DOF, ARMS>,
    state: &'static str,
) -> Result<Posture, ModelError> {
    driven.state(state).map_err(|arm| ModelError::NoPosture {
        model: driven.model().id(),
        arm,
        state,
    })
}

#[cfg(test)]
mod tests {
    use robot_description::states;

    use super::*;
    use crate::test_support::{V1, V2, driven};

    // A request names each arm and gripper of each OpenArm model by its description's name.
    #[test]
    fn a_request_names_each_limb_of_an_openarm_by_its_descriptions_name() {
        for model in [V1, V2] {
            for (place, arm) in driven(model).description().arms().iter().enumerate() {
                let id = ArmId::new(place);
                assert_eq!(arm_in("arm_name", &arm.name), Ok(id), "{model}");
                assert_eq!(
                    gripper_in("gripper_name", &arm.gripper.name),
                    Ok(id),
                    "{model}"
                );
            }
        }
    }

    /// A name that is no arm, or no gripper, of the robot is refused in the words of the
    /// field, naming the robot's arms or grippers.
    #[test]
    fn a_name_of_no_limb_is_refused_naming_the_limbs() {
        let [left, right] = arm_names();
        assert_eq!(
            arm_in("arm_name", "left"),
            Err(format!(
                "arm_name names \"left\", no arm of this robot: its arms are \"{left}\" and \
                 \"{right}\""
            ))
        );
        let [left, right] = gripper_names();
        assert_eq!(
            gripper_in("gripper_name", "left"),
            Err(format!(
                "gripper_name names \"left\", no gripper of this robot: its grippers are \
                 \"{left}\" and \"{right}\""
            ))
        );
    }

    /// Each arm's posture of a state is the description's, and a state the description
    /// gives no arm is refused naming the model and the state.
    #[test]
    fn a_posture_is_the_descriptions_and_a_missing_one_is_refused() {
        let driven = driven(V2);
        let ready = postures_of(driven, states::READY).expect("each arm's ready");
        for arm in PerArm::<(), ARMS>::ids() {
            assert_eq!(
                ready[arm].as_slice(),
                driven
                    .description()
                    .state(arm_name(arm), states::READY)
                    .expect("ready")
            );
        }
        let refused = postures_of(driven, "no_such_state")
            .expect_err("no arm has it")
            .to_string();
        assert_eq!(
            refused,
            "model openarm_v2 gives its arm left_arm no no_such_state posture"
        );
    }
}
