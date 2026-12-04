//! The bundled arm robots as tests read them: the arms by their places, the
//! models the tests drive, each held to a backbone's arms, their bundled
//! descriptions and collision meshes, the platform's lift, an arm built
//! from its bundled description and where an OpenArm arm's base stands, the
//! joints both arms stand at in the path tests, and the time the tests measure
//! the arms at.

use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, SystemTime};

use robot_description::{ArmId, Body, Driven, NodeArms, PerArm, RobotDescription, TWO_ARM_LIMBS};
use srs_model::{ARM_DOF, Arm, BaseFrame, JointVec};

/// The arms of each model the tests drive.
const ARMS: usize = 2;

/// The arms, in place order: the left arm, then the right.
pub const LEFT: ArmId = ArmId::new(0);
pub const RIGHT: ArmId = ArmId::new(1);

/// The models the tests drive, by their robot_identity model ids: the two
/// OpenArms, and botshare's platform, whose lift carries an OpenArm v2.
pub const V1: &str = "openarm_v1";
pub const V2: &str = "openarm_v2";
pub const PLATFORM: &str = "botshare_openarm_v2";

/// A backbone's arms on a fixed body, as an OpenArm's stand.
const FIXED_ARMS: NodeArms<ARM_DOF, ARMS> = NodeArms::new(TWO_ARM_LIMBS, &[Body::Fixed]);

/// A backbone's arms on a lift on a differential base, as botshare's
/// platform carries them.
const LIFTED_ARMS: NodeArms<ARM_DOF, ARMS> =
    NodeArms::new(TWO_ARM_LIMBS, &[Body::LiftOnDifferentialBase]);

/// The models the tests drive, each with the arms a backbone holds it to:
/// [`V1`] and [`V2`] on a fixed body and [`PLATFORM`] on its lift.
const MODELS: [(&str, &NodeArms<ARM_DOF, ARMS>); 3] = [
    (V1, &FIXED_ARMS),
    (V2, &FIXED_ARMS),
    (PLATFORM, &LIFTED_ARMS),
];

/// Each of [`MODELS`] held to a backbone's arms, in their order, read once
/// per test binary.
static DRIVEN: LazyLock<[Driven<ARM_DOF, ARMS>; 3]> = LazyLock::new(|| {
    MODELS.map(|(model, arms)| arms.model(model).expect("a backbone drives the model"))
});

/// The place of `model` among [`MODELS`].
///
/// # Panics
///
/// On a model the tests do not drive, naming it.
fn place_of(model: &str) -> usize {
    MODELS
        .iter()
        .position(|&(id, _)| id == model)
        .unwrap_or_else(|| panic!("the tests drive V1, V2 and the platform, not {model}"))
}

/// `model`, one of [`V1`], [`V2`] and [`PLATFORM`], held to a backbone's arms.
pub fn driven(model: &str) -> &'static Driven<ARM_DOF, ARMS> {
    &DRIVEN[place_of(model)]
}

/// The collision meshes of `model`, one of [`V1`], [`V2`] and [`PLATFORM`],
/// written once per test binary into a directory of their own: the directory.
pub fn meshes(model: &str) -> &'static str {
    static DIRS: [OnceLock<tempfile::TempDir>; 3] = [const { OnceLock::new() }; 3];
    DIRS[place_of(model)]
        .get_or_init(|| {
            let dir = tempfile::tempdir().expect("a scratch dir for the meshes");
            driven(model)
                .model()
                .write_meshes_to(dir.path())
                .unwrap_or_else(|error| panic!("{model}'s meshes written: {error}"));
            dir
        })
        .path()
        .to_str()
        .expect("a UTF-8 path")
}

/// The lift of [`PLATFORM`].
pub fn platform_lift() -> robot_description::Lift {
    description(PLATFORM)
        .lift()
        .expect("the platform's lift reads")
        .expect("the platform has a lift")
}

/// The bundled description of `model`, one of [`V1`], [`V2`] and [`PLATFORM`].
pub fn description(model: &str) -> &'static RobotDescription {
    driven(model).description()
}

/// The arm `arm` of `model`, built from its bundled description.
pub fn bundled_arm(model: &str, arm: ArmId) -> Arm {
    let description = description(model);
    Arm::from_description(description, &description.arms()[arm.place()])
        .expect("build the arm from the bundled URDF")
}

/// Where an OpenArm arm's base stands: fixed joints alone carry it, so its frame takes
/// no mount positions.
pub fn fixed_base(model: &Arm) -> BaseFrame {
    model
        .base_frame_at(&[])
        .expect("an OpenArm's arms stand on fixed joints")
}

/// An in-limit pose of v1's left arm, its elbow bent.
pub const POSE_TEST_Q: JointVec = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];

/// Where both arms stand in the path tests: [`POSE_TEST_Q`], the right arm's
/// mirrored into its limits, whose second joint runs the other way.
pub const BOTH_HELD: PerArm<JointVec, ARMS> =
    PerArm::new([POSE_TEST_Q, [0.0, 0.8, 0.0, 1.2, 0.0, 0.0, 0.0]]);

/// When the arms of the unit tests are measured: a time of its own, apart
/// from the node's clock.
pub fn measured_at() -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000)
}
