//! Shared fixture loading for the integration tests. Builds an [`Arm`] from the
//! fixture's URDF and the base link of its arm on `side` ([`openarm_v1`]), the same
//! robot-agnostic entry point (`from_urdf`) production uses. `side` is
//! `"left"`/`"right"`; left vs right is just a different chain in the same URDF,
//! selected by the base link.
//!
//! Each integration test is its own crate, so items unused by one suite are
//! expected; the allow keeps clippy's -D warnings gate meaningful for the rest.
#![allow(dead_code)]

use kinematics_properties::TOLERANCE;
use properties::STRAIGHT_ELBOW_BAND;
use srs_model::{Arm, ArmAnglePolicy, BaseFrame, ELBOW, JointVec};
use std::sync::LazyLock;

pub mod openarm_v1;
pub mod properties;

/// The fixture's arm on `side`, loaded once per test binary.
pub fn arm(side: &str) -> &'static Arm {
    fn load(side: &str) -> Arm {
        Arm::from_urdf(openarm_v1::urdf(), openarm_v1::base(side)).expect("load fixture arm")
    }
    static LEFT: LazyLock<Arm> = LazyLock::new(|| load("left"));
    static RIGHT: LazyLock<Arm> = LazyLock::new(|| load("right"));
    match side {
        "left" => &LEFT,
        "right" => &RIGHT,
        _ => panic!("the fixture's arms are \"left\" and \"right\", not {side:?}"),
    }
}

/// The frame of `arm`'s base, which fixed joints alone carry on every arm the suites
/// build: the fixture's and OpenArm v2's.
pub fn fixed_base(arm: &Arm) -> BaseFrame {
    arm.base_frame_at(&[])
        .expect("the suites' arms stand on fixed joints")
}

/// Asserts `solution` is inside the arm's limits and reaches the pose FK
/// reports at `q`.
pub fn assert_reaches(arm: &Arm, q: &JointVec, solution: &JointVec) {
    for (joint, (&value, limit)) in solution.iter().zip(&arm.limits()).enumerate() {
        assert!(
            limit.contains(value),
            "joint {joint} = {value} outside [{}, {}]",
            limit.lo,
            limit.hi
        );
    }
    let base = fixed_base(arm);
    let (target, reached) = (
        arm.at(&base, q).ee_pose(),
        arm.at(&base, solution).ee_pose(),
    );
    let position_miss = (reached.translation.vector - target.translation.vector).norm();
    let orientation_miss = reached.rotation.angle_to(&target.rotation);
    assert!(
        position_miss < TOLERANCE && orientation_miss < TOLERANCE,
        "{solution:?} misses the pose of {q:?} by {position_miss:.2e} m and \
         {orientation_miss:.2e} rad"
    );
}

/// The solution IK returns, seeded with `seed`, for the pose FK reports at `q`.
/// Asserts it reaches that pose within limits, and that it exists whenever
/// `q`'s elbow is bent past [`STRAIGHT_ELBOW_BAND`].
pub fn round_trip(arm: &Arm, q: &JointVec, seed: &JointVec) -> Option<JointVec> {
    let target = arm.at(&fixed_base(arm), q).ee_pose();
    let Some(solution) = arm.solve_ik(&target, ArmAnglePolicy::FromSeed, seed) else {
        assert!(
            q[ELBOW] < STRAIGHT_ELBOW_BAND,
            "no IK solution from {seed:?} for the pose of {q:?}"
        );
        return None;
    };
    assert_reaches(arm, q, &solution.q);
    Some(solution.q)
}
