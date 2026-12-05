//! An SRS arm whose base a lift carries: a prismatic joint along +z on a fixed column,
//! with a wheel on a continuous joint off the root. The arm loads with its seven joints,
//! and every root-frame read places the base where the lift stands.

use srs_model::chain_kinematics::{Chain, ChainSpec, JointSelection, PRECISION_M};
use srs_model::nalgebra::{Isometry3, Translation3};
use srs_model::{Arm, JointVec, plan_line};

mod common;

/// The arm on its lift: the shoulder's axes z, y and x meet 0.1 m above the base, the
/// elbow turns about y 0.25 m along x from them, and the wrist's axes x, y and z meet
/// 0.2 m beyond it, where the tip stands, with a grasp frame 0.1 m past the tip.
const LIFTED: &str = r#"<?xml version="1.0"?><robot name="lifted">
  <link name="base"/><link name="column"/><link name="carriage"/><link name="arm_base"/>
  <link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/>
  <link name="l6"/><link name="l7"/><link name="grasp"/><link name="wheel"/>
  <joint name="column_joint" type="fixed">
    <parent link="base"/><child link="column"/><origin xyz="0.06 0 0.3"/>
  </joint>
  <joint name="lift" type="prismatic">
    <parent link="column"/><child link="carriage"/><axis xyz="0 0 1"/>
    <origin xyz="0 0 0.53"/>
    <limit lower="0.0" upper="0.35" effort="1" velocity="1"/>
  </joint>
  <joint name="arm_mount" type="fixed">
    <parent link="carriage"/><child link="arm_base"/><origin xyz="0.18 0.031 0.166"/>
  </joint>
  <joint name="j1" type="revolute">
    <parent link="arm_base"/><child link="l1"/><axis xyz="0 0 1"/><origin xyz="0 0 0.1"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="l1"/><child link="l2"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="l2"/><child link="l3"/><axis xyz="1 0 0"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="l3"/><child link="l4"/><axis xyz="0 1 0"/><origin xyz="0.25 0 0"/>
    <limit lower="0.0" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="l4"/><child link="l5"/><axis xyz="1 0 0"/><origin xyz="0.2 0 0"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="j6" type="revolute">
    <parent link="l5"/><child link="l6"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="j7" type="revolute">
    <parent link="l6"/><child link="l7"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="1" velocity="1"/>
  </joint>
  <joint name="grasp_joint" type="fixed">
    <parent link="l7"/><child link="grasp"/><origin xyz="0.1 0 0"/>
  </joint>
  <joint name="wheel_joint" type="continuous">
    <parent link="base"/><child link="wheel"/><axis xyz="0 1 0"/><origin xyz="0 0.2 0"/>
  </joint>
</robot>"#;

/// The lift's positions the tests pose at: its lower limit, its middle and its upper
/// limit (m).
const LIFT_POSITIONS: [f64; 3] = [0.0, 0.175, 0.35];

/// The arm's configurations the tests pose at, each elbow bent (rad).
const ARM_CONFIGURATIONS: [JointVec; 2] = [
    [0.2, -0.3, 0.1, 1.2, 0.2, 0.3, -0.1],
    [-0.9, 0.6, -0.4, 0.7, -1.1, 0.5, 0.8],
];

/// How far two poses composed along the same joints by different groupings may lie
/// apart (m and rad): the rounding of a few products of transforms.
const TOLERANCE: f64 = 1e-12;

/// The arm on the lift, controlled at its grasp frame.
fn arm() -> Arm {
    Arm::from_urdf(LIFTED, "arm_base")
        .and_then(|arm| arm.with_tool_link("grasp"))
        .expect("the lifted arm is an SRS arm")
}

/// The URDF's chain from its root to the grasp frame, the lift its first joint.
fn whole() -> Chain<8> {
    let robot = urdf_rs::read_from_string(LIFTED).expect("parse fixture");
    Chain::<8>::from_urdf(
        &robot,
        &ChainSpec {
            base_link: None,
            tip_link: "l7",
            joints: JointSelection::PathOrder,
        },
    )
    .and_then(|chain| chain.with_tool_link("grasp"))
    .expect("the root's chain drives the lift and the arm")
}

/// `q` with the lift at `lift` before it, the configuration of [`whole`].
fn with_lift(lift: f64, q: &JointVec) -> [f64; 8] {
    std::array::from_fn(|i| if i == 0 { lift } else { q[i - 1] })
}

fn assert_near(got: &Isometry3<f64>, want: &Isometry3<f64>, within: f64, label: &str) {
    let apart = (got.translation.vector - want.translation.vector).norm();
    let turned = got.rotation.angle_to(&want.rotation);
    assert!(
        apart <= within && turned <= within,
        "{label}: {apart} m and {turned} rad apart"
    );
}

// The arm takes its seven joints, the movable joints between its base and its wrist,
// and the lift that carries its base is its mount's.
#[test]
fn a_lifted_arm_loads_with_its_seven_joints() {
    let arm = arm();
    let names: Vec<&str> = (0..7).map(|i| arm.chain().joint_name(i)).collect();
    assert_eq!(names, ["j1", "j2", "j3", "j4", "j5", "j6", "j7"]);
    let mount: Vec<&str> = arm
        .mount()
        .joints()
        .map(|joint| joint.name.as_str())
        .collect();
    assert_eq!(mount, ["lift"]);
}

// At the lift's lower limit, its middle and its upper limit, the end effector in the
// root frame, each link posed on the base there, and the conversions between the frames
// agree with the URDF's chain from the root, the lift among its joints.
#[test]
fn root_frame_forms_take_the_base_where_the_lift_stands() {
    let (arm, whole) = (arm(), whole());
    let root = whole
        .base_frame_at(&[])
        .expect("the root's chain stands on the root");
    for lift in LIFT_POSITIONS {
        let base = arm.base_frame_at(&[lift]).expect("one lift position");
        for q in ARM_CONFIGURATIONS {
            let label = format!("at the lift's {lift} and {q:?}");
            let reference = whole.at(&root, &with_lift(lift, &q));
            let in_root = arm.root_ee_pose(&base, &q);
            assert_near(&in_root, &reference.ee_pose(), TOLERANCE, &label);
            assert_near(
                &base.root_pose(&arm.at(&base, &q).ee_pose()),
                &in_root,
                TOLERANCE,
                &label,
            );
            assert_near(
                &base.base_pose(&in_root),
                &arm.at(&base, &q).ee_pose(),
                TOLERANCE,
                &label,
            );
            let on = arm.at(&base, &q);
            for i in 0..7 {
                assert_near(
                    &on.link_pose_root(i),
                    &reference.link_pose_root(i + 1),
                    TOLERANCE,
                    &format!("link {} {label}", i + 1),
                );
            }
        }
    }
}

// A line planned on the lift's base ends at its goal in the root frame with the base
// there: the hand moved 3 cm across and 2 cm up from where the seed holds it.
#[test]
fn a_line_planned_on_the_lift_ends_at_its_goal() {
    let arm = arm();
    let seed = ARM_CONFIGURATIONS[0];
    for lift in LIFT_POSITIONS {
        let base = arm.base_frame_at(&[lift]).expect("one lift position");
        let end = Translation3::new(0.0, 0.03, 0.02) * arm.root_ee_pose(&base, &seed);
        let walk = plan_line(&arm, &base, &end, seed)
            .unwrap_or_else(|| panic!("a short line at the lift's {lift}"));
        let last = walk.last().expect("a walk holds its seed");
        assert_near(
            &arm.root_ee_pose(&base, last),
            &end,
            PRECISION_M,
            &format!("the line's end at the lift's {lift}"),
        );
    }
}

// On an arm whose base fixed joints alone carry, the mount holds no joint that moves,
// and the base's one frame is the mount's one pose, taken for no positions.
#[test]
fn a_fixed_mount_takes_no_positions() {
    let arm = common::arm("left");
    assert_eq!(arm.mount().joints().count(), 0);
    let base = arm
        .base_frame_at(&[])
        .expect("no position for a mount of fixed joints");
    let pose = arm
        .mount()
        .pose_at(&[])
        .expect("no position for a mount of fixed joints");
    assert_eq!(base.base_in_root(), pose);
}
