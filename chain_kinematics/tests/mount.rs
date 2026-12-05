//! A chain whose base a moving joint carries: a three-joint arm on a lift, the lift a
//! prismatic joint along +z on a fixed column, and a wheel on a continuous joint off
//! the root. The arm's chain takes its three joints, and its mount, the joints from
//! the root down to its base, places the base where the lift stands.

use chain_kinematics::nalgebra::{Isometry3, Vector3};
use chain_kinematics::{BaseFrame, Chain, ChainError, ChainSpec, JointSelection, MountError};

const LIFTED: &str = r#"<?xml version="1.0"?><robot name="lifted">
  <link name="base"/><link name="column"/><link name="carriage"/><link name="arm_base"/>
  <link name="a"/><link name="b"/><link name="c"/><link name="tip"/><link name="wheel"/>
  <joint name="column_joint" type="fixed">
    <parent link="base"/><child link="column"/><origin xyz="0.06 0 0.3" rpy="0 0 0.1"/>
  </joint>
  <joint name="lift" type="prismatic">
    <parent link="column"/><child link="carriage"/><axis xyz="0 0 1"/>
    <origin xyz="0 0 0.53"/>
    <limit lower="0.0" upper="0.35" effort="1" velocity="1"/>
  </joint>
  <joint name="arm_mount" type="fixed">
    <parent link="carriage"/><child link="arm_base"/><origin xyz="0.18 0.031 0.166" rpy="0.2 0 0"/>
  </joint>
  <joint name="j_a" type="revolute">
    <parent link="arm_base"/><child link="a"/><axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <joint name="j_b" type="revolute">
    <parent link="a"/><child link="b"/><axis xyz="0 1 0"/><origin xyz="0 0 0.1"/>
    <limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <joint name="j_c" type="revolute">
    <parent link="b"/><child link="c"/><axis xyz="1 0 0"/><origin xyz="0.2 0 0"/>
    <limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <joint name="j_tip" type="fixed">
    <parent link="c"/><child link="tip"/><origin xyz="0.1 0 0.02"/>
  </joint>
  <joint name="wheel_joint" type="continuous">
    <parent link="base"/><child link="wheel"/><axis xyz="0 1 0"/><origin xyz="0 0.2 0"/>
  </joint>
</robot>"#;

/// The lift's positions the tests pose at: its lower limit, its middle and its upper
/// limit (m).
const LIFT_POSITIONS: [f64; 3] = [0.0, 0.175, 0.35];

/// The arm's configurations the tests pose at (rad).
const ARM_CONFIGURATIONS: [[f64; 3]; 3] = [[0.0; 3], [0.4, -0.7, 1.1], [-1.3, 0.9, -0.2]];

/// How far two poses composed along the same joints by different groupings may lie
/// apart (m and rad): the rounding of a few products of transforms.
const TOLERANCE: f64 = 1e-12;

fn chain<const N: usize>(
    base_link: Option<&str>,
    joints: JointSelection<'_>,
) -> Result<Chain<N>, ChainError> {
    let robot = urdf_rs::read_from_string(LIFTED).expect("parse fixture");
    Chain::<N>::from_urdf(
        &robot,
        &ChainSpec {
            base_link,
            tip_link: "tip",
            joints,
        },
    )
}

/// The arm: its chain from its base on the lift.
fn arm() -> Chain<3> {
    chain(Some("arm_base"), JointSelection::PathOrder).expect("the arm is a three-joint chain")
}

/// The URDF's chain from its root to the arm's tip, the lift its first joint.
fn whole() -> Chain<4> {
    chain(None, JointSelection::PathOrder).expect("the root's chain drives the lift and the arm")
}

fn assert_near(got: &Isometry3<f64>, want: &Isometry3<f64>, label: &str) {
    let apart = (got.translation.vector - want.translation.vector).norm();
    let turned = got.rotation.angle_to(&want.rotation);
    assert!(
        apart <= TOLERANCE && turned <= TOLERANCE,
        "{label}: {apart} m and {turned} rad apart"
    );
}

// PathOrder takes the movable joints between base and tip: the arm's three, and not
// the lift that carries its base, which is the mount's.
#[test]
fn path_order_takes_the_arms_joints_alone() {
    let arm = arm();
    let names: Vec<&str> = (0..3).map(|i| arm.joint_name(i)).collect();
    assert_eq!(names, ["j_a", "j_b", "j_c"]);
    let mount: Vec<&str> = arm
        .mount()
        .joints()
        .map(|joint| joint.name.as_str())
        .collect();
    assert_eq!(mount, ["lift"]);
    let four = chain::<4>(Some("arm_base"), JointSelection::PathOrder)
        .expect_err("the arm has three joints");
    assert!(
        matches!(
            four,
            ChainError::JointCount {
                expected: 4,
                found: 3
            }
        ),
        "{four}"
    );
}

// A joint above the base carries the base, so naming it among the chain's joints is
// refused, as a joint off the path is.
#[test]
fn a_joint_above_the_base_is_no_joint_of_the_chain() {
    let named = chain::<3>(
        Some("arm_base"),
        JointSelection::Named(&["lift", "j_a", "j_b"]),
    )
    .expect_err("the lift carries the base");
    assert!(
        matches!(&named, ChainError::JointNotOnPath(joint) if joint == "lift"),
        "{named}"
    );
}

// At the lift's lower limit, its middle and its upper limit, the arm posed on its base
// there places every link where the URDF's chain from the root, the lift among its
// joints, places it, and its base stands the lift's position above its pose at zero.
#[test]
fn forward_kinematics_through_the_mount_is_the_urdfs_chain() {
    let (arm, whole) = (arm(), whole());
    let base_at_zero = arm.base_frame_at(&[0.0]).expect("one lift position");
    let root = whole
        .base_frame_at(&[])
        .expect("the root's chain stands on the root");
    for lift in LIFT_POSITIONS {
        let base = arm.base_frame_at(&[lift]).expect("one lift position");
        let raised =
            base.base_in_root().translation.vector - base_at_zero.base_in_root().translation.vector;
        assert!(
            (raised - Vector3::new(0.0, 0.0, lift)).norm() <= TOLERANCE,
            "the base rose by {raised:?} at the lift's {lift}"
        );
        for q in ARM_CONFIGURATIONS {
            let on = arm.at(&base, &q);
            let reference = whole.at(&root, &[lift, q[0], q[1], q[2]]);
            for i in 0..3 {
                let label = format!("link {i} at the lift's {lift} and {q:?}");
                assert_near(
                    &on.link_pose_root(i),
                    &reference.link_pose_root(i + 1),
                    &label,
                );
                assert!(
                    (on.axis_root(i) - reference.axis_root(i + 1)).norm() <= TOLERANCE,
                    "{label}"
                );
            }
            assert_near(
                &base.root_pose(&on.tip_pose()),
                &reference.tip_pose(),
                &format!("the tip at the lift's {lift} and {q:?}"),
            );
            assert_near(
                &on.tip_pose(),
                &arm.at(&base_at_zero, &q).tip_pose(),
                &format!("the tip in the base frame at the lift's {lift} and {q:?}"),
            );
        }
    }
}

// A chain whose base fixed joints alone carry has a mount of no movable joint, whose
// one pose is the chain's one frame: the frame it takes for no positions.
#[test]
fn a_fixed_mount_is_the_chains_one_frame() {
    let on_the_column = chain::<4>(Some("column"), JointSelection::PathOrder)
        .expect("the column's chain drives the lift and the arm");
    assert_eq!(on_the_column.mount().joints().count(), 0);
    let base = BaseFrame::new(
        on_the_column
            .mount()
            .pose_at(&[])
            .expect("no position for a mount of fixed joints"),
    );
    assert_eq!(on_the_column.base_frame_at(&[]), Ok(base));
}

// The mount takes one position for each of its movable joints; any other count is
// refused, naming the joints.
#[test]
fn positions_other_than_one_per_mount_joint_are_refused() {
    let arm = arm();
    for positions in [&[][..], &[0.1, 0.2][..]] {
        assert_eq!(
            arm.base_frame_at(positions),
            Err(MountError {
                joints: vec!["lift".to_string()],
                found: positions.len(),
            })
        );
    }
}

// A refusal says what to give: one position for each mount joint, in their order, or none
// (`&[]`) for a mount of no joint that moves.
#[test]
fn a_refusal_of_mount_positions_says_what_to_give() {
    let on_the_column = chain::<4>(Some("column"), JointSelection::PathOrder)
        .expect("the column's chain drives the lift and the arm");
    assert_eq!(
        on_the_column
            .base_frame_at(&[0.1])
            .expect_err("a mount of no joint that moves")
            .to_string(),
        "1 positions were given for a mount of no joint that moves: give none, `&[]`"
    );
    assert_eq!(
        arm()
            .base_frame_at(&[])
            .expect_err("a mount of one joint")
            .to_string(),
        "0 positions were given for the mount joints [\"lift\"]: give one for each, in that \
         order"
    );
}
