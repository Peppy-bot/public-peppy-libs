//! The point of this crate: chains that are not one particular arm.
//!
//! Two real robots with different joint counts, different topologies and
//! different vendors, loaded and driven through the same API. The SO-101 is
//! five actuated joints with a gripper branching off the last link; the OpenArm
//! is seven with a two-finger gripper past the wrist. Neither is special-cased.

use chain_kinematics::nalgebra::{
    Isometry3, Point3, SVector, Translation3, Unit, UnitQuaternion, Vector3, Vector6,
};
use chain_kinematics::{
    Chain, ChainError, ChainSpec, DEFAULT_DLS_LAMBDA, EeCaps, JointSelection, StepLimits,
    all_within, damped_pseudo_inverse, pose_miss, rate_step, rate_step_toward,
};
use hegel::TestCase;
use hegel::generators as gs;
use kinematics_properties::{
    ChainProperty, TIP, TOLERANCE, angles, configs, joint_name, link_name, on_a_drawn_robot, poses,
    unit_vectors,
};
use urdf_rs::Robot;

mod common;
use common::properties::{chain_ending_at, chain_of, named_chain_of, permutations};
use common::{SO101, openarm, so101};

#[test]
fn loads_arms_of_different_joint_counts() {
    let five = so101();
    let seven = openarm();
    assert_eq!(five.limits().len(), 5);
    assert_eq!(seven.limits().len(), 7);
    for (i, l) in five.limits().iter().enumerate() {
        assert!(l.lo < l.hi, "SO-101 joint {i} has an empty range");
    }
    for (i, l) in seven.limits().iter().enumerate() {
        assert!(l.lo < l.hi, "OpenArm joint {i} has an empty range");
    }
}

/// The limits these tests step at: 2 rad/s a joint, 0.15 m/s and 1 rad/s at the
/// end effector, and a 100 Hz tick.
fn step_limits<const N: usize>() -> StepLimits<N> {
    StepLimits {
        max_joint_velocity: [2.0; N],
        ee: EeCaps {
            linear_m_s: 0.15,
            angular_rad_s: 1.0,
        },
        dt_s: 0.01,
    }
}

/// The configuration `ticks` steps from `seed` toward `target` reach.
fn stepped_toward<const N: usize>(
    chain: &Chain<N>,
    seed: [f64; N],
    target: &Isometry3<f64>,
    ticks: usize,
) -> [f64; N] {
    let limits = step_limits::<N>();
    (0..ticks).fold(seed, |q, _| {
        rate_step_toward(chain, &q, &chain.root_ee_pose(&q), target, &limits)
    })
}

/// Asserts every column of `chain`'s Jacobian at `q` against a central finite
/// difference of the end-effector pose.
fn assert_jacobian_matches_finite_difference<const N: usize>(chain: &Chain<N>, q: [f64; N]) {
    const STEP: f64 = 1e-7;
    let j = chain.at(&q).jacobian();
    for i in 0..N {
        let (mut qp, mut qm) = (q, q);
        qp[i] += STEP;
        qm[i] -= STEP;
        let (a, b) = (chain.at(&qp).ee_pose(), chain.at(&qm).ee_pose());
        let lin = (a.translation.vector - b.translation.vector) / (2.0 * STEP);
        let ang = (a.rotation * b.rotation.inverse()).scaled_axis() / (2.0 * STEP);
        for (row, want) in [lin.x, lin.y, lin.z, ang.x, ang.y, ang.z]
            .into_iter()
            .enumerate()
        {
            let got = j[(row, i)];
            assert!(
                (got - want).abs() < TOLERANCE,
                "column {i} row {row}: {got} vs finite difference {want}"
            );
        }
    }
}

#[test]
fn the_lift_moves_both_seven_joint_chains_in_the_root_frame() {
    let platform = robot_description::model("botshare_openarm_v2")
        .unwrap()
        .description();
    let lift = platform.lift().unwrap().unwrap();
    let q = [0.15, 0.1, -0.48, 0.95, 0.1, 0.3, 0.2];
    for arm in platform.arms() {
        let spec = ChainSpec {
            base_link: Some(&arm.base_link),
            tip_link: &arm.grasp_link,
            joints: JointSelection::PathOrder,
        };
        let mut chain = Chain::<7>::from_urdf(platform.robot(), &spec).unwrap();
        for (i, name) in arm.joints.iter().enumerate() {
            assert_eq!(chain.joint_name(i), name);
        }
        let down = chain.root_ee_pose(&q);
        let jacobian = chain.at(&q).jacobian();
        for height in [0.0, 0.175, 0.350] {
            chain.set_mount_position(&lift.joint, height).unwrap();
            let posed = chain.at(&q);
            assert!((posed.origin_root(0).z - (1.0 + height)).abs() < 1e-12);
            let expected = Translation3::new(0.0, 0.0, height) * down;
            let miss = pose_miss(&chain.root_ee_pose(&q), &expected);
            assert!(miss.position_m < 1e-12 && miss.orientation_rad < 1e-12);
            assert!((posed.jacobian() - jacobian).norm() < 1e-12);
            assert_jacobian_matches_finite_difference(&chain, q);
            let point = Point3::from(expected.translation.vector);
            let columns = posed.point_root_jacobian(&point, q.len() - 1);
            for (i, velocity) in columns.into_iter().enumerate() {
                let in_base = posed.base_from_root().rotation * velocity;
                assert!((in_base - jacobian.column(i).fixed_rows::<3>(0)).norm() < 1e-12);
            }
        }
        let named = ChainSpec {
            joints: JointSelection::Named(&[&lift.joint]),
            ..spec
        };
        assert!(matches!(
            Chain::<1>::from_urdf(platform.robot(), &named),
            Err(ChainError::JointNotOnPath(name)) if name == lift.joint
        ));
    }
}

#[test]
fn the_so101_shoulder_can_turn_the_base_of_the_remaining_four_joints() {
    let mut full = so101();
    let [pan, rest @ ..] = common::SO101_JOINTS;
    let spec = ChainSpec {
        base_link: Some("shoulder_link"),
        tip_link: "gripper_frame_link",
        joints: JointSelection::Named(&rest),
    };
    let mut arm = Chain::<4>::from_urdf(SO101.robot(), &spec).unwrap();
    let q = [0.4, 0.3, -0.2, 0.1];
    arm.set_mount_position(pan, 0.8).unwrap();
    let expected = full.root_ee_pose(&[0.8, q[0], q[1], q[2], q[3]]);
    let miss = pose_miss(&arm.root_ee_pose(&q), &expected);
    assert!(miss.position_m < 1e-12 && miss.orientation_rad < 1e-12);
    let placed = arm.base_from_root();
    assert!(full.set_mount_position(pan, 0.5).is_err());
    assert!(arm.set_mount_position(rest[0], 0.5).is_err());
    assert!(arm.set_mount_position(pan, f64::NAN).is_err());
    assert_eq!(arm.base_from_root(), placed);

    let mut elbow = Chain::<3>::from_urdf(
        SO101.robot(),
        &ChainSpec {
            base_link: Some("upper_arm_link"),
            joints: JointSelection::PathOrder,
            ..spec
        },
    )
    .unwrap();
    assert!(elbow.set_mount_position(pan, 0.5).is_err());
}

/// The strongest check that forward kinematics and the Jacobian agree: every
/// column against a central finite difference of the pose, on chains of every
/// shape.
#[hegel::test]
fn jacobian_matches_finite_difference(tc: TestCase) {
    struct MatchesFiniteDifference;
    impl ChainProperty for MatchesFiniteDifference {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let chain = chain_of::<N>(robot);
            let q = tc.draw(configs(chain.limits()));
            assert_jacobian_matches_finite_difference(&chain, q);
        }
    }
    on_a_drawn_robot::<MatchesFiniteDifference>(&tc);
}

/// A mounted tool moves the point the Jacobian describes: its columns are the
/// rates of the tool frame, not of the link the tool is mounted on.
#[hegel::test]
fn the_jacobian_follows_a_mounted_tool(tc: TestCase) {
    struct FollowsTheTool;
    impl ChainProperty for FollowsTheTool {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let tooled = chain_ending_at::<N>(robot, &link_name(N))
                .with_tool_link(TIP)
                .expect("the drawn tip is fixed below the last link");
            let q = tc.draw(configs(tooled.limits()));
            assert_jacobian_matches_finite_difference(&tooled, q);
        }
    }
    on_a_drawn_robot::<FollowsTheTool>(&tc);
}

/// Naming the joints fixes the order of `q`, which is the whole reason the order
/// is an input: it is usually the robot's wire order, which no URDF knows.
/// Named in any order, a chain is the same arm with its values and limits
/// permuted alike.
#[hegel::test]
fn named_selection_fixes_the_joint_order(tc: TestCase) {
    struct NamesFixTheOrder;
    impl ChainProperty for NamesFixTheOrder {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let order = tc.draw(permutations(N));
            let (path_order, named) = (chain_of::<N>(robot), named_chain_of::<N>(robot, &order));
            let q = tc.draw(configs(path_order.limits()));
            let permuted: [f64; N] = std::array::from_fn(|i| q[order[i]]);
            assert_eq!(
                named.limits(),
                std::array::from_fn(|i| path_order.limits()[order[i]]),
                "the limits follow the names"
            );
            for (i, &joint) in order.iter().enumerate() {
                assert_eq!(path_order.joint_name(i), joint_name(i + 1));
                assert_eq!(
                    named.joint_name(i),
                    joint_name(joint + 1),
                    "the names follow the order"
                );
            }
            let (a, b) = (path_order.at(&q).ee_pose(), named.at(&permuted).ee_pose());
            assert!(
                (a.translation.vector - b.translation.vector).norm() < TOLERANCE
                    && a.rotation.angle_to(&b.rotation) < TOLERANCE,
                "naming the joints in {order:?} and permuting the values must describe the same pose"
            );
        }
    }
    on_a_drawn_robot::<NamesFixTheOrder>(&tc);
}

#[test]
fn a_wrong_joint_count_is_refused_at_load() {
    let robot = SO101.robot();
    let spec = ChainSpec {
        base_link: None,
        tip_link: "gripper_frame_link",
        joints: JointSelection::PathOrder,
    };
    // The SO-101 arm has five actuated joints; asking for seven must fail here,
    // at load, rather than producing a chain that silently ignores `q[5..]`.
    let err = match Chain::<7>::from_urdf(robot, &spec) {
        Ok(_) => panic!("a five-joint arm must not load as a seven-joint chain"),
        Err(e) => e,
    };
    assert!(
        format!("{err}").contains("expected 7"),
        "error should name the mismatch: {err}"
    );
}

/// The damped step is the crate's reason to exist, so it has to drive a robot it
/// was not written for: repeated, it reaches a goal the chain provably reaches,
/// the pose of another configuration.
#[test]
fn repeated_steps_reach_a_pose_on_both_robots() {
    fn run<const N: usize>(chain: &Chain<N>, seed: [f64; N], label: &str) {
        let goal_q: [f64; N] = std::array::from_fn(|i| seed[i] * 0.4);
        let goal = chain.root_ee_pose(&goal_q);
        let landed = stepped_toward(chain, seed, &goal, 3000);
        let miss = pose_miss(&chain.root_ee_pose(&landed), &goal);
        assert!(
            miss.position_m < 1e-3 && miss.orientation_rad < 1e-2,
            "{label}: the steps end {miss:?} from the goal"
        );
    }
    run(&so101(), [0.3, -0.4, 0.5, -0.3, 0.2], "SO-101");
    run(&openarm(), [0.3, -0.4, 0.2, 0.8, -0.5, 0.3, 0.6], "OpenArm");
}

#[hegel::test]
fn a_held_orientation_is_held_exactly_along_the_whole_line(tc: TestCase) {
    // A pure-translation move interpolates between two orientations that are the
    // same one, where slerp divides one vanishing sine by another. It stays inside
    // any tolerance, but it is not the identity, so over a move's length the held
    // orientation walks. Taking the endpoint there is what pins it.
    let hold = UnitQuaternion::from_axis_angle(
        &Unit::new_normalize(tc.draw(unit_vectors())),
        tc.draw(angles()),
    );
    let end = || {
        Isometry3::from_parts(
            Translation3::from(
                tc.draw(unit_vectors()) * tc.draw(gs::floats().min_value(0.0).max_value(1.0)),
            ),
            hold,
        )
    };
    let (from, to) = (end(), end());
    for k in 0..=20 {
        let s = f64::from(k) / 20.0;
        let held = chain_kinematics::interpolate(&from, &to, s).rotation;
        assert_eq!(
            held,
            hold,
            "orientation drifted at s = {s}: {:e} rad",
            held.angle_to(&hold)
        );
    }
}

#[hegel::test]
fn a_tool_frame_moves_the_end_effector_and_not_the_tip(tc: TestCase) {
    // Mounting the drawn tip as a tool on the last link: the tip pose stays the
    // link's, and the end effector is the tool frame on it, the frame a chain
    // ending at the tool link reports.
    struct ToolFrame;
    impl ChainProperty for ToolFrame {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let bare = chain_ending_at::<N>(robot, &link_name(N));
            let tooled = chain_ending_at::<N>(robot, &link_name(N))
                .with_tool_link(TIP)
                .expect("the drawn tip is fixed below the last link");
            let q = tc.draw(configs(bare.limits()));
            assert_eq!(bare.at(&q).tip_pose(), tooled.at(&q).tip_pose());
            let ee = tooled.at(&q).ee_pose();
            for (label, want) in [
                (
                    "the tip with the tool",
                    bare.at(&q).tip_pose() * tooled.tool(),
                ),
                (
                    "a chain ending at the tool",
                    chain_of::<N>(robot).at(&q).ee_pose(),
                ),
            ] {
                assert!(
                    (ee.translation.vector - want.translation.vector).norm() < TOLERANCE
                        && ee.rotation.angle_to(&want.rotation) < TOLERANCE,
                    "the end effector {ee:?} is off {label} at {want:?}"
                );
            }
        }
    }
    on_a_drawn_robot::<ToolFrame>(&tc);
}

#[test]
fn a_tool_reached_through_a_moving_joint_is_refused() {
    // The moving jaw's offset tracks the gripper opening, so it is not a frame
    // anything can be commanded at.
    let err = so101()
        .with_tool_link("moving_jaw_so101_v1_link")
        .expect_err("a link below a revolute joint is not a fixed tool frame");
    assert!(format!("{err}").contains("fixed below the tip"), "{err}");
}

#[test]
fn poses_are_reported_in_the_named_base_frame() {
    // The OpenArm chain names a base partway down the URDF, so the root -> base
    // transform is not the identity, and a pose taken to the root frame and back
    // is the one it started as.
    let root_based = openarm();
    assert_ne!(root_based.base_from_root(), Isometry3::identity());
    let q = [0.2; 7];
    let in_root = root_based.root_pose(&root_based.at(&q).ee_pose());
    let back = root_based.base_pose(&in_root);
    let ee = root_based.at(&q).ee_pose();
    assert!((back.translation.vector - ee.translation.vector).norm() < 1e-12);
    assert!(in_root.translation.vector != Vector3::zeros());
}

// A step toward any target leaves every joint inside its limits.
#[hegel::test]
fn a_step_toward_any_target_stays_inside_the_limits(tc: TestCase) {
    struct StaysInside;
    impl ChainProperty for StaysInside {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let chain = chain_of::<N>(robot);
            let q = tc.draw(configs(chain.limits()));
            let target = tc.draw(poses());
            let next = rate_step_toward(
                &chain,
                &q,
                &chain.root_ee_pose(&q),
                &target,
                &step_limits::<N>(),
            );
            assert!(all_within(&chain.limits(), &next));
        }
    }
    on_a_drawn_robot::<StaysInside>(&tc);
}

// A task increment of up to 0.1 m and 0.1 rad on each axis, from anywhere in
// the limits. A step that carries no joint past its limit is the free damped
// step; one that would carry exactly one joint past holds that joint on its
// limit and gives the rest the damped least-squares step for the task it
// leaves them: the gradient of that cost over the joints left free vanishes.
#[hegel::test]
fn a_joint_held_on_its_limit_leaves_the_task_to_the_rest(tc: TestCase) {
    struct TheRestTakeTheTask;
    impl ChainProperty for TheRestTakeTheTask {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let chain = chain_of::<N>(robot);
            let limits = chain.limits();
            let q = tc.draw(configs(limits));
            let twist: [f64; 6] = tc.draw(gs::arrays(gs::floats().min_value(-0.1).max_value(0.1)));
            let twist_in_root = Vector6::from(twist);
            let to_base = chain.base_from_root().rotation;
            let dp = to_base * twist_in_root.fixed_rows::<3>(0).into_owned();
            let dw = to_base * twist_in_root.fixed_rows::<3>(3).into_owned();
            let twist = Vector6::new(dp.x, dp.y, dp.z, dw.x, dw.y, dw.z);
            let jacobian = chain.at(&q).jacobian();
            let free_step = damped_pseudo_inverse(&jacobian, DEFAULT_DLS_LAMBDA) * twist;
            let free: [f64; N] = std::array::from_fn(|i| q[i] + free_step[i]);
            let step = rate_step(
                &chain,
                &q,
                &twist_in_root,
                &limits,
                &[f64::INFINITY; N],
                0.01,
                DEFAULT_DLS_LAMBDA,
            );
            let past: Vec<usize> = (0..N).filter(|&i| !limits[i].contains(free[i])).collect();
            if past.is_empty() {
                assert!((0..N).all(|i| (step[i] - free[i]).abs() <= TOLERANCE));
                return;
            }
            let [held] = past[..] else {
                return;
            };
            // A joint the solve on the rest carries past its limit is held too;
            // the claim below is for exactly one held joint.
            let on_a_limit = |i: usize| {
                (step[i] - limits[i].lo)
                    .abs()
                    .min((limits[i].hi - step[i]).abs())
                    <= TOLERANCE
            };
            if (0..N).any(|i| i != held && on_a_limit(i)) {
                return;
            }
            let dq = SVector::<f64, N>::from_fn(|i, _| step[i] - q[i]);
            let residual = jacobian * dq - twist;
            for i in (0..N).filter(|&i| i != held) {
                let gradient =
                    jacobian.column(i).dot(&residual) + DEFAULT_DLS_LAMBDA.powi(2) * dq[i];
                assert!(
                    gradient.abs() <= TOLERANCE,
                    "with joint {held} held, the cost still falls along joint {i} ({gradient})"
                );
            }
        }
    }
    on_a_drawn_robot::<TheRestTakeTheTask>(&tc);
}

/// One revolute joint about z at the origin, reaching a quarter metre out along
/// x to its tip, which the joint therefore sweeps through y. Every coordinate is
/// a dyadic rational, so the tip pose at `q = 0` is exact and an offset from it
/// in y is exactly the number written down: the only way to put a pose error
/// *on* the tracking floor rather than a rounding step off it.
const DYADIC_ARM: &str = r#"<?xml version="1.0"?><robot name="dyadic">
  <link name="base"/>
  <link name="arm"/>
  <link name="tip"/>
  <joint name="spin" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <origin xyz="0 0 0"/>
    <limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <joint name="reach" type="fixed">
    <parent link="arm"/><child link="tip"/><origin xyz="0.25 0 0"/>
  </joint>
</robot>"#;

#[test]
fn a_tiny_position_error_is_corrected_to_a_tenth_of_itself() {
    // Every position error draws a step, so a pose a micron away is reached to a
    // tenth of that.
    const TINY_M: f64 = 1e-6;
    let robot = urdf_rs::read_from_string(DYADIC_ARM).expect("parse the dyadic arm");
    let chain = Chain::<1>::from_urdf(
        &robot,
        &ChainSpec {
            base_link: None,
            tip_link: "tip",
            joints: JointSelection::PathOrder,
        },
    )
    .expect("one revolute joint");

    let q = [0.0];
    // The tip sits 0.25 m out, so a micron along the circle is this much joint.
    let target = chain.root_ee_pose(&[TINY_M / 0.25]);
    assert_ne!(
        stepped_toward(&chain, q, &target, 1),
        q,
        "an error of a micron must draw a step"
    );
    let landed = stepped_toward(&chain, q, &target, 2000);
    let short_m = pose_miss(&chain.root_ee_pose(&landed), &target).position_m;
    assert!(
        short_m < TINY_M / 10.0,
        "a move of a micron ends {short_m} m short"
    );
}
