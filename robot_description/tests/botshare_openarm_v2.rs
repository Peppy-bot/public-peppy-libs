//! botshare's OpenArm-ready platform, the model botshare_openarm_v2: the base of
//! botshare_base, the lift on it, and openarm_v2's two arms and grippers on the lift's
//! carriage.

use robot_description::chain_kinematics::Tree;
use robot_description::{Arm, DisabledReason, NamedStates, RobotDescription, model};

const PLATFORM: &str = "botshare_openarm_v2";

/// How far a height may lie from the one botshare gives (m): what writing a decimal
/// leaves of one value.
const HEIGHT_TOLERANCE_M: f64 = 1e-9;

fn description(id: &str) -> RobotDescription {
    model(id).expect("a bundled model").description()
}

// The platform drives on botshare_base's two wheels, carries the group lift of one
// prismatic joint from 0 to 0.350 m with the lift's velocity and effort limits as
// botshare's combined_robot.xacro gives them, and two arms of seven joints, each with its
// gripper.
#[test]
fn the_platform_stands_on_two_wheels_with_a_lift_and_two_arms() {
    let platform = description(PLATFORM);
    assert_eq!(
        platform.differential_base().expect("the platform's base"),
        description("botshare_base")
            .differential_base()
            .expect("botshare's base")
    );
    let lift = platform
        .lift()
        .expect("a lift the description gives")
        .expect("the platform's lift");
    assert_eq!(
        (lift.name.as_str(), lift.joint.as_str()),
        ("lift", "lift_joint")
    );
    assert_eq!(
        [lift.lower, lift.upper, lift.max_velocity, lift.max_effort],
        [0.0, 0.350, 0.018, 800.0]
    );
    let arms: Vec<(&str, usize, &str)> = platform
        .arms()
        .iter()
        .map(|arm| {
            (
                arm.name.as_str(),
                arm.joints.len(),
                arm.gripper.name.as_str(),
            )
        })
        .collect();
    assert_eq!(
        arms,
        [
            ("left_arm", 7, "left_gripper"),
            ("right_arm", 7, "right_gripper")
        ]
    );
}

#[test]
fn the_platform_uses_the_bases_sensors_and_openarms_wrist_frames() {
    let platform = description(PLATFORM);
    let base = description("botshare_base");
    let openarm = description("openarm_v2");
    assert_eq!(platform.lidars(), base.lidars());
    assert_eq!(platform.cameras().len(), 4);
    for sensor in base.cameras().iter().chain(
        openarm
            .cameras()
            .iter()
            .filter(|c| c.name.starts_with("wrist_")),
    ) {
        assert!(platform.cameras().contains(sensor), "{sensor:?}");
    }
}

/// The chain of `arm` from its base link to its grasp point: each joint as the URDF gives
/// it, then the collision elements and the inertial of the link it carries, the base
/// link's first, written out.
fn chain_of(description: &RobotDescription, arm: &Arm) -> Vec<String> {
    let link_parts = |name: &str| {
        let link = description
            .robot()
            .links
            .iter()
            .find(|link| link.name == name)
            .unwrap_or_else(|| panic!("the link {name}"));
        format!("{:?} {:?}", link.collision, link.inertial)
    };
    let parent_joint = |link: &str| {
        description
            .parent_joint(link)
            .expect("a link of the URDF")
            .unwrap_or_else(|| panic!("{link} hangs below {}", arm.base_link))
    };
    let joints: Vec<_> = std::iter::successors(Some(parent_joint(&arm.grasp_link)), |joint| {
        (joint.parent.link != arm.base_link).then(|| parent_joint(&joint.parent.link))
    })
    .collect();
    std::iter::once(link_parts(&arm.base_link))
        .chain(
            joints
                .iter()
                .rev()
                .flat_map(|joint| [format!("{joint:?}"), link_parts(&joint.child.link)]),
        )
        .collect()
}

// Each arm of the platform is openarm_v2's, joint for joint from its base link to its
// grasp point: the arm with its joints, limits and gripper, and each joint of its chain and
// each link it carries as the URDF gives them.
#[test]
fn each_arm_chain_is_openarm_v2s_joint_for_joint() {
    let platform = description(PLATFORM);
    let openarm = description("openarm_v2");
    assert_eq!(platform.arms(), openarm.arms());
    for (on_the_lift, on_the_stand) in platform.arms().iter().zip(openarm.arms()) {
        assert_eq!(
            chain_of(&platform, on_the_lift),
            chain_of(&openarm, on_the_stand),
            "{}",
            on_the_lift.name
        );
    }
}

// Forward kinematics of the platform's URDF stands each arm's shoulder, the frame of its
// first joint, 1.000 m above the floor with the lift at its lowest and 1.350 m with the
// lift at its highest, as botshare's README gives them.
#[test]
fn each_shoulder_stands_1_000_m_up_at_the_lifts_lowest_and_1_350_m_at_its_highest() {
    let platform = description(PLATFORM);
    let lift = platform
        .lift()
        .expect("a lift the description gives")
        .expect("the platform's lift");
    let tree = Tree::from_robot(platform.robot()).expect("a tree");
    for (position, height_m) in [(lift.lower, 1.000), (0.175, 1.175), (lift.upper, 1.350)] {
        let poses = tree.subtree_from(tree.root(), &|joint| {
            if tree.joint(joint).name == lift.joint {
                position
            } else {
                0.0
            }
        });
        for arm in platform.arms() {
            let shoulder = tree.joint_index(&arm.joints[0]).expect("an arm's joint");
            let (_, pose) = poses
                .iter()
                .find(|(link, _)| *link == tree.joint(shoulder).child)
                .expect("a link below the root");
            let z = pose.translation.z;
            assert!(
                (z - height_m).abs() <= HEIGHT_TOLERANCE_M,
                "{} with the lift at {position} m: {z} m",
                arm.name
            );
        }
    }
}

// The platform's lift names the stops of botshare's calibration, L1000, L1175 and L1350,
// from lowest to highest, and its step is their spacing, 0.175 m.
#[test]
fn the_platforms_lift_names_its_three_stops_and_steps_between_them() {
    let lift = description(PLATFORM)
        .lift()
        .expect("a lift the description gives")
        .expect("the platform's lift");
    let named: Vec<(&str, f64)> = NamedStates::as_slice(&lift.named_states)
        .iter()
        .map(|state| (state.name.as_str(), state.joint_position))
        .collect();
    assert_eq!(named, [("L1000", 0.0), ("L1175", 0.175), ("L1350", 0.350)]);
    assert_eq!(lift.step_length(), Some(0.175));
}

// The platform's SRDF disables each arm's link1 against the tablet as never touching: a
// pair that joint1 alone turns, whose distance its tool's sweep of joint1 holds above 0.
#[test]
fn the_platform_disables_each_link1_against_the_tablet_as_never_touching() {
    let platform = description(PLATFORM);
    for side in ["left", "right"] {
        let link1 = format!("openarm_{side}_link1");
        assert!(
            platform.disabled_pairs().iter().any(|pair| {
                let links = [pair.link1.as_str(), pair.link2.as_str()];
                pair.reason == DisabledReason::Never
                    && links.contains(&link1.as_str())
                    && links.contains(&"getac_tablet_link")
            }),
            "{link1}"
        );
    }
}
