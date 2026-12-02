//! A self model whose arm's base a lift carries: a two-joint arm on a carriage that a
//! prismatic joint lifts along +z, a roof and a post fixed above and beside it, and the
//! two wheels of a differential base. The carriage and the arm stand where the lift does,
//! and the wheels where their joints' zero holds them. A second robot stands two such arms
//! each on a lift of its own, so its self model has two mount joints, each carrying its
//! own carriage and arm.

use robot_description::RobotDescription;
use self_collision_model::{BuildError, CollisionError, MountError, SelfCollisionModel};

#[path = "fixtures/models.rs"]
mod fixture;

use fixture::{distance_between, least_distance_within_the_limits};

/// The robot, every collision element a box or a cylinder: the base's box 0.2 m tall,
/// the carriage's box 0.1 m on a side with its center 0.5 m above the base's origin
/// at the lift's zero, the arm's links 0.2 m long and 0.04 m wide from its base 0.2 m
/// along x from the carriage's center, the roof's underside 1.49 m up, the post's face
/// 0.415 m along x, and each wheel's tire 0.075 m beside the base. `{left_wheel}` is the
/// origin of the left wheel's cylinder.
fn urdf(left_wheel: &str) -> String {
    format!(
        r#"<?xml version="1.0"?><robot name="lifted">
  <link name="base">
    <collision><origin xyz="0 0 0.1"/><geometry><box size="0.6 0.4 0.2"/></geometry></collision>
  </link>
  <link name="roof">
    <collision><geometry><box size="0.2 0.2 0.02"/></geometry></collision>
  </link>
  <joint name="roof_joint" type="fixed">
    <parent link="base"/><child link="roof"/><origin xyz="0 0 1.5"/>
  </joint>
  <link name="post">
    <collision><geometry><box size="0.05 0.2 1.2"/></geometry></collision>
  </link>
  <joint name="post_joint" type="fixed">
    <parent link="base"/><child link="post"/><origin xyz="0.44 0 0.6"/>
  </joint>
  <link name="carriage">
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="lift" type="prismatic">
    <parent link="base"/><child link="carriage"/><axis xyz="0 0 1"/><origin xyz="0 0 0.5"/>
    <limit lower="0.0" upper="0.4" effort="1" velocity="1"/>
  </joint>
  <link name="arm_base"/>
  <joint name="arm_mount" type="fixed">
    <parent link="carriage"/><child link="arm_base"/><origin xyz="0.2 0 0"/>
  </joint>
  <link name="upper">
    <collision><origin xyz="0 0 0.1"/><geometry><box size="0.04 0.04 0.2"/></geometry></collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="arm_base"/><child link="upper"/><axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <link name="fore">
    <collision><origin xyz="0 0 0.1"/><geometry><box size="0.04 0.04 0.2"/></geometry></collision>
  </link>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="fore"/><axis xyz="0 1 0"/><origin xyz="0 0 0.2"/>
    <limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <link name="grasp"/>
  <joint name="grasp_joint" type="fixed">
    <parent link="fore"/><child link="grasp"/><origin xyz="0 0 0.2"/>
  </joint>
  <link name="left_wheel">
    <collision>
      <origin xyz="{left_wheel}" rpy="1.5707963267948966 0 0"/>
      <geometry><cylinder radius="0.1" length="0.05"/></geometry>
    </collision>
  </link>
  <joint name="left_wheel_joint" type="continuous">
    <parent link="base"/><child link="left_wheel"/><axis xyz="0 1 0"/><origin xyz="0 0.3 0"/>
  </joint>
  <link name="right_wheel">
    <collision>
      <origin rpy="1.5707963267948966 0 0"/>
      <geometry><cylinder radius="0.1" length="0.05"/></geometry>
    </collision>
  </link>
  <joint name="right_wheel_joint" type="continuous">
    <parent link="base"/><child link="right_wheel"/><axis xyz="0 1 0"/><origin xyz="0 -0.3 0"/>
  </joint>
</robot>"#
    )
}

/// The arm and its empty gripper, the base checked against neither wheel it touches
/// beside, and the arm's two links not against each other at the elbow they share.
const SRDF: &str = r#"<?xml version="1.0"?><robot name="lifted">
  <group name="arm"><chain base_link="arm_base" tip_link="grasp"/></group>
  <group name="gripper"/>
  <end_effector name="hand" parent_link="grasp" group="gripper"/>
  <disable_collisions link1="base" link2="left_wheel" reason="Adjacent"/>
  <disable_collisions link1="base" link2="right_wheel" reason="Adjacent"/>
  <disable_collisions link1="upper" link2="fore" reason="Adjacent"/>
</robot>"#;

/// The wheel's cylinder on its axis.
const ON_THE_AXIS: &str = "0 0 0";

/// The meshes directory, which a robot of boxes and cylinders reads nothing from.
const NO_MESHES: &str = "";

/// The lift's positions the tests set: its lower limit, its middle and its upper limit
/// (m).
const LIFT_POSITIONS: [f64; 3] = [0.0, 0.2, 0.4];

/// How far a distance between two pieces may read under the distance between their
/// boxes and cylinders (m): each piece stands at most 1 mm out from its surface.
const FIT_M: f64 = 2e-3;

/// How far two distances that geometry says are one may differ (m): the rounding of
/// the pieces' placement.
const ROUNDING_M: f64 = 1e-9;

type Model = SelfCollisionModel<2, 1>;

fn built(left_wheel: &str) -> Result<Model, CollisionError> {
    let description =
        RobotDescription::parse(&urdf(left_wheel), SRDF).expect("the lifted robot parses");
    SelfCollisionModel::from_description(&description, NO_MESHES)
}

fn model() -> Model {
    built(ON_THE_AXIS).expect("the lifted robot's self model builds")
}

/// Asserts the distance `got` reads the distance `want` between two pieces' surfaces.
fn assert_reads(got: f64, want: f64, label: &str) {
    assert!(
        want - FIT_M <= got && got <= want + ROUNDING_M,
        "{label}: {got} m, the surfaces {want} m apart"
    );
}

// The lift carries the arm's base, so it is the model's one mount joint.
#[test]
fn the_mount_joints_are_the_joints_above_the_arms_base() {
    assert_eq!(model().mount_joints(), ["lift"]);
}

// The carriage rises with the lift toward the roof fixed above it: the gap between the
// carriage's top, 0.55 m up at the lift's zero, and the roof's underside closes by the
// lift's position.
#[test]
fn a_body_the_lift_carries_closes_on_a_fixed_body_as_the_lift_rises() {
    let mut model = model();
    let q = [[0.0, 0.0]];
    let at_zero = distance_between(&mut model, &q, "carriage", "roof");
    for lift in LIFT_POSITIONS {
        model
            .set_mount_positions(&[lift])
            .expect("one lift position");
        let gap = distance_between(&mut model, &q, "carriage", "roof");
        let label = format!("at the lift's {lift}");
        assert_reads(gap, 1.49 - (0.55 + lift), &label);
        assert!((at_zero - gap - lift).abs() <= ROUNDING_M, "{label}");
    }
}

// The arm stands on the lift: its upper link rises from the base's top by the lift's
// position and holds its distance from the carriage it rides with.
#[test]
fn the_arm_rides_the_lift() {
    let mut model = model();
    let q = [[0.3, 0.0]];
    let beside = distance_between(&mut model, &q, "upper", "carriage");
    for lift in LIFT_POSITIONS {
        model
            .set_mount_positions(&[lift])
            .expect("one lift position");
        let label = format!("at the lift's {lift}");
        assert_reads(
            distance_between(&mut model, &q, "upper", "base"),
            0.3 + lift,
            &label,
        );
        let held = distance_between(&mut model, &q, "upper", "carriage");
        assert!(
            (held - beside).abs() <= ROUNDING_M,
            "{label}: {held} m, {beside} m at zero"
        );
    }
}

// With the forearm bent toward the post, the post is its nearest body at every position
// of the lift, and the gradient of that distance over the arm's joints is the one its
// finite differences give there.
#[test]
fn the_distance_gradient_takes_the_arm_where_the_lift_stands() {
    let h = 1e-5;
    let mut model = model();
    let q = [[0.1, 1.2]];
    for lift in LIFT_POSITIONS {
        model
            .set_mount_positions(&[lift])
            .expect("one lift position");
        let nearest = model.min_distance(&q).expect("a finite configuration");
        let pair = (nearest.link_a.to_string(), nearest.link_b.to_string());
        assert_eq!(
            fixture::unordered(&pair.0, &pair.1),
            fixture::unordered("fore", "post")
        );
        let analytic = model
            .distance_gradient(&q)
            .expect("a defined gradient")
            .joints;
        for joint in 0..2 {
            let (mut plus, mut minus) = (q, q);
            plus[0][joint] += h;
            minus[0][joint] -= h;
            let finite = (model.min_distance(&plus).expect("finite").distance
                - model.min_distance(&minus).expect("finite").distance)
                / (2.0 * h);
            assert!(
                (analytic[0][joint] - finite).abs() < 1e-3,
                "joint {joint} at the lift's {lift}: analytic {} finite {finite}",
                analytic[0][joint]
            );
        }
    }
}

// A wheel's turn leaves its cylinder where it stands, so the model holds each wheel at
// its joint's zero, a body no chain moves, its tire 0.075 m beside the base.
#[test]
fn the_wheels_stand_at_their_joints_zero() {
    let mut model = model();
    let still: Vec<String> = model
        .fixed_pieces_in_root()
        .into_iter()
        .map(|(name, _)| name.to_string())
        .collect();
    assert!(
        still.contains(&"left_wheel".to_string()) && still.contains(&"right_wheel".to_string()),
        "{still:?}"
    );
    for wheel in ["left_wheel", "right_wheel"] {
        assert_reads(
            distance_between(&mut model, &[[0.0, 0.0]], wheel, "base"),
            0.075,
            wheel,
        );
    }
}

// A cylinder off its continuous joint's axis orbits as the joint turns, so it is no
// wheel, and the model refuses its link, naming the link, its joint and why the
// description gives no wheels.
#[test]
fn a_cylinder_off_its_joints_axis_is_refused() {
    let error = built("0 0 0.02")
        .err()
        .expect("an orbiting cylinder is no wheel");
    assert!(
        matches!(
            &error,
            CollisionError::Build(BuildError::Geometry(reason))
                if reason.starts_with("collision link 'left_wheel' is neither")
                    && reason.contains("'left_wheel_joint'")
                    && reason.contains("the description gives no wheels")
        ),
        "{error}"
    );
}

// The model takes one position for each mount joint; any other count is refused,
// naming the joints.
#[test]
fn mount_positions_other_than_one_per_joint_are_refused() {
    let mut model = model();
    for positions in [&[][..], &[0.1, 0.2][..]] {
        let error = model
            .set_mount_positions(positions)
            .expect_err("the model has one mount joint");
        assert!(
            matches!(
                &error,
                CollisionError::Mount(MountError { joints, found })
                    if *joints == ["lift"] && *found == positions.len()
            ),
            "{error}"
        );
    }
}

/// One side of [`two_lifts_urdf`]: the lift `{side}_lift`, its carriage's box 0.1 m on a
/// side with its center 0.5 m up and `y` along y at the lift's zero, and on it an arm of
/// two links 0.2 m long and 0.04 m wide from its base 0.2 m along x from the carriage's
/// center.
fn lifted_arm(side: &str, y: f64) -> String {
    format!(
        r#"<link name="{side}_carriage">
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
  </link>
  <joint name="{side}_lift" type="prismatic">
    <parent link="base"/><child link="{side}_carriage"/><axis xyz="0 0 1"/>
    <origin xyz="0 {y} 0.5"/><limit lower="0.0" upper="0.4" effort="1" velocity="1"/>
  </joint>
  <link name="{side}_arm_base"/>
  <joint name="{side}_arm_mount" type="fixed">
    <parent link="{side}_carriage"/><child link="{side}_arm_base"/><origin xyz="0.2 0 0"/>
  </joint>
  <link name="{side}_upper">
    <collision><origin xyz="0 0 0.1"/><geometry><box size="0.04 0.04 0.2"/></geometry></collision>
  </link>
  <joint name="{side}_shoulder" type="revolute">
    <parent link="{side}_arm_base"/><child link="{side}_upper"/><axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <link name="{side}_fore">
    <collision><origin xyz="0 0 0.1"/><geometry><box size="0.04 0.04 0.2"/></geometry></collision>
  </link>
  <joint name="{side}_elbow" type="revolute">
    <parent link="{side}_upper"/><child link="{side}_fore"/><axis xyz="0 1 0"/>
    <origin xyz="0 0 0.2"/><limit lower="-2.0" upper="2.0" effort="1" velocity="1"/>
  </joint>
  <link name="{side}_grasp"/>
  <joint name="{side}_grasp_joint" type="fixed">
    <parent link="{side}_fore"/><child link="{side}_grasp"/><origin xyz="0 0 0.2"/>
  </joint>"#
    )
}

/// How far the guide of [`two_lifts_urdf`] stands beside the path of the left carriage
/// (m).
const GUIDE_GAP_M: f64 = 0.0005;

/// The robot of two lifted arms, every collision element a box: the base's box 0.2 m
/// tall, a roof whose underside stands 1.49 m up over both carriages, the left side
/// ([`lifted_arm`]) 0.3 m along +y and the right one 0.3 m along -y, and a guide 0.01 m
/// tall with its center 0.6 m up, fixed [`GUIDE_GAP_M`] behind the path of the left
/// carriage along x, which the carriage passes between 0.045 m and 0.155 m of its lift.
fn two_lifts_urdf() -> String {
    format!(
        r#"<?xml version="1.0"?><robot name="two_lifts">
  <link name="base">
    <collision><origin xyz="0 0 0.1"/><geometry><box size="0.6 0.8 0.2"/></geometry></collision>
  </link>
  <link name="roof">
    <collision><geometry><box size="0.2 1.0 0.02"/></geometry></collision>
  </link>
  <joint name="roof_joint" type="fixed">
    <parent link="base"/><child link="roof"/><origin xyz="0 0 1.5"/>
  </joint>
  <link name="guide">
    <collision><geometry><box size="0.02 0.1 0.01"/></geometry></collision>
  </link>
  <joint name="guide_joint" type="fixed">
    <parent link="base"/><child link="guide"/><origin xyz="{} 0.3 0.6"/>
  </joint>
  {}
  {}
</robot>"#,
        -(0.05 + GUIDE_GAP_M + 0.01),
        lifted_arm("left", 0.3),
        lifted_arm("right", -0.3)
    )
}

/// The two arms with their empty grippers and their home postures, the two links of each
/// arm not checked against each other at the elbow they share.
const TWO_LIFTS_SRDF: &str = r#"<?xml version="1.0"?><robot name="two_lifts">
  <group name="left_arm"><chain base_link="left_arm_base" tip_link="left_grasp"/></group>
  <group name="right_arm"><chain base_link="right_arm_base" tip_link="right_grasp"/></group>
  <group name="left_gripper"/>
  <group name="right_gripper"/>
  <end_effector name="left_hand" parent_link="left_grasp" group="left_gripper"/>
  <end_effector name="right_hand" parent_link="right_grasp" group="right_gripper"/>
  <group_state name="home" group="left_arm">
    <joint name="left_shoulder" value="0"/><joint name="left_elbow" value="0"/>
  </group_state>
  <group_state name="home" group="right_arm">
    <joint name="right_shoulder" value="0"/><joint name="right_elbow" value="0"/>
  </group_state>
  <disable_collisions link1="left_upper" link2="left_fore" reason="Adjacent"/>
  <disable_collisions link1="right_upper" link2="right_fore" reason="Adjacent"/>
</robot>"#;

/// The description of the robot of two lifted arms.
fn two_lifts_description() -> RobotDescription {
    RobotDescription::parse(&two_lifts_urdf(), TWO_LIFTS_SRDF)
        .expect("the robot of two lifted arms parses")
}

/// The self model of the robot of two lifted arms.
fn two_lifts_model() -> SelfCollisionModel<2, 2> {
    SelfCollisionModel::from_description(&two_lifts_description(), NO_MESHES)
        .expect("the self model of two lifted arms builds")
}

/// The positions of the two lifts the tests set: one at its lower limit and the other at
/// its middle, then the other way about (m).
const TWO_LIFT_POSITIONS: [[f64; 2]; 2] = [[0.0, 0.2], [0.2, 0.0]];

// Each carriage and its arm stand where the position of their own lift puts them: the gap
// between each carriage's top, 0.55 m up at its lift's zero, and the roof closes by its
// own lift's position, and its arm's upper link rises from the base's top by it.
#[test]
fn each_carriage_and_its_arm_ride_their_own_lift() {
    let mut model = two_lifts_model();
    assert_eq!(model.mount_joints(), ["left_lift", "right_lift"]);
    let q = [[0.3, 0.0]; 2];
    for positions in TWO_LIFT_POSITIONS {
        model
            .set_mount_positions(&positions)
            .expect("a position for each lift");
        for (side, lift) in ["left", "right"].into_iter().zip(positions) {
            let label = format!("{side} with the lifts at {positions:?}");
            assert_reads(
                distance_between(&mut model, &q, &format!("{side}_carriage"), "roof"),
                1.49 - (0.55 + lift),
                &label,
            );
            assert_reads(
                distance_between(&mut model, &q, &format!("{side}_upper"), "base"),
                0.3 + lift,
                &label,
            );
        }
    }
}

// A position that is not finite leaves its lift where it stood, and the other lift takes
// its position: with the left lift at its middle and the right one at its lower limit, a
// left position that is not finite beside a right one at the middle reads both carriages'
// gaps to the roof at the middle.
#[test]
fn a_mount_position_that_is_not_finite_leaves_its_joint_where_it_stood() {
    let mut model = two_lifts_model();
    let q = [[0.0, 0.0]; 2];
    let [lower, middle, _] = LIFT_POSITIONS;
    for not_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        model
            .set_mount_positions(&[middle, lower])
            .expect("a position for each lift");
        model
            .set_mount_positions(&[not_finite, middle])
            .expect("a position for each lift");
        for side in ["left", "right"] {
            assert_reads(
                distance_between(&mut model, &q, &format!("{side}_carriage"), "roof"),
                1.49 - (0.55 + middle),
                &format!("{side} after the left lift at {not_finite}"),
            );
        }
    }
}

// The least distance of a pair the lift slides past each other is taken over the lift's
// whole stroke: the left carriage passes the guide GUIDE_GAP_M apart between the lift's
// samples, and stands farther from it at each end of the stroke.
#[test]
fn a_pair_the_lift_slides_apart_reads_its_least_distance_over_the_stroke() {
    let description = two_lifts_description();
    let mut model = two_lifts_model();
    assert_reads(
        least_distance_within_the_limits(&mut model, &description, "left_carriage", "guide"),
        GUIDE_GAP_M,
        "the left carriage past the guide",
    );
}
