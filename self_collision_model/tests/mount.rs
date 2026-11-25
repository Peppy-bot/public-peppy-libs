//! A self model whose arm's base a lift carries: a two-joint arm on a carriage that a
//! prismatic joint lifts along +z, a roof and a post fixed above and beside it, and the
//! two wheels of a differential base. The carriage and the arm stand where the lift does,
//! and the wheels where their joints' zero holds them.

use robot_description::RobotDescription;
use self_collision_model::{BuildError, CollisionError, MountError, SelfCollisionModel};

#[path = "fixtures/models.rs"]
mod fixture;

use fixture::distance_between;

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
