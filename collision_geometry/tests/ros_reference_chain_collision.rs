//! The collision geometry of a chain against MoveIt: `ChainGeometry` places the links
//! that a serial chain read from a URDF carries at a configuration of its joints. The
//! evidence: at every configuration of every chain collision scenario of the ROS reference
//! harness, OpenArm v2 dressed in its meshes and an arm dressed in boxes, cylinders and
//! spheres and a turned wedge, the chain of each arm from the URDF root to its grasp link
//! carries the links that MoveIt's arm carries, each at MoveIt's transform within
//! [`FRAME_TOLERANCE`]. For each sphere padding, each link holds the collision spheres
//! that CHOMP's collision checker places on it, within [`FRAME_TOLERANCE`].

use chain_kinematics::{ChainSpec, JointSelection};
use collision_geometry::chain::{ChainGeometry, PlacedChain};
use collision_geometry::nalgebra::{Isometry3, Matrix3, Point3, Rotation3, Translation3, Vector3};
use collision_geometry::spheres::CollisionSphere;
use ros_reference::LinkPose;
use ros_reference::chain_collision::{ArmCase, Cases};

/// The largest miss of a link frame against MoveIt's, in meters or as a rotation matrix
/// entry: rounding of the same chain of transforms, composed in another order.
const FRAME_TOLERANCE: f64 = 1e-12;

/// The joint count of every arm that the test poses.
const CHAIN_JOINTS: usize = 7;

fn moveit_pose(pose: &LinkPose) -> Isometry3<f64> {
    Isometry3::from_parts(
        Translation3::from(Vector3::from(pose.translation)),
        Rotation3::from_matrix_unchecked(Matrix3::from_row_slice(&pose.rotation)).into(),
    )
}

fn pose_of<'a>(placed: &'a PlacedChain, link: &str) -> &'a Isometry3<f64> {
    placed
        .links()
        .find(|(geometry, _)| geometry.name() == link)
        .map(|(_, pose)| pose)
        .unwrap_or_else(|| panic!("the chain carries {link}"))
}

/// Every chain collision scenario of the harness.
fn scenarios() -> Vec<Cases> {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a chain collision scenario"
    );
    scenarios
}

#[test]
fn each_chain_carries_moveits_links_at_moveits_frames() {
    for cases in scenarios() {
        for posed in &cases.arms {
            let at = format!("{} {}", cases.name, posed.arm.name);
            let geometry = geometry_of(&cases, posed);
            let mut carried: Vec<&str> = geometry.links().iter().map(|link| link.name()).collect();
            carried.sort_unstable();
            let mut moved: Vec<&str> = posed.links.iter().map(String::as_str).collect();
            moved.sort_unstable();
            assert_eq!(carried, moved, "{at}: the carried links");
            for (index, configuration) in posed.configurations.iter().enumerate() {
                let placed = geometry.place(&positions(&configuration.positions));
                for pose in &configuration.links {
                    let (ours, theirs) = (pose_of(&placed, &pose.link), moveit_pose(pose));
                    let translation = (ours.translation.vector - theirs.translation.vector).amax();
                    let rotation = (ours.rotation.to_rotation_matrix().matrix()
                        - theirs.rotation.to_rotation_matrix().matrix())
                    .amax();
                    assert!(
                        translation <= FRAME_TOLERANCE && rotation <= FRAME_TOLERANCE,
                        "{at} configuration {index} {}: misses MoveIt's frame by \
                         {translation:e} m and {rotation:e} in rotation",
                        pose.link
                    );
                }
            }
        }
    }
}

// For each sphere padding, each link holds the collision spheres that CHOMP's collision
// checker places on it: as many, in MoveIt's order, each center and radius within
// FRAME_TOLERANCE of MoveIt's.
#[test]
fn each_link_holds_chomps_collision_spheres() {
    for cases in scenarios() {
        for posed in &cases.arms {
            let geometry = geometry_of(&cases, posed);
            for (padding, by_link) in cases.sphere_paddings.iter().zip(&posed.spheres) {
                for (name, moveits) in posed.links.iter().zip(by_link) {
                    let at = format!(
                        "{} {} {name} padded by {padding}",
                        cases.name, posed.arm.name
                    );
                    let link = geometry
                        .links()
                        .iter()
                        .find(|link| link.name() == name)
                        .expect("the chain carries MoveIt's links");
                    let ours: Vec<CollisionSphere> = link
                        .pieces()
                        .iter()
                        .flat_map(|piece| piece.sphere_source().spheres(*padding))
                        .collect();
                    assert_eq!(ours.len(), moveits.len(), "{at}: the count of spheres");
                    for (k, (ours, theirs)) in ours.iter().zip(moveits).enumerate() {
                        let miss = (ours.center - Point3::from(theirs.center))
                            .amax()
                            .max((ours.radius - theirs.radius).abs());
                        assert!(
                            miss <= FRAME_TOLERANCE,
                            "{at} sphere {k}: {ours:?} against MoveIt's {theirs:?}"
                        );
                    }
                }
            }
        }
    }
}

/// The scenario's mesh directory.
fn mesh_directory(cases: &Cases) -> &str {
    cases
        .robot
        .meshes
        .to_str()
        .expect("the mesh directory is UTF-8")
}

/// The geometry of the arm of `posed`, the chain from the URDF root to its grasp link,
/// which refuses an arm of another joint count than [`CHAIN_JOINTS`].
fn geometry_of(cases: &Cases, posed: &ArmCase) -> ChainGeometry<CHAIN_JOINTS> {
    let arm = &posed.arm;
    assert_eq!(
        arm.joints.len(),
        CHAIN_JOINTS,
        "{} {}: the parity test poses arms of {CHAIN_JOINTS} joints",
        cases.name,
        arm.name
    );
    let joints: Vec<&str> = arm.joints.iter().map(String::as_str).collect();
    ChainGeometry::<CHAIN_JOINTS>::from_urdf(
        cases.robot.description.urdf(),
        mesh_directory(cases),
        &ChainSpec {
            base_link: None,
            tip_link: &arm.grasp_link,
            joints: JointSelection::Named(&joints),
        },
    )
    .unwrap_or_else(|e| panic!("{} {}: {e}", cases.name, arm.name))
}

fn positions(positions: &[f64]) -> [f64; CHAIN_JOINTS] {
    positions
        .try_into()
        .expect("the harness pairs one position per joint")
}
