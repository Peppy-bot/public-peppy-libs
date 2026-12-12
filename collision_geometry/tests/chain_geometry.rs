//! The collision pieces of a chain of any shape: which links the chain carries, where
//! they stand, and what each piece holds. The body fixed to the root around a chain:
//! which links it holds, where their meshes stand, and the pieces of its slices.

use chain_kinematics::{Chain, ChainSpec, JointSelection};
use collision_geometry::chain::{BodyGeometry, ChainGeometry, LinkGeometry};
use collision_geometry::clip::ClipRegion;
use collision_geometry::fit::{fit_pieces, verify_contains};
use collision_geometry::nalgebra::Point3;
use collision_geometry::urdf_collision::UrdfCollisions;
use hegel::TestCase;
use hegel::generators as gs;
use kinematics_properties::{
    ChainProperty, TIP, TOLERANCE, configs, joint_name, link_name, on_a_drawn_robot, placements,
};
use urdf_rs::{Axis, Joint, JointLimit, JointType, Link, LinkName, Robot, Vec3};

mod common;
use common::properties::{MESHES_DIR, MOUNT, SPUN, dressed};

/// The joints a dressed robot's chain drives: its drawn joints, from its mount to its
/// tip, past the continuous joints of the mount and of [`SPUN`], which the chain holds
/// at 0.
fn driven_joints<const N: usize>() -> Vec<String> {
    (1..=N).map(joint_name).collect()
}

/// The chain from the root to the tip, driven by `joints`.
fn spec<'a>(joints: &'a [&'a str]) -> ChainSpec<'a> {
    ChainSpec {
        base_link: None,
        tip_link: TIP,
        joints: JointSelection::Named(joints),
    }
}

/// The URDF of a drawn robot, dressed in collision elements.
fn dressed_urdf<const N: usize>(tc: &TestCase, robot: &Robot) -> String {
    urdf_rs::write_to_string(&tc.draw(dressed(robot.clone(), N))).expect("a drawn robot writes")
}

fn meshes_dir() -> &'static str {
    MESHES_DIR.to_str().expect("the mesh directory is UTF-8")
}

fn geometry_of<const N: usize>(urdf: &str) -> ChainGeometry<N> {
    let names = driven_joints::<N>();
    let joints: Vec<&str> = names.iter().map(String::as_str).collect();
    ChainGeometry::<N>::from_urdf(urdf, meshes_dir(), &spec(&joints)).expect("a dressed robot fits")
}

/// The chain carries the links its joints move, the tip fixed below the last one and the
/// spun link on the continuous joint of the path that the chain holds at 0 included, and
/// no other: not the mount at the root, nor the stand fixed to `link_0` below the
/// mount's continuous joint, nor the finger on a joint off the path that the chain does
/// not drive. Each link carries one piece per collision element. The tip stands where
/// the chain's own kinematics put it.
#[hegel::test]
fn the_chain_carries_the_links_its_joints_move(tc: TestCase) {
    struct CarriesMovedLinks;
    impl ChainProperty for CarriesMovedLinks {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let urdf = dressed_urdf::<N>(tc, robot);
            let geometry = geometry_of::<N>(&urdf);
            let mut carried: Vec<&str> = geometry.links().iter().map(LinkGeometry::name).collect();
            carried.sort_unstable();
            let mut moved: Vec<String> = (1..=N)
                .map(link_name)
                .chain([TIP.to_owned(), SPUN.to_owned()])
                .collect();
            moved.sort_unstable();
            assert_eq!(carried, moved);

            let collisions = UrdfCollisions::from_urdf(&urdf).expect("the written URDF reads");
            for link in geometry.links() {
                assert_eq!(
                    link.pieces().len(),
                    collisions.collisions_of(link.name()).len(),
                    "{}: one piece per collision element",
                    link.name()
                );
            }

            let q = tc.draw(configs(geometry.chain().limits()));
            let names = driven_joints::<N>();
            let joints: Vec<&str> = names.iter().map(String::as_str).collect();
            let chain = Chain::<N>::from_urdf(
                &urdf_rs::read_from_string(&urdf).expect("the written URDF reads"),
                &spec(&joints),
            )
            .expect("a drawn robot is a valid chain");
            let tip = chain.root_ee_pose(&q);
            let placed = geometry.place(&q);
            let (_, tip_pose) = placed
                .links()
                .find(|(link, _)| link.name() == TIP)
                .expect("the chain carries its tip");
            assert!(
                (tip_pose.translation.vector - tip.translation.vector).norm() < TOLERANCE
                    && tip_pose.rotation.angle_to(&tip.rotation) < TOLERANCE,
                "the tip stands at {tip_pose}, the chain puts it at {tip}"
            );
        }
    }
    on_a_drawn_robot::<CarriesMovedLinks>(&tc);
}

/// Each piece holds the surface of its collision element: a mesh, or the polytope
/// about a box, a cylinder or a sphere.
#[hegel::test]
fn each_piece_holds_its_collision_surface(tc: TestCase) {
    struct PieceHoldsSurface;
    impl ChainProperty for PieceHoldsSurface {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let urdf = dressed_urdf::<N>(tc, robot);
            let geometry = geometry_of::<N>(&urdf);
            for link in geometry.links() {
                for piece in link.pieces() {
                    let surface = piece
                        .element()
                        .surface(meshes_dir())
                        .expect("the surface reads");
                    for point in &surface {
                        let escape = piece
                            .hull()
                            .planes()
                            .iter()
                            .map(|(normal, offset)| normal.dot(&point.coords) - offset)
                            .fold(f64::NEG_INFINITY, f64::max);
                        assert!(
                            escape <= TOLERANCE,
                            "a point of a collision surface of {} lies {escape} m outside its piece",
                            link.name()
                        );
                    }
                }
            }
        }
    }
    on_a_drawn_robot::<PieceHoldsSurface>(&tc);
}

/// The bounding sphere of each piece holds the piece wherever the chain stands.
#[hegel::test]
fn each_bounding_sphere_holds_its_piece(tc: TestCase) {
    struct SphereHoldsPiece;
    impl ChainProperty for SphereHoldsPiece {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let geometry = geometry_of::<N>(&dressed_urdf::<N>(tc, robot));
            let q = tc.draw(configs(geometry.chain().limits()));
            for (link, piece) in geometry.place(&q).pieces() {
                let (center, radius) = piece.bounding_sphere();
                for vertex in piece.vertices() {
                    let from_center = (vertex - center).norm();
                    assert!(
                        from_center <= radius + TOLERANCE,
                        "a vertex of {link} lies {from_center} m from the center of its sphere of radius {radius} m"
                    );
                }
            }
        }
    }
    on_a_drawn_robot::<SphereHoldsPiece>(&tc);
}

/// The root a body test hangs a dressed robot's mount from: it holds no collision element.
const HANGER: &str = "hanger";

/// The joint from [`HANGER`] to the mount.
const HANG: &str = "hang_joint";

/// `robot`, a dressed robot, with its mount hung from [`HANGER`] by [`HANG`], a joint of
/// kind `kind` at `origin` that turns about its z axis where it moves.
fn hung(robot: &Robot, kind: JointType, origin: urdf_rs::Pose) -> String {
    let hanger = Link {
        name: HANGER.to_owned(),
        inertial: Default::default(),
        visual: Vec::new(),
        collision: Vec::new(),
    };
    let hang = Joint {
        name: HANG.to_owned(),
        joint_type: kind,
        origin,
        parent: LinkName {
            link: HANGER.to_owned(),
        },
        child: LinkName {
            link: MOUNT.to_owned(),
        },
        axis: Axis {
            xyz: Vec3([0.0, 0.0, 1.0]),
        },
        limit: JointLimit {
            lower: -1.0,
            upper: 1.0,
            effort: 1.0,
            velocity: 1.0,
            ..JointLimit::default()
        },
        calibration: None,
        dynamics: None,
        mimic: None,
        safety_controller: None,
    };
    let robot = Robot {
        links: robot.links.iter().cloned().chain([hanger]).collect(),
        joints: robot.joints.iter().cloned().chain([hang]).collect(),
        ..robot.clone()
    };
    urdf_rs::write_to_string(&robot).expect("a hung robot writes")
}

/// The body of a dressed robot hung by a fixed joint at a drawn placement holds the mount
/// alone: not the empty hanger at the root, nor the stand fixed to `link_0` below the
/// mount's continuous joint, nor any link a joint moves. The mesh of each element of the
/// mount stands where the chain that a revolute joint at that placement carries the mount
/// on places it at 0.
#[hegel::test]
fn the_body_stands_where_a_chain_carrying_its_link_stands_at_0(tc: TestCase) {
    struct StandsAsAChain;
    impl ChainProperty for StandsAsAChain {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let dressed = tc.draw(dressed(robot.clone(), N));
            let origin = tc.draw(placements());
            let body = BodyGeometry::from_urdf(
                &hung(&dressed, JointType::Fixed, origin.clone()),
                meshes_dir(),
            )
            .expect("a dressed body fits");
            assert_eq!(body.link_names().collect::<Vec<_>>(), [MOUNT]);
            let carrier = ChainGeometry::<1>::from_urdf(
                &hung(&dressed, JointType::Revolute, origin),
                meshes_dir(),
                &ChainSpec {
                    base_link: None,
                    tip_link: MOUNT,
                    joints: JointSelection::Named(&[HANG]),
                },
            )
            .expect("a dressed mount on a joint fits");
            let placed = carrier.place(&[0.0]);
            let [(link, _)] = <[_; 1]>::try_from(placed.links().collect::<Vec<_>>())
                .expect("the chain carries the mount alone");
            assert_eq!(link.name(), MOUNT);
            let held: Vec<_> = body.filter_meshes().collect();
            let carried: Vec<_> = placed.filter_meshes().collect();
            assert_eq!(
                held.len(),
                carried.len(),
                "one mesh per element of the mount"
            );
            for ((mesh, frame), (carried_mesh, pose)) in held.into_iter().zip(carried) {
                assert_eq!(mesh, carried_mesh);
                assert!(
                    (frame.to_homogeneous() - pose.to_homogeneous()).norm() < TOLERANCE,
                    "the body stands a mesh of the mount at {frame}, the chain at {pose}"
                );
            }
        }
    }
    on_a_drawn_robot::<StandsAsAChain>(&tc);
}

/// The overlap of the two clip regions that a test cuts a body's mesh into, as the
/// regions' rules ask of adjoining regions.
const OVERLAP_M: f64 = 0.005;

/// The surfaces of the mount of a dressed robot, hung by a fixed joint at a drawn
/// placement, cut into the slices of two clip regions in the frame of the root, split
/// across a drawn axis in the middle half of the surfaces and overlapping by
/// [`OVERLAP_M`]: the pieces fitted to the two slices together hold every vertex and
/// every face of the surfaces, as a URDF that names the slices as elements holds its
/// mesh.
#[hegel::test]
fn the_pieces_of_two_overlapping_slices_hold_the_surfaces(tc: TestCase) {
    struct Sliced;
    impl ChainProperty for Sliced {
        fn check<const N: usize>(tc: &TestCase, robot: &Robot) {
            let dressed = tc.draw(dressed(robot.clone(), N));
            let urdf = hung(&dressed, JointType::Fixed, tc.draw(placements()));
            let soup = UrdfCollisions::from_urdf(&urdf)
                .expect("a hung robot's collisions read")
                .fixed_surfaces_in_root(MOUNT, meshes_dir())
                .expect("the mount is fixed to the root")
                .concat();
            let axis = tc.draw(gs::integers::<usize>().min_value(0).max_value(2));
            let (low, high) = soup
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| {
                    (low.min(p[axis]), high.max(p[axis]))
                });
            let split = low + (high - low) * tc.draw(gs::floats().min_value(0.25).max_value(0.75));
            let (mut below, mut above) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            below[axis] = split + OVERLAP_M / 2.0;
            above[axis] = split - OVERLAP_M / 2.0;
            let slices: Vec<Vec<Point3<f64>>> =
                [([f64::NEG_INFINITY; 3], below), (above, [f64::INFINITY; 3])]
                    .into_iter()
                    .map(|(min, max)| {
                        ClipRegion::new(Point3::from(min), Point3::from(max))
                            .expect("a region of the surfaces")
                            .slice(&soup)
                    })
                    .collect();
            let pieces = fit_pieces(MOUNT, &slices).expect("each slice of the mount fits");
            verify_contains(MOUNT, &pieces, &soup)
                .expect("the pieces of the two slices hold the surfaces");
        }
    }
    on_a_drawn_robot::<Sliced>(&tc);
}
