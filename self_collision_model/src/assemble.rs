//! Fit the collision bodies of the self-collision model directly from the URDF and
//! its meshes, at construction time. There is no intermediate artifact: the
//! hulls can never go stale against the geometry.

use std::collections::{HashMap, HashSet};

use crate::nalgebra::{Isometry3, Point3};
use chain_kinematics::{Joint, JointKind, Mount, Tree};
use collision_geometry::GeometryError;
use collision_geometry::fit::{fit_fixed_link, fit_pieces};
use collision_geometry::gjk::Hull;
use collision_geometry::urdf_collision::UrdfCollisions;
use robot_description::{DifferentialBase, Finger, FingerSpan, NoDifferentialBase};

use crate::BuildError;

/// Convex-hull pieces for every collision body: bodies fixed to the root and the
/// wheels held at their joints' zero (in the root frame), bodies the mount joints carry
/// (in the frame of the child link of the nearest mount joint above them), chain links
/// (in link frame, with any *fixed* collision-bearing child baked in), and the fingers,
/// each fit as its own body in its finger-link frame and placed live from its chain's
/// opening. A body has one piece per collision element of its links.
pub(crate) struct FittedBodies {
    pub fixed: Vec<(String, Vec<Hull>)>,
    /// Each body a mount joint carries, with the index of that joint among the mount
    /// joints.
    pub mounted: Vec<(String, usize, Vec<Hull>)>,
    pub links: HashMap<String, Vec<Hull>>,
    pub fingers: Vec<FittedFinger>,
}

/// A finger: a collision-bearing link on a movable joint off a chain link, fit as its
/// own hull and placed at the live opening. `parent_link` is the chain link it hangs
/// off (its FK segment host); `joint` places its hull in that link's frame at a
/// given opening ([`Joint::pose_at`]). `span` holds the joint's positions where
/// the gripper's `closed` and `open` states put it.
pub(crate) struct FittedFinger {
    pub name: String,
    pub parent_link: String,
    pub hulls: Vec<Hull>,
    pub joint: Joint,
    pub span: FingerSpan,
}

/// Fit all collision bodies of the URDF `tree` holds. `chains` are the moving-link
/// names per chain (from FK) and `mount_joints` the joints that carry the chains'
/// bases; every other collision-bearing link must be an attached child of a chain
/// link, fixed to the root, carried by mount joints alone, or a wheel of `wheels`, and
/// any other is refused, naming it, so every body is modeled. A child on a movable
/// joint is a finger, which `fingers` must name with its closed and open positions.
pub(crate) fn fit_bodies(
    urdf: &UrdfCollisions,
    tree: &Tree,
    chains: &[Vec<String>],
    mount_joints: &[String],
    wheels: &Result<DifferentialBase, NoDifferentialBase>,
    fingers: &[&Finger],
    meshes_dir: &str,
) -> Result<FittedBodies, BuildError> {
    let chain_set: HashSet<&str> = chains.iter().flatten().map(String::as_str).collect();

    let mut links = HashMap::new();
    let mut fitted_fingers: Vec<FittedFinger> = Vec::new();
    let mut attached: HashSet<String> = HashSet::new();
    for name in chains.iter().flatten() {
        // A chain link's surfaces are its own plus those of any *fixed*
        // collision-bearing child (a fixed sensor or hand base rides rigidly with
        // the link). A *movable* collision-bearing child is a finger: its own body,
        // fit from its own surfaces and placed live at the current opening; the
        // link's pieces cover only the link and its fixed children. Only direct
        // children are handled; a deeper collision-bearing descendant (a multi-link
        // end-effector) falls through to the pass below, which refuses it, since an
        // arm's joint moves it, so such a URDF fails construction. A mimic
        // finger joint's own declared limits are its travel; the mimic
        // multiplier/offset are not resolved, sound while those limits cover the true
        // travel.
        let mut surfaces = urdf.link_surfaces(name, meshes_dir)?;
        for child in urdf.children_of(name) {
            if chain_set.contains(child.as_str()) || urdf.collisions_of(&child).is_empty() {
                continue;
            }
            let (joint, _) = urdf
                .parent_of(&child)
                .expect("children_of implies a parent joint");
            let joint = joint.clone();
            attached.insert(child.clone());
            if !joint.placement.kind.is_movable() {
                surfaces.extend(urdf.child_surfaces_in_parent(&child, 0.0, meshes_dir)?);
                continue;
            }
            // A movable finger placed live per opening. A continuous finger joint is
            // refused when the model builds its runtime placer; the URDF reader
            // refuses a planar or floating one.
            let finger = fingers
                .iter()
                .find(|finger| finger.link == child)
                .ok_or_else(|| BuildError::UnnamedFinger {
                    link: child.clone(),
                })?;
            let finger_surfaces = urdf.link_surfaces(&child, meshes_dir)?;
            let hulls = fit_pieces(&child, &finger_surfaces)?;
            fitted_fingers.push(FittedFinger {
                name: child,
                parent_link: name.clone(),
                hulls,
                joint,
                span: finger.span,
            });
        }
        links.insert(name.clone(), fit_pieces(name, &surfaces)?);
    }
    if let Some(finger) = fingers.iter().find(|finger| {
        !urdf.collisions_of(&finger.link).is_empty()
            && !fitted_fingers
                .iter()
                .any(|fitted| fitted.name == finger.link)
    }) {
        return Err(BuildError::NoSuchFinger {
            link: finger.link.to_string(),
        });
    }

    let mut fixed = Vec::new();
    let mut mounted = Vec::new();
    for name in urdf.collision_link_names() {
        if chain_set.contains(name.as_str()) || attached.contains(&name) {
            continue;
        }
        let link = tree
            .link_index(&name)
            .expect("a collision link is a link of the URDF");
        let mount = Mount::of(tree, link);
        let Some(nearest) = mount.joints().last() else {
            let hulls = fit_fixed_link(urdf, &name, meshes_dir)?;
            fixed.push((name, hulls));
            continue;
        };
        let on_mount_joint = mount_joints.iter().position(|joint| *joint == nearest.name);
        if let Some(joint) = on_mount_joint {
            let carrier = nearest.child;
            let in_carrier = if carrier == link {
                Isometry3::identity()
            } else {
                tree.fixed_path_to(carrier, &name).expect(
                    "fixed joints alone join a link to the child of the joint that moves \
                     nearest above it",
                )
            };
            let hulls = fit_placed(urdf, &name, &in_carrier, meshes_dir)?;
            mounted.push((name, joint, hulls));
            continue;
        }
        if !turns_a_wheel(wheels, nearest) {
            return Err(unplaced(&name, nearest, wheels));
        }
        // A wheel's collision cylinder stands about its joint's axis, so the wheel's
        // turn leaves its geometry where it stands at zero.
        let hulls = fit_placed(urdf, &name, &mount.pose_with(|_| 0.0), meshes_dir)?;
        fixed.push((name, hulls));
    }

    Ok(FittedBodies {
        fixed,
        mounted,
        links,
        fingers: fitted_fingers,
    })
}

/// The pieces of `link`, fit from its collision surfaces placed by `pose`, the meshes
/// read from `meshes_dir`.
fn fit_placed(
    urdf: &UrdfCollisions,
    link: &str,
    pose: &Isometry3<f64>,
    meshes_dir: &str,
) -> Result<Vec<Hull>, GeometryError> {
    let surfaces: Vec<Vec<Point3<f64>>> = urdf
        .link_surfaces(link, meshes_dir)?
        .into_iter()
        .map(|surface| surface.into_iter().map(|point| pose * point).collect())
        .collect();
    fit_pieces(link, &surfaces)
}

/// Whether `joint` turns a wheel of the differential base `wheels` gives.
fn turns_a_wheel(wheels: &Result<DifferentialBase, NoDifferentialBase>, joint: &Joint) -> bool {
    wheels.as_ref().is_ok_and(|base| {
        [&base.left, &base.right]
            .iter()
            .any(|wheel| wheel.joint == joint.name)
    })
}

/// The refusal of the collision link `link`, whose nearest joint above that moves,
/// `joint`, carries no chain's base and turns no wheel: on a continuous joint of a
/// description that gives no differential base, with the reason it gives none.
fn unplaced(
    link: &str,
    joint: &Joint,
    wheels: &Result<DifferentialBase, NoDifferentialBase>,
) -> BuildError {
    let moves = format!(
        "it moves on the joint '{}', which carries no arm's base and turns no wheel",
        joint.name
    );
    let why = match (joint.placement.kind, wheels) {
        (JointKind::Continuous { .. }, Err(no_base)) => {
            format!("{moves}; the description gives no wheels: {no_base}")
        }
        _ => moves,
    };
    BuildError::Geometry(format!(
        "collision link '{link}' is neither a chain link, an attached child, nor fixed to the root: {why}"
    ))
}
