//! Fit the collision bodies of the self-collision model directly from the URDF and
//! its meshes, at construction time. There is no intermediate artifact: the
//! hulls can never go stale against the geometry.

use std::collections::{HashMap, HashSet};

use crate::nalgebra::Isometry3;
use chain_kinematics::{Joint, JointKind};
use collision_geometry::GeometryError;
use collision_geometry::fit::fit_pieces;
use collision_geometry::gjk::Hull;
use collision_geometry::urdf_collision::UrdfCollisions;
use robot_description::{DifferentialBase, Finger, FingerSpan, Lift, NoDifferentialBase};

use crate::BuildError;

/// A body outside the arm chains, in the root frame at lift position zero.
pub(crate) struct Support {
    pub name: String,
    pub hulls: Vec<Hull>,
    pub lifted: bool,
}

/// Convex-hull pieces for every collision body: supports, chain links (in link frame, with any *fixed* collision-bearing child
/// baked in), and the fingers, each fit as its own body in its finger-link frame
/// and placed live from its chain's opening. A body has one piece per collision
/// element of its links.
pub(crate) struct FittedBodies {
    pub supports: Vec<Support>,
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

/// Fit all collision bodies. `chains` are the moving-link names per chain (from
/// FK). Every other collision body belongs to a support, a fixed child or a
/// finger whose closed and open positions come from the description.
pub(crate) fn fit_bodies(
    urdf: &UrdfCollisions,
    chains: &[Vec<String>],
    fingers: &[&Finger],
    lift: Option<&Lift>,
    base: Result<&DifferentialBase, &NoDifferentialBase>,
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
        // end-effector) falls through to the fixed-body pass below, which errors if
        // it is not actually fixed to the root, so such a URDF fails construction. A mimic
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

    let mut supports = Vec::new();
    for name in urdf.collision_link_names() {
        if chain_set.contains(name.as_str()) || attached.contains(&name) {
            continue;
        }
        let mut pose = Isometry3::identity();
        let mut lifted = false;
        let mut link = name.as_str();
        while let Some((joint, parent)) = urdf.parent_of(link) {
            // A validated wheel is a cylinder centered on its axle at every turn.
            if lift.is_some_and(|lift| joint.name == lift.joint) {
                lifted = true;
            } else if joint.placement.kind.is_movable()
                && !base.is_ok_and(|base| {
                    joint.name == base.left.joint || joint.name == base.right.joint
                })
            {
                if let (JointKind::Continuous { .. }, Err(reason)) = (joint.placement.kind, base) {
                    return Err(BuildError::Geometry(format!(
                        "collision link '{name}' on joint '{}': {reason}",
                        joint.name
                    )));
                }
                return Err(BuildError::Geometry(format!(
                    "collision link '{name}' is neither a chain link, an attached child, nor fixed to the root: unsupported joint '{}'",
                    joint.name
                )));
            }
            pose = joint.pose_at(0.0) * pose;
            link = parent;
        }
        let mut surfaces = urdf
            .link_surfaces(&name, meshes_dir)
            .map_err(GeometryError::from)?;
        for point in surfaces.iter_mut().flatten() {
            *point = pose * *point;
        }
        supports.push(Support {
            hulls: fit_pieces(&name, &surfaces)?,
            name,
            lifted,
        });
    }

    Ok(FittedBodies {
        supports,
        links,
        fingers: fitted_fingers,
    })
}
