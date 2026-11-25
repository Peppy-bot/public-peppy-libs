//! What carries a link down from the URDF root, and where a chain's base stands.
//!
//! A [`Mount`] is every joint on the path from the root to a link. Its movable joints,
//! such as a lift under an arm's base, place the link, and the link's pose in the root
//! frame is a pure function of their positions. A [`BaseFrame`] is a chain's base
//! placed so: its pose in the root frame at one position of the mount, and the
//! transform between the two frames.

use nalgebra::Isometry3;

use crate::MountError;
use crate::tree::{Joint, Tree};

/// The joints that carry a link down from the URDF root: every joint on the path from
/// the root to the link, in path order. Its movable joints are the mount's joints; a
/// link that fixed joints alone join to the root has a mount of no movable joint and
/// one pose.
#[derive(Debug, Clone)]
pub struct Mount {
    /// Every joint from the root down to the link, in path order.
    path: Vec<Joint>,
}

impl Mount {
    /// The mount of the link `link` (an index of `tree`): the joints from the root of
    /// `tree` down to it.
    pub fn of(tree: &Tree, link: usize) -> Self {
        Self {
            path: tree
                .path_to(link)
                .into_iter()
                .map(|joint| tree.joint(joint).clone())
                .collect(),
        }
    }

    /// The mount's movable joints, each with its placement, in path order: the order
    /// [`pose_at`](Self::pose_at) takes their positions in.
    pub fn joints(&self) -> impl Iterator<Item = &Joint> {
        self.path
            .iter()
            .filter(|joint| joint.placement.kind.is_movable())
    }

    /// The link's pose in the root frame with the mount's movable joints at
    /// `positions`, one for each in path order. Any other count of positions is
    /// refused, naming the joints.
    pub fn pose_at(&self, positions: &[f64]) -> Result<Isometry3<f64>, MountError> {
        if positions.len() != self.joints().count() {
            return Err(MountError {
                joints: self.joints().map(|joint| joint.name.clone()).collect(),
                found: positions.len(),
            });
        }
        Ok(self.pose_with(|rank| positions[rank]))
    }

    /// The link's pose in the root frame with the mount's movable joint of rank `k`,
    /// counted from 0 in path order, at `position(k)`: [`pose_at`](Self::pose_at) for a
    /// caller that holds the positions in an order of its own.
    pub fn pose_with(&self, position: impl Fn(usize) -> f64) -> Isometry3<f64> {
        let (pose, _) =
            self.path
                .iter()
                .fold((Isometry3::identity(), 0), |(above, rank), joint| {
                    if joint.placement.kind.is_movable() {
                        (above * joint.pose_at(position(rank)), rank + 1)
                    } else {
                        (above * joint.pose_at(0.0), rank)
                    }
                });
        pose
    }
}

/// Where a chain's base stands in the root frame, as its [`Mount`] holds it at one
/// position: the base's pose there and the `root -> base` transform. A `Copy` value, so
/// a control tick takes one from the measured mount and hands it to every root-frame
/// read of that tick.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaseFrame {
    /// The base's pose in the root frame, where posing a chain starts.
    base_in_root: Isometry3<f64>,
    /// The inverse of `base_in_root`.
    base_from_root: Isometry3<f64>,
}

impl BaseFrame {
    /// The frame of a base whose pose in the root frame is `base_in_root`, as
    /// [`Mount::pose_at`] gives it.
    pub fn new(base_in_root: Isometry3<f64>) -> Self {
        Self {
            base_in_root,
            base_from_root: base_in_root.inverse(),
        }
    }

    /// The base's pose in the root frame.
    pub fn base_in_root(&self) -> Isometry3<f64> {
        self.base_in_root
    }

    /// The `root -> base` transform.
    pub fn base_from_root(&self) -> Isometry3<f64> {
        self.base_from_root
    }

    /// Convert a root-frame pose into the base frame.
    pub fn base_pose(&self, in_root: &Isometry3<f64>) -> Isometry3<f64> {
        self.base_from_root * in_root
    }

    /// Convert a base-frame pose back into the root frame.
    pub fn root_pose(&self, base: &Isometry3<f64>) -> Isometry3<f64> {
        self.base_from_root.inverse() * base
    }
}
