//! The governor's only door to the collision model.
//!
//! The underlying model keys distance reads off an ambient finger and mount
//! placement (`set_gripper_openings` and `set_mount_positions`, then
//! `min_distance`), which makes "query at a stale placement" representable.
//! This wrapper removes that state from the governor's vocabulary: the raw
//! model is private, every query takes the whole governed configuration and
//! the positions of the mount that carries the arms (`&[]` where fixed joints
//! alone carry them, in [`SelfCollisionModel::mount_joints`]'s order), and the
//! placement happens inside the call that uses it, so each read is at the
//! placement its call names.
//!
//! The model takes `&mut self` (its query scratch is the library's), so its
//! queries run one at a time, and each answers for the configuration and mount
//! positions it is given, whatever queries ran before it.

use control_core::footprint::Footprint;
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::throttle::{LOG_WINDOW, Throttle};
use self_collision_model::{CollisionError, DistanceGradient, SelfCollisionModel};
use srs_model::ARM_DOF;
use tracing::warn;

use crate::robot::ARMS;

use super::{GOV_DOF, GovState, NearestPair, split};

pub(super) struct ConfiguredModel {
    inner: SelfCollisionModel<ARM_DOF, ARMS>,
    /// Throttles the failed-query log. A failed query stays fail-safe (`None`
    /// reads as a breach in the scan and as "no pair" in the readout), but a
    /// persistently failing model must be visible in the log, not
    /// indistinguishable from geometry.
    query_error_log: Throttle,
}

impl ConfiguredModel {
    pub fn new(inner: SelfCollisionModel<ARM_DOF, ARMS>) -> Self {
        Self {
            inner,
            query_error_log: Throttle::new(LOG_WINDOW),
        }
    }

    /// A model of its own with this one's bodies and pairs, whose failed
    /// queries are logged apart from this one's.
    pub fn duplicate(&self) -> Self {
        Self::new(self.inner.clone())
    }

    fn min_distance_at(
        &mut self,
        q: &[f64; GOV_DOF],
        mount: &[f64],
    ) -> Option<self_collision_model::Proximity<'_>> {
        let s = split(q);
        if let Err(e) = self.place(&s, mount) {
            if self.query_error_log.admit() {
                warn!("collision model query failed (treated as a breach): {e}");
            }
            return None;
        }
        match self.inner.min_distance(&s.arms.into_array()) {
            Ok(p) => Some(p),
            Err(e) => {
                if self.query_error_log.admit() {
                    warn!("collision model query failed (treated as a breach): {e}");
                }
                None
            }
        }
    }

    /// Place the fingers at the openings of `s` and the mount at `mount`.
    fn place(&mut self, s: &GovState, mount: &[f64]) -> Result<(), CollisionError> {
        self.inner.set_gripper_openings(&s.grippers.into_array());
        self.inner.set_mount_positions(mount)
    }

    /// Signed clearance at a governed configuration, the mount at `mount`.
    /// `None` on a query error so callers fail safe.
    pub fn distance(&mut self, q: &[f64; GOV_DOF], mount: &[f64]) -> Option<f64> {
        self.min_distance_at(q, mount).map(|p| p.distance)
    }

    /// The nearest checked pair at a governed configuration, the mount at
    /// `mount`, for the readout.
    pub fn proximity(&mut self, q: &[f64; GOV_DOF], mount: &[f64]) -> Option<NearestPair> {
        self.min_distance_at(q, mount).map(|p| NearestPair {
            distance: p.distance,
            link_a: p.link_a.to_string(),
            link_b: p.link_b.to_string(),
        })
    }

    /// `d(clearance)/d(dof)` at a governed configuration, the mount at
    /// `mount`, with the proximity it was taken at.
    pub fn gradient(
        &mut self,
        q: &[f64; GOV_DOF],
        mount: &[f64],
    ) -> Result<DistanceGradient<'_, ARM_DOF, ARMS>, CollisionError> {
        let s = split(q);
        self.place(&s, mount)?;
        self.inner.distance_gradient(&s.arms.into_array())
    }

    /// Whether every body that rides an arm, its gripper's fingers among
    /// them, stands within `footprint` on the floor at a governed
    /// configuration, the mount at `mount`: each hull piece by the floor
    /// projection of its placed vertices, rounded by its radius
    /// ([`Footprint::holds`]). `None` when the placement or a piece fails.
    pub(crate) fn limbs_within(
        &mut self,
        q: &[f64; GOV_DOF],
        mount: &[f64],
        footprint: &Footprint,
    ) -> Option<bool> {
        let s = split(q);
        self.place(&s, mount).ok()?;
        let joints = s.arms.into_array();
        (0..ARMS).try_fold(true, |all, chain| {
            let pieces = self.inner.pieces_of_chain_in_root(chain, &joints).ok()?;
            let within =
                pieces
                    .iter()
                    .flat_map(|(_, placed)| placed)
                    .try_fold(true, |all, piece| {
                        let radius = NonNegativeFinite::parse(piece.hull().inflation()).ok()?;
                        let floor: Vec<[f64; 2]> = piece.vertices().map(|v| [v.x, v.y]).collect();
                        Some(all && footprint.holds(&floor, radius))
                    })?;
            Some(all && within)
        })
    }

    /// The joints that carry the arms' bases, in the order a query takes
    /// their positions.
    pub fn mount_joints(&self) -> &[String] {
        self.inner.mount_joints()
    }

    /// Every pair of bodies the model checks, by link name.
    #[cfg(test)]
    pub(crate) fn checked_pairs(&self) -> Vec<(&str, &str)> {
        self.inner.checked_pairs()
    }

    /// Upper bound (m) on how much the clearance can change over `step`, the
    /// change of every governed DOF. Placement-free by the library's
    /// construction (precomputed levers), so it takes only the step.
    pub(super) fn step_bound(&self, step: &GovState) -> f64 {
        self.inner
            .clearance_step_bound(&step.arms.into_array(), &step.grippers.into_array())
    }
}
