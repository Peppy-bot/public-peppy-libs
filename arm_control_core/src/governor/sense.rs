//! The limiters and projection share one snapshot of clearances and gradients.
//! The floor scan probes the segment separately. Each probe places the fingers
//! from its own configuration at the tick's lift position.

use self_collision_model::CollisionError;
use tracing::error;

use super::limiters::Tripwire;
use super::{GOV_DOF, GovState, Governor, NearestPair, concat, governed_gradient};

/// Everything the collision stages read, sampled once at `prev`.
pub(super) struct Sensed {
    /// Signed surface clearance at `prev` (m; negative is penetration).
    pub d_prev: f64,
    /// `d(clearance)/d(dof)` at `prev`. `None` at a touch, where the witness
    /// points coincide and no separating direction exists: the barrier
    /// stands down there and the floor scan alone guards the step, so the
    /// operator can still drive out of the contact.
    pub grad: Option<[f64; GOV_DOF]>,
    /// The nearest checked pair at `prev`, for the log line and the readout.
    pub pair: NearestPair,
    /// `Some` only while the measured-state tripwire is latched.
    pub tripwire: Option<Tripwire>,
}

impl Governor {
    /// Sample the model at `prev` and, while the tripwire is armed, at the
    /// commanded configurations it needs. `None` when the clearance at `prev`
    /// cannot be obtained at all, which the caller turns into a hold.
    pub(super) fn sense(
        &mut self,
        prev: &GovState,
        cand: &GovState,
        measured: &GovState,
    ) -> Option<Sensed> {
        // The tripwire samples the measured state first; every later query in
        // this function re-places the fingers, so nothing may read the model
        // between these calls and their use.
        let tripwire = self.sense_tripwire(prev, cand, measured);

        match self.model.gradient(&concat(prev)) {
            Ok(g) => Some(Sensed {
                d_prev: g.proximity.distance,
                grad: Some(governed_gradient(&g)),
                pair: NearestPair {
                    distance: g.proximity.distance,
                    link_a: g.proximity.link_a.to_string(),
                    link_b: g.proximity.link_b.to_string(),
                },
                tripwire,
            }),
            Err(CollisionError::WitnessesCoincide { .. }) => {
                // A touch, where no direction is defined. There is no gradient to
                // steer on, but there is still a distance to hold, so report the
                // reading without one: freezing here would trap the operator in
                // the contact.
                let pair = self.proximity(prev)?;
                Some(Sensed {
                    d_prev: pair.distance,
                    grad: None,
                    pair,
                    tripwire,
                })
            }
            Err(e) => {
                // NonFinite / NoPairs cannot arise from a finite, governed prev
                // with pairs configured; treat as a fault and hold rather than
                // steer on it.
                error!("collision: distance_gradient: {e}; holding");
                None
            }
        }
    }
}
