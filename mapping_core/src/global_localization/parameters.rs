// Copyright 2026 Peppy Inc
//
// This file is part of mapping_core.
//
// mapping_core is free software: you can redistribute it and/or modify it under the terms of
// the GNU General Public License as published by the Free Software Foundation, either version
// 3 of the License, or (at your option) any later version.
//
// mapping_core is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
// without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
// See the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with
// mapping_core, in COPYING. If not, see <https://www.gnu.org/licenses/>.

//! AMCL's parameters that global localization reads, by the names of Nav2 1.5.2's AMCL
//! node (src/amcl_node.cpp `initParameters`), for its likelihood field model and its
//! motion models.

use super::likelihood_field::LikelihoodField;
use super::motion_model::{MotionModel, RobotModelType};
use super::particle_filter::FilterParameters;
use thiserror::Error;

/// AMCL's parameters, by the names of its node. Each is required.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmclParameters {
    /// The variance coefficients of the motion model's noise, each 0 or more: of a turn,
    /// from the turn (`alpha1`) and from the move (`alpha2`); of a move, from the move
    /// (`alpha3`) and from the turns (`alpha4`); of a sideways move of the omnidirectional
    /// model, from the turn (`alpha4`) and from the move (`alpha5`).
    pub alpha1: f64,
    pub alpha2: f64,
    pub alpha3: f64,
    pub alpha4: f64,
    pub alpha5: f64,
    /// How far (m) from an occupied cell the likelihood field reaches, above 0.
    pub laser_likelihood_max_dist: f64,
    /// The range limits (m) within which AMCL reads a scan: each above 0 tightens the
    /// scan's own.
    pub laser_max_range: f64,
    pub laser_min_range: f64,
    /// How many beams of a scan weigh a particle, from 2.
    pub max_beams: u32,
    /// The particles that global localization spreads, and the most that resampling
    /// keeps, from 2.
    pub max_particles: u32,
    /// The fewest particles that resampling keeps, at most `max_particles`.
    pub min_particles: u32,
    /// KLD sampling's bound on the error of the particles' distribution, above 0, and its
    /// normal quantile.
    pub pf_err: f64,
    pub pf_z: f64,
    /// How many filter updates go between two resamplings, from 1.
    pub resample_interval: u32,
    /// The motion model that moves the particles.
    pub robot_model_type: RobotModelType,
    /// The standard deviation (m) of a beam's end about the nearest occupied cell, above 0.
    pub sigma_hit: f64,
    /// How far the odometry turns (rad) or moves (m), 0 or more, before the filter updates.
    pub update_min_a: f64,
    pub update_min_d: f64,
    /// The weight of a hit in a beam's likelihood, above 0.
    pub z_hit: f64,
    /// The weight of a random reading, 0 or more.
    pub z_rand: f64,
}

/// Why parameters make no global localization.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum AmclParameterError {
    #[error("{name} is {value}, and every parameter of AMCL is finite")]
    NotFinite { name: &'static str, value: f64 },
    #[error("{name} is {value}, and it must be above 0")]
    NotPositive { name: &'static str, value: f64 },
    #[error("{name} is {value}, and it must be 0 or more")]
    Negative { name: &'static str, value: f64 },
    #[error("max_beams is {0}, and the likelihood field weighs a particle by 2 beams or more")]
    TooFewBeams(u32),
    #[error("max_particles is {0}, and global localization needs at least 2 particles to compare")]
    TooFewParticles(u32),
    #[error(
        "min_particles is {min}, above max_particles {max}: give a min_particles of \
         max_particles or fewer"
    )]
    MinAboveMax { min: u32, max: u32 },
    #[error("resample_interval is 0, and it must be 1 or more")]
    NoResampleInterval,
}

/// AMCL's parameters as the parts of AMCL take them, each checked as AMCL takes it, which
/// [`AmclSettings::parse`] alone gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmclSettings {
    pub(crate) filter: FilterParameters,
    pub(crate) motion: MotionModel,
    pub(crate) laser: LikelihoodField,
    pub(crate) laser_likelihood_max_dist: f64,
    pub(crate) update_min_a: f64,
    pub(crate) update_min_d: f64,
    pub(crate) resample_interval: u32,
}

impl AmclSettings {
    /// `parameters` as AMCL's parts take them, refused naming the first parameter AMCL does
    /// not take.
    pub fn parse(parameters: AmclParameters) -> Result<Self, AmclParameterError> {
        let z_hit_denom = 2.0 * parameters.sigma_hit * parameters.sigma_hit;
        // A weighted return exceeds the lower range limit and is a positive f32.
        // AMCL floors its stride, so it selects fewer than twice max_beams rays.
        let shortest = (parameters.laser_min_range as f32).max(f32::from_bits(1));
        let peak = parameters.z_hit + parameters.z_rand * (1.0 / f64::from(shortest));
        let max_gain = peak.powi(3) * (2.0 * f64::from(parameters.max_beams));
        let reals = [
            ("alpha1", parameters.alpha1),
            ("alpha2", parameters.alpha2),
            ("alpha3", parameters.alpha3),
            ("alpha4", parameters.alpha4),
            ("alpha5", parameters.alpha5),
            (
                "laser_likelihood_max_dist",
                parameters.laser_likelihood_max_dist,
            ),
            ("laser_max_range", parameters.laser_max_range),
            ("laser_min_range", parameters.laser_min_range),
            ("pf_err", parameters.pf_err),
            ("pf_z", parameters.pf_z),
            ("sigma_hit", parameters.sigma_hit),
            ("2 * sigma_hit squared", z_hit_denom),
            ("update_min_a", parameters.update_min_a),
            ("update_min_d", parameters.update_min_d),
            ("z_hit", parameters.z_hit),
            ("z_rand", parameters.z_rand),
            ("maximum laser weight from z_hit and z_rand", max_gain),
        ];
        if let Some((name, value)) = reals.into_iter().find(|(_, value)| !value.is_finite()) {
            return Err(AmclParameterError::NotFinite { name, value });
        }
        let positive = [
            (
                "laser_likelihood_max_dist",
                parameters.laser_likelihood_max_dist,
            ),
            ("pf_err", parameters.pf_err),
            ("sigma_hit", parameters.sigma_hit),
            ("z_hit", parameters.z_hit),
            ("2 * sigma_hit squared", z_hit_denom),
        ];
        if let Some((name, value)) = positive.into_iter().find(|(_, value)| *value <= 0.0) {
            return Err(AmclParameterError::NotPositive { name, value });
        }
        let at_least_zero = [
            ("alpha1", parameters.alpha1),
            ("alpha2", parameters.alpha2),
            ("alpha3", parameters.alpha3),
            ("alpha4", parameters.alpha4),
            ("alpha5", parameters.alpha5),
            ("update_min_a", parameters.update_min_a),
            ("update_min_d", parameters.update_min_d),
            ("z_rand", parameters.z_rand),
        ];
        if let Some((name, value)) = at_least_zero.into_iter().find(|(_, value)| *value < 0.0) {
            return Err(AmclParameterError::Negative { name, value });
        }
        if parameters.max_beams < 2 {
            return Err(AmclParameterError::TooFewBeams(parameters.max_beams));
        }
        if parameters.max_particles < 2 {
            return Err(AmclParameterError::TooFewParticles(
                parameters.max_particles,
            ));
        }
        if parameters.min_particles > parameters.max_particles {
            return Err(AmclParameterError::MinAboveMax {
                min: parameters.min_particles,
                max: parameters.max_particles,
            });
        }
        if parameters.resample_interval == 0 {
            return Err(AmclParameterError::NoResampleInterval);
        }
        Ok(Self {
            filter: FilterParameters {
                min_samples: parameters.min_particles as usize,
                max_samples: parameters.max_particles as usize,
                pop_err: parameters.pf_err,
                pop_z: parameters.pf_z,
            },
            motion: MotionModel {
                robot_model_type: parameters.robot_model_type,
                alphas: [
                    parameters.alpha1,
                    parameters.alpha2,
                    parameters.alpha3,
                    parameters.alpha4,
                    parameters.alpha5,
                ],
            },
            laser: LikelihoodField {
                z_hit: parameters.z_hit,
                z_rand: parameters.z_rand,
                z_hit_denom,
                max_beams: parameters.max_beams as usize,
                laser_min_range: parameters.laser_min_range,
                laser_max_range: parameters.laser_max_range,
            },
            laser_likelihood_max_dist: parameters.laser_likelihood_max_dist,
            update_min_a: parameters.update_min_a,
            update_min_d: parameters.update_min_d,
            resample_interval: parameters.resample_interval,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The parameters of Nav2's nav2_params.yaml, with recovery rates of 0.
    pub(crate) fn nav2_parameters() -> AmclParameters {
        AmclParameters {
            alpha1: 0.2,
            alpha2: 0.2,
            alpha3: 0.2,
            alpha4: 0.2,
            alpha5: 0.2,
            laser_likelihood_max_dist: 2.0,
            laser_max_range: 100.0,
            laser_min_range: -1.0,
            max_beams: 60,
            max_particles: 2000,
            min_particles: 500,
            pf_err: 0.05,
            pf_z: 0.99,
            resample_interval: 1,
            robot_model_type: RobotModelType::Differential,
            sigma_hit: 0.2,
            update_min_a: 0.2,
            update_min_d: 0.25,
            z_hit: 0.5,
            z_rand: 0.5,
        }
    }

    fn refusal(parameters: AmclParameters) -> Option<AmclParameterError> {
        AmclSettings::parse(parameters).err()
    }

    #[test]
    fn nav2s_parameters_are_accepted() {
        assert_eq!(refusal(nav2_parameters()), None);
    }

    #[test]
    fn finite_parameters_must_give_representable_laser_weights() {
        let defaults = nav2_parameters();
        for parameters in [
            AmclParameters {
                z_hit: 1e110,
                ..defaults
            },
            AmclParameters {
                z_rand: 1e110,
                ..defaults
            },
            AmclParameters {
                sigma_hit: 1e200,
                ..defaults
            },
            AmclParameters {
                sigma_hit: 1e-200,
                ..defaults
            },
        ] {
            assert!(refusal(parameters).is_some(), "{parameters:?}");
        }
    }

    #[test]
    fn a_parameter_that_is_not_finite_is_refused_by_name() {
        let value = f64::INFINITY;
        let parameters = AmclParameters {
            alpha3: value,
            ..nav2_parameters()
        };
        assert_eq!(
            refusal(parameters),
            Some(AmclParameterError::NotFinite {
                name: "alpha3",
                value
            })
        );
        let parameters = AmclParameters {
            z_rand: f64::NAN,
            ..nav2_parameters()
        };
        assert!(matches!(
            refusal(parameters),
            Some(AmclParameterError::NotFinite { name: "z_rand", value }) if value.is_nan()
        ));
    }

    #[test]
    fn a_parameter_that_must_lie_above_0_is_refused_at_0() {
        let parameters = AmclParameters {
            sigma_hit: 0.0,
            ..nav2_parameters()
        };
        assert_eq!(
            refusal(parameters),
            Some(AmclParameterError::NotPositive {
                name: "sigma_hit",
                value: 0.0
            })
        );
    }

    #[test]
    fn a_parameter_that_must_be_0_or_more_is_refused_below_0_and_accepted_at_0() {
        let parameters = AmclParameters {
            update_min_d: -0.1,
            ..nav2_parameters()
        };
        assert_eq!(
            refusal(parameters),
            Some(AmclParameterError::Negative {
                name: "update_min_d",
                value: -0.1
            })
        );
        let parameters = AmclParameters {
            update_min_d: 0.0,
            ..nav2_parameters()
        };
        assert_eq!(refusal(parameters), None);
    }

    #[test]
    fn fewer_than_2_beams_are_refused() {
        let parameters = AmclParameters {
            max_beams: 1,
            ..nav2_parameters()
        };
        assert_eq!(
            refusal(parameters),
            Some(AmclParameterError::TooFewBeams(1))
        );
    }

    #[test]
    fn global_localization_needs_two_particles_to_compare() {
        for max_particles in [0, 1] {
            let parameters = AmclParameters {
                max_particles,
                min_particles: 0,
                ..nav2_parameters()
            };
            assert_eq!(
                refusal(parameters),
                Some(AmclParameterError::TooFewParticles(max_particles))
            );
        }
        assert_eq!(
            refusal(AmclParameters {
                max_particles: 2,
                min_particles: 1,
                ..nav2_parameters()
            }),
            None
        );
    }

    #[test]
    fn the_hit_weight_must_be_positive_even_when_the_random_weight_is_zero() {
        for z_rand in [0.0, 1.0] {
            let parameters = AmclParameters {
                z_hit: 0.0,
                z_rand,
                ..nav2_parameters()
            };
            assert_eq!(
                refusal(parameters),
                Some(AmclParameterError::NotPositive {
                    name: "z_hit",
                    value: 0.0
                })
            );
        }
        assert_eq!(
            refusal(AmclParameters {
                z_hit: 1.0,
                z_rand: 0.0,
                ..nav2_parameters()
            }),
            None
        );
    }

    #[test]
    fn a_min_particles_above_max_particles_is_refused_and_one_equal_to_it_accepted() {
        let parameters = AmclParameters {
            min_particles: 2001,
            ..nav2_parameters()
        };
        assert_eq!(
            refusal(parameters),
            Some(AmclParameterError::MinAboveMax {
                min: 2001,
                max: 2000
            })
        );
        let parameters = AmclParameters {
            min_particles: 2000,
            ..nav2_parameters()
        };
        assert_eq!(refusal(parameters), None);
    }

    #[test]
    fn a_resample_interval_of_0_is_refused() {
        let parameters = AmclParameters {
            resample_interval: 0,
            ..nav2_parameters()
        };
        assert_eq!(
            refusal(parameters),
            Some(AmclParameterError::NoResampleInterval)
        );
    }
}
