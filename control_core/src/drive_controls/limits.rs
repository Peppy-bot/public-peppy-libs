//! The limits of a base's motion that the controls scale to: the velocity range of each axis,
//! as drive_link's drive_states gives it, and the velocity a deflection of the controls asks
//! for within them. The other limits a drive_states gives are its follower's to keep.

use thiserror::Error;

use super::Deflection;
use crate::twist::PlanarTwist;

/// The velocity ranges of a drive_states, by the names drive_link gives them: of its
/// `linear_limits`, `min_velocity` and `max_velocity` along x and along y (m/s); of its
/// `angular_limits`, `min_rate` and `max_rate` (rad/s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityRanges {
    pub min_velocity: [f64; 2],
    pub max_velocity: [f64; 2],
    pub min_rate: f64,
    pub max_rate: f64,
}

/// A velocity range of a drive_states that is not finite or does not hold 0, by the name of
/// its axis.
#[derive(Clone, Debug, PartialEq, Error)]
#[error(
    "{name} runs from {min} to {max}: give a finite range that holds 0, its minimum at most 0 \
     and its maximum at least 0"
)]
pub struct NotARange {
    pub name: &'static str,
    pub min: f64,
    pub max: f64,
}

/// The velocities one axis takes, from its most negative to its most positive: finite, the
/// range holding 0.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Range {
    min: f64,
    max: f64,
}

impl Range {
    /// The range from `min` to `max` that drive_states gives for the axis `name`.
    fn parse(name: &'static str, min: f64, max: f64) -> Result<Self, NotARange> {
        if min.is_finite() && max.is_finite() && min <= 0.0 && max >= 0.0 {
            return Ok(Self { min, max });
        }
        Err(NotARange { name, min, max })
    }

    /// `fraction` of the limit in its direction: of the most positive velocity for a fraction
    /// of 0 or above, of the most negative below.
    fn scaled(self, fraction: f64) -> f64 {
        if fraction >= 0.0 {
            fraction * self.max
        } else {
            -fraction * self.min
        }
    }
}

/// The velocity ranges of a base's three axes: x and y of its linear velocity and its turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaseLimits {
    x: Range,
    y: Range,
    turn: Range,
}

impl BaseLimits {
    /// The limits of `ranges`, refused naming the first axis whose range is not finite or
    /// does not hold 0: along x, along y, then the turn.
    pub fn parse(ranges: &VelocityRanges) -> Result<Self, NotARange> {
        Ok(Self {
            x: Range::parse(
                "linear_limits along x",
                ranges.min_velocity[0],
                ranges.max_velocity[0],
            )?,
            y: Range::parse(
                "linear_limits along y",
                ranges.min_velocity[1],
                ranges.max_velocity[1],
            )?,
            turn: Range::parse("angular_limits", ranges.min_rate, ranges.max_rate)?,
        })
    }

    /// Whether the base drives sideways: its range along y is not 0 to 0.
    pub fn has_sideways(&self) -> bool {
        self.y != Range { min: 0.0, max: 0.0 }
    }

    /// The velocity `deflection` asks for: on each axis that fraction of the limit in its
    /// direction, `max_velocity` or `min_velocity` along x and along y and `max_rate` or
    /// `min_rate` for the turn.
    pub fn setpoint(&self, deflection: Deflection) -> PlanarTwist {
        PlanarTwist::new(
            self.x.scaled(deflection.x()),
            self.y.scaled(deflection.y()),
            self.turn.scaled(deflection.turn()),
        )
        .expect("a fraction from -1 to 1 of a finite limit is finite")
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The ranges of a base along x, along y and of its turn, each `[min, max]`.
    pub(in crate::drive_controls) fn ranges(
        x: [f64; 2],
        y: [f64; 2],
        turn: [f64; 2],
    ) -> VelocityRanges {
        VelocityRanges {
            min_velocity: [x[0], y[0]],
            max_velocity: [x[1], y[1]],
            min_rate: turn[0],
            max_rate: turn[1],
        }
    }

    /// A differential base: forward faster than back, no sideways, and a turn faster one way
    /// than the other.
    pub(in crate::drive_controls) fn differential() -> BaseLimits {
        BaseLimits::parse(&ranges([-0.2, 0.5], [0.0, 0.0], [-0.8, 1.0])).unwrap()
    }

    /// A base that drives sideways too, faster leftward than rightward.
    fn holonomic() -> BaseLimits {
        BaseLimits::parse(&ranges([-0.2, 0.5], [-0.3, 0.4], [-0.8, 1.0])).unwrap()
    }

    fn deflected(x: f64, y: f64, turn: f64) -> Deflection {
        Deflection::parse(x, y, turn).unwrap()
    }

    #[test]
    fn a_full_deflection_gives_the_limit_in_its_direction() {
        let base = holonomic();
        assert_eq!(
            base.setpoint(deflected(1.0, 1.0, 1.0)).axes(),
            [0.5, 0.4, 1.0]
        );
        assert_eq!(
            base.setpoint(deflected(-1.0, -1.0, -1.0)).axes(),
            [-0.2, -0.3, -0.8]
        );
        assert_eq!(base.setpoint(Deflection::REST), PlanarTwist::ZERO);
    }

    #[test]
    fn a_partial_deflection_gives_that_fraction_of_its_directions_limit() {
        let base = holonomic();
        assert_eq!(
            base.setpoint(deflected(0.5, 0.0, 0.0)).axes(),
            [0.25, 0.0, 0.0]
        );
        assert_eq!(
            base.setpoint(deflected(-0.5, 0.0, 0.0)).axes(),
            [-0.1, 0.0, 0.0]
        );
        assert_eq!(
            base.setpoint(deflected(0.0, -0.25, 0.75)).axes(),
            [0.0, -0.075, 0.75]
        );
    }

    #[test]
    fn a_base_without_sideways_gives_no_y_whatever_the_deflection() {
        let base = differential();
        assert!(!base.has_sideways());
        assert!(holonomic().has_sideways());
        assert_eq!(base.setpoint(deflected(0.0, 1.0, 0.0)), PlanarTwist::ZERO);
        assert_eq!(
            base.setpoint(deflected(0.2, -1.0, 0.0)).axes(),
            [0.1, 0.0, 0.0]
        );
    }

    #[test]
    fn every_setpoint_lies_within_the_limits() {
        let base = holonomic();
        let fractions = [-1.0, -0.7, -0.05, 0.0, 0.3, 1.0];
        for x in fractions {
            for y in fractions {
                for turn in fractions {
                    let [vx, vy, wz] = base.setpoint(deflected(x, y, turn)).axes();
                    assert!((-0.2..=0.5).contains(&vx), "{x}: {vx}");
                    assert!((-0.3..=0.4).contains(&vy), "{y}: {vy}");
                    assert!((-0.8..=1.0).contains(&wz), "{turn}: {wz}");
                }
            }
        }
    }

    #[test]
    fn a_range_that_does_not_hold_zero_is_refused_naming_its_axis() {
        assert_eq!(
            BaseLimits::parse(&ranges([0.1, 0.5], [0.0, 0.0], [-1.0, 1.0]))
                .unwrap_err()
                .to_string(),
            "linear_limits along x runs from 0.1 to 0.5: give a finite range that holds 0, its \
             minimum at most 0 and its maximum at least 0"
        );
        let refused = BaseLimits::parse(&ranges([-0.2, 0.5], [0.0, -0.1], [-1.0, 1.0]))
            .unwrap_err()
            .to_string();
        assert!(
            refused.starts_with("linear_limits along y runs from 0 to -0.1"),
            "{refused}"
        );
        let refused = BaseLimits::parse(&ranges([-0.2, 0.5], [0.0, 0.0], [-1.0, f64::INFINITY]))
            .unwrap_err()
            .to_string();
        assert!(
            refused.starts_with("angular_limits runs from -1 to inf"),
            "{refused}"
        );
        let refused =
            BaseLimits::parse(&ranges([f64::NAN, 0.5], [0.0, 0.0], [-1.0, 1.0])).unwrap_err();
        assert_eq!(refused.name, "linear_limits along x");
    }
}
