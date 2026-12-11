//! How far an operator's drive controls are pushed: the deflection of each
//! axis of a base's motion as a fraction of full deflection, which a
//! drive_targets target carries and a leader scales to the base's limits.

use thiserror::Error;

/// The controls' deflection, each axis a fraction of full deflection from -1
/// to 1: `x` forward (+) and back, `y` leftward (+) and rightward, `turn`
/// counterclockwise (+) and clockwise, seen from above. A control rests
/// exactly where its axis is 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deflection {
    x: f64,
    y: f64,
    turn: f64,
}

/// An axis of a deflection that is not finite or lies outside -1 to 1.
#[derive(Clone, Copy, Debug, PartialEq, Error)]
#[error(
    "a deflection {axis} of {value} lies outside -1 to 1: give each of x, y and turn as a \
     fraction of full deflection from -1 to 1"
)]
pub struct DeflectionOutOfRange {
    pub axis: &'static str,
    pub value: f64,
}

impl Deflection {
    /// Every control at rest.
    pub const REST: Self = Self {
        x: 0.0,
        y: 0.0,
        turn: 0.0,
    };

    /// The deflection of `x`, `y` and `turn`, each finite and from -1 to 1;
    /// the first axis that is not is refused.
    pub fn parse(x: f64, y: f64, turn: f64) -> Result<Self, DeflectionOutOfRange> {
        for (axis, value) in [("x", x), ("y", y), ("turn", turn)] {
            if !(-1.0..=1.0).contains(&value) {
                return Err(DeflectionOutOfRange { axis, value });
            }
        }
        Ok(Self { x, y, turn })
    }

    pub fn x(self) -> f64 {
        self.x
    }

    pub fn y(self) -> f64 {
        self.y
    }

    pub fn turn(self) -> f64 {
        self.turn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deflection_holds_each_axis_from_minus_one_to_one() {
        let full = Deflection::parse(1.0, -1.0, 0.5).unwrap();
        assert_eq!([full.x(), full.y(), full.turn()], [1.0, -1.0, 0.5]);
        assert_ne!(full, Deflection::REST);
        assert_eq!(Deflection::parse(0.0, -0.0, 0.0).unwrap(), Deflection::REST);
        assert_eq!(
            Deflection::parse(0.0, 1.5, 0.0).unwrap_err().to_string(),
            "a deflection y of 1.5 lies outside -1 to 1: give each of x, y and turn as a \
             fraction of full deflection from -1 to 1"
        );
        for bad in [f64::NAN, f64::INFINITY, -1.0 - f64::EPSILON] {
            assert_eq!(
                Deflection::parse(0.0, 0.0, bad).unwrap_err().axis,
                "turn",
                "{bad}"
            );
        }
    }
}
