//! The stick whose left and right turn a base and whose up and down step a lift, as a leader
//! registers it: one axis at a time.

use super::{Deflection, LiftDeflection, LiftStep};

/// How far a stick lies from its center while it rests, as a fraction of its travel: joy's
/// `deadzone` of 0.05, the default of ROS's joy_node. A page applies it before it reports,
/// so a deflection within it reports 0; control_core_py holds its Python copy.
pub const STICK_REST_BAND: f64 = 0.05;

/// An axis of the stick that turns the base and steps the lift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StickAxis {
    /// Left and right: the base's turn.
    Turn,
    /// Up and down: the lift's steps.
    Lift,
}

/// The one-axis rule of the stick that turns the base and steps the lift: the axis that leaves
/// the rest band first takes the stick until the stick is back within the rest band on both
/// axes, and the other axis counts as at rest meanwhile. When both leave the rest band in the
/// same reading, the axis of the larger deflection takes the stick, the turn on a tie. So a
/// diagonal push turns the base or steps the lift, never both.
///
/// The page applies the rest band before it reports, so an axis lies within the rest band
/// exactly where its deflection is 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OneAxisStick {
    holder: Option<StickAxis>,
}

impl OneAxisStick {
    /// The controls as the stick registers them at a reading of the page's controls, the turn
    /// of `deflection` and `lift` being the stick's two axes: `deflection` with its turn at
    /// rest while the lift holds the stick, and the step `lift` asks for while the lift holds
    /// it, none otherwise.
    pub fn register(
        &mut self,
        deflection: Deflection,
        lift: LiftDeflection,
    ) -> (Deflection, Option<LiftStep>) {
        self.holder = self.holder_at(deflection.turn(), lift.value());
        match self.holder {
            Some(StickAxis::Lift) => (deflection.without_turn(), LiftStep::of(lift)),
            Some(StickAxis::Turn) | None => (deflection, None),
        }
    }

    /// The axis that holds the stick since the last reading, none while the stick rests.
    pub fn holder(&self) -> Option<StickAxis> {
        self.holder
    }

    /// The axis that holds the stick at a reading of `turn` and `lift`.
    fn holder_at(&self, turn: f64, lift: f64) -> Option<StickAxis> {
        let turns = turn != 0.0;
        let lifts = lift != 0.0;
        if !turns && !lifts {
            return None;
        }
        if self.holder.is_some() {
            return self.holder;
        }
        if turns && turn.abs() >= lift.abs() {
            return Some(StickAxis::Turn);
        }
        Some(StickAxis::Lift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reading of the stick: the turn and the lift, each past the rest band.
    fn read(stick: &mut OneAxisStick, turn: f64, lift: f64) -> (f64, Option<LiftStep>) {
        let deflection = Deflection::parse(0.5, 0.0, turn).unwrap();
        let (registered, step) = stick.register(deflection, LiftDeflection::parse(lift).unwrap());
        assert_eq!(registered.x(), 0.5, "the stick leaves the other axes alone");
        (registered.turn(), step)
    }

    #[test]
    fn a_diagonal_push_turns_the_base_when_the_turn_leaves_the_rest_band_first() {
        let mut stick = OneAxisStick::default();
        assert_eq!(read(&mut stick, 0.2, 0.0), (0.2, None));
        assert_eq!(
            read(&mut stick, 0.6, 0.7),
            (0.6, None),
            "the lift counts as at rest"
        );
        assert_eq!(
            read(&mut stick, 0.0, 0.9),
            (0.0, None),
            "until both axes rest"
        );
        assert_eq!(stick.holder(), Some(StickAxis::Turn));
        assert_eq!(read(&mut stick, 0.0, 0.0), (0.0, None));
        assert_eq!(stick.holder(), None);
        assert_eq!(
            read(&mut stick, 0.0, 0.3),
            (0.0, Some(LiftStep::Up)),
            "then the lift"
        );
    }

    #[test]
    fn a_diagonal_push_steps_the_lift_when_the_lift_leaves_the_rest_band_first() {
        let mut stick = OneAxisStick::default();
        assert_eq!(read(&mut stick, 0.0, -0.1), (0.0, Some(LiftStep::Down)));
        assert_eq!(
            read(&mut stick, -0.9, -0.4),
            (0.0, Some(LiftStep::Down)),
            "the turn counts as at rest"
        );
        assert_eq!(
            read(&mut stick, -0.9, 0.0),
            (0.0, None),
            "until both axes rest"
        );
        assert_eq!(stick.holder(), Some(StickAxis::Lift));
        assert_eq!(read(&mut stick, 0.0, 0.0), (0.0, None));
        assert_eq!(read(&mut stick, -0.9, 0.0), (-0.9, None), "then the turn");
    }

    #[test]
    fn when_both_axes_leave_the_rest_band_in_one_reading_the_larger_takes_the_stick() {
        let mut stick = OneAxisStick::default();
        assert_eq!(read(&mut stick, 0.3, -0.5), (0.0, Some(LiftStep::Down)));
        read(&mut stick, 0.0, 0.0);
        assert_eq!(read(&mut stick, -0.5, 0.3), (-0.5, None));
        read(&mut stick, 0.0, 0.0);
        assert_eq!(
            read(&mut stick, 0.4, -0.4),
            (0.4, None),
            "the turn on a tie"
        );
    }
}
