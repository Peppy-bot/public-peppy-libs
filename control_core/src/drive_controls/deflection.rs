//! How far a page's controls are pushed, as the page reports it, and how long a report stands.
//! A page reports the controls that drive a base ([`Deflection`]) and the control that steps a
//! lift ([`LiftDeflection`]) together.

use thiserror::Error;

use crate::stream_window::StreamWindow;

/// How long a page may send no report of its controls before every control counts as resting
/// (ns): five of the reports a page sends at least every 0.05 s while a control is out of
/// rest.
pub const PAGE_SILENCE: StreamWindow<i64> = StreamWindow::new(250_000_000);

/// A page's controls, each axis a fraction of full deflection from -1 to 1: `x` forward (+)
/// and back, `y` leftward (+) and rightward, `turn` counterclockwise (+) and clockwise, seen
/// from above. The page applies each stick's rest band before it reports, so a control rests
/// exactly where its axis is 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Deflection {
    x: f64,
    y: f64,
    turn: f64,
}

/// How far a page's control of the lift is pushed, a fraction of full deflection from -1 to
/// 1: up (+) and down, past the stick's rest band. A key that steps the lift reports a full
/// deflection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftDeflection(f64);

/// An axis of a reported deflection that lies outside -1 to 1, or is not a number.
#[derive(Clone, Debug, PartialEq, Error)]
#[error(
    "a deflection {axis} of {value} lies outside -1 to 1: report each axis as a fraction of \
     full deflection from -1 to 1"
)]
pub struct NotADeflection {
    pub axis: &'static str,
    pub value: f64,
}

/// `value`, the deflection of `axis`, while it is finite and from -1 to 1.
fn within_full_deflection(axis: &'static str, value: f64) -> Result<f64, NotADeflection> {
    if (-1.0..=1.0).contains(&value) {
        return Ok(value);
    }
    Err(NotADeflection { axis, value })
}

/// The newest report of a page's controls as the leader keeps it: the deflection of the
/// controls that drive the base and of the control that steps the lift, the leader's count of
/// changes of its driven pair that the page acts on, and when the report arrived on the
/// leader's timeline (ns).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PageReport {
    deflection: Deflection,
    lift: LiftDeflection,
    change: u64,
    arrived_ns: i64,
}

impl PageReport {
    /// A report of the controls that drive the base, its control of the lift at rest.
    pub fn new(deflection: Deflection, change: u64, arrived_ns: i64) -> Self {
        Self {
            deflection,
            lift: LiftDeflection::REST,
            change,
            arrived_ns,
        }
    }

    /// The report with its control of the lift pushed `lift`.
    pub fn with_lift(self, lift: LiftDeflection) -> Self {
        Self { lift, ..self }
    }

    /// The controls that drive the base, as the report gives them at `now_ns` to a leader
    /// whose count is `change`: its deflection while it stands ([`Self::stands_at`]), every
    /// control at rest otherwise.
    pub fn controls_at(&self, now_ns: i64, change: u64) -> Deflection {
        if self.stands_at(now_ns, change) {
            return self.deflection;
        }
        Deflection::REST
    }

    /// The control of the lift, as the report gives it at `now_ns` to a leader whose count is
    /// `change`: its deflection while it stands ([`Self::stands_at`]), at rest otherwise.
    pub fn lift_at(&self, now_ns: i64, change: u64) -> LiftDeflection {
        if self.stands_at(now_ns, change) {
            return self.lift;
        }
        LiftDeflection::REST
    }

    /// Whether the report stands at `now_ns` for a leader whose count is `change`: it acts on
    /// that count and arrived within 0.25 s.
    fn stands_at(&self, now_ns: i64, change: u64) -> bool {
        self.change == change && PAGE_SILENCE.streams(Some(self.arrived_ns), now_ns)
    }
}

impl Deflection {
    /// Every control at rest.
    pub const REST: Self = Self {
        x: 0.0,
        y: 0.0,
        turn: 0.0,
    };

    /// The deflection the page reports, each axis finite and from -1 to 1.
    pub fn parse(x: f64, y: f64, turn: f64) -> Result<Self, NotADeflection> {
        Ok(Self {
            x: within_full_deflection("x", x)?,
            y: within_full_deflection("y", y)?,
            turn: within_full_deflection("turn", turn)?,
        })
    }

    /// The deflection with its turn at rest, as the stick that turns the base and steps the
    /// lift registers it while the lift holds the stick.
    pub(super) fn without_turn(self) -> Self {
        Self { turn: 0.0, ..self }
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

impl LiftDeflection {
    /// The control of the lift at rest.
    pub const REST: Self = Self(0.0);

    /// The deflection the page reports, finite and from -1 to 1.
    pub fn parse(lift: f64) -> Result<Self, NotADeflection> {
        within_full_deflection("lift", lift).map(Self)
    }

    pub fn value(self) -> f64 {
        self.0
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
            "a deflection y of 1.5 lies outside -1 to 1: report each axis as a fraction of full \
             deflection from -1 to 1"
        );
        for bad in [f64::NAN, f64::INFINITY, -1.0 - f64::EPSILON] {
            assert!(Deflection::parse(0.0, 0.0, bad).is_err(), "{bad}");
            assert_eq!(
                LiftDeflection::parse(bad).unwrap_err().axis,
                "lift",
                "{bad}"
            );
        }
        assert_eq!(LiftDeflection::parse(-1.0).unwrap().value(), -1.0);
        assert_eq!(LiftDeflection::parse(0.0).unwrap(), LiftDeflection::REST);
    }

    #[test]
    fn a_page_report_drives_for_a_quarter_second_while_it_acts_on_the_leaders_count() {
        let forward = Deflection::parse(1.0, 0.0, 0.0).unwrap();
        let report = PageReport::new(forward, 3, 100);
        assert_eq!(report.controls_at(100, 3), forward);
        assert_eq!(report.controls_at(100 + 250_000_000, 3), forward);
        assert_eq!(
            report.controls_at(100 + 250_000_001, 3),
            Deflection::REST,
            "silent"
        );
        assert_eq!(
            report.controls_at(100, 4),
            Deflection::REST,
            "another count"
        );
    }

    #[test]
    fn a_page_reports_its_lift_control_beside_the_base_and_it_stands_as_long() {
        let up = LiftDeflection::parse(0.4).unwrap();
        let base_only = PageReport::new(Deflection::REST, 3, 100);
        assert_eq!(base_only.lift_at(100, 3), LiftDeflection::REST);
        let report = base_only.with_lift(up);
        assert_eq!(report.lift_at(100 + 250_000_000, 3), up);
        assert_eq!(report.controls_at(100, 3), Deflection::REST);
        assert_eq!(
            report.lift_at(100 + 250_000_001, 3),
            LiftDeflection::REST,
            "silent"
        );
        assert_eq!(
            report.lift_at(100, 4),
            LiftDeflection::REST,
            "another count"
        );
    }
}
