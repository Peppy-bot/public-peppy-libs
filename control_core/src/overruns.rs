//! The tally of a fixed-rate loop's late steps with its throttled report ([`Overruns`]).

use std::time::{Duration, Instant};

use crate::throttle::Throttle;

use tracing::warn;

/// How often [`Overruns`] reports accumulated overruns, so a chronically overloaded
/// loop is loud in the log without flooding it at the control rate.
const OVERRUN_REPORT_PERIOD: Duration = Duration::from_secs(1);

/// An overrun tally due for reporting: how many control-loop overruns
/// accumulated since the last report, and the worst lateness among them.
#[derive(Debug, PartialEq)]
struct OverrunReport {
    count: u32,
    worst: Duration,
}

/// The overruns of a loop that steps once per period: how many of its steps came
/// past their deadline since the last report and the worst lateness among them,
/// reported in one warning at most once a second of the machine's clock. A loop on a
/// clock's steps records the lateness of each of its steps.
pub struct Overruns {
    period: Duration,
    count: u32,
    worst_late: Duration,
    /// Admits one report per [`OVERRUN_REPORT_PERIOD`], however often the loop
    /// overruns.
    report_gate: Throttle,
}

impl Overruns {
    /// No overruns yet of a loop that steps every `period`, its first report due
    /// one report period from now.
    pub fn new(period: Duration) -> Self {
        Self::reporting_from(period, Instant::now())
    }

    /// No overruns yet, the first report due one report period after `report_epoch`.
    fn reporting_from(period: Duration, report_epoch: Instant) -> Self {
        Self {
            period,
            count: 0,
            worst_late: Duration::ZERO,
            report_gate: Throttle::started_at(OVERRUN_REPORT_PERIOD, report_epoch),
        }
    }

    /// Tally a step `late` past its deadline, nothing for a step on time (a `late` of
    /// zero), then warn of the tally when a report is due.
    pub fn record(&mut self, late: Duration) {
        self.tally(late);
        if let Some(OverrunReport { count, worst }) = self.due_report(Instant::now()) {
            warn!(
                "{count} control-loop overrun(s) since last report (period {:?}, worst {worst:?} late)",
                self.period,
            );
        }
    }

    /// Tally a step `late` past its deadline; a `late` of zero is a step on time.
    fn tally(&mut self, late: Duration) {
        if late.is_zero() {
            return;
        }
        self.count += 1;
        self.worst_late = self.worst_late.max(late);
    }

    /// The overrun tally to report, if any overruns accumulated and the report
    /// interval has elapsed; resets the tally. `None` otherwise.
    fn due_report(&mut self, now: Instant) -> Option<OverrunReport> {
        if self.count == 0 || !self.report_gate.admit_at(now) {
            return None;
        }
        let report = OverrunReport {
            count: self.count,
            worst: self.worst_late,
        };
        self.count = 0;
        self.worst_late = Duration::ZERO;
        Some(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERIOD: Duration = Duration::from_millis(10);

    #[test]
    fn due_report_only_after_interval_with_overruns() {
        let t0 = Instant::now();
        let mut overruns = Overruns::reporting_from(PERIOD, t0);

        // No overruns: nothing to report even after the interval.
        assert_eq!(overruns.due_report(t0 + OVERRUN_REPORT_PERIOD), None);

        overruns.tally(PERIOD);
        // Interval not yet elapsed: deferred.
        assert_eq!(overruns.due_report(t0 + OVERRUN_REPORT_PERIOD / 2), None);
        // Interval elapsed: tally returned and reset.
        assert_eq!(
            overruns.due_report(t0 + OVERRUN_REPORT_PERIOD),
            Some(OverrunReport {
                count: 1,
                worst: PERIOD
            })
        );
        assert_eq!(overruns.count, 0);
        assert_eq!(overruns.due_report(t0 + 2 * OVERRUN_REPORT_PERIOD), None);
    }

    #[test]
    fn a_step_on_time_tallies_no_overrun_and_a_late_step_its_lateness() {
        // A report epoch an hour ahead holds every report past the end of the test.
        let mut overruns =
            Overruns::reporting_from(PERIOD, Instant::now() + Duration::from_secs(3600));
        overruns.record(Duration::ZERO);
        assert_eq!(overruns.count, 0);
        overruns.record(PERIOD / 4);
        overruns.record(Duration::ZERO);
        overruns.record(PERIOD / 2);
        assert_eq!(overruns.count, 2);
        assert_eq!(overruns.worst_late, PERIOD / 2);
    }
}
