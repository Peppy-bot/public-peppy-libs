//! The release burst that ends a leader's stream toward a robot, as
//! xr_commander's ReleaseHold ends the headset's (publish.py:116-125): the
//! leader sends its release setpoint for [`RELEASE_HOLD`] and at least
//! [`RELEASE_HOLD_SETPOINTS`] times, so one lost setpoint cannot lose the
//! release.

use std::time::{Duration, Instant};

/// How long a release burst sends.
pub const RELEASE_HOLD: Duration = Duration::from_millis(250);
/// The fewest setpoints a release burst sends.
pub const RELEASE_HOLD_SETPOINTS: u32 = 3;

/// A time on the clock a leader's stream runs on.
pub trait StreamTime: Copy {
    /// The time from `earlier` to this one, none when this one is earlier.
    fn since(self, earlier: Self) -> Duration;
}

impl StreamTime for Instant {
    fn since(self, earlier: Self) -> Duration {
        self.saturating_duration_since(earlier)
    }
}

/// Nanoseconds of a node's clock, as [`crate::node_clock`] counts them.
impl StreamTime for i64 {
    fn since(self, earlier: Self) -> Duration {
        Duration::from_nanos(u64::try_from(self - earlier).unwrap_or(0))
    }
}

/// One release burst under way: when it started, on the clock of its
/// stream, and how many setpoints it has sent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReleaseBurst<T> {
    started: T,
    sent: u32,
}

impl<T: StreamTime> ReleaseBurst<T> {
    /// A burst that starts at `started` and has sent nothing yet.
    pub fn starting_at(started: T) -> Self {
        Self { started, sent: 0 }
    }

    /// Counts a setpoint the burst sent.
    pub fn count_sent(&mut self) {
        self.sent += 1;
    }

    /// Whether the burst has run its course at `now`: [`RELEASE_HOLD`] since
    /// it started, and [`RELEASE_HOLD_SETPOINTS`] sent. A leader sends a
    /// burst's setpoint first and asks after, as xr_commander's ReleaseHold
    /// sends on the step it ends (publish.py ReleaseHold.step).
    pub fn ran_out(&self, now: T) -> bool {
        self.sent >= RELEASE_HOLD_SETPOINTS && now.since(self.started) >= RELEASE_HOLD
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;

    /// A burst started at 0 ns of the node's clock that has sent `sent`.
    fn burst_that_sent(sent: u32) -> ReleaseBurst<i64> {
        let mut burst = ReleaseBurst::starting_at(0);
        for _ in 0..sent {
            burst.count_sent();
        }
        burst
    }

    #[test]
    fn a_burst_runs_out_once_it_has_sent_three_for_a_quarter_second() {
        assert!(!burst_that_sent(3).ran_out(249 * MS));
        assert!(burst_that_sent(3).ran_out(250 * MS));
        assert!(!burst_that_sent(2).ran_out(10_000 * MS), "two sent");
        assert!(!burst_that_sent(0).ran_out(-MS), "a time before its start");
    }

    #[test]
    fn a_burst_on_a_monotonic_clock_runs_out_the_same() {
        let start = Instant::now();
        let mut burst = ReleaseBurst::starting_at(start);
        for _ in 0..RELEASE_HOLD_SETPOINTS {
            burst.count_sent();
        }
        assert!(!burst.ran_out(start + Duration::from_millis(249)));
        assert!(burst.ran_out(start + RELEASE_HOLD));
    }
}
