//! Whether a stream of commands is live: its newest command arrived within a
//! window, the window the contract of its link states, on whatever clock the
//! node counts arrivals by; and whether a part's sensing reports: its newest
//! measurement at most [`SILENT_AFTER_NS`] old on the clock of its stamps.

use std::ops::Sub;

/// The window, of the duration type `D` of the node's clock, within which a
/// leader's newest command keeps its stream live.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamWindow<D>(D);

impl<D: Copy + PartialOrd> StreamWindow<D> {
    pub const fn new(window: D) -> Self {
        Self(window)
    }

    /// Whether a stream whose newest command arrived at `last` is live at
    /// `now`: until more than the window passes with no command. A command
    /// that arrived after `now` keeps it live, as does one at `now`.
    pub fn streams<T: Copy + Sub<Output = D>>(&self, last: Option<T>, now: T) -> bool {
        last.is_some_and(|last| now - last <= self.0)
    }
}

/// How old a part's newest measurement may be before its sensing is silent
/// (ns): base_state's and lift_state's 0.5 s.
pub const SILENT_AFTER_NS: i64 = 500_000_000;

/// Whether a measurement stamped `stamp_ns` is at most [`SILENT_AFTER_NS`]
/// old at `at_ns`, judged for any two times the clock's nanoseconds hold.
pub fn fresh_at(stamp_ns: i64, at_ns: i64) -> bool {
    at_ns <= stamp_ns.saturating_add(SILENT_AFTER_NS)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::{Duration, Instant};

    // A stream lives through the window from its newest command and ends past
    // it; one with no command never streams.
    #[test]
    fn a_stream_lives_through_its_window_and_ends_past_it() {
        let window = StreamWindow::new(500_i64);
        assert!(!window.streams(None, 1_000_i64));
        assert!(window.streams(Some(1_000_i64), 1_500));
        assert!(!window.streams(Some(1_000_i64), 1_501));
        assert!(
            window.streams(Some(2_000_i64), 1_000),
            "a command after now"
        );
    }

    // A measurement is fresh through 0.5 s from its stamp and stale past it; one
    // stamped after the time it is judged at is fresh.
    #[test]
    fn a_measurement_is_fresh_through_half_a_second_from_its_stamp() {
        assert!(fresh_at(1_000, 1_000 + SILENT_AFTER_NS));
        assert!(!fresh_at(1_000, 1_000 + SILENT_AFTER_NS + 1));
        assert!(fresh_at(2_000, 1_000), "a stamp after the time judged at");
    }

    // Freshness holds for any two times the clock's nanoseconds hold: a stamp
    // at the far end of them from the reading is judged without overflow.
    #[test]
    fn freshness_is_judged_at_the_ends_of_the_clocks_nanoseconds() {
        assert!(!fresh_at(i64::MIN, i64::MAX));
        assert!(fresh_at(i64::MAX, i64::MIN));
        assert!(fresh_at(i64::MAX - 1, i64::MAX));
    }

    // On a monotonic clock, a command after now counts as one at now.
    #[test]
    fn a_window_on_a_monotonic_clock_counts_the_same() {
        let window = StreamWindow::new(Duration::from_millis(250));
        let now = Instant::now();
        assert!(window.streams(Some(now), now + Duration::from_millis(250)));
        assert!(!window.streams(Some(now), now + Duration::from_millis(251)));
        assert!(window.streams(Some(now + Duration::from_secs(1)), now));
    }
}
