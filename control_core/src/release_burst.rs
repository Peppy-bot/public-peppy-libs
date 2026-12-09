//! The release burst that ends a leader's stream toward a robot, as
//! xr_commander's ReleaseHold ends the headset's (nodes-hub
//! `xr_commander/src/xr_commander/publish.py:116-125`): the leader sends its
//! release setpoint for at least [`BURST_NS`] and at least
//! [`BURST_SETPOINTS`] times, so one lost setpoint cannot lose the release.

use std::time::Instant;

/// How long (ns) a release burst sends at least: 0.25 s.
pub const BURST_NS: i64 = 250_000_000;
/// The fewest setpoints a release burst sends.
pub const BURST_SETPOINTS: u32 = 3;

/// A time on the clock a leader's stream runs on.
pub trait StreamTime: Copy {
    /// The nanoseconds from `earlier` to this time, 0 when this time is
    /// earlier.
    fn ns_since(self, earlier: Self) -> i64;
}

/// A monotonic time; a span past `i64::MAX` ns counts as `i64::MAX`.
impl StreamTime for Instant {
    fn ns_since(self, earlier: Self) -> i64 {
        i64::try_from(self.saturating_duration_since(earlier).as_nanos()).unwrap_or(i64::MAX)
    }
}

/// Nanoseconds of the clock a drive_link leader counts its stream on, as
/// [`crate::drive_link::WINDOW_NS`] counts them; a span past the range of
/// `i64` counts as `i64::MAX`.
impl StreamTime for i64 {
    fn ns_since(self, earlier: Self) -> i64 {
        self.saturating_sub(earlier).max(0)
    }
}

/// One release burst under way: when it started, on the clock of its
/// stream, and how many setpoints it has sent.
#[derive(Clone, Copy, Debug)]
pub struct ReleaseBurst<T> {
    started: T,
    sent: u32,
}

impl<T: StreamTime> ReleaseBurst<T> {
    /// A burst that starts at `started` and has sent nothing yet.
    pub fn starting_at(started: T) -> Self {
        Self { started, sent: 0 }
    }

    /// The burst after it sends a setpoint at `now`: none once that
    /// setpoint completes it, as xr_commander's ReleaseHold ends on the step
    /// that sends its last value (publish.py `ReleaseHold.step`).
    pub fn after_send(self, now: T) -> Option<Self> {
        Self {
            sent: self.sent.saturating_add(1),
            ..self
        }
        .unless_complete_at(now)
    }

    /// The burst after a step at `now` on which it sends nothing, for a
    /// leader that steps between the sends of its burst: none once the
    /// burst has completed by `now`.
    pub fn after_step_without_send(self, now: T) -> Option<Self> {
        self.unless_complete_at(now)
    }

    /// This burst, none once it has sent [`BURST_SETPOINTS`] and run for
    /// [`BURST_NS`] at `now`.
    fn unless_complete_at(self, now: T) -> Option<Self> {
        let complete = self.sent >= BURST_SETPOINTS && now.ns_since(self.started) >= BURST_NS;
        (!complete).then_some(self)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const MS: i64 = 1_000_000;

    /// A burst started at 0 ns that sent `sent` setpoints, each at 0 ns.
    fn burst_that_sent(sent: u32) -> ReleaseBurst<i64> {
        (0..sent).fold(ReleaseBurst::starting_at(0), |burst, _| {
            burst
                .after_send(0)
                .expect("a send at the start completes no burst")
        })
    }

    // A span to an earlier time is none, and a span past the range of i64
    // the longest, on either clock.
    #[test]
    fn a_span_is_never_negative_and_never_overflows() {
        assert_eq!(MS.ns_since(0), MS);
        assert_eq!(0_i64.ns_since(MS), 0);
        assert_eq!(i64::MAX.ns_since(i64::MIN), i64::MAX);
        assert_eq!(i64::MIN.ns_since(i64::MAX), 0);
        let start = Instant::now();
        let later = start + Duration::from_millis(1);
        assert_eq!(later.ns_since(start), MS);
        assert_eq!(start.ns_since(later), 0);
    }

    // The send that completes a burst is its third or a later one, at
    // BURST_NS from its start or later.
    #[test]
    fn the_send_that_completes_a_burst_is_its_third_at_a_quarter_second() {
        assert!(burst_that_sent(2).after_send(BURST_NS - 1).is_some());
        assert!(burst_that_sent(2).after_send(BURST_NS).is_none());
        assert!(burst_that_sent(5).after_send(BURST_NS).is_none());
        assert!(
            burst_that_sent(1).after_send(10_000 * MS).is_some(),
            "two sent"
        );
    }

    // A step that sends nothing completes a burst that sent its setpoints
    // once BURST_NS passed, and counts no setpoint.
    #[test]
    fn a_step_without_a_send_completes_a_burst_and_counts_nothing() {
        assert!(
            burst_that_sent(3)
                .after_step_without_send(BURST_NS - 1)
                .is_some()
        );
        assert!(
            burst_that_sent(3)
                .after_step_without_send(BURST_NS)
                .is_none()
        );
        let two_sent = burst_that_sent(2)
            .after_step_without_send(BURST_NS)
            .and_then(|burst| burst.after_step_without_send(BURST_NS));
        assert!(two_sent.is_some(), "still two sent");
        assert!(
            two_sent
                .and_then(|burst| burst.after_send(BURST_NS))
                .is_none()
        );
    }

    // A burst that sent its setpoints runs on at a time before its start.
    #[test]
    fn a_time_before_the_start_completes_no_burst() {
        assert!(burst_that_sent(3).after_step_without_send(-MS).is_some());
        assert!(burst_that_sent(2).after_send(-BURST_NS).is_some());
    }

    // On a monotonic clock the burst completes at the same send.
    #[test]
    fn a_burst_on_a_monotonic_clock_completes_the_same() {
        let start = Instant::now();
        let quarter_second = Duration::from_nanos(BURST_NS.unsigned_abs());
        let two_sent = (0..2).fold(ReleaseBurst::starting_at(start), |burst, _| {
            burst.after_send(start).expect("no time passed")
        });
        assert!(
            two_sent
                .after_send(start + quarter_second - Duration::from_nanos(1))
                .is_some()
        );
        assert!(two_sent.after_send(start + quarter_second).is_none());
    }
}
