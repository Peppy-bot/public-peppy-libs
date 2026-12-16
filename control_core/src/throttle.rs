//! Rate gate for a repeating event: admits at most one per window.

use std::time::{Duration, Instant};

/// The window of a node's throttled failure log: at most one line per failing
/// stream or publisher in it, so a misrouted producer or a stalled clock is
/// visible in the log without flooding it at the stream rate.
pub const LOG_WINDOW: Duration = Duration::from_secs(1);

/// Admits at most one event per window, so a condition that persists at loop
/// or producer rate stays visible without burying everything else.
///
/// It never sleeps: it answers whether now is a moment to act and leaves the caller
/// running at its own rate.
///
/// The first call always admits. A condition's onset is the report worth most
/// and the one a fresh window would otherwise swallow.
pub struct Throttle {
    period: Duration,
    last: Option<Instant>,
}

impl Throttle {
    pub fn new(period: Duration) -> Self {
        Self { period, last: None }
    }

    /// Whether to act at `now`; acting starts the next window.
    ///
    /// Takes the clock rather than reading it, so a caller that already has a
    /// timestamp uses the same one and a test drives the window without
    /// sleeping.
    pub fn admit_at(&mut self, now: Instant) -> bool {
        let due = self
            .last
            .is_none_or(|last| now.duration_since(last) >= self.period);
        if due {
            self.last = Some(now);
        }
        due
    }

    /// [`admit_at`](Self::admit_at) against the current instant.
    pub fn admit(&mut self) -> bool {
        self.admit_at(Instant::now())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_event_always_admits() {
        assert!(Throttle::new(Duration::from_secs(3600)).admit());
    }

    #[test]
    fn admits_once_per_window() {
        let mut throttle = Throttle::new(Duration::from_secs(3600));
        assert!(throttle.admit());
        assert!(!throttle.admit(), "the window has not elapsed");
        assert!(!throttle.admit());
    }

    #[test]
    fn a_new_window_admits_again() {
        let mut throttle = Throttle::new(Duration::from_millis(10));
        let t0 = Instant::now();
        assert!(throttle.admit_at(t0));
        assert!(!throttle.admit_at(t0 + Duration::from_millis(9)));
        assert!(throttle.admit_at(t0 + Duration::from_millis(10)));
    }

    #[test]
    fn a_zero_window_always_admits() {
        let mut throttle = Throttle::new(Duration::ZERO);
        assert!(throttle.admit());
        assert!(throttle.admit());
    }
}
