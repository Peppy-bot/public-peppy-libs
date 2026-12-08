//! The one leader a follower keeps setpoints from, among the leaders that
//! stream to it: the first to stream holds until it has been silent for a
//! window, and the next setpoint after that silence takes the hold, on
//! whatever clock the node counts arrivals by.

use std::cmp::Ordering;
use std::fmt::Debug;
use std::ops::Sub;

use thiserror::Error;

use crate::stream_window::StreamWindow;

/// The leader whose setpoints a follower keeps, keyed by `L`, on a clock of
/// times `T` and durations `D`: no leader at first, then the leader of the
/// first kept setpoint, until its stream has been silent for more than the
/// window.
pub struct LeaderHold<L, T, D> {
    window: StreamWindow<D>,
    holder: Option<Holder<L, T>>,
}

/// The leader that holds, and the time of its newest kept setpoint.
struct Holder<L, T> {
    leader: L,
    newest: T,
}

/// A window of a leader hold that is not above zero, which no stream could
/// keep a hold through.
#[derive(Clone, Copy, Debug, PartialEq, Error)]
#[error("the window of a leader hold must be above zero, got {0:?}")]
pub struct NotPositiveWindow<D: Debug>(pub D);

impl<L, T, D> LeaderHold<L, T, D>
where
    L: Eq + Clone,
    T: Copy + Ord + Sub<Output = D>,
    D: Copy + PartialOrd + Default + Debug,
{
    /// A hold no leader holds yet, whose holder keeps it while its newest
    /// setpoint is within `window`, or the refusal of a window that is not
    /// above zero (the duration type's default).
    pub fn new(window: D) -> Result<Self, NotPositiveWindow<D>> {
        if window.partial_cmp(&D::default()) != Some(Ordering::Greater) {
            return Err(NotPositiveWindow(window));
        }
        Ok(Self {
            window: StreamWindow::new(window),
            holder: None,
        })
    }

    /// Whether [`note`](Self::note) keeps a setpoint of `leader` that arrived
    /// at `now`: when no leader holds, when `leader` holds, or when the
    /// holder's newest setpoint is more than the window before `now`, as
    /// [`StreamWindow::streams`] counts it. Changes nothing.
    pub fn keeps(&self, leader: &L, now: T) -> bool {
        self.holder.as_ref().is_none_or(|holder| {
            holder.leader == *leader || !self.window.streams(Some(holder.newest), now)
        })
    }

    /// Notes a setpoint of `leader` that arrived at `now`, and answers whether
    /// it is kept, as [`keeps`](Self::keeps) answers. A kept setpoint of the
    /// holder makes its newest time the later of that time and `now`; one of
    /// another leader makes that leader the holder, its newest time `now`. A
    /// dropped setpoint changes nothing.
    pub fn note(&mut self, leader: &L, now: T) -> bool {
        if !self.keeps(leader, now) {
            return false;
        }
        let newest = match &self.holder {
            Some(holder) if holder.leader == *leader => holder.newest.max(now),
            _ => now,
        };
        self.holder = Some(Holder {
            leader: leader.clone(),
            newest,
        });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::{Duration, Instant};

    use hegel::TestCase;
    use hegel::generators::{self as gs, Generator};

    const WINDOW: i64 = 250;

    fn hold() -> LeaderHold<&'static str, i64, i64> {
        LeaderHold::new(WINDOW).expect("a window above zero")
    }

    // A window that is not above zero is refused, naming it; the least window
    // above zero is taken.
    #[test]
    fn a_window_not_above_zero_is_refused() {
        for window in [0, -WINDOW] {
            let refused = LeaderHold::<&str, i64, i64>::new(window).err();
            assert_eq!(refused, Some(NotPositiveWindow(window)));
        }
        assert_eq!(
            NotPositiveWindow(Duration::ZERO).to_string(),
            "the window of a leader hold must be above zero, got 0ns"
        );
        let zero = LeaderHold::<&str, Instant, Duration>::new(Duration::ZERO).err();
        assert_eq!(zero, Some(NotPositiveWindow(Duration::ZERO)));
        assert!(LeaderHold::<&str, i64, i64>::new(1).is_ok());
    }

    // The first setpoint takes the hold, and the holder's setpoints are kept
    // through any silence.
    #[test]
    fn the_first_setpoint_takes_the_hold_and_the_holders_are_kept() {
        let mut hold = hold();
        assert!(hold.keeps(&"panel", 1_000));
        assert!(hold.note(&"panel", 1_000));
        assert!(hold.note(&"panel", 1_000 + WINDOW));
        assert!(hold.note(&"panel", 5_000), "after a silence");
        assert!(!hold.note(&"hands", 5_000));
    }

    // Another leader's setpoint is dropped while the holder's newest is
    // within the window, at its edge too, and takes the hold past it.
    #[test]
    fn another_leaders_setpoint_is_dropped_through_the_window_and_takes_the_hold_past_it() {
        let mut hold = hold();
        assert!(hold.note(&"panel", 1_000));
        assert!(!hold.keeps(&"hands", 1_000 + WINDOW));
        assert!(!hold.note(&"hands", 1_000 + WINDOW));
        assert!(hold.keeps(&"hands", 1_000 + WINDOW + 1));
        assert!(hold.note(&"hands", 1_000 + WINDOW + 1));
        assert!(
            !hold.note(&"panel", 1_000 + WINDOW + 1),
            "the hands hold now"
        );
    }

    // A dropped setpoint changes nothing: the window still runs from the
    // holder's newest setpoint, and the holder stays.
    #[test]
    fn a_dropped_setpoint_changes_nothing() {
        let mut hold = hold();
        assert!(hold.note(&"panel", 1_000));
        assert!(!hold.note(&"hands", 1_100));
        assert!(!hold.note(&"headset", 1_000 + WINDOW));
        assert!(hold.note(&"headset", 1_000 + WINDOW + 1));
    }

    // A setpoint of the holder that arrives older than its newest is kept and
    // moves the newest time back by nothing.
    #[test]
    fn a_late_setpoint_of_the_holder_moves_its_newest_back_by_nothing() {
        let mut hold = hold();
        assert!(hold.note(&"panel", 1_000));
        assert!(hold.note(&"panel", 900));
        assert!(!hold.note(&"hands", 1_000 + WINDOW));
        assert!(hold.note(&"hands", 1_000 + WINDOW + 1));
    }

    // A holder whose newest setpoint is after now holds.
    #[test]
    fn a_newest_setpoint_after_now_holds() {
        let mut hold = hold();
        assert!(hold.note(&"panel", 2_000));
        assert!(!hold.keeps(&"hands", 1_000));
        assert!(!hold.note(&"hands", 1_000));
    }

    // On a monotonic clock, the hold counts the window the same.
    #[test]
    fn a_hold_on_a_monotonic_clock_counts_the_same() {
        let window = Duration::from_millis(250);
        let start = Instant::now();
        let mut hold = LeaderHold::new(window).expect("a window above zero");
        assert!(hold.note(&"panel", start));
        assert!(!hold.note(&"hands", start + window));
        assert!(!hold.note(&"hands", start - window), "before the newest");
        assert!(hold.note(&"hands", start + window + Duration::from_nanos(1)));
    }

    // Notes of three leaders at drawn times on a grid around the window, in
    // any order: each is kept exactly when no note was kept before it, when
    // its leader sent the last kept note, or when every kept note of the
    // holder since it took the hold is more than the window before it; asked
    // first, the hold answers what the note then does.
    #[hegel::test]
    fn a_note_is_kept_by_its_holder_or_after_the_holders_silence(tc: TestCase) {
        let notes: Vec<(u8, i64)> = tc.draw(gs::vecs(hegel::tuples!(
            gs::integers::<u8>().max_value(2),
            gs::integers::<i64>()
                .min_value(0)
                .max_value(40)
                .map(|step| step * WINDOW / 10),
        )));
        let mut hold = LeaderHold::new(WINDOW).expect("a window above zero");
        let mut holder = None;
        let mut holders_kept: Vec<i64> = Vec::new();
        for (leader, at) in notes {
            let kept = holder.is_none_or(|holder| {
                holder == leader || holders_kept.iter().all(|&kept| at - kept > WINDOW)
            });
            assert_eq!(hold.keeps(&leader, at), kept, "leader {leader} at {at}");
            assert_eq!(hold.note(&leader, at), kept, "leader {leader} at {at}");
            if !kept {
                continue;
            }
            if holder != Some(leader) {
                holder = Some(leader);
                holders_kept.clear();
            }
            holders_kept.push(at);
        }
    }
}
