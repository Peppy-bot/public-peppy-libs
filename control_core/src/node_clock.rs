//! The clock a node reads: the wall clock, or the simulation clock of the domain the
//! node is bound to. It gives the time now, a wait until a deadline on it, and a wait for
//! a future that such a deadline bounds ([`NodeClock::timeout_at`]), each time in
//! nanoseconds since the Unix epoch; [`duration_ns`] gives a duration in those
//! nanoseconds, to set a deadline that far past now.
//!
//! A simulation clock reads the ticks of its domain, which the instance's clock
//! receives: [`NodeClock::simulation`] gives the clock and the [`TickFeed`] that sets it,
//! and [`node_clock!`](crate::node_clock!) gives a node its clock, in a simulation one
//! that a task feeds each tick of the instance's clock.
//! Before its first tick a simulation clock reads 0. [`BackSteps`] tells whether a clock
//! went back between two looks, [`Timeline`] counts the time a clock passes and no time
//! across a step back, and [`wire_from_ns`] gives a time of a clock, in the signed
//! nanoseconds a node compares times in, as a time on the wire.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use frame_tree::Stamp;
use tokio::sync::watch;

use crate::time::elapsed_ns;

/// A node's clock: the wall clock or a simulation clock. Clones read one clock.
#[derive(Clone, Debug)]
pub struct NodeClock(Source);

#[derive(Clone, Debug)]
enum Source {
    Wall,
    Simulation {
        /// The time of the newest tick, 0 before the first.
        ticks: watch::Receiver<u64>,
        /// The steps back the feed counted so far.
        steps_back: Arc<AtomicU64>,
    },
}

/// What sets a simulation clock: the time of each of its ticks.
#[derive(Debug)]
pub struct TickFeed {
    ticks: watch::Sender<u64>,
    steps_back: Arc<AtomicU64>,
}

impl TickFeed {
    /// Sets the clock to the tick at `time_ns`. A tick before the one before it is a step
    /// back, counted before the clock reads it, so a reader that sees the tick sees the
    /// step back too.
    pub fn tick(&self, time_ns: u64) {
        // The read of the tick before ends here, ahead of the send that replaces it.
        let stepped_back = time_ns < *self.ticks.borrow();
        self.tick_after(time_ns, stepped_back);
    }

    /// Sets the clock to the tick at `time_ns` and counts one step back when `stepped_back`
    /// says the clock stepped back since the tick before, before the clock reads the tick, so
    /// each [`BackSteps`] sees the step back once, at its next look.
    fn tick_after(&self, time_ns: u64, stepped_back: bool) {
        if stepped_back {
            self.steps_back.fetch_add(1, Ordering::Release);
        }
        self.ticks.send_replace(time_ns);
    }
}

impl NodeClock {
    /// The wall clock of the machine.
    pub fn wall() -> Self {
        Self(Source::Wall)
    }

    /// A simulation clock that reads 0, and the feed that sets it at each tick. Once the
    /// feed is dropped, the clock keeps its last tick and ends no wait past it.
    pub fn simulation() -> (Self, TickFeed) {
        let (sender, ticks) = watch::channel(0);
        let steps_back = Arc::new(AtomicU64::new(0));
        let feed = TickFeed {
            ticks: sender,
            steps_back: Arc::clone(&steps_back),
        };
        (Self(Source::Simulation { ticks, steps_back }), feed)
    }

    /// A watch of this clock's steps back from now on.
    pub fn back_steps(&self) -> BackSteps {
        BackSteps(match &self.0 {
            Source::Wall => Watched::Wall {
                reading: wall_now_ns(),
            },
            Source::Simulation { steps_back, .. } => Watched::Simulation {
                seen: steps_back.load(Ordering::Acquire),
                steps_back: Arc::clone(steps_back),
            },
        })
    }

    /// The time now on this clock, in nanoseconds since the Unix epoch.
    pub fn now_ns(&self) -> u64 {
        match &self.0 {
            Source::Wall => wall_now_ns(),
            Source::Simulation { ticks, .. } => *ticks.borrow(),
        }
    }

    /// Resolves once this clock reads `deadline_ns` or later, at once for a deadline it
    /// has reached. A simulation clock whose feed was dropped ends no wait past its last
    /// tick.
    pub async fn until(&self, deadline_ns: u64) {
        match &self.0 {
            Source::Wall => {
                let left = deadline_ns.saturating_sub(wall_now_ns());
                tokio::time::sleep(Duration::from_nanos(left)).await;
            }
            Source::Simulation { ticks, .. } => {
                if ticks
                    .clone()
                    .wait_for(|now| *now >= deadline_ns)
                    .await
                    .is_err()
                {
                    std::future::pending::<()>().await;
                }
            }
        }
    }

    /// Waits for `future`, bounded by `deadline_ns` on this clock: the future's output when
    /// it completes first, [`Elapsed`] once the clock reads the deadline, as
    /// [`until`](Self::until) reaches it. The future is polled first, so it wins when it
    /// completes as the clock reaches the deadline, or is ready at a deadline the clock
    /// passed. It is the node's clock's counterpart of [`tokio::time::timeout_at`].
    pub async fn timeout_at<F: Future>(
        &self,
        deadline_ns: u64,
        future: F,
    ) -> Result<F::Output, Elapsed> {
        tokio::select! {
            biased;
            output = future => Ok(output),
            () = self.until(deadline_ns) => Err(Elapsed),
        }
    }

    /// The ticks of a simulation clock, which change at each tick and close when its feed
    /// is dropped; none for the wall clock.
    pub fn ticks(&self) -> Option<watch::Receiver<u64>> {
        match &self.0 {
            Source::Wall => None,
            Source::Simulation { ticks, .. } => Some(ticks.clone()),
        }
    }
}

/// The deadline of [`NodeClock::timeout_at`] passed on the node's clock before its future
/// completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the deadline passed on the node's clock before the wait completed")]
pub struct Elapsed;

/// `duration` in nanoseconds of a node's clock, [`u64::MAX`] for a duration longer than a
/// `u64` holds.
pub fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// Whether a node's clock went back between one look and the next, as tf2_ros's buffer
/// watches its clock for a jump back in time (tf2_ros/src/buffer.cpp:70-80). A simulation
/// clock's feed counts each tick before the tick before it and each step back it is told
/// of, so a step back is seen even where the clock went forward again before the next
/// look. The wall clock is read at each look, and a reading before the one at the look
/// before is a step back.
#[derive(Debug)]
pub struct BackSteps(Watched);

#[derive(Debug)]
enum Watched {
    Wall {
        /// The reading at the last look.
        reading: u64,
    },
    Simulation {
        /// The steps back the feed counted.
        steps_back: Arc<AtomicU64>,
        /// The count at the last look.
        seen: u64,
    },
}

impl BackSteps {
    /// Whether the clock went back since the last look, or since the watch began.
    pub fn went_back(&mut self) -> bool {
        match &mut self.0 {
            Watched::Wall { reading } => {
                let now = wall_now_ns();
                let went_back = now < *reading;
                *reading = now;
                went_back
            }
            Watched::Simulation { steps_back, seen } => {
                let count = steps_back.load(Ordering::Acquire);
                let went_back = count != *seen;
                *seen = count;
                went_back
            }
        }
    }
}

/// The time a node's clock passed, in nanoseconds, which never goes back: a reading before
/// the one before it passes no time, so every age a node counts on it, of a command or of
/// a report, stays what it was across a clock that steps back.
#[derive(Debug, Default)]
pub struct Timeline {
    last_reading_ns: Option<i64>,
    elapsed_ns: i64,
}

impl Timeline {
    /// The time on the timeline at the clock's reading `reading_ns`, 0 at the first
    /// reading, or `None` while the clock has given no time, as a simulation clock before
    /// its first tick. A clock that gives no time after it gave one stands still.
    pub fn at(&mut self, reading_ns: Option<i64>) -> Option<i64> {
        let Some(reading_ns) = reading_ns else {
            return self.last_reading_ns.map(|_| self.elapsed_ns);
        };
        if let Some(last_ns) = self.last_reading_ns {
            self.elapsed_ns += elapsed_ns(last_ns, reading_ns).max(0);
        }
        self.last_reading_ns = Some(reading_ns);
        Some(self.elapsed_ns)
    }
}

/// Now on the wall clock of the machine, in nanoseconds since the Unix epoch; 0 for a
/// clock set before the epoch.
fn wall_now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, duration_ns)
}

/// `time_ns`, nanoseconds of a node's clock, as a time on the wire: the time of their
/// [`Stamp`], the Unix epoch for a time before it.
pub fn wire_from_ns(time_ns: i64) -> SystemTime {
    Stamp::from_nanos(time_ns.max(0).unsigned_abs()).time()
}

/// Feeds `feed` each tick of the instance's clock that `next_tick` gives, its time in
/// nanoseconds since the Unix epoch, until the follow is dropped. `steps_back` reads the
/// instance's clock's count of steps back, which counts each of its ticks that comes before
/// the tick before it; a change of it since the tick before, or since the follow began, is
/// fed with the tick as one step back, and the count alone tells a step back. A step back
/// whose low tick a later tick replaced before `next_tick` gave it is seen too, and a low
/// tick that lands between a tick and the look at the count is counted once. Public for
/// [`node_clock!`](crate::node_clock!), which runs it in the crate of the node it expands in.
#[doc(hidden)]
pub async fn follow_ticks(
    mut next_tick: impl AsyncFnMut() -> u64,
    steps_back: impl Fn() -> u64,
    feed: TickFeed,
) {
    let mut seen = steps_back();
    loop {
        let time_ns = next_tick().await;
        let count = steps_back();
        feed.tick_after(time_ns, count != seen);
        seen = count;
    }
}

/// The [`NodeClock`] of the node that expands it, fed by `clock`, a handle of the
/// instance's clock (the one `peppygen::clock::init` gives, or a reference to it): the wall
/// clock for a handle on wall time, which has no `origin`, else a simulation clock that a
/// task of its own, on its own handle of `clock`, feeds each tick and each step back until
/// the cancellation token of `runner` stops it. `runner` is the node's `NodeRunner`, or an
/// `Arc` of it.
///
/// ```ignore
/// let clock = peppygen::clock::init(&runner).await?;
/// let tree_clock = control_core::node_clock!(runner, clock);
/// ```
#[macro_export]
macro_rules! node_clock {
    ($runner:expr, $clock:expr $(,)?) => {{
        let runner: &peppygen::NodeRunner = &$runner;
        let mut ticks = ($clock).clone();
        if ticks.origin().is_none() {
            $crate::node_clock::NodeClock::wall()
        } else {
            let counts = ::std::clone::Clone::clone(&ticks);
            let stopping = ::std::clone::Clone::clone(runner.cancellation_token());
            let (clock, feed) = $crate::node_clock::NodeClock::simulation();
            ::tokio::spawn(async move {
                ::tokio::select! {
                    () = stopping.cancelled() => {}
                    () = $crate::node_clock::follow_ticks(
                        async move || ticks.next_tick().await,
                        move || counts.steps_back(),
                        feed,
                    ) => {}
                }
            });
            clock
        }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    #[test]
    fn a_time_of_the_clock_goes_on_the_wire_as_its_nanoseconds() {
        assert_eq!(
            wire_from_ns(1_500_000_000),
            UNIX_EPOCH + Duration::from_millis(1_500)
        );
        assert_eq!(wire_from_ns(-1), UNIX_EPOCH);
    }

    #[test]
    fn the_timeline_follows_the_clock_forward_and_stands_still_when_it_goes_back() {
        let mut timeline = Timeline::default();
        assert_eq!(timeline.at(None), None, "no time before the clock's first");
        assert_eq!(timeline.at(Some(5_000)), Some(0));
        assert_eq!(timeline.at(Some(5_300)), Some(300));
        assert_eq!(
            timeline.at(Some(1_000)),
            Some(300),
            "a step back passes no time"
        );
        assert_eq!(timeline.at(Some(1_200)), Some(500));
        assert_eq!(
            timeline.at(None),
            Some(500),
            "a clock that gives no time stands still"
        );
    }

    #[test]
    fn a_simulation_clock_reads_0_then_its_newest_tick() {
        let (clock, feed) = NodeClock::simulation();
        assert_eq!(clock.now_ns(), 0);
        feed.tick(30);
        feed.tick(45);
        assert_eq!(clock.now_ns(), 45);
        assert_eq!(clock.clone().now_ns(), 45, "a clone reads the same clock");
    }

    #[test]
    fn a_step_back_of_a_simulation_clock_is_seen_at_the_next_look_even_once_it_went_forward() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(100);
        let mut back_steps = clock.back_steps();
        feed.tick(100);
        feed.tick(200);
        assert!(!back_steps.went_back(), "a tick on or after the last one");
        feed.tick(150);
        feed.tick(300);
        assert!(
            back_steps.went_back(),
            "back to 150 and on to 300 between two looks"
        );
        assert!(!back_steps.went_back(), "each step back is seen once");
        feed.tick(10);
        assert!(back_steps.went_back());
    }

    #[test]
    fn a_step_back_the_feed_is_told_of_is_seen_at_the_next_look_though_every_tick_went_forward() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(100);
        let mut back_steps = clock.back_steps();
        feed.tick_after(300, true);
        assert!(back_steps.went_back(), "a step back no tick showed");
        assert!(!back_steps.went_back(), "each step back is seen once");
        assert_eq!(clock.now_ns(), 300, "a step back leaves the time as it is");
    }

    #[test]
    fn the_wall_clock_goes_on_between_two_looks() {
        let mut back_steps = BackSteps(Watched::Wall { reading: 0 });
        assert!(!back_steps.went_back());
        let mut ahead = BackSteps(Watched::Wall { reading: u64::MAX });
        assert!(
            ahead.went_back(),
            "a reading before the one at the last look"
        );
    }

    #[tokio::test]
    async fn a_wait_on_a_simulation_clock_ends_at_the_first_tick_at_its_deadline() {
        let (clock, feed) = NodeClock::simulation();
        let waiting = tokio::spawn({
            let clock = clock.clone();
            async move { clock.until(30).await }
        });
        tokio::task::yield_now().await;
        feed.tick(29);
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished(), "29 ns is before the deadline");
        feed.tick(31);
        waiting.await.expect("the wait ends at the tick of 31 ns");
        clock.until(31).await;
        clock.until(5).await;
    }

    #[tokio::test]
    async fn a_closed_simulation_clock_ends_the_waits_it_reached_and_no_other() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(5);
        drop(feed);
        clock.until(5).await;
        let waiting = tokio::spawn({
            let clock = clock.clone();
            async move { clock.until(9).await }
        });
        tokio::task::yield_now().await;
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished(), "a closed clock never reaches 9 ns");
        waiting.abort();
        let ticks = clock.ticks().expect("a simulation clock has ticks");
        assert!(
            ticks.has_changed().is_err(),
            "the ticks of a dropped feed are closed"
        );
    }

    #[tokio::test]
    async fn the_wall_clock_reads_the_machine_and_ends_a_wait_whose_deadline_passed_at_once() {
        let clock = NodeClock::wall();
        let before = wall_now_ns();
        let now = clock.now_ns();
        assert!(now >= before && now > 0);
        clock.until(now).await;
        assert!(clock.ticks().is_none());
    }

    #[test]
    fn a_duration_is_its_nanoseconds_up_to_the_most_a_u64_holds() {
        assert_eq!(duration_ns(Duration::from_millis(1_500)), 1_500_000_000);
        assert_eq!(duration_ns(Duration::MAX), u64::MAX);
    }

    #[tokio::test]
    async fn a_bounded_wait_on_a_simulation_clock_elapses_at_the_first_tick_at_its_deadline() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(100);
        let waiting = tokio::spawn({
            let clock = clock.clone();
            async move { clock.timeout_at(130, std::future::pending::<()>()).await }
        });
        tokio::task::yield_now().await;
        feed.tick(129);
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished(), "129 ns is 1 ns before the deadline");
        feed.tick(130);
        tokio::task::yield_now().await;
        assert!(waiting.is_finished(), "the wait ends at the tick of 130 ns");
        assert_eq!(waiting.await.expect("the wait's task ends"), Err(Elapsed));
    }

    #[tokio::test]
    async fn a_future_ready_by_the_deadline_of_a_bounded_wait_on_a_simulation_clock_wins() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(200);
        assert_eq!(clock.timeout_at(300, std::future::ready(7)).await, Ok(7));
        assert_eq!(
            clock.timeout_at(100, std::future::ready(7)).await,
            Ok(7),
            "a ready future wins over a deadline the clock passed"
        );
        assert_eq!(
            clock.timeout_at(100, std::future::pending::<()>()).await,
            Err(Elapsed)
        );
        let answering = tokio::spawn({
            let clock = clock.clone();
            async move {
                let answer = async {
                    clock.until(300).await;
                    7
                };
                clock.timeout_at(300, answer).await
            }
        });
        tokio::task::yield_now().await;
        assert!(!answering.is_finished(), "the clock reads 200 ns");
        feed.tick(300);
        assert_eq!(
            answering.await.expect("the wait's task ends"),
            Ok(7),
            "a future that completes at the tick that reaches the deadline wins"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_bounded_wait_on_the_wall_clock_elapses_once_paused_time_reaches_its_deadline() {
        const HOUR: Duration = Duration::from_secs(3_600);
        const MINUTE: Duration = Duration::from_secs(60);
        let clock = NodeClock::wall();
        assert_eq!(
            clock.timeout_at(0, std::future::ready(7)).await,
            Ok(7),
            "a ready future wins over a deadline the clock passed"
        );
        assert_eq!(
            clock.timeout_at(0, std::future::pending::<()>()).await,
            Err(Elapsed)
        );
        let deadline_ns = clock.now_ns().saturating_add(duration_ns(HOUR));
        assert_eq!(
            clock.timeout_at(deadline_ns, std::future::ready(7)).await,
            Ok(7)
        );
        let waiting = tokio::spawn({
            let clock = clock.clone();
            async move {
                clock
                    .timeout_at(deadline_ns, std::future::pending::<()>())
                    .await
            }
        });
        // The wait sleeps on tokio's paused time from the machine's clock at its start to
        // the deadline: the hour less the real time since the deadline was read, far under
        // the minute this checks before the hour.
        tokio::task::yield_now().await;
        tokio::time::advance(HOUR - MINUTE).await;
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished(), "a minute before the deadline");
        tokio::time::advance(MINUTE).await;
        assert_eq!(waiting.await.expect("the wait's task ends"), Err(Elapsed));
    }

    #[tokio::test]
    async fn the_ticks_followed_set_the_clock_and_a_change_of_the_steps_back_is_a_step_back() {
        let (clock, feed) = NodeClock::simulation();
        let mut back_steps = clock.back_steps();
        // Each tick's time and the instance's clock's count of steps back once it landed.
        let mut ticks = [(100, 2), (200, 2), (300, 3), (400, 3)].into_iter();
        let steps_back = Cell::new(2);
        let mut looks = Vec::new();
        let follow = follow_ticks(
            async || {
                looks.push((clock.now_ns(), back_steps.went_back()));
                let Some((time_ns, count)) = ticks.next() else {
                    return std::future::pending().await;
                };
                steps_back.set(count);
                time_ns
            },
            || steps_back.get(),
            feed,
        );
        tokio::select! {
            biased;
            () = follow => panic!("the follow ends only with its node"),
            () = std::future::ready(()) => {}
        }
        assert_eq!(
            looks,
            [
                (0, false),
                (100, false),
                (200, false),
                (300, true),
                (400, false)
            ],
            "the steps back before the follow began are no step back, and 300 ns came after \
             a step back the instance's clock counted"
        );
    }

    #[tokio::test]
    async fn a_step_back_that_the_tick_and_the_steps_back_both_show_is_counted_once() {
        // 50 ns comes before 100 ns, and the instance's clock counted that step back.
        assert_eq!(
            steps_back_at_each_look([(100, 0), (50, 1), (60, 1)]).await,
            [0, 0, 1, 1],
            "a look between two counts of one step back would see it twice"
        );
    }

    #[tokio::test]
    async fn a_low_tick_that_lands_between_a_tick_and_the_look_at_the_count_is_counted_once() {
        // 150 ns lands after `next_tick` gave 200 ns and before the follow looked at the
        // count, which counted it then; the next pass gives 150 ns.
        assert_eq!(
            steps_back_at_each_look([(100, 0), (200, 1), (150, 1), (300, 1)]).await,
            [0, 0, 1, 1, 1],
            "the step back to 150 ns is counted with 200 ns, and not again when 150 ns comes"
        );
    }

    /// The steps back a followed simulation clock counted at each look of the follow for its
    /// next tick, fed `ticks`: each tick's time and the instance's clock's count of steps
    /// back once the follow has the tick.
    async fn steps_back_at_each_look<const N: usize>(ticks: [(u64, u64); N]) -> Vec<u64> {
        let (clock, feed) = NodeClock::simulation();
        let mut ticks = ticks.into_iter();
        let steps_back = Cell::new(0);
        let mut counted = Vec::new();
        let follow = follow_ticks(
            async || {
                counted.push(steps_back_counted(&clock));
                let Some((time_ns, count)) = ticks.next() else {
                    return std::future::pending().await;
                };
                steps_back.set(count);
                time_ns
            },
            || steps_back.get(),
            feed,
        );
        tokio::select! {
            biased;
            () = follow => panic!("the follow ends only with its node"),
            () = std::future::ready(()) => {}
        }
        counted
    }

    fn steps_back_counted(clock: &NodeClock) -> u64 {
        match &clock.0 {
            Source::Simulation { steps_back, .. } => steps_back.load(Ordering::Acquire),
            Source::Wall => panic!("a wall clock counts no steps back"),
        }
    }
}
