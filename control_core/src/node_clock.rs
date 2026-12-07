//! The clock a node reads: the wall clock, or the simulation clock of the domain the
//! node is bound to. It gives the time now and a wait until a deadline on it, each in
//! nanoseconds since the Unix epoch, and the time now in the signed nanoseconds a node
//! compares times in ([`NodeClock::now_signed_ns`]).
//!
//! A simulation clock reads the ticks of its domain, which the node receives and passes
//! in: [`NodeClock::simulation`] gives the clock and the [`TickFeed`] that sets it, and
//! [`follow_ticks`] feeds it each tick a node's receive gives. Before its first tick a
//! simulation clock reads 0. [`BackSteps`] tells whether a clock went back between two
//! looks, [`wire_from_ns`] gives a time of a clock, in the signed nanoseconds a node
//! compares times in, as a time on the wire, and [`ns_from_wire`] a time on the wire as
//! those nanoseconds. [`RuntimeClock`] is the clock peppy's runtime binds a node to, as a
//! library takes it from the node, and [`runtime_now`] reads the runtime's reading into it.
//! [`clock_closed`] ends a node whose simulation clock's ticks ended.
//!
//! A node expands [`node_clock!`](crate::node_clock!) for the clock the launcher binds it to,
//! and [`runtime_now_ns!`](crate::runtime_now_ns!) for its [`RuntimeClock`].

use std::fmt::Display;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use frame_tree::Stamp;
use tokio::sync::watch;
use tracing::warn;

use crate::fault::Fault;

/// A node's clock: the wall clock or a simulation clock. Clones read one clock.
#[derive(Clone, Debug)]
pub struct NodeClock(Source);

#[derive(Clone, Debug)]
enum Source {
    Wall,
    Simulation {
        /// The time of the newest tick, 0 before the first.
        ticks: watch::Receiver<u64>,
        /// The ticks so far that came before the tick before them.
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
        if time_ns < *self.ticks.borrow() {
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

    /// Now on this clock, in the signed nanoseconds since the Unix epoch a node compares
    /// times in, saturating at `i64::MAX`.
    pub fn now_signed_ns(&self) -> i64 {
        i64::try_from(self.now_ns()).unwrap_or(i64::MAX)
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
                wait_for_tick(ticks, |now| now >= deadline_ns).await;
            }
        }
    }

    /// Resolves once this clock reads `deadline_ns` or later, as [`NodeClock::until`] does,
    /// or at the first tick of a simulation clock whose time `ends` holds of. A wait on the
    /// wall clock sleeps on tokio's timer for the time left to the deadline as it begins.
    pub(crate) async fn until_or(&self, deadline_ns: u64, mut ends: impl FnMut(u64) -> bool) {
        let Source::Simulation { ticks, .. } = &self.0 else {
            return self.until(deadline_ns).await;
        };
        wait_for_tick(ticks, |now| now >= deadline_ns || ends(now)).await;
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

/// Resolves once `ends` holds of the time of a simulation clock's `ticks`, now or at a later
/// tick; never once the clock's feed is dropped first.
async fn wait_for_tick(ticks: &watch::Receiver<u64>, mut ends: impl FnMut(u64) -> bool) {
    if ticks.clone().wait_for(|now| ends(*now)).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// Whether a node's clock went back between one look and the next, as tf2_ros's buffer
/// watches its clock for a jump back in time (geometry2 rolling @8899fb6c,
/// tf2_ros/src/buffer.cpp:76-86). A simulation clock's feed counts each tick before the tick
/// before it, so a step back is seen even where the clock went forward again before the next
/// look. The wall clock is read at each look, and a reading before the one at the look before
/// is a step back.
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

/// Now on the wall clock of the machine, in nanoseconds since the Unix epoch; 0 for a
/// clock set before the epoch.
fn wall_now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| {
            u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
        })
}

/// The clock peppy's runtime binds a node to, as a library takes it from the node: now in
/// the signed nanoseconds since the Unix epoch a node compares times in, or why the clock
/// gives no time, in words: the runtime's error, as on a simulated domain before its first
/// tick, after `clock not ready: `, or a reading past those nanoseconds ([`runtime_now`]).
pub type RuntimeClock = fn() -> Result<i64, String>;

/// `read`, the runtime's reading of its clock in nanoseconds since the Unix epoch or its
/// error, as a [`RuntimeClock`] gives it.
pub fn runtime_now<E: Display>(read: Result<u64, E>) -> Result<i64, String> {
    let ns = read.map_err(|e| format!("clock not ready: {e}"))?;
    i64::try_from(ns).map_err(|_| {
        format!("clock reads {ns} ns, past the signed nanoseconds a node compares times in")
    })
}

/// `time_ns`, nanoseconds of a node's clock, as a time on the wire: the time of their
/// [`Stamp`], the Unix epoch for a time before it.
pub fn wire_from_ns(time_ns: i64) -> SystemTime {
    Stamp::from_nanos(time_ns.max(0).unsigned_abs()).time()
}

/// A wire time as nanoseconds on a node's clock, as its [`Stamp`] counts them, or `None`
/// for a time no stamp holds: one before the clock's origin, or one past the last
/// nanosecond an `i64` counts.
pub fn ns_from_wire(time: SystemTime) -> Option<i64> {
    Stamp::from_time(time)
        .ok()
        .and_then(|stamp| i64::try_from(stamp.as_nanos()).ok())
}

/// Feeds `feed` the time of each tick `next_tick` receives, in nanoseconds since the
/// Unix epoch, until it gives `Ok(None)`, the end of the clock's ticks, and then calls
/// `closed`. A tick that does not decode is left out, with a warning, and the ticks after
/// it go on.
pub async fn follow_ticks<E: Display>(
    mut next_tick: impl AsyncFnMut() -> Result<Option<u64>, E>,
    feed: TickFeed,
    closed: impl FnOnce(),
) {
    loop {
        match next_tick().await {
            Ok(Some(time_ns)) => feed.tick(time_ns),
            Ok(None) => break,
            Err(error) => warn!("a tick of the simulation clock did not decode: {error}"),
        }
    }
    drop(feed);
    closed();
}

/// The end of a node's simulation clock's ticks, the reason the node ends for it: `waiting`
/// names what of the node waits on the clock.
#[derive(Debug, thiserror::Error)]
#[error(
    "the simulation clock of the node closed: {waiting} past its last tick, so the node exits \
     for its restart policy to subscribe again"
)]
struct ClockClosed {
    waiting: &'static str,
}

/// Ends a node whose simulation clock's ticks ended: raises `fault`, its reason naming
/// `waiting`, what of the node waits on the clock, and calls `stop`, which stops the node.
pub fn clock_closed(fault: &Fault, waiting: &'static str, stop: impl FnOnce()) {
    fault.raise(ClockClosed { waiting }, stop);
}

/// Declares the clock a node reads, the one the launcher binds it to.
///
/// Input: what of the node waits on the clock, the clause of the reason the node ends for
/// at the end of its simulation clock's ticks, as in
/// `control_core::node_clock!("no wait of a lookup ends");`.
///
/// Emits `pub(crate) const WAITS_ON_THE_CLOCK: &str`, the clause, and `pub(crate) async fn
/// node_clock(runner:
/// &Arc<NodeRunner>, fault: Fault) -> peppygen::Result<NodeClock>`: the wall clock for a
/// node bound to no simulated domain; else a [`NodeClock::simulation`] that [`follow_ticks`]
/// feeds, on a task of its own, the ticks of the node's subscription to its domain's clock,
/// which keeps the newest. The end of the ticks ends the node by [`clock_closed`] with
/// `WAITS_ON_THE_CLOCK`. A subscription that fails is the node's startup error.
///
/// Needs: peppygen's `NodeRunner`, whose `processor().clock().domain()` names the node's
/// simulated domain and whose `cancellation_token()` stops the node, and its `Result`;
/// peppylib's `clock::subscribe` and `messaging::TopicBuffer`; the node's dependencies
/// `peppygen` and `peppylib` under those names, as the paths `::peppygen` and `::peppylib`
/// name them where the macro expands.
#[macro_export]
macro_rules! node_clock {
    ($waiting:literal) => {
        /// What of the node waits on its clock, the clause of the reason the node ends for at
        /// the end of its simulation clock's ticks.
        pub(crate) const WAITS_ON_THE_CLOCK: &str = $waiting;

        #[doc = concat!(
            "The clock the launcher binds the node to. The end of a simulation clock's ticks \
             raises `fault` and stops the node: ",
            $waiting,
            " past its last tick."
        )]
        pub(crate) async fn node_clock(
            runner: &::std::sync::Arc<::peppygen::NodeRunner>,
            fault: $crate::fault::Fault,
        ) -> ::peppygen::Result<$crate::node_clock::NodeClock> {
            if runner.processor().clock().domain().is_none() {
                return Ok($crate::node_clock::NodeClock::wall());
            }
            let mut subscription = ::peppylib::clock::subscribe(
                runner,
                ::peppylib::messaging::TopicBuffer::KeepLatest,
            )
            .await?;
            let (clock, feed) = $crate::node_clock::NodeClock::simulation();
            let stopping = runner.cancellation_token().clone();
            $crate::__private::tokio::spawn($crate::node_clock::follow_ticks(
                async move || {
                    subscription
                        .on_next_tick()
                        .await
                        .map(|tick| tick.map(|tick| tick.time()))
                },
                feed,
                move || {
                    $crate::node_clock::clock_closed(&fault, WAITS_ON_THE_CLOCK, || {
                        stopping.cancel()
                    })
                },
            ));
            Ok(clock)
        }
    };
}

/// Declares the reading of the clock peppy's runtime binds a node to, the node's
/// [`RuntimeClock`].
///
/// Input: none, as in `control_core::runtime_now_ns!();`.
///
/// Emits `pub(crate) fn now_ns() -> Result<i64, String>`: the generated crate's reading of
/// the runtime's clock, read by [`runtime_now`].
///
/// Needs: peppygen's `clock::now_ns`, the reading in nanoseconds since the Unix epoch or the
/// runtime's error; the node's dependency `peppygen` under that name, as the path
/// `::peppygen` names it where the macro expands.
#[macro_export]
macro_rules! runtime_now_ns {
    () => {
        /// The clock peppy's runtime binds the node to, now in nanoseconds, or why it gives
        /// no time, as on a simulated domain before its first tick.
        pub(crate) fn now_ns() -> ::core::result::Result<i64, ::std::string::String> {
            $crate::node_clock::runtime_now(::peppygen::clock::now_ns())
        }
    };
}

/// Declares the reading of the clock peppy's runtime binds a node to as a time on the wire, the
/// time the node stamps its messages with and ages the messages it receives by.
///
/// Input: none, as in `control_core::clock_now!();`.
///
/// Emits `pub(crate) fn clock_now() -> Result<SystemTime, String>`: the generated crate's
/// reading of the runtime's clock, read by [`runtime_now`], as a time on the wire
/// ([`wire_from_ns`]).
///
/// Needs: peppygen's `clock::now_ns`, the reading in nanoseconds since the Unix epoch or the
/// runtime's error; the node's dependency `peppygen` under that name, as the path
/// `::peppygen` names it where the macro expands.
#[macro_export]
macro_rules! clock_now {
    () => {
        /// The clock peppy's runtime binds the node to, now as a time on the wire, or why it
        /// gives no time, as on a simulated domain before its first tick.
        pub(crate) fn clock_now()
        -> ::core::result::Result<::std::time::SystemTime, ::std::string::String> {
            $crate::node_clock::runtime_now(::peppygen::clock::now_ns())
                .map($crate::node_clock::wire_from_ns)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    use node_test_support::Logged;

    #[test]
    fn a_time_of_the_clock_goes_on_the_wire_as_its_nanoseconds() {
        assert_eq!(
            wire_from_ns(1_500_000_000),
            UNIX_EPOCH + Duration::from_millis(1_500)
        );
        assert_eq!(wire_from_ns(-1), UNIX_EPOCH);
    }

    #[test]
    fn a_wire_time_and_its_nanoseconds_round_trip() {
        let time_ns = 1_234_567_891_011;
        assert_eq!(ns_from_wire(wire_from_ns(time_ns)), Some(time_ns));
    }

    #[test]
    fn a_time_before_the_clock_origin_reads_none() {
        let before = UNIX_EPOCH - Duration::from_secs(1);
        assert_eq!(ns_from_wire(before), None);
    }

    #[test]
    fn a_runtime_reading_is_its_nanoseconds_and_a_failed_or_too_large_one_says_why() {
        assert_eq!(runtime_now::<&str>(Ok(1_500)), Ok(1_500));
        assert_eq!(
            runtime_now(Err::<u64, _>("no tick yet")),
            Err("clock not ready: no tick yet".to_string())
        );
        let past = i64::MAX.unsigned_abs() + 1;
        assert_eq!(
            runtime_now::<&str>(Ok(past)),
            Err(format!(
                "clock reads {past} ns, past the signed nanoseconds a node compares times in"
            ))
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
    fn the_signed_reading_is_the_clocks_nanoseconds_saturating_past_the_last_signed_one() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(5_000);
        assert_eq!(clock.now_signed_ns(), 5_000);
        feed.tick(i64::MAX.unsigned_abs() + 1);
        assert_eq!(clock.now_signed_ns(), i64::MAX);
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
    fn a_closed_clock_raises_the_fault_naming_what_waits_on_it_and_stops_the_node() {
        let fault = Fault::default();
        let stopped = Cell::new(false);
        clock_closed(&fault, "no wait of a lookup ends", || stopped.set(true));
        assert!(stopped.get());
        assert_eq!(
            fault.take().map(|reason| reason.to_string()).as_deref(),
            Some(
                "the simulation clock of the node closed: no wait of a lookup ends past its last \
                 tick, so the node exits for its restart policy to subscribe again"
            )
        );
    }

    #[tokio::test]
    async fn the_ticks_followed_set_the_clock_a_tick_that_does_not_decode_is_left_out_and_the_end_closes_it()
     {
        let (logged, _guard) = Logged::capture();
        let (clock, feed) = NodeClock::simulation();
        let mut received = vec![
            Ok(Some(1)),
            Err("a tick that does not decode"),
            Ok(Some(2)),
            Ok(None),
            Ok(Some(3)),
        ]
        .into_iter();
        let closes = Cell::new(0);
        follow_ticks(
            async || received.next().expect("a receive past the end"),
            feed,
            || closes.set(closes.get() + 1),
        )
        .await;
        assert_eq!(
            clock.now_ns(),
            2,
            "the tick after the bad one came, and none after the end"
        );
        assert_eq!(closes.get(), 1);
        assert_eq!(logged.lines_holding("did not decode"), 1);
        let ticks = clock.ticks().expect("a simulation clock has ticks");
        assert!(
            ticks.has_changed().is_err(),
            "the end of the ticks closes the clock"
        );
    }
}
