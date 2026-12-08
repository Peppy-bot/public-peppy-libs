//! The time a node's control loop runs on ([`LoopTime`]): the host's, tokio's timer pacing the
//! loop ([`Pacer`](crate::pacer::Pacer)) and `Instant::now()` timing its moves, or the node's
//! clock, the clock's ticks pacing the loop and the runtime clock's readings timing its moves. A
//! tick's time is one reading ([`TickTime`]), and the readers beside the loop take their instants
//! from the same source ([`Instants`]). A loop on a clock that can step back, as a node's clock
//! does, holds the time of its last tick ([`LastTick`]): a reading before it means the clock went
//! back, and the loop's timeline starts over from that reading.

use std::time::{Duration, Instant};

use crate::node_clock::{NodeClock, RuntimeClock};

/// How often a loop on the node's clock reads the runtime clock while it waits for the runtime
/// clock to take a tick the node's clock has taken.
pub(crate) const RUNTIME_CLOCK_POLL: Duration = Duration::from_millis(1);

/// Where a loop and the readers beside it take the instants that time its moves: the host's
/// monotonic clock, or a node's runtime clock, whose instants a loop on the node's clock gives
/// ([`LoopTime::instants`]).
#[derive(Clone, Copy, Debug)]
pub enum Instants {
    /// The host's monotonic clock, `Instant::now()`.
    Host,
    /// A node's runtime clock.
    Clock(RuntimeInstants),
}

impl Instants {
    /// The instant now.
    pub fn now(&self) -> Instant {
        match self {
            Self::Host => Instant::now(),
            Self::Clock(runtime) => instant_of(runtime.epoch, (runtime.clock)().ok()),
        }
    }
}

/// The instants of a node's runtime clock `clock`, each reading in nanoseconds since the Unix
/// epoch counted on from `epoch`, the instant that stands for the Unix epoch. A clock that reads
/// no time, as a simulated domain's before its first tick, reads the epoch, as the node's clock
/// reads 0 then.
#[derive(Clone, Copy, Debug)]
pub struct RuntimeInstants {
    clock: RuntimeClock,
    epoch: Instant,
}

/// `ns`, a reading of the runtime clock in nanoseconds since the Unix epoch, as nanoseconds
/// on from the epoch: a reading before the Unix epoch lies at the epoch.
fn since_epoch(ns: i64) -> u64 {
    ns.max(0).unsigned_abs()
}

/// The instant of `reading`, a reading of the runtime clock, counted on from `epoch`: `epoch`
/// itself while the clock reads no time ([`RuntimeInstants`]).
fn instant_of(epoch: Instant, reading: Option<i64>) -> Instant {
    reading.map_or(epoch, |ns| epoch + Duration::from_nanos(since_epoch(ns)))
}

/// One tick's time: the instant that times the loop's moves, and the runtime clock's reading
/// (ns), `None` while it reads no time.
#[derive(Debug)]
pub struct TickTime {
    pub now: Instant,
    pub now_ns: Option<i64>,
}

/// The time a node's control loop runs on, with the node's runtime clock, which stamps what
/// the loop sends: the host's ([`LoopTime::host`]) or the node's clock ([`LoopTime::node`]).
#[derive(Clone, Debug)]
pub struct LoopTime(pub(crate) Form);

#[derive(Clone, Debug)]
pub(crate) enum Form {
    /// Tokio's timer paces the loop, `Instant::now()` times its moves, and `clock` stamps what
    /// it sends.
    Host { clock: RuntimeClock },
    /// The node's clock paces the loop, and the runtime clock's readings time its moves and
    /// stamp what it sends.
    Node(NodeTime),
}

impl LoopTime {
    /// The host's time: tokio's timer paces the loop, `Instant::now()` times its moves, and
    /// `clock`, the node's runtime clock, stamps what it sends.
    pub fn host(clock: RuntimeClock) -> Self {
        Self(Form::Host { clock })
    }

    /// The node's clock: the loop waits for each deadline on `ticks`, the node's clock, and
    /// each tick's time is one reading of `clock`, the runtime clock, which times its moves and
    /// stamps what it sends. The two clocks take each tick of a simulated domain on feeds of
    /// their own, and a tick of the loop starts once both have reached its deadline.
    pub fn node(clock: RuntimeClock, ticks: NodeClock) -> Self {
        Self(Form::Node(NodeTime {
            clock,
            ticks,
            epoch: Instant::now(),
        }))
    }

    /// The node's runtime clock.
    pub fn clock(&self) -> RuntimeClock {
        match &self.0 {
            Form::Host { clock } => *clock,
            Form::Node(node) => node.clock,
        }
    }

    /// Where the readers beside the loop take their instants.
    pub fn instants(&self) -> Instants {
        match &self.0 {
            Form::Host { .. } => Instants::Host,
            Form::Node(node) => node.instants(),
        }
    }

    /// The time of a tick that starts now: on the host, `Instant::now()` and the runtime clock's
    /// reading after it; on the node's clock, one reading of the runtime clock, as the instant
    /// and as its nanoseconds.
    pub fn tick_time(&self) -> TickTime {
        match &self.0 {
            Form::Host { clock } => TickTime {
                now: Instant::now(),
                now_ns: clock().ok(),
            },
            Form::Node(node) => {
                let now_ns = (node.clock)().ok();
                TickTime {
                    now: instant_of(node.epoch, now_ns),
                    now_ns,
                }
            }
        }
    }
}

/// The time of a loop's last tick on a clock that can step back, as a node's clock does. A
/// reading before it means the clock went back: the loop forgets the tick, and its timeline
/// starts over from that reading, each loop by its own rule for a timeline with no last tick.
pub struct LastTick<T>(Option<T>);

impl<T: Copy + Ord> LastTick<T> {
    /// No tick yet.
    pub const fn none() -> Self {
        Self(None)
    }

    /// A last tick at `at`.
    pub(crate) const fn at(at: T) -> Self {
        Self(Some(at))
    }

    /// The time of the last tick: none before the first, and none once the clock went back.
    pub fn time(&self) -> Option<T> {
        self.0
    }

    /// The loop ticks at `at`.
    pub fn tick(&mut self, at: T) {
        self.0 = Some(at);
    }

    /// Whether the clock, reading `now`, went back before the last tick. The loop then forgets
    /// the tick, and its timeline starts over from `now`.
    pub fn went_back(&mut self, now: T) -> bool {
        let went_back = self.0.is_some_and(|last| now < last);
        if went_back {
            self.0 = None;
        }
        went_back
    }

    /// The loop ticks on the clock's reading `now`, `None` while the clock gives no time: the
    /// reading when it lies before the last tick, the clock gone back to it
    /// ([`LastTick::went_back`]), and the reading is the last tick from here.
    pub fn went_back_to(&mut self, now: Option<T>) -> Option<T> {
        let now = now?;
        let went_back = self.went_back(now);
        self.tick(now);
        went_back.then_some(now)
    }
}

/// A loop's time on the node's clock: the runtime clock `clock`, whose readings count on from
/// `epoch`, and the node's clock `ticks`, which the loop waits on.
#[derive(Clone, Debug)]
pub(crate) struct NodeTime {
    clock: RuntimeClock,
    ticks: NodeClock,
    epoch: Instant,
}

impl NodeTime {
    /// The instants of the runtime clock, counted on from the epoch.
    pub(crate) fn instants(&self) -> Instants {
        Instants::Clock(RuntimeInstants {
            clock: self.clock,
            epoch: self.epoch,
        })
    }

    /// Resolves once the node's clock and the runtime clock both read `deadline`, or both
    /// read before `reached`, each an instant of [`NodeTime::instants`]. `reached` is the last
    /// deadline of the loop's timeline: one both clocks reached, or the runtime clock's
    /// reading where the timeline starts or re-anchors after an overrun. A clock that goes
    /// back before `reached` ends the wait once the other follows it there, and the loop
    /// starts its timeline over from the runtime clock's reading ([`LastTick::went_back`]).
    /// The node's clock is waited on until it reads the deadline or goes back before
    /// `reached`, then both clocks are read again each [`RUNTIME_CLOCK_POLL`] until one of
    /// the two holds.
    pub(crate) async fn until(&self, deadline: Instant, reached: Option<Instant>) {
        let deadline_ns = self.ns_since_epoch(deadline);
        let reached_ns = reached.map(|reached| self.ns_since_epoch(reached));
        let before_reached = |ns: u64| reached_ns.is_some_and(|reached_ns| ns < reached_ns);
        self.ticks.until_or(deadline_ns, before_reached).await;
        loop {
            let node_ns = self.ticks.now_ns();
            // A runtime clock that reads no time reads the epoch, as its instants do.
            let runtime_ns = (self.clock)().ok().map_or(0, since_epoch);
            let both_reached = node_ns >= deadline_ns && runtime_ns >= deadline_ns;
            if both_reached || (before_reached(node_ns) && before_reached(runtime_ns)) {
                return;
            }
            tokio::time::sleep(RUNTIME_CLOCK_POLL).await;
        }
    }

    /// `instant`, an instant of [`NodeTime::instants`], as nanoseconds since the Unix epoch.
    fn ns_since_epoch(&self, instant: Instant) -> u64 {
        u64::try_from(instant.duration_since(self.epoch).as_nanos()).unwrap_or(u64::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use node_test_support::{RUNTIME_NS, runtime_clock, unticked};

    /// How far the runtime clock of [`stepping_clock`] moves on at each read.
    const CLOCK_STEP: Duration = Duration::from_millis(1);

    /// A runtime clock that moves on [`CLOCK_STEP`] at each read ([`RUNTIME_NS`]).
    fn stepping_clock() -> Result<i64, String> {
        let step = i64::try_from(CLOCK_STEP.as_nanos()).expect("a step within i64 nanoseconds");
        RUNTIME_NS.set(RUNTIME_NS.get() + step);
        Ok(RUNTIME_NS.get())
    }

    // On the node's clock a tick's instant and its nanoseconds are one reading of the runtime
    // clock, which moves on at each read, and the instants of the readers beside the loop count
    // the same time: the read after the tick's lies one step of the clock past it.
    #[test]
    fn a_tick_on_the_node_clock_takes_one_reading_of_the_runtime_clock() {
        let time = LoopTime::node(stepping_clock, NodeClock::simulation().0);
        let Form::Node(node) = &time.0 else {
            panic!("a loop on the node's clock");
        };
        let tick = time.tick_time();
        let now_ns = tick.now_ns.expect("a reading");
        let since_epoch = Duration::from_nanos(u64::try_from(now_ns).expect("after the epoch"));
        assert_eq!(tick.now, node.epoch + since_epoch);
        assert_eq!(time.instants().now() - tick.now, CLOCK_STEP);
    }

    // Before its domain's first tick the runtime clock gives no time, and the loop's instants
    // read the epoch.
    #[test]
    fn before_its_first_tick_the_node_clock_reads_its_epoch() {
        let time = LoopTime::node(unticked, NodeClock::simulation().0);
        let Instants::Clock(runtime) = time.instants() else {
            panic!("the node's clock gives the runtime clock's instants");
        };
        let tick = time.tick_time();
        assert_eq!(tick.now_ns, None);
        assert_eq!(tick.now, runtime.epoch);
    }

    /// A reading of the runtime clock 5 s before the Unix epoch (ns).
    const BEFORE_THE_UNIX_EPOCH_NS: i64 = -5_000_000_000;

    fn clock_before_the_unix_epoch() -> Result<i64, String> {
        Ok(BEFORE_THE_UNIX_EPOCH_NS)
    }

    // A runtime clock that reads before the Unix epoch gives the tick that reading, and the
    // loop's instants lie at the epoch, as for a clock that reads no time.
    #[test]
    fn a_reading_before_the_unix_epoch_lies_at_the_epoch() {
        let time = LoopTime::node(clock_before_the_unix_epoch, NodeClock::simulation().0);
        let Instants::Clock(runtime) = time.instants() else {
            panic!("the node's clock gives the runtime clock's instants");
        };
        let tick = time.tick_time();
        assert_eq!(tick.now_ns, Some(BEFORE_THE_UNIX_EPOCH_NS));
        assert_eq!(tick.now, runtime.epoch);
        assert_eq!(time.instants().now(), runtime.epoch);
    }

    // A reading before the last tick is a step back of the clock, which forgets the tick; a
    // reading at or after it is none, and with no tick there is nothing to go back from.
    #[test]
    fn a_reading_before_the_last_tick_is_a_step_back_that_forgets_the_tick() {
        let mut last = LastTick::none();
        assert!(!last.went_back(5));
        last.tick(10);
        assert!(!last.went_back(10));
        assert!(!last.went_back(11));
        assert_eq!(last.time(), Some(10));
        assert!(last.went_back(9));
        assert_eq!(last.time(), None);
        assert!(!last.went_back(1));
        assert_eq!(LastTick::at(3).time(), Some(3));
    }

    // A loop that ticks on a clock's readings reads a step back once, on the tick whose reading
    // lies before the last tick's; a reading on from it, and a tick that reads no time, read
    // none.
    #[test]
    fn a_reading_before_the_last_ticks_is_the_one_step_back_the_loop_reads() {
        let mut ticks = LastTick::at(1_000);
        assert_eq!(ticks.went_back_to(Some(900)), Some(900));
        assert_eq!(ticks.went_back_to(Some(900)), None);
        assert_eq!(ticks.went_back_to(None), None);
        assert_eq!(ticks.went_back_to(Some(950)), None);
        assert_eq!(ticks.went_back_to(Some(10)), Some(10));
        assert_eq!(LastTick::none().went_back_to(Some(0)), None);
    }

    // On the host a tick's instant is the monotonic clock's, and the runtime clock gives its
    // nanoseconds.
    #[test]
    fn a_tick_on_the_host_reads_the_monotonic_clock() {
        let time = LoopTime::host(runtime_clock);
        RUNTIME_NS.set(1_500_000_000);
        let before = Instant::now();
        let tick = time.tick_time();
        assert!(before <= tick.now && tick.now <= Instant::now());
        assert_eq!(tick.now_ns, Some(1_500_000_000));
        assert!(matches!(time.instants(), Instants::Host));
    }
}
