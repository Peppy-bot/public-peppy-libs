//! Fixed-rate pacing for the control loop, on the host's time or a node's clock
//! ([`LoopTime`]), with overrun accounting.

use std::ops::{Add, Sub};
use std::time::{Duration, Instant};

use crate::loop_time::{Form, LastTick, LoopTime, NodeTime};
use crate::throttle::Throttle;

use tracing::warn;

use thiserror::Error;

/// A pacer needs a period to pace to.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("pacer period must be non-zero")]
pub struct ZeroPacerPeriod;

/// How often [`Pacer`] reports accumulated overruns, so a chronically overloaded
/// loop is loud in the log without flooding it at the control rate.
const OVERRUN_REPORT_PERIOD: Duration = Duration::from_secs(1);

/// An overrun tally due for reporting: how many control-loop overruns
/// accumulated since the last report, and the worst lateness among them.
#[derive(Debug, PartialEq)]
struct OverrunReport {
    count: u32,
    worst: Duration,
}

/// Paces the control loop against an absolute timeline and reports overruns. The
/// deadline advances by exactly one period per tick, so the ~1 ms overshoot every
/// `tokio::time::sleep` incurs is corrected on the next cycle instead of
/// accumulating. A tick that finishes past its deadline is an overrun: the
/// timeline re-anchors to now (the next cycle starts immediately rather than
/// bursting to catch up) and the overrun is tallied for the periodic report.
/// On a node's clock the one rule holds on the clock's time. A clock that jumps
/// several periods between two ticks runs one tick at once at its reading, and the
/// timeline re-anchors there. A jump during the wait ends the wait: the tick it
/// woke runs, then one overrun tick at once, and the timeline re-anchors at that
/// tick's reading. The wait for a deadline ends once both clocks read it, or both read
/// before the timeline's last deadline, a step back, which starts the timeline over
/// ([`LastTick`]): the next deadline lies one period past the runtime clock's reading.
/// A runtime clock that steps back before the pacer schedules the next tick sets that
/// tick's deadline one period past its reading, and the wait ends once both clocks read
/// it. A node's clock that steps back first, before the schedule, and either clock that
/// steps back first during the wait end the wait once the other follows it.
pub struct Pacer(Pacing);

/// The timeline of a pacer, and what it waits on for each deadline.
enum Pacing {
    /// Tokio's timer.
    Host(Timeline<tokio::time::Instant>),
    /// The node's clock, the timeline on the runtime clock's instants.
    Node {
        time: NodeTime,
        timeline: Timeline<Instant>,
    },
}

impl Pacer {
    /// Create a pacer ticking at `period` on tokio's timer, its first deadline one
    /// period past now, or [`ZeroPacerPeriod`] if the period is zero: a zero period
    /// makes every tick an overrun, so `pace()` would spin without awaiting.
    pub fn new(period: Duration) -> Result<Self, ZeroPacerPeriod> {
        let period = nonzero(period)?;
        Ok(Self(Pacing::Host(Timeline::new(
            tokio::time::Instant::now(),
            period,
        ))))
    }

    /// Create a pacer ticking at `period` on `time`, as [`Pacer::new`] creates one
    /// on tokio's timer; on a node's clock its first deadline lies one period past
    /// the runtime clock's reading now.
    pub fn on(period: Duration, time: &LoopTime) -> Result<Self, ZeroPacerPeriod> {
        let Form::Node(node) = &time.0 else {
            return Self::new(period);
        };
        let period = nonzero(period)?;
        Ok(Self(Pacing::Node {
            time: node.clone(),
            timeline: Timeline::new(node.instants().now(), period),
        }))
    }

    /// Wait until the next tick deadline, tallying an overrun (and re-anchoring)
    /// when the loop body already blew past it: on the host, a sleep on tokio's
    /// timer; on a node's clock, a wait until the node's clock and the runtime
    /// clock both read the deadline.
    pub async fn pace(&mut self) {
        match &mut self.0 {
            Pacing::Host(timeline) => {
                if let Some(deadline) = timeline.schedule(tokio::time::Instant::now()) {
                    tokio::time::sleep_until(deadline).await;
                }
                timeline.report_overruns();
            }
            Pacing::Node { time, timeline } => {
                let now = time.instants().now();
                let reached = timeline.last_reached(now);
                if let Some(deadline) = timeline.schedule(now) {
                    time.until(deadline, reached).await;
                }
                timeline.report_overruns();
            }
        }
    }
}

/// `period`, or [`ZeroPacerPeriod`] for a period of zero.
fn nonzero(period: Duration) -> Result<Duration, ZeroPacerPeriod> {
    if period.is_zero() {
        return Err(ZeroPacerPeriod);
    }
    Ok(period)
}

/// The deadlines of a loop's ticks, one period apart on an absolute timeline of
/// instants `T`, and the overruns tallied since the last report.
struct Timeline<T> {
    /// The deadline of the tick the loop waits for or ran last, which the next
    /// lies one period past.
    last_deadline: LastTick<T>,
    period: Duration,
    overruns: u32,
    worst_late: Duration,
    /// Rate gate for the overrun report, so a loop overrunning every tick
    /// reports periodically rather than at tick rate.
    report_gate: Throttle,
}

impl<T> Timeline<T>
where
    T: Copy + Ord + Add<Duration, Output = T> + Sub<Output = Duration>,
{
    /// A timeline whose first deadline lies one `period` past `start`.
    fn new(start: T, period: Duration) -> Self {
        Self {
            last_deadline: LastTick::at(start),
            period,
            overruns: 0,
            worst_late: Duration::ZERO,
            report_gate: Throttle::started_at(OVERRUN_REPORT_PERIOD, Instant::now()),
        }
    }

    /// The timeline's last deadline, its start or its re-anchor after an overrun among
    /// them, as the clock reads `now`: none once `now` lies before it, a clock that went
    /// back, which starts the timeline over ([`LastTick::went_back`]).
    fn last_reached(&mut self, now: T) -> Option<T> {
        self.last_deadline.went_back(now);
        self.last_deadline.time()
    }

    /// Advance the deadline by one period: the deadline to sleep until (the tick is
    /// on time when `now` is at or before it), or `None` on an overrun (`now` is
    /// already past it), in which case the overrun is tallied and the timeline
    /// re-anchors to `now`. A clock that went back before the last deadline starts
    /// the timeline over ([`LastTick::went_back`]): the deadline lies one period
    /// past `now`.
    fn schedule(&mut self, now: T) -> Option<T> {
        let next_tick = self.last_reached(now).unwrap_or(now) + self.period;
        if next_tick >= now {
            self.last_deadline.tick(next_tick);
            return Some(next_tick);
        }
        self.overruns += 1;
        self.worst_late = self.worst_late.max(now - next_tick);
        self.last_deadline.tick(now);
        None
    }

    /// Log the overruns tallied, once the report interval has elapsed on the host's
    /// clock.
    fn report_overruns(&mut self) {
        if let Some(OverrunReport { count, worst }) = self.due_report(Instant::now()) {
            warn!(
                "{count} control-loop overrun(s) since last report (period {:?}, worst {worst:?} late)",
                self.period,
            );
        }
    }

    /// The overrun tally to report, if any overruns accumulated and the report
    /// interval has elapsed; resets the tally. `None` otherwise.
    fn due_report(&mut self, now: Instant) -> Option<OverrunReport> {
        if self.overruns == 0 || !self.report_gate.admit_at(now) {
            return None;
        }
        let report = OverrunReport {
            count: self.overruns,
            worst: self.worst_late,
        };
        self.overruns = 0;
        self.worst_late = Duration::ZERO;
        Some(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;
    use std::pin::pin;
    use std::task::{Context, Waker};

    use crate::loop_time::RUNTIME_CLOCK_POLL;
    use crate::node_clock::{NodeClock, TickFeed};

    const PERIOD: Duration = Duration::from_millis(10);

    /// The runtime clock's reading at 1 s.
    const ONE_SECOND_NS: i64 = 1_000_000_000;

    thread_local! {
        /// The runtime clock of a test (ns), which each test sets on its own thread.
        static RUNTIME_NS: Cell<i64> = const { Cell::new(0) };
    }

    /// The runtime clock of a test ([`RUNTIME_NS`]).
    fn runtime_clock() -> Result<i64, String> {
        Ok(RUNTIME_NS.get())
    }

    /// The node's clock and the runtime clock of a simulated domain, both at `start_ns`,
    /// the loop's time on them, and the feed of the node's clock.
    fn node_time_at(start_ns: i64) -> (LoopTime, TickFeed) {
        let (ticks, feed) = NodeClock::simulation();
        let time = LoopTime::node(runtime_clock, ticks);
        tick(&feed, start_ns);
        (time, feed)
    }

    /// The domain ticks at `ns`: the runtime clock reads it, then the node's clock.
    fn tick(feed: &TickFeed, ns: i64) {
        RUNTIME_NS.set(ns);
        node_clock_ticks(feed, ns);
    }

    /// The node's clock ticks at `ns`, the runtime clock reading what it read.
    fn node_clock_ticks(feed: &TickFeed, ns: i64) {
        feed.tick(u64::try_from(ns).expect("a time after the Unix epoch"));
    }

    /// `period` as nanoseconds of the clocks.
    fn ns_of(period: Duration) -> i64 {
        i64::try_from(period.as_nanos()).expect("a period within i64 nanoseconds")
    }

    /// Poll `pace` once, on a waker that wakes nothing: whether it is ready now.
    fn ready_now<F: Future>(pace: std::pin::Pin<&mut F>) -> bool {
        pace.poll(&mut Context::from_waker(Waker::noop()))
            .is_ready()
    }

    // On the host a tick waits for its deadline on tokio's timer: one period of it.
    #[tokio::test(start_paused = true)]
    async fn on_the_host_a_tick_waits_one_period_of_tokios_timer() {
        let mut pacer = Pacer::new(PERIOD).expect("a period");
        let start = tokio::time::Instant::now();
        pacer.pace().await;
        assert_eq!(tokio::time::Instant::now() - start, PERIOD);
    }

    // On the node's clock a tick is due once the clock reaches its deadline, one period past
    // the clock's time when the pacer started, and no time of tokio's timer passes.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_tick_is_due_once_the_clock_reaches_its_deadline() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        let start = tokio::time::Instant::now();
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, ONE_SECOND_NS + ns_of(PERIOD) - 1);
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, ONE_SECOND_NS + ns_of(PERIOD));
        assert!(ready_now(pace.as_mut()));
        assert_eq!(tokio::time::Instant::now(), start);
    }

    // A clock that jumps several periods between two ticks runs one tick at once and
    // re-anchors there, as an overrun on the host does: the next tick is due one period past
    // the jump.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_clock_that_jumps_runs_one_tick_and_re_anchors() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        let jumped_ns = ONE_SECOND_NS + 3 * ns_of(PERIOD) + ns_of(PERIOD) / 2;
        tick(&feed, jumped_ns);
        assert!(ready_now(pin!(pacer.pace())));
        let mut pace = pin!(pacer.pace());
        tick(&feed, jumped_ns + ns_of(PERIOD) - 1);
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, jumped_ns + ns_of(PERIOD));
        assert!(ready_now(pace.as_mut()));
    }

    // A clock that jumps several periods during the wait wakes the tick it waited for, then
    // runs one overrun tick at once and re-anchors there: the next tick is due one period past
    // the jump.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_jump_during_the_wait_runs_the_woken_tick_then_one_overrun_tick() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        let jumped_ns = ONE_SECOND_NS + 3 * ns_of(PERIOD) + ns_of(PERIOD) / 2;
        {
            let mut pace = pin!(pacer.pace());
            assert!(!ready_now(pace.as_mut()));
            tick(&feed, jumped_ns);
            assert!(
                ready_now(pace.as_mut()),
                "the jump wakes the tick it waited for"
            );
        }
        assert!(ready_now(pin!(pacer.pace())), "one overrun tick at once");
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, jumped_ns + ns_of(PERIOD) - 1);
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, jumped_ns + ns_of(PERIOD));
        assert!(ready_now(pace.as_mut()));
    }

    // A tick the node's clock has reached waits until the runtime clock takes it too.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_tick_waits_for_the_runtime_clock_to_take_its_deadline() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        let deadline_ns = ONE_SECOND_NS + ns_of(PERIOD);
        node_clock_ticks(&feed, deadline_ns);
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        RUNTIME_NS.set(deadline_ns);
        tokio::time::advance(RUNTIME_CLOCK_POLL).await;
        assert!(ready_now(pace.as_mut()));
    }

    // A clock that steps back between two ticks starts the timeline over: the next tick is due
    // one period past the clock's reading, and the deadline it stepped back from is gone.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_step_back_between_ticks_starts_the_timeline_over() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        tick(&feed, ONE_SECOND_NS + ns_of(PERIOD));
        assert!(ready_now(pin!(pacer.pace())));
        let back_ns = ONE_SECOND_NS - 10 * ns_of(PERIOD);
        tick(&feed, back_ns);
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD) - 1);
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD));
        assert!(ready_now(pace.as_mut()));
    }

    // A clock that steps back while a tick waits for its deadline ends the wait at once, and
    // the next tick is due one period past the clock's reading.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_step_back_during_the_wait_ends_it() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        let back_ns = ONE_SECOND_NS - 10 * ns_of(PERIOD);
        {
            let mut pace = pin!(pacer.pace());
            assert!(!ready_now(pace.as_mut()));
            tick(&feed, back_ns);
            assert!(ready_now(pace.as_mut()));
        }
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD) - 1);
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD));
        assert!(ready_now(pace.as_mut()));
    }

    // A tick the node's clock has reached, waiting for the runtime clock to take it, waits on
    // once the node's clock steps back, until the runtime clock follows it back.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_step_back_while_the_runtime_clock_lags_waits_for_it_to_follow() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        node_clock_ticks(&feed, ONE_SECOND_NS + ns_of(PERIOD));
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        let back_ns = ONE_SECOND_NS - 10 * ns_of(PERIOD);
        node_clock_ticks(&feed, back_ns);
        tokio::time::advance(RUNTIME_CLOCK_POLL).await;
        assert!(!ready_now(pace.as_mut()));
        RUNTIME_NS.set(back_ns);
        tokio::time::advance(RUNTIME_CLOCK_POLL).await;
        assert!(ready_now(pace.as_mut()));
    }

    // A runtime clock that steps back during the wait before the node's clock does keeps the
    // tick waiting, also once the node's clock reads the deadline, until the node's clock
    // follows it back; that tick runs at once, and the next is due one period past the
    // runtime clock's reading.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_step_back_of_the_runtime_clock_first_waits_for_the_node_clock() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        tick(&feed, ONE_SECOND_NS + ns_of(PERIOD));
        assert!(ready_now(pin!(pacer.pace())));
        let back_ns = ONE_SECOND_NS - 10 * ns_of(PERIOD);
        {
            let mut pace = pin!(pacer.pace());
            assert!(!ready_now(pace.as_mut()));
            RUNTIME_NS.set(back_ns);
            tokio::time::advance(RUNTIME_CLOCK_POLL).await;
            assert!(
                !ready_now(pace.as_mut()),
                "the node's clock reads the time before"
            );
            node_clock_ticks(&feed, ONE_SECOND_NS + 2 * ns_of(PERIOD));
            tokio::time::advance(RUNTIME_CLOCK_POLL).await;
            assert!(
                !ready_now(pace.as_mut()),
                "the node's clock reads the deadline, the runtime clock before it"
            );
            node_clock_ticks(&feed, back_ns);
            tokio::time::advance(RUNTIME_CLOCK_POLL).await;
            assert!(ready_now(pace.as_mut()), "the node's clock followed");
        }
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD) - 1);
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD));
        assert!(ready_now(pace.as_mut()));
    }

    // A node's clock that steps back between two ticks before the runtime clock does keeps the
    // next tick waiting until the runtime clock follows it back; that tick runs at once, and
    // the next is due one period past the runtime clock's reading.
    #[tokio::test(start_paused = true)]
    async fn on_the_node_clock_a_step_back_of_the_node_clock_first_waits_for_the_runtime_clock() {
        let (time, feed) = node_time_at(ONE_SECOND_NS);
        let mut pacer = Pacer::on(PERIOD, &time).expect("a period");
        tick(&feed, ONE_SECOND_NS + ns_of(PERIOD));
        assert!(ready_now(pin!(pacer.pace())));
        let back_ns = ONE_SECOND_NS - 10 * ns_of(PERIOD);
        node_clock_ticks(&feed, back_ns);
        {
            let mut pace = pin!(pacer.pace());
            assert!(!ready_now(pace.as_mut()));
            tokio::time::advance(RUNTIME_CLOCK_POLL).await;
            assert!(
                !ready_now(pace.as_mut()),
                "the runtime clock reads the time before"
            );
            RUNTIME_NS.set(back_ns);
            tokio::time::advance(RUNTIME_CLOCK_POLL).await;
            assert!(ready_now(pace.as_mut()), "the runtime clock followed");
        }
        let mut pace = pin!(pacer.pace());
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD) - 1);
        assert!(!ready_now(pace.as_mut()));
        tick(&feed, back_ns + ns_of(PERIOD));
        assert!(ready_now(pace.as_mut()));
    }

    fn timeline_at(
        start: tokio::time::Instant,
        report_epoch: Instant,
    ) -> Timeline<tokio::time::Instant> {
        Timeline {
            last_deadline: LastTick::at(start),
            period: PERIOD,
            overruns: 0,
            worst_late: Duration::ZERO,
            report_gate: Throttle::started_at(OVERRUN_REPORT_PERIOD, report_epoch),
        }
    }

    #[test]
    fn new_rejects_a_zero_period() {
        assert!(matches!(Pacer::new(Duration::ZERO), Err(ZeroPacerPeriod)));
        let (time, _feed) = node_time_at(ONE_SECOND_NS);
        assert!(matches!(
            Pacer::on(Duration::ZERO, &time),
            Err(ZeroPacerPeriod)
        ));
    }

    #[test]
    fn schedule_keeps_absolute_timeline() {
        let start = tokio::time::Instant::now();
        let mut p = timeline_at(start, Instant::now());
        // On-time ticks: deadlines land exactly one period apart, regardless of
        // where within the cycle the tick finishes (sleep overshoot corrects).
        assert_eq!(p.schedule(start), Some(start + PERIOD));
        assert_eq!(
            p.schedule(start + PERIOD + PERIOD / 2),
            Some(start + 2 * PERIOD)
        );
        assert_eq!(p.overruns, 0);
    }

    #[test]
    fn schedule_treats_an_exact_deadline_as_on_time() {
        let start = tokio::time::Instant::now();
        let mut p = timeline_at(start, Instant::now());
        // The tick finishes exactly on the deadline (now == next_tick after the
        // one-period advance): on time, not an overrun.
        assert_eq!(p.schedule(start + PERIOD), Some(start + PERIOD));
        assert_eq!(p.overruns, 0);
    }

    #[test]
    fn schedule_tallies_overrun_and_reanchors() {
        let start = tokio::time::Instant::now();
        let mut p = timeline_at(start, Instant::now());
        // The tick finishes half a period past its deadline: no sleep, tallied,
        // and the timeline restarts from the late finish.
        let late_finish = start + PERIOD + PERIOD / 2;
        assert_eq!(p.schedule(late_finish), None);
        assert_eq!(p.overruns, 1);
        assert_eq!(p.worst_late, PERIOD / 2);
        assert_eq!(p.schedule(late_finish), Some(late_finish + PERIOD));
    }

    #[test]
    fn schedule_starts_the_timeline_over_from_a_clock_that_went_back() {
        let start = tokio::time::Instant::now();
        let mut p = timeline_at(start + 10 * PERIOD, Instant::now());
        // The clock reads before the last deadline: the next deadline lies one period past
        // its reading, and no overrun is tallied.
        let back = start + 2 * PERIOD;
        assert_eq!(p.schedule(back), Some(back + PERIOD));
        assert_eq!(p.overruns, 0);
        assert_eq!(p.schedule(back + PERIOD), Some(back + 2 * PERIOD));
    }

    #[test]
    fn schedule_keeps_worst_lateness() {
        let start = tokio::time::Instant::now();
        let mut p = timeline_at(start, Instant::now());
        let late_finish = start + PERIOD + PERIOD / 2;
        assert_eq!(p.schedule(late_finish), None);
        assert_eq!(p.schedule(late_finish + PERIOD + PERIOD / 4), None);
        assert_eq!(p.overruns, 2);
        assert_eq!(p.worst_late, PERIOD / 2);
    }

    #[test]
    fn due_report_only_after_interval_with_overruns() {
        let start = tokio::time::Instant::now();
        let t0 = Instant::now();
        let mut p = timeline_at(start, t0);

        // No overruns: nothing to report even after the interval.
        assert_eq!(p.due_report(t0 + OVERRUN_REPORT_PERIOD), None);

        p.schedule(start + 2 * PERIOD); // one overrun
        // Interval not yet elapsed: deferred.
        assert_eq!(p.due_report(t0 + OVERRUN_REPORT_PERIOD / 2), None);
        // Interval elapsed: tally returned and reset.
        assert_eq!(
            p.due_report(t0 + OVERRUN_REPORT_PERIOD),
            Some(OverrunReport {
                count: 1,
                worst: PERIOD
            })
        );
        assert_eq!(p.overruns, 0);
        assert_eq!(p.due_report(t0 + 2 * OVERRUN_REPORT_PERIOD), None);
    }
}
