//! The setpoints drive_link's leader sends: the stream of the controls toward the driven
//! base, and the release burst of zeros that ends it.
//!
//! At each step the leader names the setpoint it wants streamed now and the pair it goes to,
//! or none. The stream sends that pair its setpoint at once and then every 0.05 s while it is
//! wanted. When a pair that got the stream stops getting it, it gets the release burst while
//! it stays paired, and a stream to it ends its burst. A burst toward a base that reports a
//! hold runs on through the hold.
//!
//! The stream also tells when drive_link's window of the last setpoint it sent ends, a zero
//! of a burst included, with one step of the leader's loop for the setpoint's transit
//! ([`window_ends_ns`]): through that time the base it went to counts the leader as
//! streaming, and refuses a goal that waits on the leader's silence (`leader_streaming`).

use crate::drive_link;
use crate::twist::PlanarTwist;

/// A step of the stream (ns): base_state's limiter steps at least every 0.05 s, so a setpoint
/// every 0.05 s, 20 Hz, reaches each step of the slowest loop it allows.
const STEP_NS: i64 = 50_000_000;
/// The release burst: zeros for 0.25 s (ns) and at least [`BURST_SETPOINTS`] of them, so that
/// one lost setpoint cannot lose the stop, as xr_commander's release burst of an arm.
const BURST_NS: i64 = 250_000_000;
const BURST_SETPOINTS: u32 = 3;

/// The stream toward one pair: the setpoint after the last is due at `due_ns`.
#[derive(Debug)]
struct Streaming<P> {
    to: P,
    due_ns: i64,
}

/// The release burst toward one pair: started at `started_ns`, `sent` zeros so far, the next
/// due at `due_ns`.
#[derive(Debug)]
struct Burst<P> {
    to: P,
    started_ns: i64,
    sent: u32,
    due_ns: i64,
}

impl<P> Burst<P> {
    fn done(&self, now_ns: i64) -> bool {
        self.sent >= BURST_SETPOINTS && now_ns - self.started_ns >= BURST_NS
    }
}

/// The step after a setpoint due at `due_ns` that left at `now_ns`: one step on, or one step
/// after `now_ns` once the stream fell a step behind.
fn next_due(due_ns: i64, now_ns: i64) -> i64 {
    let next_ns = due_ns + STEP_NS;
    if next_ns > now_ns {
        next_ns
    } else {
        now_ns + STEP_NS
    }
}

/// A leader's stream and its bursts, each toward a pair `P`.
#[derive(Debug)]
pub struct Stream<P> {
    streaming: Option<Streaming<P>>,
    /// The bursts under way, one per pair at most.
    bursts: Vec<Burst<P>>,
    /// When the last setpoint left, to any pair; none before the first.
    last_sent_ns: Option<i64>,
}

impl<P> Default for Stream<P> {
    fn default() -> Self {
        Self {
            streaming: None,
            bursts: Vec::new(),
            last_sent_ns: None,
        }
    }
}

/// When drive_link's window of a leader's own stream ends (ns), its last setpoint sent at
/// `last_sent_ns` from a loop that steps every `loop_step_ns`: the send plus
/// [`drive_link::WINDOW_NS`] plus one step of the loop. The base counts the window from the
/// setpoint's arrival, as twist_mux 4.5.1 counts an input's timeout from the arrival of its
/// newest message (topic_handle.hpp:108-112, 195-197), and the setpoint arrives after the
/// leader sent it: the leader's first step past the bare window still counts it as streaming,
/// and its next step does not.
pub fn window_ends_ns(last_sent_ns: i64, loop_step_ns: i64) -> i64 {
    last_sent_ns
        .saturating_add(drive_link::WINDOW_NS)
        .saturating_add(loop_step_ns)
}

impl<P> Stream<P> {
    /// When drive_link's window of the leader's own stream ends (ns), [`window_ends_ns`] of
    /// the last setpoint sent, to any pair and a zero of a burst included, from the leader's
    /// loop that steps every `loop_step_ns`; none before the first. The stream is live through
    /// that time and has passed its window after it.
    pub fn window_ends_ns(&self, loop_step_ns: i64) -> Option<i64> {
        self.last_sent_ns
            .map(|sent_ns| window_ends_ns(sent_ns, loop_step_ns))
    }
}

impl<P: Clone + PartialEq> Stream<P> {
    /// One step at `now_ns`, `wanted` the setpoint the leader wants streamed now with the
    /// pair it goes to, and `paired` whether a pair is still paired: each setpoint to send
    /// now, with the pair it goes to.
    pub fn step(
        &mut self,
        now_ns: i64,
        wanted: Option<(P, PlanarTwist)>,
        paired: impl Fn(&P) -> bool,
    ) -> Vec<(P, PlanarTwist)> {
        let wanted_to = wanted.as_ref().map(|(to, _)| to);

        // A stream that goes elsewhere now ends with the burst.
        if let Some(ended) = self
            .streaming
            .take_if(|streaming| Some(&streaming.to) != wanted_to)
        {
            self.bursts.push(Burst {
                to: ended.to,
                started_ns: now_ns,
                sent: 0,
                due_ns: now_ns,
            });
        }
        // A burst gives way to a stream to its own pair, and ends with its pair.
        self.bursts
            .retain(|burst| Some(&burst.to) != wanted_to && paired(&burst.to));

        let mut sent = Vec::new();
        if let Some((to, setpoint)) = wanted {
            let due_ns = self
                .streaming
                .as_ref()
                .map_or(now_ns, |streaming| streaming.due_ns);
            let due_now = now_ns >= due_ns;
            self.streaming = Some(Streaming {
                to: to.clone(),
                due_ns: if due_now {
                    next_due(due_ns, now_ns)
                } else {
                    due_ns
                },
            });
            if due_now {
                sent.push((to, setpoint));
            }
        }
        for burst in self
            .bursts
            .iter_mut()
            .filter(|burst| now_ns >= burst.due_ns)
        {
            sent.push((burst.to.clone(), PlanarTwist::ZERO));
            burst.sent += 1;
            burst.due_ns = next_due(burst.due_ns, now_ns);
        }
        self.bursts.retain(|burst| !burst.done(now_ns));
        if !sent.is_empty() {
            self.last_sent_ns = Some(now_ns);
        }
        sent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;
    const FORWARD: [f64; 3] = [0.5, 0.0, 0.0];
    const ZERO: [f64; 3] = [0.0; 3];

    /// One setpoint sent: its pair, when (ms) and its axes.
    type Sent = (&'static str, i64, [f64; 3]);

    /// Steps `stream` every `poll_ms` from `from_ms` to `until_ms`, the leader wanting
    /// forward toward `wanted` (none for `None`), every pair in `paired` still paired.
    fn run(
        stream: &mut Stream<&'static str>,
        (from_ms, until_ms, poll_ms): (i64, i64, i64),
        wanted: Option<&'static str>,
        paired: &[&'static str],
    ) -> Vec<Sent> {
        let forward = PlanarTwist::new(0.5, 0.0, 0.0).unwrap();
        (from_ms..until_ms)
            .step_by(usize::try_from(poll_ms).unwrap())
            .flat_map(|at_ms| {
                stream
                    .step(at_ms * MS, wanted.map(|to| (to, forward)), |pair| {
                        paired.contains(pair)
                    })
                    .into_iter()
                    .map(move |(to, setpoint)| (to, at_ms, setpoint.axes()))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn a_wanted_setpoint_streams_at_once_and_every_twentieth_of_a_second() {
        let mut stream = Stream::default();
        let streamed = run(&mut stream, (0, 200, 10), Some("alpha"), &["alpha"]);
        assert_eq!(
            streamed,
            [0, 50, 100, 150].map(|at_ms| ("alpha", at_ms, FORWARD))
        );
    }

    #[test]
    fn a_stream_behind_by_a_step_goes_on_a_step_after_its_late_setpoint() {
        let mut stream = Stream::default();
        let streamed = run(&mut stream, (0, 400, 130), Some("alpha"), &["alpha"]);
        assert_eq!(
            streamed,
            [0, 130, 260, 390].map(|at_ms| ("alpha", at_ms, FORWARD))
        );
    }

    #[test]
    fn a_stream_that_ends_sends_zeros_every_twentieth_of_a_second_for_a_quarter_second() {
        let mut stream = Stream::default();
        run(&mut stream, (0, 100, 10), Some("alpha"), &["alpha"]);
        let released = run(&mut stream, (100, 1_000, 10), None, &["alpha"]);
        assert_eq!(
            released,
            [100, 150, 200, 250, 300, 350].map(|at_ms| ("alpha", at_ms, ZERO))
        );
    }

    #[test]
    fn a_burst_sends_three_zeros_however_slow_the_steps() {
        let mut stream = Stream::default();
        run(&mut stream, (0, 100, 10), Some("alpha"), &["alpha"]);
        let released = run(&mut stream, (400, 1_600, 300), None, &["alpha"]);
        assert_eq!(
            released,
            [400, 700, 1_000].map(|at_ms| ("alpha", at_ms, ZERO))
        );
    }

    #[test]
    fn a_stream_to_another_pair_bursts_the_first_and_a_stream_back_ends_its_burst() {
        let mut stream = Stream::default();
        let both = ["alpha", "bravo"];
        run(&mut stream, (0, 100, 50), Some("alpha"), &both);
        assert_eq!(
            run(&mut stream, (100, 160, 50), Some("bravo"), &both),
            [
                ("bravo", 100, FORWARD),
                ("alpha", 100, ZERO),
                ("bravo", 150, FORWARD),
                ("alpha", 150, ZERO),
            ]
        );
        // Back to alpha: alpha's burst ends, its stream starts at once, and bravo bursts.
        assert_eq!(
            run(&mut stream, (160, 170, 10), Some("alpha"), &both),
            [("alpha", 160, FORWARD), ("bravo", 160, ZERO)]
        );
    }

    // drive_link's window ends its length and one step of the leader's loop after the last
    // setpoint sent: a step that sends nothing leaves the end where it is, and the burst's
    // last zero moves it on.
    #[test]
    fn the_window_ends_drive_links_window_after_the_last_setpoint_sent_the_bursts_included() {
        const LOOP_STEP_NS: i64 = 10 * MS;
        let mut stream = Stream::default();
        assert_eq!(
            stream.window_ends_ns(LOOP_STEP_NS),
            None,
            "none before any setpoint"
        );
        run(&mut stream, (0, 100, 10), Some("alpha"), &["alpha"]);
        assert_eq!(
            stream.window_ends_ns(LOOP_STEP_NS),
            Some(50 * MS + drive_link::WINDOW_NS + LOOP_STEP_NS)
        );
        let released = run(&mut stream, (100, 1_000, 10), None, &["alpha"]);
        assert_eq!(released.last(), Some(&("alpha", 350, ZERO)));
        assert_eq!(
            stream.window_ends_ns(LOOP_STEP_NS),
            Some(350 * MS + drive_link::WINDOW_NS + LOOP_STEP_NS)
        );
    }

    // The window's end saturates at the ends of the timeline's nanoseconds.
    #[test]
    fn the_windows_end_saturates() {
        assert_eq!(window_ends_ns(i64::MAX - 1, 10 * MS), i64::MAX);
    }

    #[test]
    fn a_burst_ends_with_its_pair() {
        let mut stream = Stream::default();
        run(&mut stream, (0, 100, 50), Some("alpha"), &["alpha"]);
        assert_eq!(
            run(&mut stream, (100, 110, 10), None, &["alpha"]),
            [("alpha", 100, ZERO)]
        );
        assert_eq!(run(&mut stream, (110, 1_000, 10), None, &[]), []);
    }
}
