//! What the tests of this crate and of the crates and nodes on it share, behind
//! the `testing` feature for theirs: how long a node's test rig waits in real
//! time for what the node answers, the wait within it, a wire time as
//! nanoseconds of the rig's clock, and the text logged while a test runs
//! ([`Logged`]); and what this crate's loop tests share.

use std::fmt::Display;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use crate::node_clock::ns_from_wire;
use crate::sync::lock_ignoring_poison;

#[cfg(test)]
pub(crate) mod loops;

/// How long a rig waits in real time for what the node answers: a bound on a
/// test that fails.
pub const ANSWER_BUDGET: Duration = Duration::from_secs(30);

/// `answer`, which `what` names, within [`ANSWER_BUDGET`] of real time.
///
/// # Panics
///
/// When `answer` is not ready within [`ANSWER_BUDGET`], naming `what`.
pub async fn within<T>(what: impl Display, answer: impl Future<Output = T>) -> T {
    tokio::time::timeout(ANSWER_BUDGET, answer)
        .await
        .unwrap_or_else(|_| panic!("the rig waited {ANSWER_BUDGET:?} for {what}"))
}

/// A wire time as nanoseconds of the rig's clock.
///
/// # Panics
///
/// On a time no stamp holds.
pub fn ns(time: SystemTime) -> i64 {
    ns_from_wire(time).expect("a time of the rig's clock")
}

/// The text logged on this thread while the capture's guard lives. Every
/// test that reaches a log site a capture counts runs under a capture: a site
/// first reached on a thread with no subscriber can cache itself as never
/// logged, and a counting test then reads no line.
#[derive(Clone, Default)]
pub struct Logged(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        lock_ignoring_poison(&self.0).extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Logged {
    /// The capture of what is logged on this thread until the guard drops.
    pub fn capture() -> (Self, tracing::subscriber::DefaultGuard) {
        let logged = Self::default();
        let writer = logged.clone();
        let guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_writer(move || writer.clone())
                .with_ansi(false)
                .finish(),
        );
        (logged, guard)
    }

    /// How many lines logged so far hold `text`.
    pub fn lines_holding(&self, text: &str) -> usize {
        String::from_utf8_lossy(&lock_ignoring_poison(&self.0))
            .lines()
            .filter(|line| line.contains(text))
            .count()
    }
}

#[cfg(test)]
mod tests {
    use std::time::UNIX_EPOCH;

    use super::*;
    use crate::node_clock::wire_from_ns;

    /// The granularity of tokio's timer, which rounds each deadline up to it: an answer this
    /// far inside the budget is due on an earlier tick of the timer than the budget's end.
    const TIMER_GRANULARITY: Duration = Duration::from_millis(1);

    #[tokio::test(start_paused = true)]
    async fn an_answer_within_the_budget_is_given() {
        let answer = async {
            tokio::time::sleep(ANSWER_BUDGET - TIMER_GRANULARITY).await;
            7
        };
        assert_eq!(within("the answer", answer).await, 7);
    }

    #[tokio::test(start_paused = true)]
    #[should_panic(expected = "the rig waited 30s for the lift's result")]
    async fn an_answer_that_never_comes_fails_the_test_naming_it() {
        within("the lift's result", std::future::pending::<()>()).await;
    }

    #[test]
    fn a_wire_time_reads_as_the_nanoseconds_it_was_made_from() {
        let time_ns = 1_020_000_000;
        assert_eq!(ns(wire_from_ns(time_ns)), time_ns);
    }

    #[test]
    #[should_panic(expected = "a time of the rig's clock")]
    fn a_time_before_the_clocks_origin_fails_the_test() {
        ns(UNIX_EPOCH - Duration::from_nanos(1));
    }
}
