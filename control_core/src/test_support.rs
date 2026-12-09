//! What tests share. For the tests of a node's crate (feature
//! `test_support`): the log of the node the test binary runs in process
//! ([`keep_the_log`], [`logged_with`]). For this crate's loop tests: a record
//! of when a scripted loop listened, the cancel a scripted step fires, and the
//! text logged while a test runs.

#[cfg(test)]
use std::cell::{Cell, RefCell};
#[cfg(test)]
use std::future::Future;
#[cfg(test)]
use std::sync::Arc;
use std::sync::{Mutex, OnceLock};

#[cfg(test)]
use tokio::sync::oneshot;
#[cfg(test)]
use tokio::time::Instant;
use tracing::Level;
use tracing::field::{Field, Visit};
use tracing_subscriber::filter::Targets;
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};

use crate::sync::lock_ignoring_poison;

/// Every message kept since [`keep_the_log`] first ran.
fn kept() -> &'static Mutex<Vec<String>> {
    static KEPT: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    KEPT.get_or_init(|| Mutex::new(Vec::new()))
}

/// The layer that keeps each event's message.
struct Keeper;

impl<S: tracing::Subscriber> Layer<S> for Keeper {
    fn on_event(&self, event: &tracing::Event<'_>, _context: Context<'_, S>) {
        let mut message = MessageOf(String::new());
        event.record(&mut message);
        lock_ignoring_poison(kept()).push(message.0);
    }
}

/// The text of an event's `message` field.
struct MessageOf(String);

impl Visit for MessageOf {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

/// Keep the message of every event that `target` (a crate, or a module of
/// it) logs at `level` and above in this test binary from now on, the events
/// of every other target left out. A node runs in its tests' process and logs
/// through `tracing`, so one subscriber serves the whole binary: the first
/// test that reads the log installs it, and a test finds its own lines by a
/// value no other test's node logs. Every call in a binary names the same
/// target and level.
pub fn keep_the_log(target: &'static str, level: Level) {
    static INSTALLED: OnceLock<(&'static str, Level)> = OnceLock::new();
    let installed = INSTALLED.get_or_init(|| {
        tracing::subscriber::set_global_default(
            tracing_subscriber::registry()
                .with(Keeper.with_filter(Targets::new().with_target(target, level))),
        )
        .expect("the test binary installs one subscriber");
        (target, level)
    });
    assert_eq!(
        *installed,
        (target, level),
        "a test binary keeps the log of one target at one level"
    );
}

/// The messages kept so far that hold every one of `parts`.
pub fn logged_with(parts: &[&str]) -> Vec<String> {
    lock_ignoring_poison(kept())
        .iter()
        .filter(|line| parts.iter().all(|part| line.contains(part)))
        .cloned()
        .collect()
}

#[cfg(test)]
/// When a scripted loop listened for each request or message, on the test's
/// clock. A listen past the most the test expects fails the test at once, so
/// a loop that runs on past a cancel ends the test with a failure.
pub(crate) struct Listened {
    most: usize,
    pub(crate) at: RefCell<Vec<Instant>>,
}

#[cfg(test)]
impl Listened {
    pub(crate) fn at_most(most: usize) -> Self {
        Self {
            most,
            at: RefCell::default(),
        }
    }

    /// Notes one listen and gives how many there were.
    pub(crate) fn note(&self) -> usize {
        let mut listens = self.at.borrow_mut();
        listens.push(Instant::now());
        assert!(
            listens.len() <= self.most,
            "listen {} is past the {} the test expects",
            listens.len(),
            self.most
        );
        listens.len()
    }

    pub(crate) fn count(&self) -> usize {
        self.at.borrow().len()
    }
}

#[cfg(test)]
/// The sender that cancels a loop, held so a scripted step can fire it, and
/// the future the loop watches.
pub(crate) fn cancellation() -> (Cell<Option<oneshot::Sender<()>>>, impl Future<Output = ()>) {
    let (cancel, cancelled) = oneshot::channel();
    (Cell::new(Some(cancel)), async move {
        let _ = cancelled.await;
    })
}

#[cfg(test)]
pub(crate) fn cancel(sender: &Cell<Option<oneshot::Sender<()>>>) {
    if let Some(sender) = sender.take() {
        let _ = sender.send(());
    }
}

#[cfg(test)]
/// The text logged on this thread while the capture's guard lives. Every
/// test that reaches a log site a capture counts runs under a capture: a site
/// first reached on a thread with no subscriber can cache itself as never
/// logged, and a counting test then reads no line.
#[derive(Clone, Default)]
pub(crate) struct Logged(Arc<Mutex<Vec<u8>>>);

#[cfg(test)]
impl std::io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        lock_ignoring_poison(&self.0).extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
impl Logged {
    pub(crate) fn capture() -> (Self, tracing::subscriber::DefaultGuard) {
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

    pub(crate) fn lines_holding(&self, text: &str) -> usize {
        String::from_utf8_lossy(&lock_ignoring_poison(&self.0))
            .lines()
            .filter(|line| line.contains(text))
            .count()
    }
}
