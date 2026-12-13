//! What tests share: for the tests of a node's crate (feature
//! `test_support`), the log of the node the test binary runs in process
//! ([`keep_the_log`], [`logged_with`]) and the fleet its harness tests
//! script ([`fleet`]); for this crate's unit tests, the helpers of `unit`.

pub mod fleet;
#[cfg(test)]
pub(crate) mod unit;

use std::sync::{Mutex, OnceLock};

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
