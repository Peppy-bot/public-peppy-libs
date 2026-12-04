//! What a node's generated crates hold that the macros of this crate and of
//! the crates on it name, as the tests that expand those macros stand them
//! in: the generated crate's error and result, the processor of the instance
//! the runtime bound the node to, the node's stop, the cause of a goal's
//! cancel, how an action's handler decided a goal, and the constants those
//! tests share. Each test names these at its root, where the macros reach them
//! by the paths `::peppygen` and `::peppylib`.

use std::fmt;
use std::sync::Arc;

use tokio::sync::watch;

/// The generated crate's error.
#[derive(Debug)]
pub enum Error {
    /// The runtime refused the declare of the publisher of this topic.
    Refused(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(topic) => write!(f, "the runtime refused the publisher of {topic}"),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// The core node of the instance the runtime bound a node to.
pub const BOUND_CORE_NODE: &str = "core";

/// The instance id of the instance the runtime bound a node to.
pub const BOUND_INSTANCE_ID: &str = "instance";

/// The node's processor: the instance the runtime bound the node to.
pub struct Processor;

impl Processor {
    pub fn bound_core_node(&self) -> &str {
        BOUND_CORE_NODE
    }

    pub fn bound_instance_id(&self) -> &str {
        BOUND_INSTANCE_ID
    }
}

/// The node's stop: a test raises it, or the test's node: a service of it once
/// it has answered every request queued on it, or the end of its clock's ticks.
/// Clones share it.
#[derive(Clone)]
pub struct CancellationToken(Arc<watch::Sender<bool>>);

impl Default for CancellationToken {
    fn default() -> Self {
        Self(Arc::new(watch::Sender::new(false)))
    }
}

impl CancellationToken {
    /// Resolves once the node stops.
    pub async fn cancelled(&self) {
        let _ = self.0.subscribe().wait_for(|stopped| *stopped).await;
    }

    /// Stop the node.
    pub fn cancel(&self) {
        self.0.send_replace(true);
    }
}

/// Why a goal's caller cancelled it.
pub struct CancelCause(pub String);

impl CancelCause {
    pub fn reason(&self) -> &str {
        &self.0
    }
}

/// How the handler of an action decided a goal: accepted, or refused with a
/// failure kind of the action and a message.
#[derive(Debug, PartialEq)]
pub enum Decided<K> {
    Accepted,
    Refused(K, String),
}

pub const NANOS_PER_MILLI: i64 = 1_000_000;

/// The orientation [x, y, z, w] of no turn.
pub const IDENTITY: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
