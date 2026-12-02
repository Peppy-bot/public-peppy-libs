//! What a library's loop learns of each message it sends through its node's
//! port: the message went out, or why not ([`PortError`]); and the log of one
//! output's failures, throttled ([`Slot`]).

use std::time::Instant;

use tracing::{error, warn};

use crate::throttle::{LOG_WINDOW, Throttle};

/// Why a message did not go out: the node did not build it from its
/// generated types, or did not publish it.
#[derive(Debug)]
pub enum PortError {
    Build(String),
    Publish(String),
}

/// One output a loop publishes on, named `what`, with the throttle of its
/// failure log: a message that fails to build or to publish fails at every
/// step, and the log says so once per [`LOG_WINDOW`] per output.
pub struct Slot {
    what: String,
    error_log: Throttle,
}

impl Slot {
    pub fn new(what: impl Into<String>) -> Self {
        Self {
            what: what.into(),
            error_log: Throttle::new(LOG_WINDOW),
        }
    }

    /// Emit one failure line for this output, at most once per
    /// [`LOG_WINDOW`].
    pub fn log_throttled(&mut self, emit: impl FnOnce()) {
        if self.error_log.admit() {
            emit();
        }
    }

    /// The log naming the output and why when a message `sent` through the
    /// port was not built or not published.
    pub fn log_unsent(&mut self, sent: Result<(), PortError>) {
        self.log_unsent_at(sent, Instant::now());
    }

    /// [`log_unsent`](Self::log_unsent) at `now`, the throttle's window read
    /// against it.
    fn log_unsent_at(&mut self, sent: Result<(), PortError>, now: Instant) {
        let Err(unsent) = sent else {
            return;
        };
        if !self.error_log.admit_at(now) {
            return;
        }
        let what = &self.what;
        match unsent {
            PortError::Build(e) => error!("{what} build: {e}"),
            PortError::Publish(e) => warn!("{what} publish: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::Logged;

    fn build_failure() -> Result<(), PortError> {
        Err(PortError::Build("a field is missing".to_string()))
    }

    // A message that went out logs nothing; the first that did not logs the
    // output's name and why, and each output logs its own, a name built while
    // the loop runs as one written in the source.
    #[test]
    fn a_slot_logs_a_message_that_did_not_go_out_by_its_output_and_why() {
        let (logged, _guard) = Logged::capture();
        let mut base_states = Slot::new("base_states");
        base_states.log_unsent(Ok(()));
        assert_eq!(logged.lines_holding("base_states"), 0);
        base_states.log_unsent(build_failure());
        let arm = "left_arm";
        let mut setpoints = Slot::new(format!("{arm} joint_setpoints"));
        setpoints.log_unsent(Err(PortError::Publish("no route".to_string())));
        assert_eq!(
            logged.lines_holding("ERROR control_core::port: base_states build: a field is missing"),
            1
        );
        assert_eq!(
            logged.lines_holding(
                "WARN control_core::port: left_arm joint_setpoints publish: no route"
            ),
            1
        );
    }

    // An output that fails at every step logs once per window: the failures
    // within LOG_WINDOW of the logged one log nothing, and the first a whole
    // window after it logs again.
    #[test]
    fn a_slot_logs_its_failures_once_per_window() {
        let (logged, _guard) = Logged::capture();
        let mut base_states = Slot::new("base_states");
        let start = Instant::now();
        let line = "base_states build: a field is missing";
        base_states.log_unsent_at(build_failure(), start);
        base_states.log_unsent_at(build_failure(), start);
        base_states.log_unsent_at(build_failure(), start + LOG_WINDOW / 2);
        assert_eq!(logged.lines_holding(line), 1);
        base_states.log_unsent_at(build_failure(), start + LOG_WINDOW);
        assert_eq!(logged.lines_holding(line), 2);
    }
}
