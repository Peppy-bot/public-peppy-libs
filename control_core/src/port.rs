//! What a library's loop learns of each message it sends through its node's
//! port: the message went out, or why not ([`PortError`]); and the log of one
//! output's failures, throttled ([`Slot`]).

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
    what: &'static str,
    error_log: Throttle,
}

impl Slot {
    pub fn new(what: &'static str) -> Self {
        Self {
            what,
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
        let what = self.what;
        match sent {
            Ok(()) => {}
            Err(PortError::Build(e)) => self.log_throttled(|| error!("{what} build: {e}")),
            Err(PortError::Publish(e)) => self.log_throttled(|| warn!("{what} publish: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::Logged;

    // A message that went out logs nothing; the first that did not logs the
    // output's name and why, and each output logs its own.
    #[test]
    fn a_slot_logs_a_message_that_did_not_go_out_by_its_output_and_why() {
        let (logged, _guard) = Logged::capture();
        let mut base_states = Slot::new("base_states");
        base_states.log_unsent(Ok(()));
        assert_eq!(logged.lines_holding("base_states"), 0);
        base_states.log_unsent(Err(PortError::Build("a field is missing".to_string())));
        let mut drive_states = Slot::new("drive_states");
        drive_states.log_unsent(Err(PortError::Publish("no route".to_string())));
        assert_eq!(
            logged.lines_holding("ERROR control_core::port: base_states build: a field is missing"),
            1
        );
        assert_eq!(
            logged.lines_holding("WARN control_core::port: drive_states publish: no route"),
            1
        );
    }
}
