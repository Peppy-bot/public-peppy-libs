//! The kept log of control_core's test support, in a test binary of its own:
//! the subscriber it installs serves the whole binary.

#![cfg(feature = "test_support")]

use control_core::test_support::{keep_the_log, logged_with};
use tracing::Level;

// The log keeps the events of its target at its level and above, and leaves
// out the lower levels and every other target.
#[test]
fn the_log_keeps_its_target_at_its_level_and_above() {
    keep_the_log("test_support", Level::INFO);
    tracing::info!(target: "test_support", "kept 41ae: an info line");
    tracing::warn!(target: "test_support::module", "kept 41ae: a warning of a module");
    tracing::debug!(target: "test_support", "kept 41ae: a debug line");
    tracing::warn!(target: "another_node", "kept 41ae: a warning of another node");
    assert_eq!(
        logged_with(&["kept 41ae"]),
        [
            "kept 41ae: an info line",
            "kept 41ae: a warning of a module"
        ]
    );
    assert_eq!(
        logged_with(&["kept 41ae", "module"]),
        ["kept 41ae: a warning of a module"]
    );
}

// Every call in a binary names the one target and level its subscriber keeps.
#[test]
#[should_panic(expected = "a test binary keeps the log of one target at one level")]
fn a_second_target_in_one_binary_is_refused() {
    keep_the_log("test_support", Level::INFO);
    keep_the_log("another_node", Level::INFO);
}
