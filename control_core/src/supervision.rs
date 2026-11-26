//! The tasks a node runs for its whole life, supervised as one set: the first
//! of them to end, by returning, failing or panicking, ends the node
//! ([`end_at_first_exit`]). A task with no result of its own joins the set
//! through [`spawn_supervised`].

use std::fmt::Display;
use std::future::Future;

use tokio::task::JoinSet;
use tracing::error;

/// Spawn `task`, meant to run for the life of the node, into the supervised
/// `set`, its `()` taken as the set's `Ok`, so its end ends the node like any
/// other task's.
pub fn spawn_supervised<E: Send + 'static>(
    set: &mut JoinSet<Result<(), E>>,
    task: impl Future<Output = ()> + Send + 'static,
) {
    set.spawn(async move {
        task.await;
        Ok(())
    });
}

/// Wait for the first task of `set` to end and log how it ended, naming the
/// tasks `what` names, then call `stop`, which ends the node, and shut every
/// other task of the set down.
pub async fn end_at_first_exit<E: Display + 'static>(
    mut set: JoinSet<Result<(), E>>,
    what: &str,
    stop: impl FnOnce(),
) {
    if let Some(joined) = set.join_next().await {
        match joined {
            Ok(Ok(())) => error!("{what} task exited; shutting node down"),
            Ok(Err(e)) => error!(error = %e, "{what} task failed; shutting node down"),
            Err(e) if e.is_panic() => {
                error!(error = %e, "{what} task panicked; shutting node down")
            }
            Err(e) => error!(error = %e, "{what} task join failed; shutting node down"),
        }
    }
    stop();
    set.shutdown().await;
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    use tokio::sync::oneshot;

    use crate::test_support::Logged;

    #[tokio::test]
    async fn the_first_task_to_end_stops_the_node_and_shuts_the_others_down() {
        let (logged, _guard) = Logged::capture();
        let mut set = JoinSet::<Result<(), String>>::new();
        let (running, shut_down) = oneshot::channel::<()>();
        spawn_supervised(&mut set, async move {
            let _running = running;
            std::future::pending::<()>().await;
        });
        spawn_supervised(&mut set, async {});
        let stops = Cell::new(0);
        end_at_first_exit(set, "test", || stops.set(stops.get() + 1)).await;
        assert_eq!(stops.get(), 1, "the node stops once");
        assert!(
            shut_down.await.is_err(),
            "the task still running is shut down"
        );
        assert_eq!(
            logged.lines_holding("test task exited; shutting node down"),
            1
        );
    }

    #[tokio::test]
    async fn a_task_that_fails_or_panics_is_logged_by_how_it_ended() {
        let (logged, _guard) = Logged::capture();
        let mut failing = JoinSet::new();
        failing.spawn(async { Err::<(), _>("the stream closed") });
        end_at_first_exit(failing, "test", || {}).await;
        let mut panicking = JoinSet::<Result<(), String>>::new();
        spawn_supervised(&mut panicking, async { panic!("a task's bug") });
        end_at_first_exit(panicking, "test", || {}).await;
        assert_eq!(
            logged.lines_holding("test task failed; shutting node down"),
            1
        );
        assert_eq!(logged.lines_holding("the stream closed"), 1);
        assert_eq!(
            logged.lines_holding("test task panicked; shutting node down"),
            1
        );
    }
}
