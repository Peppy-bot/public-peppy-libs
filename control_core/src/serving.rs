//! The loop that serves one service for the life of a node, and the pause
//! after a runtime error; and the goal an action's decider accepts, kept
//! until its handler takes it ([`Accepted`]).

use std::fmt::Display;
use std::future::Future;
use std::sync::Mutex;
use std::time::Duration;

use tracing::warn;

use crate::latched_log::LatchedLog;
use crate::sync::lock_ignoring_poison;
use crate::time::sleep_unless_cancelled;

/// Pause after a service error before the loop listens again, so a broken
/// transport cannot hot-spin a loop.
const RETRY_BACKOFF: Duration = Duration::from_secs(1);

/// Serves `service` one request at a time until `cancelled` resolves:
/// `serve_requests` listens once and answers each request until the request
/// stream ends (a generated `handle_requests`), and the loop listens again
/// 1 s after it returns, so a service that stops at once cannot hot-spin the
/// loop. A cancel ends the loop at once, while it serves or waits. Each
/// return is logged: an error that ends `serve_requests` before it serves,
/// the first of a run at error level as `"{service} failing, suppressing
/// repeats: {error}"`, and a request stream that ends, which shows that the
/// service listened and so ends the run of errors, at warn level.
pub async fn serve<F, E>(
    service: &str,
    cancelled: impl Future<Output = ()>,
    mut serve_requests: impl FnMut() -> F,
) where
    F: Future<Output = Result<(), E>>,
    E: Display,
{
    let mut cancelled = std::pin::pin!(cancelled);
    let service_errors = LatchedLog::error(service.to_owned());
    loop {
        let served = tokio::select! {
            biased;
            () = &mut cancelled => return,
            served = serve_requests() => served,
        };
        match served {
            Ok(()) => {
                service_errors.success();
                warn!("{service}: its request stream ended; it listens again in 1 s");
            }
            Err(e) => service_errors.failure(e),
        }
        if !sleep_unless_cancelled(RETRY_BACKOFF, &mut cancelled).await {
            return;
        }
    }
}

/// The goal an action's decider accepts, kept from its decision until the
/// handler takes it with the goal's context.
pub struct Accepted<T>(Mutex<Option<T>>);

impl<T> Default for Accepted<T> {
    fn default() -> Self {
        Self(Mutex::new(None))
    }
}

impl<T> Accepted<T> {
    /// Keep `goal`, the goal the decider accepts.
    pub fn keep(&self, goal: T) {
        *lock_ignoring_poison(&self.0) = Some(goal);
    }

    /// The goal the decider kept.
    ///
    /// # Panics
    ///
    /// When the decider kept none: a handler takes the goal only once its
    /// decider accepted it.
    pub fn take(&self) -> T {
        lock_ignoring_poison(&self.0)
            .take()
            .expect("the decider keeps the goal it accepts")
    }

    /// The decision on `admitted`: an admitted goal kept and accepted, or a
    /// refusal of the failure's kind and message.
    pub fn decide<K, D>(
        &self,
        admitted: Result<T, (K, String)>,
        accept: impl FnOnce() -> D,
        refuse: impl FnOnce(K, String) -> D,
    ) -> D {
        match admitted {
            Ok(goal) => {
                self.keep(goal);
                accept()
            }
            Err((kind, message)) => refuse(kind, message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decision as a decider answers it: accepted, or refused with a kind
    /// and a message.
    #[derive(Debug, PartialEq)]
    enum Decision {
        Accept,
        Refuse(&'static str, String),
    }

    // An admitted goal is accepted and kept for the handler; a refusal keeps
    // nothing and carries the failure's kind and message.
    #[test]
    fn an_admitted_goal_is_accepted_and_kept_and_a_refused_one_is_not() {
        let accepted = Accepted::default();
        let refuse = |kind, message| Decision::Refuse(kind, message);
        assert_eq!(
            accepted.decide(Ok(7), || Decision::Accept, refuse),
            Decision::Accept
        );
        assert_eq!(accepted.take(), 7);
        assert_eq!(
            accepted.decide(
                Err(("rejected", "too far".to_string())),
                || Decision::Accept,
                refuse
            ),
            Decision::Refuse("rejected", "too far".to_string())
        );
        assert!(lock_ignoring_poison(&accepted.0).is_none());
    }

    use tokio::time::Instant;

    use crate::test_support::{Listened, Logged, cancel, cancellation};

    #[tokio::test]
    async fn a_cancel_that_already_happened_ends_the_loop_before_it_listens() {
        let listened = Listened::at_most(0);
        serve("cancelled", std::future::ready(()), || async {
            listened.note();
            Ok::<(), String>(())
        })
        .await;
        assert_eq!(listened.count(), 0);
    }

    /// On a paused clock that moves only when every task waits: the bound
    /// runs out only when the loop waits on after the cancel with nothing
    /// left to wake it.
    #[tokio::test(start_paused = true)]
    async fn a_cancel_ends_the_loop_while_it_waits_for_a_request() {
        let (sender, cancelled) = cancellation();
        let listened = Listened::at_most(1);
        let serving = serve("waiting", cancelled, || async {
            listened.note();
            std::future::pending::<Result<(), String>>().await
        });
        let cancel_once_listening = async {
            while listened.count() == 0 {
                tokio::task::yield_now().await;
            }
            cancel(&sender);
        };
        tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(serving, cancel_once_listening)
        })
        .await
        .expect("the cancel ends the loop");
        assert_eq!(listened.count(), 1);
    }

    /// On a paused clock that moves only when every task waits: the pause
    /// is the clock's, not the host's.
    #[tokio::test(start_paused = true)]
    async fn a_request_stream_that_ends_is_logged_and_waited_out_before_the_loop_listens_again() {
        let (logged, _guard) = Logged::capture();
        let (sender, cancelled) = cancellation();
        let listened = Listened::at_most(3);
        serve("served", cancelled, || async {
            if listened.note() == 3 {
                cancel(&sender);
            }
            Ok::<(), String>(())
        })
        .await;
        let listens = listened.at.borrow();
        assert_eq!(listens.len(), 3);
        assert!(
            listens
                .windows(2)
                .all(|pair| pair[1] - pair[0] >= RETRY_BACKOFF)
        );
        assert_eq!(
            logged.lines_holding("served: its request stream ended; it listens again in 1 s"),
            3
        );
    }

    /// On a paused clock that moves only when every task waits: the pause
    /// is the clock's, not the host's.
    #[tokio::test(start_paused = true)]
    async fn an_error_is_waited_out_before_the_loop_listens_again() {
        let (_logged, _guard) = Logged::capture();
        let (sender, cancelled) = cancellation();
        let listened = Listened::at_most(2);
        serve("failing", cancelled, || async {
            if listened.note() == 1 {
                return Err("the session is closed".to_owned());
            }
            cancel(&sender);
            Ok(())
        })
        .await;
        let listens = listened.at.borrow();
        assert_eq!(listens.len(), 2);
        assert!(listens[1] - listens[0] >= RETRY_BACKOFF);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cancel_ends_the_loop_while_it_waits_out_an_error() {
        let (_logged, _guard) = Logged::capture();
        let (sender, cancelled) = cancellation();
        let listened = Listened::at_most(1);
        let start = Instant::now();
        serve("failing", cancelled, || async {
            listened.note();
            cancel(&sender);
            Err::<(), _>("the session is closed")
        })
        .await;
        assert_eq!(listened.count(), 1);
        assert!(Instant::now() - start < RETRY_BACKOFF);
    }

    /// Listens 1, 2, 4 and 5 fail and the request stream of listen 3 ends,
    /// so the errors make two runs.
    #[tokio::test(start_paused = true)]
    async fn the_first_error_of_each_run_is_logged() {
        let (logged, _guard) = Logged::capture();
        let (sender, cancelled) = cancellation();
        let listened = Listened::at_most(5);
        serve("get_limb_names", cancelled, || async {
            let listen = listened.note();
            if listen == 5 {
                cancel(&sender);
            }
            match listen {
                3 => Ok(()),
                _ => Err("the session is closed"),
            }
        })
        .await;
        assert_eq!(
            logged.lines_holding(
                "get_limb_names failing, suppressing repeats: the session is closed"
            ),
            2
        );
    }

    /// A node spawns each loop onto the runtime's worker threads, which
    /// takes a `Send` future, with a request closure that borrows what the
    /// task owns, as a generated `handle_requests(&runner, ..)` does.
    #[tokio::test]
    async fn the_loop_runs_as_a_spawned_task() {
        let serving = tokio::spawn(async move {
            let requests = tokio::sync::Semaphore::new(0);
            serve("spawned", std::future::ready(()), || async {
                requests.acquire().await.map(drop)
            })
            .await;
        });
        serving.await.expect("the loop ends at the cancel");
    }
}
