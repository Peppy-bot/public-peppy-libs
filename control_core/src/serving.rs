//! The loop that serves one service for the life of a node, and the pause
//! after a runtime error; the goal an action's decider accepts, kept until
//! its handler takes it ([`Accepted`]); the loop that serves an action's
//! goals one at a time ([`serve_goals`]); the hand-over of a goal or a
//! message to the loop that runs it ([`hand_over`]); and the error of a
//! goal's end in words ([`error_in_words`]).

use std::fmt::Display;
use std::future::Future;
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::time::Duration;

use tokio::sync::mpsc;
use tracing::{error, warn};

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

/// Serve an action's goals one at a time until the goal stream closes or
/// `start` breaks: `next_goal` waits for the next goal and decides it, keeping
/// an accepted goal in the [`Accepted`] it is given, and gives the goal's
/// context, or `None` once the stream closes; `start` starts the kept goal
/// with its context, and the next goal is read once `start` has ended.
/// `next_goal` answers each goal it refuses itself and gives the context of
/// an accepted goal alone. The stream's error ends serving and is returned.
///
/// # Panics
///
/// When `next_goal` gives a context and kept no goal ([`Accepted::take`]).
pub async fn serve_goals<T, C, E>(
    mut next_goal: impl AsyncFnMut(&Accepted<T>) -> Result<Option<C>, E>,
    mut start: impl AsyncFnMut(T, C) -> ControlFlow<()>,
) -> Result<(), E> {
    loop {
        let accepted = Accepted::default();
        let Some(ctx) = next_goal(&accepted).await? else {
            return Ok(());
        };
        if start(accepted.take(), ctx).await.is_break() {
            return Ok(());
        }
    }
}

/// What a goal's end or feedback, `sent` through the goal's generated context, gives, as the
/// goal contexts of the libraries give it: its error in words.
pub async fn error_in_words<E: Display>(
    sent: impl Future<Output = Result<(), E>>,
) -> Result<(), String> {
    sent.await.map_err(|e| e.to_string())
}

/// Hand `value` to the loop that reads `sender`'s channel: `Continue` once the channel takes
/// it, or, once the channel is closed, `closed`, the caller's words for the loop that has
/// ended, logged at error level, and `Break`, which a goal's start ends on.
pub async fn hand_over<T>(
    sender: &mpsc::Sender<T>,
    value: T,
    closed: impl Display,
) -> ControlFlow<()> {
    if sender.send(value).await.is_err() {
        error!("{closed}");
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;
    use std::future::poll_fn;
    use std::task::Poll;

    use tokio::sync::oneshot;

    /// A goal stream that gives each of `goals` in order, keeping it as its
    /// decider accepts it with the context named after it, then closes. A
    /// read after the close panics.
    fn stream(
        goals: Vec<u32>,
    ) -> impl AsyncFnMut(&Accepted<u32>) -> Result<Option<String>, &'static str> {
        let mut goals = goals.into_iter();
        let mut closed = false;
        async move |accepted| {
            assert!(!closed, "the stream is read after it closed");
            let next = goals.next();
            closed = next.is_none();
            Ok(next.map(|goal| {
                accepted.keep(goal);
                format!("context {goal}")
            }))
        }
    }

    // A stream that closes ends serving, and starts nothing.
    #[tokio::test]
    async fn a_goal_stream_that_closes_ends_serving() {
        let mut started = Vec::new();
        let served = serve_goals(stream(Vec::new()), async |goal, ctx| {
            started.push((goal, ctx));
            ControlFlow::Continue(())
        })
        .await;
        assert_eq!(served, Ok(()));
        assert!(started.is_empty());
    }

    // Each goal is started in the order the stream gives it, with its
    // context.
    #[tokio::test]
    async fn goals_are_started_in_order_each_with_its_context() {
        let mut started = Vec::new();
        let served = serve_goals(stream(vec![1, 2, 3]), async |goal, ctx| {
            started.push((goal, ctx));
            ControlFlow::Continue(())
        })
        .await;
        assert_eq!(served, Ok(()));
        assert_eq!(
            started,
            [
                (1, "context 1".to_string()),
                (2, "context 2".to_string()),
                (3, "context 3".to_string())
            ]
        );
    }

    // A start that breaks ends serving: the goals after it are not started.
    #[tokio::test]
    async fn a_start_that_breaks_ends_serving() {
        let mut started = Vec::new();
        let served = serve_goals(stream(vec![1, 2]), async |goal, _| {
            started.push(goal);
            ControlFlow::Break(())
        })
        .await;
        assert_eq!(served, Ok(()));
        assert_eq!(started, [1]);
    }

    // The stream's error ends serving and is returned: the stream is read
    // once.
    #[tokio::test]
    async fn the_goal_streams_error_is_returned() {
        let reads = Cell::new(0);
        let served = serve_goals(
            async |_: &Accepted<u32>| {
                reads.set(reads.get() + 1);
                Err::<Option<String>, _>("the handle is gone")
            },
            async |_, _| ControlFlow::Continue(()),
        )
        .await;
        assert_eq!(served, Err("the handle is gone"));
        assert_eq!(reads.get(), 1);
    }

    // The next goal is read once the start of the goal before it has ended:
    // while the first goal's start waits, the stream is read once.
    #[tokio::test]
    async fn a_goal_is_read_once_the_start_before_it_has_ended() {
        let reads = Cell::new(0);
        let (release, held) = oneshot::channel::<()>();
        let mut held = Some(held);
        let serving = serve_goals(
            async |accepted: &Accepted<u32>| {
                reads.set(reads.get() + 1);
                assert!(reads.get() <= 2, "the stream is read after it closed");
                Ok::<_, &'static str>((reads.get() == 1).then(|| {
                    accepted.keep(1);
                    "context 1".to_string()
                }))
            },
            async |_, _: String| {
                if let Some(held) = held.take() {
                    held.await.expect("the test releases the start");
                }
                ControlFlow::Continue(())
            },
        );
        tokio::pin!(serving);

        let polled = poll_fn(|cx| Poll::Ready(serving.as_mut().poll(cx))).await;
        assert!(polled.is_pending(), "the first goal's start waits");
        assert_eq!(reads.get(), 1);

        release.send(()).expect("the start still waits");
        assert_eq!(serving.await, Ok(()));
        assert_eq!(reads.get(), 2);
    }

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

    use crate::test_support::Logged;
    use crate::test_support::loops::{Listened, cancel, cancellation};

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

    // A goal's end that reaches its caller gives Ok, and one that does not gives its error in
    // words.
    #[tokio::test]
    async fn the_error_of_a_goals_end_is_given_in_words() {
        assert_eq!(error_in_words(async { Ok::<(), u8>(()) }).await, Ok(()));
        assert_eq!(
            error_in_words(async { Err::<(), _>("the caller is gone") }).await,
            Err("the caller is gone".to_string())
        );
    }

    // A value goes to an open channel and keeps its caller going, logging nothing; on a closed
    // channel the caller's words are logged once and the caller breaks.
    #[tokio::test]
    async fn a_hand_over_continues_on_an_open_channel_and_breaks_on_a_closed_one() {
        let (logged, _guard) = Logged::capture();
        let closed = "planner: the loop is not running";
        let (sender, mut receiver) = mpsc::channel(1);
        assert_eq!(
            hand_over(&sender, 7, closed).await,
            ControlFlow::Continue(())
        );
        assert_eq!(receiver.recv().await, Some(7));
        assert_eq!(logged.lines_holding(closed), 0);
        drop(receiver);
        assert_eq!(hand_over(&sender, 8, closed).await, ControlFlow::Break(()));
        assert_eq!(logged.lines_holding(closed), 1);
        assert_eq!(logged.lines_holding("ERROR"), 1);
    }
}
