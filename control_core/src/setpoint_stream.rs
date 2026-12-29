//! A setpoint stream: the latest setpoint, published at each step of the
//! caller's steps until cancelled.

use std::future::Future;

use crate::latched_log::LatchedLog;

/// Where a setpoint stream sends each message: a node wraps the publisher of
/// its writer slot in one, and a test supplies a fake.
pub trait SetpointSink {
    type Message;

    /// Sends one message, or says why it was not sent.
    fn send(&self, message: Self::Message) -> impl Future<Output = Result<(), String>> + Send;
}

/// Publishes the setpoint `next_message` builds to `sink` at each step
/// `next_step` gives until `cancelled` resolves: the caller's steps of its
/// clock, `async move || steps.next_step().await`. A step whose
/// `next_message` returns `None` publishes nothing. A failed build or send
/// warns once per failure burst, naming the operation
/// `"{label} command publish"`, and the next step tries again.
pub async fn stream_setpoints<S: SetpointSink, Step>(
    sink: S,
    mut next_step: impl AsyncFnMut() -> Step,
    cancelled: impl Future<Output = ()>,
    label: String,
    mut next_message: impl FnMut() -> Option<Result<S::Message, String>>,
) {
    let publish_warn = LatchedLog::warn(format!("{label} command publish"));
    let mut cancelled = std::pin::pin!(cancelled);

    loop {
        tokio::select! {
            () = &mut cancelled => return,
            _ = next_step() => {}
        }

        let Some(built) = next_message() else {
            continue;
        };
        let result = match built {
            Ok(msg) => sink.send(msg).await,
            Err(e) => Err(e),
        };
        match result {
            Ok(()) => publish_warn.success(),
            Err(e) => publish_warn.failure(&e),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::sync::oneshot;

    use super::*;
    use crate::test_support::unit::Logged;

    /// The steps a stream takes before the test judges what was published.
    const STEPS: usize = 21;
    /// Only every third step has something to stream, as a disengaged arm
    /// does: the rest must skip.
    const STEPS_PER_MESSAGE: usize = 3;

    /// A sink that counts what reached it, and can refuse every send.
    struct Recorder {
        sent: Arc<AtomicUsize>,
        fails: bool,
    }

    impl SetpointSink for Recorder {
        type Message = u8;

        async fn send(&self, _message: u8) -> Result<(), String> {
            self.sent.fetch_add(1, Ordering::SeqCst);
            if self.fails {
                return Err("publisher is down".to_string());
            }
            Ok(())
        }
    }

    /// Steps that come at once, `left` of them, and then none; `asked_past`
    /// tells the test that the stream asked past them.
    struct GivenSteps {
        left: usize,
        asked_past: Option<oneshot::Sender<()>>,
    }

    impl GivenSteps {
        /// `count` steps, and the signal that the stream asked past them.
        fn new(count: usize) -> (Self, oneshot::Receiver<()>) {
            let (asked_past, all_taken) = oneshot::channel();
            let steps = Self {
                left: count,
                asked_past: Some(asked_past),
            };
            (steps, all_taken)
        }

        async fn next_step(&mut self) {
            if self.left == 0 {
                if let Some(asked_past) = self.asked_past.take() {
                    let _ = asked_past.send(());
                }
                std::future::pending::<()>().await;
            }
            self.left -= 1;
        }
    }

    /// The sender that cancels a stream, and the future the stream watches.
    fn cancellation() -> (oneshot::Sender<()>, impl Future<Output = ()>) {
        let (cancel, cancelled) = oneshot::channel();
        (cancel, async move {
            let _ = cancelled.await;
        })
    }

    #[tokio::test]
    async fn a_step_with_nothing_to_stream_is_skipped_and_the_stream_lives_on() {
        let sent = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (mut steps, all_taken) = GivenSteps::new(STEPS);
        let (cancel, cancelled) = cancellation();
        let stream = {
            let (sent, asked) = (sent.clone(), asked.clone());
            tokio::spawn(stream_setpoints(
                Recorder { sent, fails: false },
                async move || steps.next_step().await,
                cancelled,
                "test".to_string(),
                move || {
                    let step = asked.fetch_add(1, Ordering::SeqCst);
                    (step % STEPS_PER_MESSAGE == STEPS_PER_MESSAGE - 1).then_some(Ok(1u8))
                },
            ))
        };

        all_taken.await.expect("the stream asks past its steps");
        assert_eq!(
            asked.load(Ordering::SeqCst),
            STEPS,
            "each step asks for one message"
        );
        assert_eq!(
            sent.load(Ordering::SeqCst),
            STEPS / STEPS_PER_MESSAGE,
            "only the steps with a message publish, and none repeats"
        );
        assert!(
            !stream.is_finished(),
            "a skipped step must not end the task"
        );

        cancel.send(()).expect("the stream is still running");
        stream.await.expect("cancellation ends the task");
    }

    #[tokio::test]
    async fn a_failing_send_keeps_the_stream_running() {
        let (_logged, _guard) = Logged::capture();
        let sent = Arc::new(AtomicUsize::new(0));
        let (mut steps, all_taken) = GivenSteps::new(STEPS);
        let (cancel, cancelled) = cancellation();
        let stream = tokio::spawn(stream_setpoints(
            Recorder {
                sent: sent.clone(),
                fails: true,
            },
            async move || steps.next_step().await,
            cancelled,
            "test".to_string(),
            || Some(Ok(1u8)),
        ));

        all_taken.await.expect("the stream asks past its steps");
        assert_eq!(
            sent.load(Ordering::SeqCst),
            STEPS,
            "a failed publish is retried at the next step"
        );
        assert!(
            !stream.is_finished(),
            "a failing publisher must not end the task"
        );
        cancel.send(()).expect("the stream is still running");
        stream.await.expect("cancellation ends the task");
    }
}
