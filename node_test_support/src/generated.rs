//! What a node's generated crates hold that the macros of control_core and of
//! the crates on it name, as the tests that expand those macros stand them
//! in: the generated crate's error and result, the node's runner with the
//! processor of the instance the runtime bound the node to and the clock it
//! binds the node to, the publisher of a topic, the producer of a received
//! message, a held subscription, the node's stop, the request and the decision
//! of an action's goal with the goals a handle serves, a service's answers to
//! the requests a test queues, the cause of a goal's cancel, and how a goal
//! ended. Each test names these at its root, where the macros reach them by
//! the paths `::peppygen` and `::peppylib`, and holds the members of its node
//! and the payload its publishers carry.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::fmt;
use std::sync::{Arc, Mutex};

use tokio::sync::watch;

use control_core::sync::lock_ignoring_poison;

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

/// What a test's node records, in order, shared with the node's runner.
pub type Record<T> = Arc<Mutex<Vec<T>>>;

/// What a node's publishers published, in order, each payload under its
/// publisher's topic.
pub type Published<P> = Record<(&'static str, P)>;

/// The values queued on `queue`, taken, which leaves it empty.
pub fn take_queued<Q: Default>(queue: &Mutex<Q>) -> Q {
    std::mem::take(&mut *lock_ignoring_poison(queue))
}

/// A service of a test's node as its generated `handle_requests` serves it: answers each
/// request queued on `requests`, which it takes, by `answer`, records each answer it gives
/// in `answers`, in order, then stops the node by `stopped`.
pub fn answer_queued<R, A>(
    requests: &Mutex<Vec<R>>,
    answers: &Mutex<Vec<A>>,
    stopped: &CancellationToken,
    answer: impl Fn(R) -> Option<A>,
) {
    let given: Vec<A> = take_queued(requests)
        .into_iter()
        .filter_map(answer)
        .collect();
    lock_ignoring_poison(answers).extend(given);
    stopped.cancel();
}

/// The node's runner: the processor of the instance the runtime bound the node
/// to, the node's stop, the record of what its publishers publish, the topic
/// whose publisher's declare the runtime refuses, and the node's members
/// (`M`): the messages, goals and requests the test queues on them, and what
/// they record. Its publishers carry the payload `P`.
pub struct NodeRunner<M, P> {
    pub processor: Processor,
    pub stopped: CancellationToken,
    pub published: Published<P>,
    pub refused: Option<&'static str>,
    pub members: M,
}

impl<M, P> NodeRunner<M, P> {
    /// The runner of a node with the members `members`, on the wall clock,
    /// every declare of whose publishers the runtime grants.
    pub fn with_members(members: M) -> Self {
        Self {
            processor: Processor::default(),
            stopped: CancellationToken::default(),
            published: Published::default(),
            refused: None,
            members,
        }
    }

    pub fn processor(&self) -> &Processor {
        &self.processor
    }

    pub fn cancellation_token(&self) -> &CancellationToken {
        &self.stopped
    }

    /// The publisher of `topic`, which records in [`published`](Self::published).
    pub fn publisher(&self, topic: &'static str) -> TopicPublisher<P> {
        TopicPublisher {
            topic,
            published: Arc::clone(&self.published),
        }
    }

    /// The publisher of `topic` as its declare gives it: the runtime refuses
    /// the declare of [`refused`](Self::refused).
    pub fn declared(&self, topic: &'static str) -> Result<TopicPublisher<P>> {
        if self.refused == Some(topic) {
            return Err(Error::Refused(topic.to_owned()));
        }
        Ok(self.publisher(topic))
    }
}

impl<M: Default, P> Default for NodeRunner<M, P> {
    fn default() -> Self {
        Self::with_members(M::default())
    }
}

/// The node's processor: the instance the runtime bound the node to, and the
/// clock it binds the node to, the wall clock by default.
#[derive(Default)]
pub struct Processor {
    clock: ClockBinding,
}

impl Processor {
    /// The processor of a node the runtime binds to the clock of the simulated
    /// domain `domain`.
    pub fn bound_to_domain(domain: &str) -> Self {
        Self {
            clock: ClockBinding(Some(domain.to_owned())),
        }
    }

    pub fn bound_core_node(&self) -> &str {
        BOUND_CORE_NODE
    }

    pub fn bound_instance_id(&self) -> &str {
        BOUND_INSTANCE_ID
    }

    pub fn clock(&self) -> &ClockBinding {
        &self.clock
    }
}

/// The clock the runtime binds a node to: the wall clock, or the clock of the
/// simulated domain it names.
#[derive(Default)]
pub struct ClockBinding(Option<String>);

impl ClockBinding {
    pub fn domain(&self) -> Option<&str> {
        self.0.as_deref()
    }
}

/// A publisher of one topic, which records each payload it publishes under its
/// topic.
pub struct TopicPublisher<P> {
    topic: &'static str,
    published: Published<P>,
}

impl<P> TopicPublisher<P> {
    pub async fn publish(&self, payload: P) -> Result<()> {
        lock_ignoring_poison(&self.published).push((self.topic, payload));
        Ok(())
    }
}

/// The producer of a received message, or of a service the node asks: its
/// core node and its instance id.
#[derive(Default)]
pub struct ProducerRef {
    pub core_node: String,
    pub instance_id: String,
}

/// A held subscription: the messages queued on its topic, each with its sender
/// (`S`), in order, then its end; or, held open, no message more.
pub struct Subscription<S, M> {
    carried: VecDeque<(S, M)>,
    after_the_last: AfterTheLast,
}

/// What a subscription gives once it has given every message queued on it.
enum AfterTheLast {
    /// Its end: `next` gives `None`.
    End,
    /// No message more, as a slot whose peer stopped sending: `next` waits
    /// until the test ends.
    Silence,
}

impl<S, M> Subscription<S, M> {
    /// The subscription to the messages queued on `queue`, which it takes,
    /// then its end.
    pub fn of(queue: &Mutex<Vec<(S, M)>>) -> Self {
        Self {
            carried: take_queued(queue).into(),
            after_the_last: AfterTheLast::End,
        }
    }

    pub async fn next(&mut self) -> Result<Option<(S, M)>> {
        if let Some(received) = self.carried.pop_front() {
            return Ok(Some(received));
        }
        match self.after_the_last {
            AfterTheLast::End => Ok(None),
            AfterTheLast::Silence => std::future::pending().await,
        }
    }
}

impl<M> Subscription<(), M> {
    /// The subscription to the messages queued on `queue`, which it takes, each
    /// from a sender the test leaves unnamed, held open after them.
    pub fn held_open(queue: &Mutex<Vec<M>>) -> Self {
        Self {
            carried: take_queued(queue)
                .into_iter()
                .map(|message| ((), message))
                .collect(),
            after_the_last: AfterTheLast::Silence,
        }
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

/// A goal's request, `data` its fields, as the decider of its action reads it.
pub struct GoalRequest<D> {
    pub data: D,
}

/// How the decider of an action decided a goal: accepted, or refused with a
/// failure kind of the action (`K`) and a message.
#[derive(Debug, PartialEq)]
pub enum GoalDecision<K> {
    Accept,
    Refuse(K, String),
}

impl<K> GoalDecision<K> {
    pub fn accept() -> Self {
        Self::Accept
    }

    pub fn refuse(kind: K, message: impl Into<String>) -> Self {
        Self::Refuse(kind, message.into())
    }
}

/// The decisions of an action's decider, in order.
pub type Decisions<K> = Record<GoalDecision<K>>;

/// The goals an action's handle serves: the requests the test queued, each
/// decided once, and the record of each decision.
pub struct QueuedGoals<D, K> {
    requests: std::vec::IntoIter<D>,
    decisions: Decisions<K>,
}

impl<D, K> QueuedGoals<D, K> {
    /// The goals queued on `queue`, which it takes, each decision recorded in
    /// `decisions`.
    pub fn new(queue: &Mutex<Vec<D>>, decisions: &Decisions<K>) -> Self {
        Self {
            requests: take_queued(queue).into_iter(),
            decisions: Arc::clone(decisions),
        }
    }

    /// Decide each queued goal in turn by `decider` until it accepts one:
    /// whether it accepted one before the queued goals ran out.
    pub fn decide_next(
        &mut self,
        decider: impl Fn(&GoalRequest<D>) -> Result<GoalDecision<K>>,
    ) -> Result<bool> {
        for data in self.requests.by_ref() {
            let decision = decider(&GoalRequest { data })?;
            let accepted = matches!(decision, GoalDecision::Accept);
            lock_ignoring_poison(&self.decisions).push(decision);
            if accepted {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// Why a goal's caller cancelled it.
pub struct CancelCause(pub String);

impl CancelCause {
    pub fn reason(&self) -> &str {
        &self.0
    }
}

/// How a goal ended through its generated context, and each feedback it gave
/// there: completed or cancelled with its result (`R`), failed with a failure
/// kind of its action (`K`) and a message, or a feedback (`F`) of an action
/// that gives one.
#[derive(Debug, PartialEq)]
pub enum Seen<R, K, F = Infallible> {
    Completed(R),
    Cancelled(String, R),
    Failed(K, String),
    Feedback(F),
}

#[cfg(test)]
mod tests {
    use super::*;

    // A service answers each queued request in order, records each answer it gives and no
    // other, takes the queue and stops the node.
    #[test]
    fn a_service_answers_each_queued_request_records_what_it_gives_and_stops_the_node() {
        let requests = Mutex::new(vec![1, 2, 3]);
        let answers = Mutex::new(Vec::new());
        let stopped = CancellationToken::default();
        answer_queued(&requests, &answers, &stopped, |request| {
            (request != 2).then_some(request * 10)
        });
        assert_eq!(*lock_ignoring_poison(&answers), [10, 30]);
        assert!(lock_ignoring_poison(&requests).is_empty());
        assert!(*stopped.0.borrow());
    }
}
