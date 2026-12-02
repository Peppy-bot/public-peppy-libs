//! What a library's loop learns of each message it sends through its node's
//! port: the message went out, or why not ([`PortError`]); the log of one
//! output's failures, throttled ([`Slot`]); the messaging a node's port
//! sends through ([`Messaging`]), the node's own declared by
//! [`messaging!`](crate::messaging); and one outbound slot of a port, its
//! publisher declared ([`declared`]) with the slot's build ([`Outbound`]).

use std::fmt::Display;
use std::future::Future;
use std::time::Instant;

use frame_tree::MovingMessage;
use tracing::{error, warn};

use crate::throttle::{LOG_WINDOW, Throttle};

/// Why a message did not go out: the node did not build it from its
/// generated types, or did not publish it.
#[derive(Debug)]
pub enum PortError {
    Build(String),
    Publish(String),
}

/// The messaging a node's port sends through: a message built for one of its
/// publishers, then published on that publisher. A node declares its own with
/// [`messaging!`](crate::messaging).
pub trait Messaging: Send + Sync + 'static {
    /// One declared publisher of a topic.
    type Publisher: Send + Sync;
    /// A message built for a publisher.
    type Payload: Send;
    /// Why a message was not built or not published.
    type Error: Display + Send;

    /// Publish `payload` on `publisher`.
    fn publish(
        publisher: &Self::Publisher,
        payload: Self::Payload,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send;

    /// Publish `built` on `publisher`, or say why it was not built or not
    /// published.
    fn send(
        publisher: &Self::Publisher,
        built: Built<Self>,
    ) -> impl Future<Output = Result<(), PortError>> + Send {
        async move {
            let payload = built.map_err(|e| PortError::Build(e.to_string()))?;
            Self::publish(publisher, payload)
                .await
                .map_err(|e| PortError::Publish(e.to_string()))
        }
    }
}

/// A message built for one of `M`'s publishers, or why it was not built.
pub type Built<M> = Result<<M as Messaging>::Payload, <M as Messaging>::Error>;

/// The build of a message of transforms: the transforms of one measurement,
/// each a record of a child frame placed in its parent frame, and when they all
/// started.
pub type TransformsBuild<M> = fn(MovingMessage) -> Built<M>;

/// One outbound slot of a node's port: its declared publisher and the slot's
/// build, the function that builds each of its messages.
pub struct Outbound<M: Messaging, B> {
    publisher: M::Publisher,
    build: B,
}

impl<M: Messaging, B> Outbound<M, B> {
    /// The slot of `publisher`, each message built by `build`.
    pub fn new(publisher: M::Publisher, build: B) -> Self {
        Self { publisher, build }
    }

    /// The slot named `what`, its publisher [`declared`] by `declaring`, each
    /// message built by `build`.
    pub async fn declare(
        what: &str,
        declaring: impl Future<Output = Result<M::Publisher, M::Error>>,
        build: B,
    ) -> Result<Self, M::Error> {
        Ok(Self::new(declared(what, declaring).await?, build))
    }

    /// The slot's build.
    pub fn build(&self) -> &B {
        &self.build
    }

    /// Publish `built` on the slot's publisher, or say why it was not built or
    /// not published.
    pub async fn send(&self, built: Built<M>) -> Result<(), PortError> {
        M::send(&self.publisher, built).await
    }
}

/// The publisher `declaring` declares, or its failure, logged naming `what`.
pub async fn declared<P, E: Display>(
    what: &str,
    declaring: impl Future<Output = Result<P, E>>,
) -> Result<P, E> {
    declaring
        .await
        .inspect_err(|e| error!("declare {what} publisher: {e}"))
}

/// Declares a node's [`Messaging`] over peppylib's publishers, each message
/// built by the node's generated crate.
///
/// Input: the visibility and the name of the type, as in
/// `control_core::messaging!(pub Peppy);`.
///
/// Emits `pub struct Peppy;` and its `Messaging` impl, whose publisher is
/// `::peppylib::TopicPublisher`, whose payload is `::peppylib::Payload` and
/// whose error is `::peppygen::Error`, the error of each generated
/// `build_message` and of each publish. A port sends each message as
/// `Peppy::send(&publisher, build_message(...))`, with `Messaging` in scope.
///
/// Needs: the node's dependencies `peppygen` and `peppylib` under those names,
/// as the paths `::peppygen` and `::peppylib` name them where the macro
/// expands.
#[macro_export]
macro_rules! messaging {
    ($vis:vis $name:ident) => {
        /// The node's messaging: peppylib's publishers, each message built by
        /// the generated crate.
        $vis struct $name;

        impl $crate::port::Messaging for $name {
            type Publisher = ::peppylib::TopicPublisher;
            type Payload = ::peppylib::Payload;
            type Error = ::peppygen::Error;

            fn publish(
                publisher: &Self::Publisher,
                payload: Self::Payload,
            ) -> impl ::core::future::Future<Output = ::core::result::Result<(), Self::Error>>
            + ::core::marker::Send {
                publisher.publish(payload)
            }
        }
    };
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

    use std::sync::Mutex;

    use crate::sync::lock_ignoring_poison;
    use crate::test_support::Logged;

    fn build_failure() -> Result<(), PortError> {
        Err(PortError::Build("a field is missing".to_string()))
    }

    /// A messaging whose publishers record each payload they publish.
    struct Recording;

    /// A publisher of [`Recording`]: the payloads it published, or the reason
    /// it refuses each.
    #[derive(Default)]
    struct RecordingPublisher {
        refusal: Option<&'static str>,
        published: Mutex<Vec<&'static str>>,
    }

    impl RecordingPublisher {
        fn refusing(refusal: &'static str) -> Self {
            Self {
                refusal: Some(refusal),
                ..Self::default()
            }
        }

        fn published(&self) -> Vec<&'static str> {
            lock_ignoring_poison(&self.published).clone()
        }
    }

    impl Messaging for Recording {
        type Publisher = RecordingPublisher;
        type Payload = &'static str;
        type Error = &'static str;

        async fn publish(
            publisher: &RecordingPublisher,
            payload: &'static str,
        ) -> Result<(), &'static str> {
            if let Some(refusal) = publisher.refusal {
                return Err(refusal);
            }
            lock_ignoring_poison(&publisher.published).push(payload);
            Ok(())
        }
    }

    // A publisher that is declared logs nothing; one that is not is the
    // slot's failure, logged naming the slot.
    #[tokio::test]
    async fn a_slot_whose_publisher_is_not_declared_logs_its_name_and_why() {
        let (logged, _guard) = Logged::capture();
        let declared = Outbound::<Recording, ()>::declare(
            "limb_states",
            async { Ok(RecordingPublisher::default()) },
            (),
        )
        .await;
        assert!(declared.is_ok());
        assert_eq!(logged.lines_holding("limb_states"), 0);
        let refused = Outbound::<Recording, ()>::declare(
            "upstream left_arm joint_states",
            async { Err("no session") },
            (),
        )
        .await;
        assert!(matches!(refused, Err("no session")));
        assert_eq!(
            logged.lines_holding(
                "ERROR control_core::port: declare upstream left_arm joint_states publisher: \
                 no session"
            ),
            1
        );
    }

    // A built message goes out on its publisher.
    #[tokio::test]
    async fn a_send_publishes_a_built_message() {
        let publisher = RecordingPublisher::default();
        let sent = Recording::send(&publisher, Ok("base_states")).await;
        assert!(sent.is_ok(), "{sent:?}");
        assert_eq!(publisher.published(), ["base_states"]);
    }

    // A message that was not built is a build failure with the builder's
    // reason, and nothing is published.
    #[tokio::test]
    async fn a_send_of_an_unbuilt_message_is_a_build_failure() {
        let publisher = RecordingPublisher::default();
        let sent = Recording::send(&publisher, Err("a field is missing")).await;
        assert!(
            matches!(&sent, Err(PortError::Build(e)) if e == "a field is missing"),
            "{sent:?}"
        );
        assert!(publisher.published().is_empty());
    }

    // A built message its publisher refuses is a publish failure with the
    // publisher's reason.
    #[tokio::test]
    async fn a_send_its_publisher_refuses_is_a_publish_failure() {
        let publisher = RecordingPublisher::refusing("no route");
        let sent = Recording::send(&publisher, Ok("base_states")).await;
        assert!(
            matches!(&sent, Err(PortError::Publish(e)) if e == "no route"),
            "{sent:?}"
        );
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
