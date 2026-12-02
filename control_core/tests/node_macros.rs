//! The macros a robot node expands over its generated crate, each expanded against stand-ins
//! of the generated items it names: the followers of a link of transforms take a message of
//! each of its topics into the robot's tree under the publisher that sent it, and the payload
//! of a message of transforms carries each record field for field and goes out on a publisher
//! through the node's messaging. The macros name the node's crates by the paths `::peppygen`
//! and `::peppylib`, so this crate stands in for both under those names, its root holding the
//! items of each.

extern crate self as peppygen;
extern crate self as peppylib;

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use control_core::node_clock::NodeClock;
use control_core::port::Messaging;
use control_core::robot_tree::RobotTree;
use frame_tree::{FrameName, LookupTime, MovingMessage, Stamp, TransformRecord};

/// The generated crate's error. No stand-in fails.
#[derive(Debug)]
pub enum Error {}

impl fmt::Display for Error {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {}
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// The producer of a received message.
pub struct ProducerRef {
    pub core_node: String,
    pub instance_id: String,
}

/// The cancel of a node that runs until its test ends.
#[derive(Clone)]
pub struct CancellationToken;

impl CancellationToken {
    pub async fn cancelled(&self) {
        std::future::pending().await
    }
}

/// A node whose link of transforms carries the messages of `moving` on transforms and those of
/// `fixed` on static_transforms, each once, to its one subscription.
pub struct NodeRunner {
    moving: Mutex<Vec<(ProducerRef, other_transforms::transforms::Message)>>,
    fixed: Mutex<Vec<(ProducerRef, other_transforms::static_transforms::Message)>>,
    stopped: CancellationToken,
}

impl NodeRunner {
    pub fn cancellation_token(&self) -> &CancellationToken {
        &self.stopped
    }
}

/// A held subscription: the messages its topic carries, in order, then its end.
pub struct Subscription<M>(VecDeque<(ProducerRef, M)>);

impl<M> Subscription<M> {
    /// The subscription to the messages `carried`, which it takes.
    fn of(carried: &Mutex<Vec<(ProducerRef, M)>>) -> Self {
        Self(std::mem::take(&mut *carried.lock().expect("an unpoisoned lock")).into())
    }

    pub async fn next(&mut self) -> Result<Option<(ProducerRef, M)>> {
        Ok(self.0.pop_front())
    }
}

/// The item of transforms each generated topic of transforms holds.
#[derive(Debug, PartialEq)]
pub struct TransformsItem {
    pub frame: String,
    pub child_frame: String,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// The node's generated module of its consumed link of transforms.
pub mod other_transforms {
    pub mod transforms {
        use std::time::SystemTime;

        pub use crate::TransformsItem as MessageTransformsItem;
        use crate::{NodeRunner, Result, Subscription};

        pub struct Message {
            pub timestamp: SystemTime,
            pub transforms: Vec<MessageTransformsItem>,
            pub start_timestamp: SystemTime,
        }

        pub async fn subscribe(runner: &NodeRunner) -> Result<Subscription<Message>> {
            Ok(Subscription::of(&runner.moving))
        }
    }

    pub mod static_transforms {
        pub use crate::TransformsItem as MessageTransformsItem;
        use crate::{NodeRunner, Result, Subscription};

        pub struct Message {
            pub transforms: Vec<MessageTransformsItem>,
        }

        pub async fn subscribe(runner: &NodeRunner) -> Result<Subscription<Message>> {
            Ok(Subscription::of(&runner.fixed))
        }
    }
}

/// The node's generated module of its emitted transforms topic.
pub mod transforms {
    use std::time::SystemTime;

    pub use crate::TransformsItem as MessageTransformsItem;
    use crate::{Payload, Result};

    pub fn build_message(
        timestamp: SystemTime,
        transforms: Vec<MessageTransformsItem>,
        start_timestamp: SystemTime,
    ) -> Result<Payload> {
        Ok(Payload {
            timestamp,
            transforms,
            start_timestamp,
        })
    }
}

/// A message of the transforms topic as its `build_message` builds it.
#[derive(Debug, PartialEq)]
pub struct Payload {
    timestamp: SystemTime,
    transforms: Vec<TransformsItem>,
    start_timestamp: SystemTime,
}

/// A publisher that records each payload it publishes.
#[derive(Default)]
pub struct TopicPublisher {
    published: Mutex<Vec<Payload>>,
}

impl TopicPublisher {
    pub async fn publish(&self, payload: Payload) -> Result<()> {
        self.published
            .lock()
            .expect("an unpoisoned lock")
            .push(payload);
        Ok(())
    }
}

control_core::messaging!(pub Peppy);

mod follow {
    use peppygen::other_transforms;

    control_core::follow_tree!(other_transforms);
}

mod transforms_topic {
    use peppygen::transforms;

    control_core::transforms_payload!(transforms);
}

const IDENTITY: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
const NANOS_PER_SECOND: u64 = 1_000_000_000;
/// The longest a test waits on the runtime's paused clock for the followers to take what the
/// link carries. The runtime moves the paused clock only once every task waits.
const WAIT: Duration = Duration::from_secs(5);

fn time(seconds: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(seconds)
}

fn frame(name: &str) -> FrameName {
    FrameName::parse(name).expect("a frame name")
}

fn item(frame: &str, child_frame: &str, position: [f64; 3]) -> TransformsItem {
    TransformsItem {
        frame: frame.to_owned(),
        child_frame: child_frame.to_owned(),
        position,
        orientation: IDENTITY,
    }
}

fn producer(instance_id: &str) -> ProducerRef {
    ProducerRef {
        core_node: "core".to_owned(),
        instance_id: instance_id.to_owned(),
    }
}

// The arm 1 m along the base link's x at 20 s on transforms and the camera fixed 1 m above the
// arm on static_transforms, each from a publisher of its own, place the camera at (1, 0, 1) in
// the base link at 20 s: each message reaches the tree, every record parent first.
#[tokio::test(start_paused = true)]
async fn the_followers_take_both_topics_of_the_link_into_the_tree() {
    let (clock, ticks) = NodeClock::simulation();
    ticks.tick(21 * NANOS_PER_SECOND);
    let tree = Arc::new(RobotTree::new(Duration::from_secs(10), clock).expect("a window above 0"));
    let runner = Arc::new(NodeRunner {
        moving: Mutex::new(vec![(
            producer("backbone"),
            other_transforms::transforms::Message {
                timestamp: time(20),
                transforms: vec![item("base_link", "arm", [1.0, 0.0, 0.0])],
                start_timestamp: time(1),
            },
        )]),
        fixed: Mutex::new(vec![(
            producer("initializer"),
            other_transforms::static_transforms::Message {
                transforms: vec![item("arm", "camera", [0.0, 0.0, 1.0])],
            },
        )]),
        stopped: CancellationToken,
    });

    follow::follow_tree(&runner, Arc::clone(&tree))
        .await
        .expect("both subscriptions");

    let camera = tokio::time::timeout(
        WAIT,
        tree.lookup_within(
            &frame("base_link"),
            &frame("camera"),
            LookupTime::At(Stamp::from_nanos(20 * NANOS_PER_SECOND)),
            WAIT,
        ),
    )
    .await
    .expect("the followers take both messages")
    .expect("the camera in the base link");
    assert_eq!(camera.placement.position(), [1.0, 0.0, 1.0]);
}

// A message of transforms goes out through the node's messaging as the topic's message, each
// record's fields in the item's fields of the same name.
#[tokio::test]
async fn a_message_of_transforms_goes_out_field_for_field() {
    let publisher = TopicPublisher::default();
    let message = MovingMessage {
        timestamp: time(20),
        transforms: vec![TransformRecord::new(
            "base_link",
            "arm",
            [1.0, 2.0, 3.0],
            IDENTITY,
        )],
        start_timestamp: time(1),
    };

    let sent = Peppy::send(&publisher, transforms_topic::payload(message)).await;

    assert!(sent.is_ok(), "{sent:?}");
    assert_eq!(
        *publisher.published.lock().expect("an unpoisoned lock"),
        [Payload {
            timestamp: time(20),
            transforms: vec![item("base_link", "arm", [1.0, 2.0, 3.0])],
            start_timestamp: time(1),
        }]
    );
}
