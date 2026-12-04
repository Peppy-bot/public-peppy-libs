//! The macros a robot node expands over its generated crate, each expanded against stand-ins
//! of the generated items it names: the followers of a link of transforms take a message of
//! each of its topics into the robot's tree under the publisher that sent it, each follower
//! ending once its topic gives no message more, and hand each message of transforms to the
//! node's observer before the tree takes it, the payload of a message of transforms carries
//! each record field for field and goes out on a publisher through the node's messaging, the
//! node's clock is the wall clock or reads the ticks of its simulated domain until their end
//! ends the node, the runtime's clock reads the runtime's reading in nanoseconds and as a time
//! on the wire, and the bringup gate opens once the robot's initializer reports the robot
//! ready. The macros name the node's crates by the paths `::peppygen` and `::peppylib`, so this
//! crate stands in for both under those names, its root holding the items of each, those every
//! such test shares from node_test_support. It needs nothing of this crate's test code, so it
//! builds against the crate as a user does.

extern crate self as peppygen;
extern crate self as peppylib;

pub use node_test_support::generated::{Error, Processor, ProducerRef, Result, Subscription};

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use control_core::asking::READY_ASK_TIMEOUT;
use control_core::fault::Fault;
use control_core::node_clock::{NodeClock, clock_closed};
use control_core::port::Messaging;
use control_core::robot_tree::RobotTree;
use control_core::sync::wait_for;
use frame_tree::arithmetic::IDENTITY;
use frame_tree::{FrameName, LookupTime, MovingMessage, Stamp, TransformRecord};
use node_test_support::generated::{Record, take_queued};
use node_test_support::within;
use tokio::sync::watch;

/// The members of a node whose link of transforms carries the messages of `moving` on
/// transforms and those of `fixed` on static_transforms, each once, to its one subscription,
/// each subscription holding `followed` open until its follower drops it; whose subscription
/// to its clock gives the times of `ticks`, then its end; and whose robot_init, bound to the
/// producer `robot_init`, answers each ask of is_ready, recorded in `asked`, with the next
/// answer of `readiness`, and not ready once they run out.
#[derive(Default)]
pub struct Members {
    moving: Mutex<Vec<(ProducerRef, other_transforms::transforms::Message)>>,
    fixed: Mutex<Vec<(ProducerRef, other_transforms::static_transforms::Message)>>,
    followed: watch::Sender<()>,
    ticks: Mutex<VecDeque<u64>>,
    robot_init: ProducerRef,
    readiness: Mutex<VecDeque<bool>>,
    asked: Mutex<Vec<(String, Duration)>>,
}

pub type NodeRunner = node_test_support::generated::NodeRunner<Members, Payload>;

/// The item of transforms each generated topic of transforms holds.
#[derive(Debug, PartialEq)]
pub struct TransformsItem {
    pub frame: String,
    pub child_frame: String,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// A subscription of the link: the messages queued on its topic, each with its sender, in
/// order, then its end. It holds the node's `followed` open until its follower drops it.
pub struct LinkSubscription<M> {
    messages: Subscription<ProducerRef, M>,
    _follower: watch::Receiver<()>,
}

impl<M> LinkSubscription<M> {
    /// The subscription to the messages queued on `queue`, which it takes, holding the
    /// `followed` of `runner` open.
    fn of(runner: &NodeRunner, queue: &Mutex<Vec<(ProducerRef, M)>>) -> Self {
        Self {
            messages: Subscription::of(queue),
            _follower: runner.members.followed.subscribe(),
        }
    }

    pub async fn next(&mut self) -> Result<Option<(ProducerRef, M)>> {
        self.messages.next().await
    }
}

/// The node's generated module of its consumed link of transforms.
pub mod other_transforms {
    pub mod transforms {
        use std::time::SystemTime;

        pub use crate::TransformsItem as MessageTransformsItem;
        use crate::{LinkSubscription, NodeRunner, Result};

        pub struct Message {
            pub timestamp: SystemTime,
            pub transforms: Vec<MessageTransformsItem>,
            pub start_timestamp: SystemTime,
        }

        pub async fn subscribe(runner: &NodeRunner) -> Result<LinkSubscription<Message>> {
            Ok(LinkSubscription::of(runner, &runner.members.moving))
        }
    }

    pub mod static_transforms {
        pub use crate::TransformsItem as MessageTransformsItem;
        use crate::{LinkSubscription, NodeRunner, Result};

        pub struct Message {
            pub transforms: Vec<MessageTransformsItem>,
        }

        pub async fn subscribe(runner: &NodeRunner) -> Result<LinkSubscription<Message>> {
            Ok(LinkSubscription::of(runner, &runner.members.fixed))
        }
    }
}

/// How a subscription holds the messages its caller has not read yet.
pub mod messaging {
    pub enum TopicBuffer {
        KeepLatest,
    }
}

thread_local! {
    /// The runtime's reading of its clock in ns, none before its first tick, which each test
    /// sets on its own thread.
    static RUNTIME_READING: Cell<Option<u64>> = const { Cell::new(None) };
}

/// The node's clock: the subscription to the ticks of its domain, and the runtime's reading.
pub mod clock {
    use std::collections::VecDeque;

    use crate::messaging::TopicBuffer;
    use crate::{NodeRunner, Result, take_queued};

    /// One tick of a simulated domain's clock.
    pub struct ClockTick(u64);

    impl ClockTick {
        pub fn time(&self) -> u64 {
            self.0
        }
    }

    /// A held subscription to the clock: its ticks, in order, then its end.
    pub struct ClockSubscription(VecDeque<u64>);

    impl ClockSubscription {
        pub async fn on_next_tick(&mut self) -> Result<Option<ClockTick>> {
            Ok(self.0.pop_front().map(ClockTick))
        }
    }

    /// The subscription to the ticks of the node's clock, which it takes.
    pub async fn subscribe(runner: &NodeRunner, _buffer: TopicBuffer) -> Result<ClockSubscription> {
        Ok(ClockSubscription(take_queued(&runner.members.ticks)))
    }

    /// The runtime's reading of its clock, or why it gives none before its first tick.
    pub fn now_ns() -> std::result::Result<u64, &'static str> {
        crate::RUNTIME_READING.get().ok_or("no tick yet")
    }
}

/// The node's generated module of the services it asks.
pub mod consumed_services {
    pub mod robot_init {
        pub mod is_ready {
            use std::time::Duration;

            use crate::{NodeRunner, ProducerRef, Result};

            pub struct ResponseData {
                pub ready: bool,
            }

            pub struct Response {
                pub data: ResponseData,
            }

            pub fn bound_producer(runner: &NodeRunner) -> &ProducerRef {
                &runner.members.robot_init
            }

            pub async fn poll(
                runner: &NodeRunner,
                target: &ProducerRef,
                timeout: Duration,
            ) -> Result<Response> {
                runner
                    .members
                    .asked
                    .lock()
                    .expect("an unpoisoned lock")
                    .push((target.instance_id.clone(), timeout));
                let ready = runner
                    .members
                    .readiness
                    .lock()
                    .expect("an unpoisoned lock")
                    .pop_front()
                    .unwrap_or(false);
                Ok(Response {
                    data: ResponseData { ready },
                })
            }
        }
    }
}

/// The node's generated module of its emitted transforms topic.
pub mod transforms {
    use std::time::SystemTime;

    pub use crate::TransformsItem as MessageTransformsItem;
    use crate::{Payload, Result};

    pub const TOPIC: &str = module_path!();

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

pub type TopicPublisher = node_test_support::generated::TopicPublisher<Payload>;

control_core::messaging!(pub Peppy);

mod follow {
    use peppygen::other_transforms;

    control_core::follow_tree!(other_transforms);
}

mod observed_follow {
    use peppygen::other_transforms;

    control_core::follow_tree!(other_transforms, observe_moving);
}

mod transforms_topic {
    use peppygen::transforms;

    control_core::transforms_payload!(transforms);
}

mod bound_clock {
    control_core::node_clock!("no wait of a lookup ends");
}

mod runtime_clock {
    control_core::runtime_now_ns!();
}

mod wire_clock {
    control_core::clock_now!();
}

mod startup {
    control_core::bringup_gate!();
}

const NANOS_PER_SECOND: u64 = 1_000_000_000;
/// The longest a test waits on the runtime's paused clock for what the node's tasks do: the
/// followers' take of what the link carries, the end of the clock's ticks, and the gate. The
/// runtime moves the paused clock only once every task waits.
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
// the base link at 20 s: each message reaches the tree, every record parent first. Each
// follower ends once its topic gives no message more, dropping its subscription.
#[tokio::test(start_paused = true)]
async fn the_followers_take_both_topics_of_the_link_into_the_tree() {
    let (clock, ticks) = NodeClock::simulation();
    ticks.tick(21 * NANOS_PER_SECOND);
    let tree = Arc::new(RobotTree::new(Duration::from_secs(10), clock).expect("a window above 0"));
    let runner = Arc::new(NodeRunner::with_members(Members {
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
        ..Members::default()
    }));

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
    within(
        "each follower's end once its topic gives no message more",
        runner.members.followed.closed(),
    )
    .await;
}

/// Whether `tree` places the arm in the base link at `at`, looking once.
fn places_the_arm(tree: &RobotTree, at: SystemTime) -> bool {
    let at = Stamp::from_time(at).expect("a time after the epoch");
    let (base_link, arm) = (frame("base_link"), frame("arm"));
    wait_for(tree.lookup_within(&base_link, &arm, LookupTime::At(at), Duration::ZERO)).is_ok()
}

// The node's observer sees each message of transforms field for field as the tree takes it, and
// before the tree takes it: the arm 1 m along the base link's x at 20 s, then 2 m along it at
// 21 s, each seen before the tree places the arm at that message's time, and the arm placed at
// 21 s once the followers take both. The observer looks the tree up from the follower's task,
// which blocks in place on a runtime of several threads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_observer_sees_each_message_of_transforms_before_the_tree_takes_it() {
    let (clock, ticks) = NodeClock::simulation();
    ticks.tick(22 * NANOS_PER_SECOND);
    let tree = Arc::new(RobotTree::new(Duration::from_secs(10), clock).expect("a window above 0"));
    let arm_at = |seconds: u64, x: f64| other_transforms::transforms::Message {
        timestamp: time(seconds),
        transforms: vec![item("base_link", "arm", [x, 0.0, 0.0])],
        start_timestamp: time(1),
    };
    let runner = Arc::new(NodeRunner::with_members(Members {
        moving: Mutex::new(vec![
            (producer("backbone"), arm_at(20, 1.0)),
            (producer("backbone"), arm_at(21, 2.0)),
        ]),
        ..Members::default()
    }));
    let observed = Record::<(MovingMessage, bool)>::default();
    let seen = Arc::clone(&observed);
    let looked_up = Arc::clone(&tree);

    observed_follow::follow_tree(&runner, Arc::clone(&tree), move |message| {
        let placed = places_the_arm(&looked_up, message.timestamp);
        seen.lock()
            .expect("an unpoisoned lock")
            .push((message.clone(), placed));
    })
    .await
    .expect("both subscriptions");

    let arm = within(
        "the followers' take of both messages",
        tree.lookup_within(
            &frame("base_link"),
            &frame("arm"),
            LookupTime::At(Stamp::from_nanos(21 * NANOS_PER_SECOND)),
            WAIT,
        ),
    )
    .await
    .expect("the arm in the base link at 21 s");
    assert_eq!(arm.placement.position(), [2.0, 0.0, 0.0]);
    let taken = |seconds: u64, x: f64| MovingMessage {
        timestamp: time(seconds),
        transforms: vec![TransformRecord::new(
            "base_link",
            "arm",
            [x, 0.0, 0.0],
            IDENTITY,
        )],
        start_timestamp: time(1),
    };
    assert_eq!(
        *observed.lock().expect("an unpoisoned lock"),
        [(taken(20, 1.0), false), (taken(21, 2.0), false)]
    );
}

// A message of transforms goes out through the node's messaging as the topic's message, each
// record's fields in the item's fields of the same name.
#[tokio::test]
async fn a_message_of_transforms_goes_out_field_for_field() {
    let runner = NodeRunner::default();
    let publisher = runner.publisher(transforms::TOPIC);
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
        *runner.published.lock().expect("an unpoisoned lock"),
        [(
            transforms::TOPIC,
            Payload {
                timestamp: time(20),
                transforms: vec![item("base_link", "arm", [1.0, 2.0, 3.0])],
                start_timestamp: time(1),
            }
        )]
    );
}

// A node bound to no simulated domain reads the wall clock.
#[tokio::test]
async fn a_node_bound_to_no_simulated_domain_reads_the_wall_clock() {
    let runner = Arc::new(NodeRunner::default());

    let clock = bound_clock::node_clock(&runner, Fault::default())
        .await
        .expect("the wall clock");

    assert!(clock.ticks().is_none(), "the wall clock has no ticks");
}

// A node bound to the simulated domain world reads the ticks of world's clock, 5 ns then 9 ns,
// and their end raises the fault for what of the node waits on the clock and stops the node.
#[tokio::test(start_paused = true)]
async fn the_simulation_clock_reads_its_domains_ticks_and_their_end_ends_the_node() {
    let runner = Arc::new(NodeRunner {
        processor: Processor::bound_to_domain("world"),
        members: Members {
            ticks: Mutex::new(VecDeque::from([5, 9])),
            ..Members::default()
        },
        ..NodeRunner::default()
    });
    let fault = Fault::default();

    let clock = bound_clock::node_clock(&runner, fault.clone())
        .await
        .expect("the subscription to world's clock");

    tokio::time::timeout(WAIT, runner.cancellation_token().cancelled())
        .await
        .expect("the end of the ticks stops the node");
    assert_eq!(clock.now_ns(), 9);
    let closed = Fault::default();
    clock_closed(&closed, "no wait of a lookup ends", || ());
    assert_eq!(
        fault.take().map(|reason| reason.to_string()),
        closed.take().map(|reason| reason.to_string())
    );
}

// The runtime's clock reads the runtime's reading, and says why it gives none before its first
// tick.
#[test]
fn the_runtime_clock_reads_the_runtimes_reading_or_says_why_it_gives_none() {
    assert_eq!(
        runtime_clock::now_ns(),
        Err("clock not ready: no tick yet".to_owned())
    );
    RUNTIME_READING.set(Some(1_500));
    assert_eq!(runtime_clock::now_ns(), Ok(1_500));
}

// The runtime's clock as a time on the wire reads the runtime's reading, and says why it gives
// none before its first tick.
#[test]
fn the_runtime_clock_on_the_wire_reads_the_runtimes_reading_or_says_why_it_gives_none() {
    assert_eq!(
        wire_clock::clock_now(),
        Err("clock not ready: no tick yet".to_owned())
    );
    RUNTIME_READING.set(Some(1_500));
    assert_eq!(
        wire_clock::clock_now(),
        Ok(UNIX_EPOCH + Duration::from_nanos(1_500))
    );
}

// The gate asks robot_init's bound producer, initializer, whether the robot is ready, each ask
// within READY_ASK_TIMEOUT, and opens at its second answer, ready.
#[tokio::test(start_paused = true)]
async fn the_gate_opens_once_the_robots_initializer_reports_the_robot_ready() {
    let runner = Arc::new(NodeRunner::with_members(Members {
        robot_init: producer("initializer"),
        readiness: Mutex::new(VecDeque::from([false, true])),
        ..Members::default()
    }));

    let ready = tokio::time::timeout(WAIT, startup::wait_until_ready(&runner))
        .await
        .expect("the gate opens within the wait");

    assert!(ready);
    assert_eq!(
        *runner.members.asked.lock().expect("an unpoisoned lock"),
        [
            ("initializer".to_owned(), READY_ASK_TIMEOUT),
            ("initializer".to_owned(), READY_ASK_TIMEOUT)
        ]
    );
}

// A node that stops before the robot is ready ends the wait with the gate shut.
#[tokio::test(start_paused = true)]
async fn the_gate_stays_shut_for_a_node_that_stops_first() {
    let runner = Arc::new(NodeRunner::default());
    runner.cancellation_token().cancel();

    let ready = tokio::time::timeout(WAIT, startup::wait_until_ready(&runner))
        .await
        .expect("the stop ends the wait");

    assert!(!ready);
}
