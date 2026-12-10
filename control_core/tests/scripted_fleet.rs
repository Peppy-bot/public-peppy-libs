//! The scripted fleet served on a fleet mock and read by a node: the macros
//! expanded against a stand-in for the generated modules of a node, whose
//! mock hands each goal and each request of the test's node to the servers
//! the macros start, and the node's halt gate fed from what they answer. The
//! suites of the nodes serve the fleet on their own generated mocks.

#![cfg(feature = "test_support")]

use control_core::halt::{FeedEvent, HaltGate, HaltState, MoveCheck};
use control_core::robot_leases::{ChangeKind, MoveRefusalKind};
use control_core::test_support::fleet::{FOLLOW_CANCELLED, FOLLOW_LOST, MoveAsk, ScriptedFleet};
use peppygen::consumed_actions::fleet::changes::FeedbackMessage;
use peppygen::consumed_services::fleet::check_move::{Request, ResponseData};
use peppygen::mock::deps::fleet::changes::{FailureKind, GoalEvent};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, watch};

/// The modules a node's generated peppygen gives for its fleet target, as
/// far as the servers read them: each type and method of the generated
/// ones, by the same names and signatures.
mod peppygen {
    pub mod consumed_actions {
        pub mod fleet {
            pub mod changes {
                #[derive(Clone, Debug, PartialEq)]
                pub struct RobotLeasesChangesActionFeedbackMessageListingRobotsItem {
                    pub name: String,
                    pub option: String,
                    pub core_node: String,
                    pub kind: String,
                    pub clock: String,
                    pub software: String,
                    pub robot_commander: String,
                    pub instances: Vec<()>,
                    pub contracts: Vec<()>,
                }

                #[derive(Clone, Debug, PartialEq)]
                pub struct RobotLeasesChangesActionFeedbackMessageListingLeasesItem {
                    pub robot: String,
                    pub holder: String,
                    pub holder_core_node: String,
                    pub name: String,
                    pub open: bool,
                    pub giver: String,
                    pub giver_core_node: String,
                    pub receiver: String,
                    pub receiver_core_node: String,
                }

                #[derive(Clone, Debug, PartialEq)]
                pub struct RobotLeasesChangesActionFeedbackMessageListing {
                    pub version: String,
                    pub core_node: String,
                    pub launcher: String,
                    pub halted: bool,
                    pub halted_by: String,
                    pub robots: Vec<RobotLeasesChangesActionFeedbackMessageListingRobotsItem>,
                    pub leases: Vec<RobotLeasesChangesActionFeedbackMessageListingLeasesItem>,
                    pub options: Vec<()>,
                    pub documents: Vec<()>,
                    pub nodes: Vec<()>,
                }

                #[derive(Clone, Debug, PartialEq)]
                pub struct FeedbackMessage {
                    pub change: String,
                    pub robot: String,
                    pub revision: u64,
                    pub listing: RobotLeasesChangesActionFeedbackMessageListing,
                }
            }
        }
    }

    pub mod consumed_services {
        pub mod fleet {
            pub mod check_move {
                #[derive(Clone, Debug, PartialEq)]
                pub struct Request {
                    pub instance: Option<String>,
                    pub robot: Option<String>,
                }

                #[derive(Clone, Debug, PartialEq)]
                pub struct ResponseDataRefusal {
                    pub failure_kind: String,
                    pub message: String,
                }

                #[derive(Clone, Debug, PartialEq)]
                pub struct ResponseData {
                    pub refusal: Option<ResponseDataRefusal>,
                    pub revision: u64,
                }

                impl ResponseData {
                    pub fn new(refusal: Option<ResponseDataRefusal>, revision: u64) -> Self {
                        Self { refusal, revision }
                    }
                }
            }
        }
    }

    pub mod mock {
        pub mod deps {
            pub mod fleet {
                /// The mock's side of a channel whose node side is gone.
                #[derive(Debug)]
                pub struct Stopped;

                pub type Result<T> = std::result::Result<T, Stopped>;

                pub mod changes {
                    use std::time::Duration;

                    use tokio::sync::{mpsc, watch};

                    use super::Result;
                    use super::Stopped;
                    pub use crate::peppygen::consumed_actions::fleet::changes::FeedbackMessage;

                    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
                    pub enum FailureKind {
                        ResourceUnavailable,
                    }

                    /// What the node's goal reads of the mock.
                    #[derive(Clone, Debug, PartialEq)]
                    pub enum GoalEvent {
                        Feedback(Box<FeedbackMessage>),
                        Failed(FailureKind, String),
                        Cancelled(String),
                    }

                    pub struct Action(pub mpsc::UnboundedReceiver<PendingGoal>);

                    pub struct PendingGoal(pub ActiveGoal);

                    pub struct ActiveGoal {
                        pub events: mpsc::UnboundedSender<GoalEvent>,
                        pub cancel: watch::Receiver<bool>,
                    }

                    impl Action {
                        pub async fn next_goal(
                            &mut self,
                            _timeout: Duration,
                        ) -> Result<PendingGoal> {
                            self.0.recv().await.ok_or(Stopped)
                        }
                    }

                    impl PendingGoal {
                        pub async fn accept(self) -> Result<ActiveGoal> {
                            Ok(self.0)
                        }
                    }

                    impl ActiveGoal {
                        fn send(&self, event: GoalEvent) -> Result<()> {
                            self.events.send(event).map_err(|_| Stopped)
                        }

                        pub async fn publish_feedback(
                            &self,
                            feedback: &FeedbackMessage,
                        ) -> Result<()> {
                            self.send(GoalEvent::Feedback(Box::new(feedback.clone())))
                        }

                        pub async fn cancel_signal(&self) {
                            if self
                                .cancel
                                .clone()
                                .wait_for(|cancel| *cancel)
                                .await
                                .is_err()
                            {
                                std::future::pending::<()>().await;
                            }
                        }

                        pub async fn fail(
                            &self,
                            kind: FailureKind,
                            message: impl Into<String>,
                        ) -> Result<()> {
                            self.send(GoalEvent::Failed(kind, message.into()))
                        }

                        pub async fn complete_cancelled(
                            &self,
                            reason: impl Into<String>,
                        ) -> Result<()> {
                            self.send(GoalEvent::Cancelled(reason.into()))
                        }
                    }
                }

                pub mod check_move {
                    use std::time::Duration;

                    use tokio::sync::{mpsc, oneshot};

                    use super::Result;
                    use super::Stopped;
                    pub use crate::peppygen::consumed_services::fleet::check_move::{
                        Request, ResponseData,
                    };

                    pub struct Service(
                        pub tokio::sync::Mutex<mpsc::UnboundedReceiver<(Request, Responder)>>,
                    );

                    pub struct Responder(pub oneshot::Sender<ResponseData>);

                    impl Service {
                        pub async fn next_request(
                            &self,
                            _timeout: Duration,
                        ) -> Result<(Request, Responder)> {
                            self.0.lock().await.recv().await.ok_or(Stopped)
                        }
                    }

                    impl Responder {
                        pub async fn respond(self, response: ResponseData) -> Result<()> {
                            self.0.send(response).map_err(|_| Stopped)
                        }
                    }
                }

                pub struct Mock {
                    pub changes: changes::Action,
                    pub check_move: check_move::Service,
                }
            }
        }
    }
}

const ROBOT: &str = "alpha";
const BY: &str = "mcp_inst";

/// How long the node waits for what the servers give it before the test
/// fails: a bound on a hang, far past any answer.
const WAIT: Duration = Duration::from_secs(10);

/// What `answer` gives, or a failure of the test once [`WAIT`] passes.
async fn within_wait<T>(answer: impl Future<Output = T>) -> T {
    tokio::time::timeout(WAIT, answer)
        .await
        .expect("the servers answer within the wait")
}

/// The node under test, as the fleet mock sees it: its goals of `changes`
/// and its requests of `check_move`.
struct Node {
    goals: mpsc::UnboundedSender<peppygen::mock::deps::fleet::changes::PendingGoal>,
    checks: mpsc::UnboundedSender<(Request, peppygen::mock::deps::fleet::check_move::Responder)>,
}

/// One goal of `changes` of the node: what the mock gives it, and its
/// cancel.
struct NodeFollow {
    events: mpsc::UnboundedReceiver<GoalEvent>,
    cancel: watch::Sender<bool>,
}

impl Node {
    /// The node and its fleet mock, served with `fleet`.
    fn served(fleet: &ScriptedFleet) -> Self {
        use peppygen::mock::deps::fleet::{Mock, changes, check_move};
        let (goals, goals_in) = mpsc::unbounded_channel();
        let (checks, checks_in) = mpsc::unbounded_channel();
        let mock = Mock {
            changes: changes::Action(goals_in),
            check_move: check_move::Service(tokio::sync::Mutex::new(checks_in)),
        };
        control_core::serve_fleet_changes!(mock.changes, fleet);
        control_core::serve_fleet_check_move!(mock.check_move, fleet);
        Self { goals, checks }
    }

    fn follow(&self) -> NodeFollow {
        use peppygen::mock::deps::fleet::changes::{ActiveGoal, PendingGoal};
        let (events, events_in) = mpsc::unbounded_channel();
        let (cancel, cancel_in) = watch::channel(false);
        let goal = ActiveGoal {
            events,
            cancel: cancel_in,
        };
        self.goals
            .send(PendingGoal(goal))
            .expect("the server takes goals");
        NodeFollow {
            events: events_in,
            cancel,
        }
    }

    async fn check_move(&self) -> MoveCheck {
        let (answer, answered) = oneshot::channel();
        let request = Request {
            instance: Some("backbone_inst".to_owned()),
            robot: None,
        };
        let responder = peppygen::mock::deps::fleet::check_move::Responder(answer);
        self.checks
            .send((request, responder))
            .expect("the server takes requests");
        let answer: ResponseData = within_wait(answered).await.expect("the server answers");
        let failure_kind = answer
            .refusal
            .as_ref()
            .map(|refusal| refusal.failure_kind.as_str());
        MoveCheck::parse(answer.revision, failure_kind).expect("a refusal kind of check_move")
    }
}

impl NodeFollow {
    async fn next(&mut self) -> GoalEvent {
        within_wait(self.events.recv())
            .await
            .expect("the server ends the goal with an event")
    }

    /// The next feedback, which `gate` reads.
    async fn heard(&mut self, gate: &HaltGate) -> FeedbackMessage {
        let GoalEvent::Feedback(feedback) = self.next().await else {
            panic!("a feedback");
        };
        let listing = &feedback.listing;
        let event = FeedEvent::parse(
            &feedback.change,
            feedback.revision,
            listing.halted,
            &listing.halted_by,
        )
        .expect("a change of robot_leases");
        let _ = gate.follow(event);
        *feedback
    }

    /// Whether the server gave the goal nothing more by now.
    async fn is_quiet(&mut self) -> bool {
        tokio::task::yield_now().await;
        self.events.try_recv().is_err()
    }
}

// The first feedback of a follow is the listing; the halt and its clear come
// after it as changes, each listing the robot and saying the halt.
#[tokio::test]
async fn a_node_follows_the_halt_and_its_clear() {
    let fleet = ScriptedFleet::open(ROBOT);
    let node = Node::served(&fleet);
    let gate = HaltGate::default();
    let mut follow = node.follow();
    let listing = follow.heard(&gate).await;
    assert_eq!(
        (
            listing.change.as_str(),
            listing.robot.as_str(),
            listing.revision
        ),
        ("listing", "", 1)
    );
    assert_eq!(listing.listing.robots.len(), 1);
    assert_eq!(listing.listing.robots[0].name, ROBOT);
    assert!(listing.listing.leases.is_empty());
    assert_eq!(gate.state(), HaltState::Clear);
    fleet.halt(BY);
    let halt = follow.heard(&gate).await;
    assert_eq!(
        (
            halt.change.as_str(),
            halt.revision,
            halt.listing.halted,
            halt.listing.halted_by.as_str()
        ),
        ("halt_start", 2, true, BY)
    );
    assert_eq!(gate.state(), HaltState::Halted { by: BY.to_owned() });
    fleet.clear_halt();
    assert_eq!(
        follow.heard(&gate).await.change,
        ChangeKind::HaltEnd.as_str()
    );
    assert_eq!(gate.state(), HaltState::Clear);
}

// A lease of another client shows in the listing and refuses the node's
// check with `leased`; a halt ends it after the halt, and refuses the check
// with `halted`.
#[tokio::test]
async fn a_lease_shows_in_the_listing_and_answers_the_check() {
    let fleet = ScriptedFleet::open(ROBOT);
    let node = Node::served(&fleet);
    let gate = HaltGate::default();
    let mut follow = node.follow();
    follow.heard(&gate).await;
    assert_eq!(node.check_move().await, MoveCheck::parse(1, None).unwrap());
    fleet.start_lease("director_inst", "run 7");
    let lease = follow.heard(&gate).await;
    assert_eq!(
        (lease.change.as_str(), lease.robot.as_str()),
        ("lease_start", ROBOT)
    );
    let listed = &lease.listing.leases;
    assert_eq!(listed.len(), 1);
    assert_eq!(
        (
            listed[0].robot.as_str(),
            listed[0].holder.as_str(),
            listed[0].name.as_str()
        ),
        (ROBOT, "director_inst", "run 7")
    );
    assert_eq!(
        node.check_move().await,
        MoveCheck::parse(2, Some("leased")).unwrap()
    );
    fleet.halt(BY);
    assert_eq!(follow.heard(&gate).await.change, "halt_start");
    let ended = follow.heard(&gate).await;
    assert_eq!((ended.change.as_str(), ended.revision), ("lease_end", 4));
    assert!(ended.listing.leases.is_empty());
    assert_eq!(
        node.check_move().await,
        MoveCheck {
            revision: 4,
            refusal: Some(MoveRefusalKind::Halted)
        }
    );
    let asked_by_the_node = MoveAsk {
        instance: Some("backbone_inst".to_owned()),
        robot: None,
    };
    assert_eq!(fleet.asked(), vec![asked_by_the_node; 3]);
}

// Behind a held feed, the node's check reads a clear the node has not
// heard: the gate takes it, and the halt and the clear it hears after the
// release change nothing.
#[tokio::test]
async fn a_check_reads_a_clear_the_node_has_not_heard() {
    let fleet = ScriptedFleet::open(ROBOT);
    fleet.halt(BY);
    let node = Node::served(&fleet);
    let gate = HaltGate::default();
    let mut follow = node.follow();
    follow.heard(&gate).await;
    assert_eq!(gate.state(), HaltState::Halted { by: BY.to_owned() });
    fleet.hold_feed();
    fleet.clear_halt();
    fleet.halt("peppy-cli");
    fleet.clear_halt();
    assert!(follow.is_quiet().await, "the feed holds the steps");
    let check = node.check_move().await;
    assert_eq!(check, MoveCheck::parse(5, None).unwrap());
    let _ = gate.confirm(check);
    assert_eq!(gate.state(), HaltState::Clear);
    fleet.release_feed();
    for revision in 3..=5 {
        assert_eq!(follow.heard(&gate).await.revision, revision);
        assert_eq!(gate.state(), HaltState::Clear, "revision {revision}");
    }
}

// A loss fails the node's goal; the node's next goal starts at the listing
// of that moment.
#[tokio::test]
async fn a_lost_follow_fails_and_the_next_goal_starts_at_the_listing() {
    let fleet = ScriptedFleet::open(ROBOT);
    let node = Node::served(&fleet);
    let gate = HaltGate::default();
    let mut first = node.follow();
    first.heard(&gate).await;
    fleet.lose_follow();
    assert_eq!(
        first.next().await,
        GoalEvent::Failed(FailureKind::ResourceUnavailable, FOLLOW_LOST.to_owned())
    );
    let _ = gate.follow(FeedEvent::Lost);
    assert_eq!(gate.state(), HaltState::NoListing);
    fleet.halt(BY);
    let mut second = node.follow();
    within_wait(fleet.followed(2)).await;
    let listing = second.heard(&gate).await;
    assert_eq!((listing.change.as_str(), listing.revision), ("listing", 2));
    assert_eq!(gate.state(), HaltState::Halted { by: BY.to_owned() });
}

// A cancel of the node ends its goal cancelled, and the server takes the
// node's next goal.
#[tokio::test]
async fn a_cancelled_follow_ends_and_the_server_takes_the_next_goal() {
    let fleet = ScriptedFleet::open(ROBOT);
    let node = Node::served(&fleet);
    let gate = HaltGate::default();
    let mut first = node.follow();
    first.heard(&gate).await;
    first.cancel.send_replace(true);
    assert_eq!(
        first.next().await,
        GoalEvent::Cancelled(FOLLOW_CANCELLED.to_owned())
    );
    let mut second = node.follow();
    assert_eq!(second.heard(&gate).await.change, "listing");
}

// A silent fleet accepts the node's goal and gives it nothing; once it
// answers again, the goal fails as a lost follow and the node's next goal
// gets the listing.
#[tokio::test]
async fn a_silent_fleet_accepts_a_follow_and_ends_it_lost_when_it_answers_again() {
    let fleet = ScriptedFleet::open(ROBOT);
    fleet.silence();
    let node = Node::served(&fleet);
    let gate = HaltGate::default();
    let mut silent = node.follow();
    within_wait(fleet.followed(1)).await;
    assert!(silent.is_quiet().await, "the silent fleet gives nothing");
    fleet.halt(BY);
    assert!(silent.is_quiet().await, "nor a step");
    fleet.answer_again();
    assert_eq!(
        silent.next().await,
        GoalEvent::Failed(FailureKind::ResourceUnavailable, FOLLOW_LOST.to_owned())
    );
    let mut answered = node.follow();
    let listing = answered.heard(&gate).await;
    assert_eq!((listing.change.as_str(), listing.revision), ("listing", 2));
    assert_eq!(gate.state(), HaltState::Halted { by: BY.to_owned() });
}
