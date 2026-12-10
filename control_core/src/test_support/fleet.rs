//! The fleet of robot_leases.v1 that a node's harness tests script, as the
//! node's follow of `changes` and its `check_move` read it: one robot, the
//! halt, and the lease of the robot by another client, at a revision that
//! each step moves on, as the daemon's fleet book moves it (peppy
//! `crates/core-node-internal/src/services/fleet/book.rs`). The macros
//! [`serve_fleet_changes!`](crate::serve_fleet_changes) and
//! [`serve_fleet_check_move!`](crate::serve_fleet_check_move) serve it on the
//! fleet mock of the node's harness.
//!
//! Each follow of `changes` gives the listing of the fleet as it stands, then
//! each later step in order. A loss ([`ScriptedFleet::lose_follow`]) ends
//! each follow that runs once it has given the steps the feed lets through,
//! and the node's next goal starts a follow at the listing of that moment. A
//! hold of the feed ([`ScriptedFleet::hold_feed`]) keeps the steps made under
//! it from every follow that runs until its release, and `check_move`
//! answers from the newest step: a test holds the feed to make a change the
//! node has not heard. A silent fleet ([`ScriptedFleet::silence`]) gives each follow it
//! starts nothing, until it answers again
//! ([`ScriptedFleet::answer_again`]) and ends each such follow as lost.
//! `check_move` keeps each request it answers ([`ScriptedFleet::asked`]).

use tokio::sync::watch;

use crate::robot_leases::{ChangeKind, MoveRefusalKind};

/// How long a mock waits for the next request or goal of the node: longer
/// than any test.
pub const IDLE: std::time::Duration = std::time::Duration::from_secs(3600);

/// The message a lost follow fails with, as `resource_unavailable`.
pub const FOLLOW_LOST: &str = "the scripted fleet lost the follow";

/// The reason the fleet ends a follow that the node cancels with.
pub const FOLLOW_CANCELLED: &str = "the node cancelled the follow";

/// The lease of the robot by another client: its holder and its name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedLease {
    pub holder: String,
    pub name: String,
}

/// How the fleet stands: its revision, the client that halted the stack
/// while it is halted, and the lease of the robot by another client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FleetState {
    pub revision: u64,
    pub halted_by: Option<String>,
    pub lease: Option<ScriptedLease>,
}

/// A feedback of `changes`: the change, its robot (empty for the listing
/// and for a change of the halt), and the fleet after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FleetStep {
    pub change: ChangeKind,
    pub robot: String,
    pub state: FleetState,
}

/// What a follow gives next: a step, or its loss.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FollowStep {
    Change(FleetStep),
    Lost,
}

/// A refusal of `check_move`: its failure kind and its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedRefusal {
    pub kind: MoveRefusalKind,
    pub message: String,
}

/// A request of `check_move`: the instance or the robot it names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoveAsk {
    Instance(String),
    Robot(String),
}

impl MoveAsk {
    /// The request that names `instance` or `robot`. peppy rejects a
    /// check_move that names both or neither (peppy
    /// `crates/core-node-internal/src/services/daemon_interfaces/robot_leases.rs:143-144`),
    /// so such a request fails the test.
    pub fn of_request(instance: Option<String>, robot: Option<String>) -> Self {
        match (instance, robot) {
            (Some(instance), None) => Self::Instance(instance),
            (None, Some(robot)) => Self::Robot(robot),
            (instance, robot) => panic!(
                "peppy rejects a check_move that names both or neither of instance and robot: \
                 instance {instance:?}, robot {robot:?}"
            ),
        }
    }
}

/// An answer of `check_move`: its refusal, `None` when it allows the move,
/// and the revision it reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoveAnswer {
    pub refusal: Option<ScriptedRefusal>,
    pub revision: u64,
}

#[derive(Debug)]
struct Script {
    robot: String,
    /// Every step since the fleet opened, its opening listing first.
    steps: Vec<FleetStep>,
    /// The first step that a hold of the feed keeps from the follows, while
    /// one holds.
    held_from: Option<usize>,
    /// The losses of the follow so far.
    losses: u64,
    /// The follows the node started so far.
    follows: u64,
    /// Whether the fleet gives the follows it starts nothing.
    silent: bool,
    /// The times the fleet answered again after a silence.
    answers: u64,
    /// Each request of `check_move` so far, in order.
    asks: Vec<MoveAsk>,
}

impl Script {
    /// How many steps the feed lets through: every step made before a hold.
    fn let_through(&self) -> usize {
        self.held_from.unwrap_or(self.steps.len())
    }

    fn newest(&self) -> &FleetState {
        &self
            .steps
            .last()
            .expect("the fleet opens with its listing")
            .state
    }
}

/// The fleet of a test. Clones share one fleet.
#[derive(Clone, Debug)]
pub struct ScriptedFleet(watch::Sender<Script>);

impl ScriptedFleet {
    /// The fleet of `robot` at its first revision, with no halt and no
    /// lease.
    pub fn open(robot: &str) -> Self {
        let opening = FleetStep {
            change: ChangeKind::Listing,
            robot: String::new(),
            state: FleetState {
                revision: 1,
                halted_by: None,
                lease: None,
            },
        };
        Self(watch::Sender::new(Script {
            robot: robot.to_owned(),
            steps: vec![opening],
            held_from: None,
            losses: 0,
            follows: 0,
            silent: false,
            answers: 0,
            asks: Vec::new(),
        }))
    }

    /// The robot of the fleet.
    pub fn robot(&self) -> String {
        self.0.borrow().robot.clone()
    }

    /// How the fleet stands now, the steps the feed holds included.
    fn now(&self) -> FleetState {
        self.0.borrow().newest().clone()
    }

    /// Halts the stack for `by`, which ends the lease of the robot after
    /// it; a halted stack changes nothing.
    pub fn halt(&self, by: &str) {
        if self.now().halted_by.is_some() {
            return;
        }
        self.step(ChangeKind::HaltStart, |state| FleetState {
            halted_by: Some(by.to_owned()),
            ..state
        });
        if self.now().lease.is_some() {
            self.step(ChangeKind::LeaseEnd, |state| FleetState {
                lease: None,
                ..state
            });
        }
    }

    /// Ends the halt; a stack that is not halted changes nothing.
    pub fn clear_halt(&self) {
        if self.now().halted_by.is_none() {
            return;
        }
        self.step(ChangeKind::HaltEnd, |state| FleetState {
            halted_by: None,
            ..state
        });
    }

    /// Another client, `holder`, takes the lease of the robot under `name`.
    /// The daemon refuses every lease during a halt, and a lease while
    /// another one holds changes holder, so a test that scripts either
    /// fails.
    pub fn start_lease(&self, holder: &str, name: &str) {
        let now = self.now();
        assert!(
            now.halted_by.is_none(),
            "the daemon refuses every lease during a halt"
        );
        assert!(now.lease.is_none(), "the robot's lease is held already");
        let lease = ScriptedLease {
            holder: holder.to_owned(),
            name: name.to_owned(),
        };
        self.step(ChangeKind::LeaseStart, |state| FleetState {
            lease: Some(lease),
            ..state
        });
    }

    /// Keeps each step made from now on from every follow that runs until
    /// [`ScriptedFleet::release_feed`].
    pub fn hold_feed(&self) {
        self.0.send_modify(|script| {
            script.held_from = script.held_from.or(Some(script.steps.len()));
        });
    }

    /// Lets the steps the feed held through, in order, and each later one.
    pub fn release_feed(&self) {
        self.0.send_modify(|script| script.held_from = None);
    }

    /// Ends each follow that runs, once it has given the steps the feed lets
    /// through.
    pub fn lose_follow(&self) {
        self.0.send_modify(|script| script.losses += 1);
    }

    /// The fleet falls silent: each follow it starts from now on gives
    /// nothing until [`ScriptedFleet::answer_again`]. The follows that run
    /// give on.
    pub fn silence(&self) {
        self.0.send_modify(|script| script.silent = true);
    }

    /// The fleet answers again: each follow it started while silent ends as
    /// lost, and each later follow gives its listing.
    pub fn answer_again(&self) {
        self.0.send_modify(|script| {
            script.silent = false;
            script.answers += 1;
        });
    }

    /// Starts a follow of the node: its listing reads the fleet as it stands,
    /// the steps the feed holds included, and the steps after it follow. A
    /// silent fleet starts a follow that gives nothing.
    pub fn follow(&self) -> Follow {
        let mut opened = None;
        self.0.send_modify(|script| {
            script.follows += 1;
            let next_step = script.steps.len();
            let listing = (!script.silent).then(|| FleetStep {
                change: ChangeKind::Listing,
                robot: String::new(),
                state: script.newest().clone(),
            });
            let silent_since = script.silent.then_some(script.answers);
            opened = Some(Follow {
                fleet: self.clone(),
                listing,
                next_step,
                losses: script.losses,
                silent_since,
            });
        });
        opened.expect("the follow opens in the step above")
    }

    /// Resolves once the node has started `count` follows.
    pub async fn followed(&self, count: u64) {
        self.0
            .subscribe()
            .wait_for(|script| script.follows >= count)
            .await
            .map(drop)
            .expect("the fleet holds the sender of the receiver it waits on");
    }

    /// Keeps `ask` and gives the answer of `check_move` now, for the robot
    /// of the fleet whatever `ask` names: refused with `halted` during a
    /// halt, with `leased` while another client holds the lease of the
    /// robot, in the daemon's words, and allowed otherwise, at the newest
    /// revision.
    pub fn check_move(&self, ask: MoveAsk) -> MoveAnswer {
        self.0.send_modify(|script| script.asks.push(ask));
        let script = self.0.borrow();
        let now = script.newest();
        let refusal = match (&now.halted_by, &now.lease) {
            (Some(by), _) => Some(ScriptedRefusal {
                kind: MoveRefusalKind::Halted,
                message: format!(
                    "the stack is halted (by {by}): no move until the halt is cleared"
                ),
            }),
            (None, Some(lease)) => Some(ScriptedRefusal {
                kind: MoveRefusalKind::Leased,
                message: format!(
                    "robot `{}` is leased by {} under the name `{}`",
                    script.robot, lease.holder, lease.name
                ),
            }),
            (None, None) => None,
        };
        MoveAnswer {
            refusal,
            revision: now.revision,
        }
    }

    /// Each request of `check_move` so far, in order.
    pub fn asked(&self) -> Vec<MoveAsk> {
        self.0.borrow().asks.clone()
    }

    /// Makes the step of `change` that `after` gives from the newest state,
    /// at the next revision.
    fn step(&self, change: ChangeKind, after: impl FnOnce(FleetState) -> FleetState) {
        self.0.send_modify(|script| {
            let state = after(script.newest().clone());
            let robot = match change {
                ChangeKind::HaltStart | ChangeKind::HaltEnd => String::new(),
                _ => script.robot.clone(),
            };
            script.steps.push(FleetStep {
                change,
                robot,
                state: FleetState {
                    revision: state.revision + 1,
                    ..state
                },
            });
        });
    }
}

/// One follow of `changes`: its listing, then each later step the feed lets
/// through, until a loss; or, started by a silent fleet, nothing until the
/// fleet answers again or a loss.
#[derive(Debug)]
pub struct Follow {
    fleet: ScriptedFleet,
    /// The listing the follow gives first; none once given, and none for a
    /// silent follow.
    listing: Option<FleetStep>,
    /// The step this follow gives next.
    next_step: usize,
    /// The losses before this follow started.
    losses: u64,
    /// For a follow a silent fleet started, the times it answered again
    /// before.
    silent_since: Option<u64>,
}

impl Follow {
    /// The listing first, then the next step the feed lets through, once
    /// there is one; the loss once the fleet lost the follow and every step
    /// the feed lets through is given. A silent follow gives the loss once
    /// the fleet answers again or loses it, and nothing before.
    pub async fn next(&mut self) -> FollowStep {
        if let Some(listing) = self.listing.take() {
            return FollowStep::Change(listing);
        }
        let (next_step, losses, silent_since) = (self.next_step, self.losses, self.silent_since);
        let mut script = self.fleet.0.subscribe();
        let script = script
            .wait_for(|script| {
                script.losses > losses
                    || match silent_since {
                        Some(answers) => script.answers > answers,
                        None => script.let_through() > next_step,
                    }
            })
            .await
            .expect("the follow holds the sender of the receiver it waits on");
        if silent_since.is_some() || script.let_through() <= next_step {
            return FollowStep::Lost;
        }
        let step = script.steps[next_step].clone();
        drop(script);
        self.next_step += 1;
        FollowStep::Change(step)
    }
}

/// Serves the `changes` of the [`ScriptedFleet`] `fleet` on `changes`, the
/// action of the fleet mock of the harness of the node that expands it
/// (`peppygen::mock::deps::fleet::Mock::changes`), until the mock stops.
/// Each goal of the node starts a follow ([`ScriptedFleet::follow`]), whose
/// feedback is each step it gives, its listing first: a listing lists the
/// robot, simulated, running on the wall clock and with no instance, and its
/// lease, on the machine `tests` of the launcher `tests`. A
/// silent fleet accepts the goal and gives it nothing. A loss fails the goal
/// with `resource_unavailable` and [`FOLLOW_LOST`]; a cancel of the node
/// ends it cancelled for [`FOLLOW_CANCELLED`]. Gives the task that serves.
///
/// ```ignore
/// let fleet = ScriptedFleet::open("alpha");
/// control_core::serve_fleet_changes!(mocks.deps.fleet.changes, &fleet);
/// ```
#[macro_export]
macro_rules! serve_fleet_changes {
    ($changes:expr, $fleet:expr $(,)?) => {{
        use peppygen::consumed_actions::fleet::changes::{
            FeedbackMessage, RobotLeasesChangesActionFeedbackMessageListing as Listing,
            RobotLeasesChangesActionFeedbackMessageListingLeasesItem as ListedLease,
            RobotLeasesChangesActionFeedbackMessageListingRobotsItem as ListedRobot,
        };
        use peppygen::mock::deps::fleet::changes::FailureKind;
        use $crate::test_support::fleet::{
            FOLLOW_CANCELLED, FOLLOW_LOST, FleetStep, FollowStep, IDLE, ScriptedFleet,
        };

        /// The launcher of the listed stack, the option of its robot, and the
        /// machine of its daemon, of its robot and of each lease holder.
        const LISTED: &str = "tests";

        let mut changes = $changes;
        let fleet: ScriptedFleet = ::std::clone::Clone::clone($fleet);
        let robot = fleet.robot();
        let feedback = move |step: &FleetStep| FeedbackMessage {
            change: step.change.as_str().to_owned(),
            robot: step.robot.clone(),
            revision: step.state.revision,
            listing: Listing {
                version: "unknown".to_owned(),
                core_node: LISTED.to_owned(),
                launcher: LISTED.to_owned(),
                halted: step.state.halted_by.is_some(),
                halted_by: step.state.halted_by.clone().unwrap_or_default(),
                robots: ::std::vec![ListedRobot {
                    name: robot.clone(),
                    option: LISTED.to_owned(),
                    core_node: LISTED.to_owned(),
                    kind: "simulated".to_owned(),
                    clock: "wall".to_owned(),
                    software: "running".to_owned(),
                    robot_commander: ::std::string::String::new(),
                    instances: ::std::vec::Vec::new(),
                    contracts: ::std::vec::Vec::new(),
                }],
                leases: step
                    .state
                    .lease
                    .iter()
                    .map(|lease| ListedLease {
                        robot: robot.clone(),
                        holder: lease.holder.clone(),
                        holder_core_node: LISTED.to_owned(),
                        name: lease.name.clone(),
                        open: false,
                        giver: ::std::string::String::new(),
                        giver_core_node: ::std::string::String::new(),
                        receiver: ::std::string::String::new(),
                        receiver_core_node: ::std::string::String::new(),
                    })
                    .collect(),
                options: ::std::vec::Vec::new(),
                documents: ::std::vec::Vec::new(),
                nodes: ::std::vec::Vec::new(),
            },
        };
        ::tokio::spawn(async move {
            while let Ok(pending) = changes.next_goal(IDLE).await {
                let Ok(goal) = pending.accept().await else {
                    continue;
                };
                let mut follow = fleet.follow();
                loop {
                    let next = ::tokio::select! {
                        () = goal.cancel_signal() => {
                            let _ = goal.complete_cancelled(FOLLOW_CANCELLED).await;
                            break;
                        }
                        next = follow.next() => next,
                    };
                    let FollowStep::Change(step) = next else {
                        let _ = goal
                            .fail(FailureKind::ResourceUnavailable, FOLLOW_LOST)
                            .await;
                        break;
                    };
                    if goal.publish_feedback(&feedback(&step)).await.is_err() {
                        break;
                    }
                }
            }
        })
    }};
}

/// Serves the `check_move` of the [`ScriptedFleet`] `fleet` on
/// `check_move`, the service of the fleet mock of the harness of the node
/// that expands it (`peppygen::mock::deps::fleet::Mock::check_move`), until
/// the mock stops: each request gets [`ScriptedFleet::check_move`] of the
/// instance or the robot it names ([`MoveAsk::of_request`]). Gives the task
/// that serves.
///
/// ```ignore
/// control_core::serve_fleet_check_move!(mocks.deps.fleet.check_move, &fleet);
/// ```
#[macro_export]
macro_rules! serve_fleet_check_move {
    ($check_move:expr, $fleet:expr $(,)?) => {{
        use peppygen::consumed_services::fleet::check_move::{ResponseData, ResponseDataRefusal};
        use $crate::test_support::fleet::{IDLE, MoveAsk, ScriptedFleet};

        let check_move = $check_move;
        let fleet: ScriptedFleet = ::std::clone::Clone::clone($fleet);
        ::tokio::spawn(async move {
            while let Ok((request, responder)) = check_move.next_request(IDLE).await {
                let answer = fleet.check_move(MoveAsk::of_request(request.instance, request.robot));
                let refusal = answer.refusal.map(|refusal| ResponseDataRefusal {
                    failure_kind: refusal.kind.as_str().to_owned(),
                    message: refusal.message,
                });
                let _ = responder
                    .respond(ResponseData::new(refusal, answer.revision))
                    .await;
            }
        })
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROBOT: &str = "alpha";
    const BY: &str = "mcp_inst";

    /// What `follow` gives at the first poll, `None` when it waits: a test
    /// reads a follow with no wait, so a follow that gives nothing fails it.
    async fn next_now(follow: &mut Follow) -> Option<FollowStep> {
        tokio::select! {
            biased;
            next = follow.next() => Some(next),
            () = std::future::ready(()) => None,
        }
    }

    /// The change and the revision of each step `follow` gives now, its
    /// loss as `None`, until it has none to give now.
    async fn given(follow: &mut Follow) -> Vec<Option<(ChangeKind, u64)>> {
        let mut given = Vec::new();
        while let Some(next) = next_now(follow).await {
            let FollowStep::Change(step) = next else {
                given.push(None);
                return given;
            };
            given.push(Some((step.change, step.state.revision)));
        }
        given
    }

    fn halted_refusal() -> ScriptedRefusal {
        ScriptedRefusal {
            kind: MoveRefusalKind::Halted,
            message: "the stack is halted (by mcp_inst): no move until the halt is cleared"
                .to_owned(),
        }
    }

    #[test]
    fn each_step_moves_the_revision_on_and_a_halt_ends_the_lease() {
        let fleet = ScriptedFleet::open(ROBOT);
        assert_eq!(
            fleet.now(),
            FleetState {
                revision: 1,
                halted_by: None,
                lease: None
            }
        );
        fleet.start_lease("director_inst", "run 7");
        assert_eq!(fleet.now().revision, 2);
        fleet.halt(BY);
        assert_eq!(
            fleet.now(),
            FleetState {
                revision: 4,
                halted_by: Some(BY.to_owned()),
                lease: None
            },
            "the halt, then the end of the lease"
        );
        fleet.halt("peppy-cli");
        assert_eq!(fleet.now().revision, 4, "a second halt changes nothing");
        assert_eq!(fleet.now().halted_by.as_deref(), Some(BY));
        fleet.clear_halt();
        fleet.clear_halt();
        assert_eq!(
            fleet.now(),
            FleetState {
                revision: 5,
                halted_by: None,
                lease: None
            }
        );
    }

    #[test]
    #[should_panic(expected = "the daemon refuses every lease during a halt")]
    fn a_lease_during_a_halt_fails_the_test() {
        let fleet = ScriptedFleet::open(ROBOT);
        fleet.halt(BY);
        fleet.start_lease("director_inst", "run 7");
    }

    #[test]
    #[should_panic(expected = "the robot's lease is held already")]
    fn a_second_lease_fails_the_test() {
        let fleet = ScriptedFleet::open(ROBOT);
        fleet.start_lease("director_inst", "run 7");
        fleet.start_lease("mcp_inst", "run 8");
    }

    /// A request of `check_move` that names the instance `instance`.
    fn ask_of(instance: &str) -> MoveAsk {
        MoveAsk::Instance(instance.to_owned())
    }

    #[test]
    fn a_request_names_its_instance_or_its_robot() {
        assert_eq!(
            MoveAsk::of_request(Some("backbone_inst".to_owned()), None),
            ask_of("backbone_inst")
        );
        assert_eq!(
            MoveAsk::of_request(None, Some(ROBOT.to_owned())),
            MoveAsk::Robot(ROBOT.to_owned())
        );
    }

    #[test]
    #[should_panic(expected = "peppy rejects a check_move that names both or neither")]
    fn a_request_that_names_both_fails_the_test() {
        MoveAsk::of_request(Some("backbone_inst".to_owned()), Some(ROBOT.to_owned()));
    }

    #[test]
    #[should_panic(expected = "peppy rejects a check_move that names both or neither")]
    fn a_request_that_names_neither_fails_the_test() {
        MoveAsk::of_request(None, None);
    }

    #[test]
    fn a_check_answers_from_the_newest_step_in_the_daemons_words() {
        let fleet = ScriptedFleet::open(ROBOT);
        assert_eq!(
            fleet.check_move(ask_of("backbone_inst")),
            MoveAnswer {
                refusal: None,
                revision: 1
            }
        );
        fleet.start_lease("director_inst", "run 7");
        assert_eq!(
            fleet.check_move(ask_of("backbone_inst")),
            MoveAnswer {
                refusal: Some(ScriptedRefusal {
                    kind: MoveRefusalKind::Leased,
                    message: "robot `alpha` is leased by director_inst under the name `run 7`"
                        .to_owned(),
                }),
                revision: 2
            }
        );
        fleet.hold_feed();
        fleet.halt(BY);
        assert_eq!(
            fleet.check_move(ask_of("backbone_inst")),
            MoveAnswer {
                refusal: Some(halted_refusal()),
                revision: 4
            },
            "a held feed holds nothing back from a check"
        );
    }

    #[test]
    fn each_check_is_kept_with_what_it_names_in_order() {
        let fleet = ScriptedFleet::open(ROBOT);
        assert_eq!(fleet.asked(), []);
        let by_robot = MoveAsk::Robot(ROBOT.to_owned());
        fleet.check_move(ask_of("backbone_inst"));
        fleet.check_move(by_robot.clone());
        assert_eq!(fleet.asked(), [ask_of("backbone_inst"), by_robot]);
    }

    #[tokio::test]
    async fn a_follow_gives_its_listing_then_each_step_in_order() {
        let fleet = ScriptedFleet::open(ROBOT);
        fleet.halt(BY);
        let mut follow = fleet.follow();
        assert_eq!(
            next_now(&mut follow).await,
            Some(FollowStep::Change(FleetStep {
                change: ChangeKind::Listing,
                robot: String::new(),
                state: FleetState {
                    revision: 2,
                    halted_by: Some(BY.to_owned()),
                    lease: None
                }
            }))
        );
        assert_eq!(given(&mut follow).await, []);
        fleet.clear_halt();
        fleet.start_lease("director_inst", "run 7");
        let mut steps = Vec::new();
        for _ in 0..2 {
            let Some(FollowStep::Change(step)) = next_now(&mut follow).await else {
                panic!("the follow gives a step now");
            };
            steps.push((step.change, step.robot));
        }
        assert_eq!(
            steps,
            [
                (ChangeKind::HaltEnd, String::new()),
                (ChangeKind::LeaseStart, ROBOT.to_owned())
            ]
        );
    }

    #[tokio::test]
    async fn a_held_feed_keeps_its_steps_until_its_release() {
        let fleet = ScriptedFleet::open(ROBOT);
        let mut follow = fleet.follow();
        fleet.hold_feed();
        fleet.halt(BY);
        fleet.hold_feed();
        fleet.clear_halt();
        assert_eq!(given(&mut follow).await, [Some((ChangeKind::Listing, 1))]);
        let mut later = fleet.follow();
        assert_eq!(
            given(&mut later).await,
            [Some((ChangeKind::Listing, 3))],
            "a follow's listing reads the fleet as it stands"
        );
        fleet.start_lease("director_inst", "run 7");
        assert_eq!(given(&mut later).await, [], "the hold keeps a later step");
        fleet.release_feed();
        assert_eq!(
            given(&mut follow).await,
            [
                Some((ChangeKind::HaltStart, 2)),
                Some((ChangeKind::HaltEnd, 3)),
                Some((ChangeKind::LeaseStart, 4))
            ]
        );
        assert_eq!(given(&mut later).await, [Some((ChangeKind::LeaseStart, 4))]);
    }

    #[tokio::test]
    async fn a_loss_ends_each_running_follow_after_the_steps_let_through() {
        let fleet = ScriptedFleet::open(ROBOT);
        let mut follow = fleet.follow();
        fleet.halt(BY);
        fleet.hold_feed();
        fleet.clear_halt();
        fleet.lose_follow();
        assert_eq!(
            given(&mut follow).await,
            [
                Some((ChangeKind::Listing, 1)),
                Some((ChangeKind::HaltStart, 2)),
                None
            ],
            "the held step is not given"
        );
        fleet.release_feed();
        let mut next = fleet.follow();
        assert_eq!(
            given(&mut next).await,
            [Some((ChangeKind::Listing, 3))],
            "a later follow runs on"
        );
    }

    #[tokio::test]
    async fn a_silent_fleet_gives_its_follows_nothing_until_it_answers_again() {
        let fleet = ScriptedFleet::open(ROBOT);
        let mut running = fleet.follow();
        fleet.silence();
        fleet.halt(BY);
        let mut silent = fleet.follow();
        assert_eq!(given(&mut silent).await, [], "no listing and no step");
        assert_eq!(
            given(&mut running).await,
            [
                Some((ChangeKind::Listing, 1)),
                Some((ChangeKind::HaltStart, 2))
            ],
            "a follow that runs gives on"
        );
        fleet.answer_again();
        assert_eq!(given(&mut silent).await, [None]);
        assert_eq!(given(&mut running).await, [], "the running follow runs on");
        let mut answered = fleet.follow();
        assert_eq!(given(&mut answered).await, [Some((ChangeKind::Listing, 2))]);
        fleet.answer_again();
        assert_eq!(
            given(&mut answered).await,
            [],
            "an answer of a fleet that is not silent ends no follow"
        );
    }

    #[tokio::test]
    async fn a_loss_ends_a_silent_follow() {
        let fleet = ScriptedFleet::open(ROBOT);
        fleet.silence();
        let mut silent = fleet.follow();
        fleet.lose_follow();
        assert_eq!(given(&mut silent).await, [None]);
    }

    #[tokio::test]
    async fn the_wait_for_follows_ends_at_their_count() {
        let fleet = ScriptedFleet::open(ROBOT);
        let waiting = tokio::spawn({
            let fleet = fleet.clone();
            async move { fleet.followed(2).await }
        });
        let _first = fleet.follow();
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        let _second = fleet.follow();
        tokio::task::yield_now().await;
        assert!(waiting.is_finished(), "the wait ends at the second follow");
    }
}
