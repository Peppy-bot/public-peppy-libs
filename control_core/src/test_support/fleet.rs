//! The fleet of robot_leases.v1 that a node's harness tests script, by the
//! rules of the daemon's fleet book (peppy
//! `crates/core-node-internal/src/services/fleet/book.rs`): the stack it
//! lists ([`ScriptedStack`]), its robots, the lease of each robot and the
//! halt, at a revision that each step moves on; and the stack's client, the
//! node under test, whose calls of robot_leases.v1 it answers. One macro per
//! member serves it on the fleet mock of the node's harness:
//! [`serve_fleet_changes!`](crate::serve_fleet_changes),
//! [`serve_fleet_check_move!`](crate::serve_fleet_check_move),
//! [`serve_fleet_take!`](crate::serve_fleet_take),
//! [`serve_fleet_release!`](crate::serve_fleet_release),
//! [`serve_fleet_open!`](crate::serve_fleet_open),
//! [`serve_fleet_close!`](crate::serve_fleet_close),
//! [`serve_fleet_lease!`](crate::serve_fleet_lease) and
//! [`serve_fleet_list!`](crate::serve_fleet_list).
//!
//! Each follow of `changes` gives the listing of the fleet as it stands, then
//! each later step in order. A loss ([`ScriptedFleet::lose_follow`]) ends
//! each follow that runs once it has given the steps the feed lets through,
//! and the node's next goal starts a follow at the listing of that moment. A
//! later follow ends each follow that runs once it has given its listing,
//! cancelled for [`FOLLOW_REPLACED`], as the daemon keeps one follow of
//! `changes` per process of the client (peppy `FleetBook::follow`). A
//! hold of the feed ([`ScriptedFleet::hold_feed`]) keeps the steps made under
//! it from every follow that runs until its release, and every other member
//! answers from the newest step: a test holds the feed to make a change the
//! node has not heard. A silent fleet ([`ScriptedFleet::silence`]) gives each follow it
//! starts nothing, until it answers again
//! ([`ScriptedFleet::answer_again`]) and ends each such follow as lost.
//!
//! The client takes, releases, opens and closes leases by the daemon's
//! rules, and each `lease` goal of the client gives the end of each of its
//! leases that the fleet ends: a halt ends every lease, and
//! [`ScriptedFleet::end_lease`] one, and a release of the client ends its
//! lease with the event the daemon sends the releaser. The fleet keeps each
//! call of the client in order
//! ([`ScriptedFleet::calls`]), and each request of `check_move`
//! ([`ScriptedFleet::asked`]).

use std::collections::BTreeMap;

use tokio::sync::watch;

use crate::robot_leases::{ChangeKind, LeaseEventKind, MoveRefusalKind};

/// How long a mock waits for the next request or goal of the node: longer
/// than any test.
pub const IDLE: std::time::Duration = std::time::Duration::from_secs(3600);

/// The message a lost follow fails with, as `resource_unavailable`.
pub const FOLLOW_LOST: &str = "the scripted fleet lost the follow";

/// The reason the fleet ends a follow that the node cancels with.
pub const FOLLOW_CANCELLED: &str = "the node cancelled the follow";

/// The reason the fleet ends a follow that a later follow of the node
/// replaced with: the daemon's own (peppy
/// `crates/core-node-internal/src/services/daemon_interfaces/robot_leases.rs:339`).
pub const FOLLOW_REPLACED: &str =
    "a later `changes` goal of the same process of the client replaced it";

/// The reason each `lease` goal of the client ends cancelled with at
/// [`ScriptedFleet::end_lease_goal`], as a daemon that starts again ends
/// the goals of its clients.
pub const LEASE_GOAL_ENDED: &str = "the daemon ended the lease goal (by tests)";

/// The reason the fleet ends a `lease` goal that the node cancels with.
pub const LEASE_GOAL_CANCELLED: &str = "the node cancelled the lease goal";

/// The message of each close that the fleet refuses after
/// [`ScriptedFleet::refuse_closes`], as `attempt_failed`.
pub const CLOSE_REFUSED: &str = "the daemon did not close the lease";

/// Whether a robot is a physical one or a simulation of one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RobotKind {
    Simulated,
    Physical,
}

impl RobotKind {
    /// The value the listing names it by.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Simulated => "simulated",
            Self::Physical => "physical",
        }
    }
}

/// An instance a robot runs: its name in the copy of the robot, its id, and
/// its node with the node's tag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedInstance {
    pub name: String,
    pub id: String,
    pub node: String,
    pub node_tag: String,
}

/// A contract a robot implements: its name, tag and pin, and the names of
/// the instances that implement it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedContract {
    pub name: String,
    pub tag: String,
    pub sha256: String,
    pub instances: Vec<String>,
}

/// A robot the fleet lists, on the wall clock and running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedRobot {
    pub name: String,
    pub kind: RobotKind,
    pub instances: Vec<ScriptedInstance>,
    pub contracts: Vec<ScriptedContract>,
}

impl ScriptedRobot {
    /// The simulated robot `name`, with no instance and no contract.
    pub fn named(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            kind: RobotKind::Simulated,
            instances: Vec::new(),
            contracts: Vec::new(),
        }
    }

    /// Whether the robot runs the instance `id`.
    fn runs(&self, id: &str) -> bool {
        self.instances.iter().any(|instance| instance.id == id)
    }
}

/// The document of a contract the stack lists: its name, tag and pin, and
/// its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedDocument {
    pub name: String,
    pub tag: String,
    pub sha256: String,
    pub document: String,
}

/// An implementation slot at which each instance of a node serves a
/// contract: its `link_id`, and the name and the tag of the contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedEndpoint {
    pub slot: String,
    pub contract: String,
    pub contract_tag: String,
}

/// A node the stack runs on its one machine: its name and tag, its
/// endpoints, and the manifest pin and the commit of its build there. The
/// listing gives it each instance of its name and tag that a robot runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedNode {
    pub name: String,
    pub tag: String,
    pub endpoints: Vec<ScriptedEndpoint>,
    pub manifest_sha256: String,
    pub commit: String,
}

/// What the stack launched, which no step changes: the machine of its
/// daemon, of its robots and of every client, the peppy version it runs, its
/// client (the id of the node under test, which takes leases), and the
/// documents and nodes it lists.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedStack {
    pub core_node: String,
    pub version: String,
    pub client: Option<String>,
    pub documents: Vec<ScriptedDocument>,
    pub nodes: Vec<ScriptedNode>,
}

impl Default for ScriptedStack {
    /// The stack of the launcher `tests` on the machine `tests`, a peppy
    /// build that is no release (`unknown`), with no client, document or
    /// node.
    fn default() -> Self {
        Self {
            core_node: "tests".to_owned(),
            version: "unknown".to_owned(),
            client: None,
            documents: Vec::new(),
            nodes: Vec::new(),
        }
    }
}

/// The lease of `robot`, held by the client `holder` under `name`, which the
/// holder opened for any client to move the robot when `open`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedLease {
    pub robot: String,
    pub holder: String,
    pub name: String,
    pub open: bool,
}

/// How the fleet stands: its revision, the client that halted the stack
/// while it is halted, the robots it lists, and their leases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FleetState {
    pub revision: u64,
    pub halted_by: Option<String>,
    pub robots: Vec<ScriptedRobot>,
    pub leases: Vec<ScriptedLease>,
}

impl FleetState {
    /// The lease of `robot`, if one is held.
    pub fn lease_of(&self, robot: &str) -> Option<&ScriptedLease> {
        self.leases.iter().find(|lease| lease.robot == robot)
    }

    /// The robot of a request of `check_move`: the robot it names, the copy
    /// of the named endpoint it calls, or the robot that runs the instance it
    /// calls. A harness binds the node under test outside any copy, so a
    /// fleet of one robot answers every instance for that robot.
    fn robot_of(&self, ask: &MoveAsk) -> Option<String> {
        let called = match ask {
            MoveAsk::Robot(robot) => return Some(robot.clone()),
            MoveAsk::Called(called) => called,
        };
        let mut parts = called.splitn(3, '/');
        let instance = parts.next().unwrap_or_default();
        if let Some((copy, _)) = parts.nth(1).and_then(|member| member.split_once('.')) {
            return Some(copy.to_owned());
        }
        match self.robots.as_slice() {
            [only] => Some(only.name.clone()),
            robots => robots
                .iter()
                .find(|robot| robot.runs(instance))
                .map(|robot| robot.name.clone()),
        }
    }
}

/// A feedback of `changes`: the change, its robot (empty for the listing
/// and for a change of the halt), and the fleet after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FleetStep {
    pub change: ChangeKind,
    pub robot: String,
    pub state: FleetState,
}

/// What a follow gives next: a step, its loss, or its end by a later follow
/// of the node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FollowStep {
    Change(FleetStep),
    Lost,
    Replaced,
}

/// A refusal of `check_move`: its failure kind and its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptedRefusal {
    pub kind: MoveRefusalKind,
    pub message: String,
}

/// The failure kind of a refusal of a take, a release, an open or a close
/// of the client, by robot_leases' failure kinds of those members.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseRefusalKind {
    Halted,
    Leased,
    NotLeased,
    AttemptFailed,
}

/// A refusal of a take, a release, an open or a close of the client: its
/// failure kind and its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseRefusal {
    pub kind: LeaseRefusalKind,
    pub message: String,
}

/// A request of `check_move`: what the node calls, an instance alone or with
/// its endpoint (`<instance>/<slot>`, `<instance>/<slot>/<endpoint>`), or the
/// robot it names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoveAsk {
    Called(String),
    Robot(String),
}

impl MoveAsk {
    /// The request that names `instance` or `robot`. peppy rejects a
    /// check_move that names both or neither (peppy
    /// `crates/core-node-internal/src/services/daemon_interfaces/robot_leases.rs:143-144`),
    /// so such a request fails the test.
    pub fn of_request(instance: Option<String>, robot: Option<String>) -> Self {
        match (instance, robot) {
            (Some(called), None) => Self::Called(called),
            (None, Some(robot)) => Self::Robot(robot),
            (instance, robot) => panic!(
                "peppy rejects a check_move that names both or neither of instance and robot: \
                 instance {instance:?}, robot {robot:?}"
            ),
        }
    }

    /// What it calls, or the robot it names.
    fn target(&self) -> &str {
        match self {
            Self::Called(target) | Self::Robot(target) => target,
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

/// A feedback of the client's `lease` goal: its event, its robot, and its
/// cause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseEvent {
    pub event: LeaseEventKind,
    pub robot: String,
    pub cause: String,
}

/// What a `lease` goal of the client gives next: an event, or the end of
/// the goal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeaseGoalStep {
    Event(LeaseEvent),
    Ended,
}

#[derive(Debug)]
struct Script {
    stack: ScriptedStack,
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
    /// Each call of the client so far, in order.
    calls: Vec<String>,
    /// How the client's last lease of each robot ended, by robot.
    endings: BTreeMap<String, String>,
    /// Every event for the client's `lease` goals, in order.
    lease_events: Vec<LeaseEvent>,
    /// The ends of the client's `lease` goals so far.
    lease_goal_ends: u64,
    /// The client's `lease` goals that run.
    lease_goals: u64,
    /// Whether the fleet refuses each close.
    closes_refused: bool,
    /// Whether each lease the client takes ends right after its take.
    leases_end_at_take: bool,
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

    /// The client: the node under test.
    fn client(&self) -> &str {
        self.stack
            .client
            .as_deref()
            .expect("the stack of a fleet that serves the client's calls names its client")
    }

    /// Makes the step of `change` to `robot` that `after` gives from the
    /// newest state, at the next revision.
    fn step(&mut self, change: ChangeKind, robot: &str, after: impl FnOnce(&mut FleetState)) {
        let mut state = self.newest().clone();
        after(&mut state);
        state.revision += 1;
        self.steps.push(FleetStep {
            change,
            robot: robot.to_owned(),
            state,
        });
    }

    /// Ends the lease of `robot` for `cause`; a lease of the client ends
    /// with an event of its `lease` goals when `told`.
    fn end_lease(&mut self, robot: &str, cause: &str, told: bool) {
        let holder = self
            .newest()
            .lease_of(robot)
            .unwrap_or_else(|| panic!("robot `{robot}` has no lease to end"))
            .holder
            .clone();
        if self.stack.client.as_deref() == Some(holder.as_str()) {
            self.endings
                .insert(robot.to_owned(), format!("its lease ended: {cause}"));
            if told {
                self.lease_events.push(LeaseEvent {
                    event: LeaseEventKind::LeaseEnd,
                    robot: robot.to_owned(),
                    cause: cause.to_owned(),
                });
            }
        }
        self.step(ChangeKind::LeaseEnd, robot, |state| {
            state.leases.retain(|lease| lease.robot != robot);
        });
    }

    /// The refusal of the client, which holds no lease of `robot`, with how
    /// its last lease of the robot ended.
    fn not_leased(&self, robot: &str) -> String {
        let how = self
            .endings
            .get(robot)
            .map_or("it never held the lease", String::as_str);
        format!("{} holds no lease of robot `{robot}`: {how}", self.client())
    }

    /// The refusal of `what` during a halt, in the daemon's words.
    fn halted(&self, what: &str) -> Option<LeaseRefusal> {
        let by = self.newest().halted_by.as_ref()?;
        Some(LeaseRefusal {
            kind: LeaseRefusalKind::Halted,
            message: format!(
                "the stack is halted (by {by}), so {what} is refused until the halt is cleared"
            ),
        })
    }

    /// The client's lease of `robot`, or the refusal that it holds none.
    fn held(&self, robot: &str) -> Result<&ScriptedLease, LeaseRefusal> {
        self.newest()
            .lease_of(robot)
            .filter(|lease| lease.holder == self.client())
            .ok_or_else(|| LeaseRefusal {
                kind: LeaseRefusalKind::NotLeased,
                message: self.not_leased(robot),
            })
    }
}

/// The refusal of a move of `robot` by a client other than the holder of
/// `lease`, in the daemon's words.
fn leased_by_another(robot: &str, lease: &ScriptedLease) -> String {
    format!(
        "robot `{robot}` is leased by {} under the name `{}`",
        lease.holder, lease.name
    )
}

/// The fleet of a test. Clones share one fleet.
#[derive(Clone, Debug)]
pub struct ScriptedFleet(watch::Sender<Script>);

impl ScriptedFleet {
    /// The fleet of `robot` on [`ScriptedStack::default`], at its first
    /// revision, with no halt and no lease.
    pub fn open(robot: &str) -> Self {
        Self::launch(ScriptedStack::default(), vec![ScriptedRobot::named(robot)])
    }

    /// The fleet of `robots` on `stack`, at its first revision, with no halt
    /// and no lease.
    pub fn launch(stack: ScriptedStack, robots: Vec<ScriptedRobot>) -> Self {
        let opening = FleetStep {
            change: ChangeKind::Listing,
            robot: String::new(),
            state: FleetState {
                revision: 1,
                halted_by: None,
                robots,
                leases: Vec::new(),
            },
        };
        Self(watch::Sender::new(Script {
            stack,
            steps: vec![opening],
            held_from: None,
            losses: 0,
            follows: 0,
            silent: false,
            answers: 0,
            asks: Vec::new(),
            calls: Vec::new(),
            endings: BTreeMap::new(),
            lease_events: Vec::new(),
            lease_goal_ends: 0,
            lease_goals: 0,
            closes_refused: false,
            leases_end_at_take: false,
        }))
    }

    /// The first robot of the fleet.
    pub fn robot(&self) -> String {
        self.now()
            .robots
            .first()
            .expect("the fleet lists a robot")
            .name
            .clone()
    }

    /// What the stack launched.
    pub fn stack(&self) -> ScriptedStack {
        self.0.borrow().stack.clone()
    }

    /// How the fleet stands now, the steps the feed holds included.
    pub fn now(&self) -> FleetState {
        self.0.borrow().newest().clone()
    }

    /// Resolves once the fleet stands as `condition` holds, with how it
    /// stands then.
    pub async fn stands(&self, condition: impl Fn(&FleetState) -> bool) -> FleetState {
        self.0
            .subscribe()
            .wait_for(|script| condition(script.newest()))
            .await
            .map(|script| script.newest().clone())
            .expect("the fleet holds the sender of the receiver it waits on")
    }

    /// Halts the stack for `by`, which ends every lease after it, each
    /// lease of the client with an event of its `lease` goals; a halted
    /// stack changes nothing.
    pub fn halt(&self, by: &str) {
        self.0.send_modify(|script| {
            if script.newest().halted_by.is_some() {
                return;
            }
            script.step(ChangeKind::HaltStart, "", |state| {
                state.halted_by = Some(by.to_owned());
            });
            let cause = format!("the stack is halted (by {by})");
            let robots: Vec<String> = script
                .newest()
                .leases
                .iter()
                .map(|lease| lease.robot.clone())
                .collect();
            for robot in robots {
                script.end_lease(&robot, &cause, true);
            }
        });
    }

    /// Ends the halt; a stack that is not halted changes nothing.
    pub fn clear_halt(&self) {
        self.0.send_modify(|script| {
            if script.newest().halted_by.is_none() {
                return;
            }
            script.step(ChangeKind::HaltEnd, "", |state| state.halted_by = None);
        });
    }

    /// Another client, `holder`, takes the lease of the first robot under
    /// `name` ([`ScriptedFleet::start_lease_of`]).
    pub fn start_lease(&self, holder: &str, name: &str) {
        self.start_lease_of(&self.robot(), holder, name);
    }

    /// Another client, `holder`, takes the lease of `robot` under `name`.
    /// The daemon refuses every lease during a halt, and a lease while
    /// another one holds changes holder, so a test that scripts either
    /// fails.
    pub fn start_lease_of(&self, robot: &str, holder: &str, name: &str) {
        self.0.send_modify(|script| {
            let now = script.newest();
            assert!(
                now.halted_by.is_none(),
                "the daemon refuses every lease during a halt"
            );
            assert!(
                now.lease_of(robot).is_none(),
                "the robot's lease is held already"
            );
            let lease = ScriptedLease {
                robot: robot.to_owned(),
                holder: holder.to_owned(),
                name: name.to_owned(),
                open: false,
            };
            script.step(ChangeKind::LeaseStart, robot, |state| {
                state.leases.push(lease);
            });
        });
    }

    /// The holder of the lease of `robot` opens it for any client to move
    /// the robot; an open lease changes nothing.
    pub fn open_lease(&self, robot: &str) {
        self.set_open(robot, true);
    }

    /// The holder of the lease of `robot` closes it; a closed lease changes
    /// nothing.
    pub fn close_lease(&self, robot: &str) {
        self.set_open(robot, false);
    }

    fn set_open(&self, robot: &str, open: bool) {
        self.0.send_modify(|script| {
            let lease = script
                .newest()
                .lease_of(robot)
                .unwrap_or_else(|| panic!("robot `{robot}` has no lease to open or close"));
            if lease.open == open {
                return;
            }
            let change = match open {
                true => ChangeKind::LeaseOpen,
                false => ChangeKind::LeaseClose,
            };
            script.step(change, robot, |state| {
                state
                    .leases
                    .iter_mut()
                    .filter(|lease| lease.robot == robot)
                    .for_each(|lease| lease.open = open);
            });
        });
    }

    /// Ends the lease of `robot` for `cause`, as a stack reset does: a lease
    /// of the client ends with an event of its `lease` goals. A test that
    /// ends a lease no client holds fails.
    pub fn end_lease(&self, robot: &str, cause: &str) {
        self.0
            .send_modify(|script| script.end_lease(robot, cause, true));
    }

    /// `robot` joins the stack. A robot of the same name on the stack fails
    /// the test.
    pub fn join(&self, robot: ScriptedRobot) {
        self.0.send_modify(|script| {
            let name = robot.name.clone();
            assert!(
                script
                    .newest()
                    .robots
                    .iter()
                    .all(|listed| listed.name != name),
                "robot `{name}` is on the stack already"
            );
            script.step(ChangeKind::Join, &name, |state| state.robots.push(robot));
        });
    }

    /// The robot `name` leaves the stack. A test that removes a robot it
    /// does not list, or one with a lease, fails.
    pub fn leave(&self, name: &str) {
        self.0.send_modify(|script| {
            let now = script.newest();
            assert!(
                now.robots.iter().any(|robot| robot.name == name),
                "robot `{name}` is not on the stack"
            );
            assert!(
                now.lease_of(name).is_none(),
                "robot `{name}` leaves with no lease: end its lease first"
            );
            script.step(ChangeKind::Removal, name, |state| {
                state.robots.retain(|robot| robot.name != name);
            });
        });
    }

    /// The fleet refuses each close of the client from now on, with
    /// [`CLOSE_REFUSED`].
    pub fn refuse_closes(&self) {
        self.0.send_modify(|script| script.closes_refused = true);
    }

    /// Each lease the client takes from now on ends right after its take
    /// with no event, as a removal of its robot ends it before the client
    /// hears of it.
    pub fn end_leases_at_take(&self) {
        self.0
            .send_modify(|script| script.leases_end_at_take = true);
    }

    /// Ends each `lease` goal of the client that runs, cancelled with
    /// [`LEASE_GOAL_ENDED`], once it has given its events.
    pub fn end_lease_goal(&self) {
        self.0.send_modify(|script| script.lease_goal_ends += 1);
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
    /// silent fleet starts a follow that gives nothing. It ends each follow
    /// that runs ([`FollowStep::Replaced`]).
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
                number: script.follows,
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

    /// Starts a `lease` goal of the client: it gives each event for the
    /// client from now on, until [`ScriptedFleet::end_lease_goal`]. The
    /// client is a lease holder while one runs.
    pub fn lease_goal(&self) -> LeaseGoal {
        let mut started = None;
        self.0.send_modify(|script| {
            script.lease_goals += 1;
            started = Some(LeaseGoal {
                fleet: self.clone(),
                next_event: script.lease_events.len(),
                ends: script.lease_goal_ends,
            });
        });
        started.expect("the goal starts in the step above")
    }

    /// Keeps `ask` and gives the answer of `check_move` now, at the newest
    /// revision, by the daemon's rules and in its words: refused with
    /// `halted` during a halt; for the robot that `ask` names, whose copy is
    /// that of the endpoint it calls, or that runs the instance it calls
    /// (every instance, in a fleet of one robot), allowed under an open
    /// lease or one of the client, refused with
    /// `leased` under any other lease, and, with no lease, refused with
    /// `not_leased` while a `lease` goal of the client runs and allowed
    /// otherwise; allowed for an instance that no robot runs.
    pub fn check_move(&self, ask: MoveAsk) -> MoveAnswer {
        let mut answer = None;
        self.0.send_modify(|script| {
            script.calls.push(format!("check_move {}", ask.target()));
            let now = script.newest();
            let refusal = match (&now.halted_by, now.robot_of(&ask)) {
                (Some(by), _) => Some(ScriptedRefusal {
                    kind: MoveRefusalKind::Halted,
                    message: format!(
                        "the stack is halted (by {by}): no move until the halt is cleared"
                    ),
                }),
                (None, None) => None,
                (None, Some(robot)) => match now.lease_of(&robot) {
                    Some(lease)
                        if lease.open || script.stack.client.as_ref() == Some(&lease.holder) =>
                    {
                        None
                    }
                    Some(lease) => Some(ScriptedRefusal {
                        kind: MoveRefusalKind::Leased,
                        message: leased_by_another(&robot, lease),
                    }),
                    None if script.lease_goals > 0 => Some(ScriptedRefusal {
                        kind: MoveRefusalKind::NotLeased,
                        message: script.not_leased(&robot),
                    }),
                    None => None,
                },
            };
            answer = Some(MoveAnswer {
                refusal,
                revision: now.revision,
            });
            script.asks.push(ask);
        });
        answer.expect("the check answers in the step above")
    }

    /// Each request of `check_move` so far, in order.
    pub fn asked(&self) -> Vec<MoveAsk> {
        self.0.borrow().asks.clone()
    }

    /// Each call of the client so far, in order: `take <robot> <name>`,
    /// `release <robot>`, `open <robot>`, `close <robot>`, and
    /// `check_move <instance or robot>`.
    pub fn calls(&self) -> Vec<String> {
        self.0.borrow().calls.clone()
    }

    /// Serves the client's take of `robot` under `name`, by the daemon's
    /// rules and in its words: refused with `halted` during a halt and with
    /// `leased` under another client's lease; a lease of the client changes
    /// nothing, and a free robot's lease starts.
    pub fn take(&self, robot: &str, name: &str) -> Result<(), LeaseRefusal> {
        let mut taken = Ok(());
        self.0.send_modify(|script| {
            script.calls.push(format!("take {robot} {name}"));
            taken = take_by_the_client(script, robot, name);
        });
        taken
    }

    /// Serves the client's release of `robot`: its lease ends, and its
    /// `lease` goals give the end, as the daemon tells the releaser; refused
    /// with `not_leased` when the client holds no lease of it.
    pub fn release(&self, robot: &str) -> Result<(), LeaseRefusal> {
        let mut released = Ok(());
        self.0.send_modify(|script| {
            script.calls.push(format!("release {robot}"));
            released = script.held(robot).map(drop);
            if released.is_ok() {
                let cause = format!("{} released it", script.client());
                script.end_lease(robot, &cause, true);
            }
        });
        released
    }

    /// Serves the client's open of its lease of `robot`, by the daemon's
    /// rules: refused with `halted` during a halt and with `not_leased`
    /// when the client holds no lease of it.
    pub fn open_by_the_client(&self, robot: &str) -> Result<(), LeaseRefusal> {
        let mut opened = Ok(());
        self.0.send_modify(|script| {
            script.calls.push(format!("open {robot}"));
            let what = format!("opening the lease of robot `{robot}`");
            opened = match script.halted(&what) {
                Some(refusal) => Err(refusal),
                None => script.held(robot).map(drop),
            };
        });
        opened?;
        self.open_lease(robot);
        Ok(())
    }

    /// Serves the client's close of its lease of `robot`: refused with
    /// `not_leased` when the client holds no lease of it, and with
    /// [`CLOSE_REFUSED`] after [`ScriptedFleet::refuse_closes`].
    pub fn close_by_the_client(&self, robot: &str) -> Result<(), LeaseRefusal> {
        let mut closed = Ok(());
        self.0.send_modify(|script| {
            script.calls.push(format!("close {robot}"));
            closed = match script.closes_refused {
                true => Err(LeaseRefusal {
                    kind: LeaseRefusalKind::AttemptFailed,
                    message: CLOSE_REFUSED.to_owned(),
                }),
                false => script.held(robot).map(drop),
            };
        });
        closed?;
        self.close_lease(robot);
        Ok(())
    }
}

/// The client's take of `robot` under `name` in `script`.
fn take_by_the_client(script: &mut Script, robot: &str, name: &str) -> Result<(), LeaseRefusal> {
    if let Some(refusal) = script.halted(&format!("a lease of robot `{robot}`")) {
        return Err(refusal);
    }
    let client = script.client().to_owned();
    match script.newest().lease_of(robot) {
        Some(lease) if lease.holder == client => return Ok(()),
        Some(lease) => {
            return Err(LeaseRefusal {
                kind: LeaseRefusalKind::Leased,
                message: leased_by_another(robot, lease),
            });
        }
        None => {}
    }
    let lease = ScriptedLease {
        robot: robot.to_owned(),
        holder: client,
        name: name.to_owned(),
        open: false,
    };
    script.endings.remove(robot);
    script.step(ChangeKind::LeaseStart, robot, |state| {
        state.leases.push(lease)
    });
    if script.leases_end_at_take {
        script.end_lease(robot, &format!("robot `{robot}` left the stack"), false);
    }
    Ok(())
}

/// One follow of `changes`: its listing, then each later step the feed lets
/// through, until a loss or a later follow; or, started by a silent fleet,
/// nothing until the fleet answers again, a loss or a later follow.
#[derive(Debug)]
pub struct Follow {
    fleet: ScriptedFleet,
    /// The follows the node started up to this one, this one included: a
    /// follow with a higher count replaces it.
    number: u64,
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
    /// the fleet answers again or loses it, and nothing before. Once the node
    /// started a later follow, the end replaced, before any other step, as
    /// the daemon's follow reads its replacement before its next change.
    pub async fn next(&mut self) -> FollowStep {
        if let Some(listing) = self.listing.take() {
            return FollowStep::Change(listing);
        }
        let (number, next_step, losses, silent_since) =
            (self.number, self.next_step, self.losses, self.silent_since);
        let mut script = self.fleet.0.subscribe();
        let script = script
            .wait_for(|script| {
                script.follows > number
                    || script.losses > losses
                    || match silent_since {
                        Some(answers) => script.answers > answers,
                        None => script.let_through() > next_step,
                    }
            })
            .await
            .expect("the follow holds the sender of the receiver it waits on");
        if script.follows > number {
            return FollowStep::Replaced;
        }
        if silent_since.is_some() || script.let_through() <= next_step {
            return FollowStep::Lost;
        }
        let step = script.steps[next_step].clone();
        drop(script);
        self.next_step += 1;
        FollowStep::Change(step)
    }
}

/// One `lease` goal of the client: each event for the client after its
/// start, until the fleet ends it. The client is no lease holder once every
/// such goal is dropped.
#[derive(Debug)]
pub struct LeaseGoal {
    fleet: ScriptedFleet,
    /// The event this goal gives next.
    next_event: usize,
    /// The ends of the client's goals before this one started.
    ends: u64,
}

impl LeaseGoal {
    /// The next event for the client, once there is one; the end once the
    /// fleet ended the goal and the goal has given every event.
    pub async fn next(&mut self) -> LeaseGoalStep {
        let (next_event, ends) = (self.next_event, self.ends);
        let mut script = self.fleet.0.subscribe();
        let script = script
            .wait_for(|script| {
                script.lease_events.len() > next_event || script.lease_goal_ends > ends
            })
            .await
            .expect("the goal holds the sender of the receiver it waits on");
        let Some(event) = script.lease_events.get(next_event).cloned() else {
            return LeaseGoalStep::Ended;
        };
        drop(script);
        self.next_event += 1;
        LeaseGoalStep::Event(event)
    }
}

impl Drop for LeaseGoal {
    fn drop(&mut self) {
        self.fleet.0.send_modify(|script| script.lease_goals -= 1);
    }
}

/// The listing of `state` on `stack`, as the generated type `$listing` of
/// the node that expands it, built of the generated types of its items: each
/// robot on the wall clock and running, with its instances and contracts;
/// every machine, the stack's; and each node with its endpoints and the
/// instances of its name and tag that the robots run.
#[doc(hidden)]
#[macro_export]
macro_rules! __scripted_listing {
    ($stack:expr, $state:expr, $listing:ident {
        $robot:ident, $instance:ident, $contract:ident, $lease:ident,
        $document:ident, $node:ident, $node_endpoint:ident, $machine:ident,
        $node_instance:ident $(,)?
    }) => {{
        let stack: &$crate::test_support::fleet::ScriptedStack = $stack;
        let state: &$crate::test_support::fleet::FleetState = $state;
        let core_node = || ::std::clone::Clone::clone(&stack.core_node);
        $listing {
            version: stack.version.clone(),
            core_node: core_node(),
            launcher: "tests".to_owned(),
            halted: state.halted_by.is_some(),
            halted_by: state.halted_by.clone().unwrap_or_default(),
            robots: state
                .robots
                .iter()
                .map(|robot| $robot {
                    name: robot.name.clone(),
                    option: "tests".to_owned(),
                    core_node: core_node(),
                    kind: robot.kind.as_str().to_owned(),
                    clock: "wall".to_owned(),
                    software: "running".to_owned(),
                    robot_commander: ::std::string::String::new(),
                    instances: robot
                        .instances
                        .iter()
                        .map(|instance| $instance {
                            name: instance.name.clone(),
                            instance: instance.id.clone(),
                            core_node: core_node(),
                            node: instance.node.clone(),
                            node_tag: instance.node_tag.clone(),
                        })
                        .collect(),
                    contracts: robot
                        .contracts
                        .iter()
                        .map(|contract| $contract {
                            name: contract.name.clone(),
                            tag: contract.tag.clone(),
                            sha256: contract.sha256.clone(),
                            instances: contract.instances.clone(),
                        })
                        .collect(),
                })
                .collect(),
            leases: state
                .leases
                .iter()
                .map(|lease| $lease {
                    robot: lease.robot.clone(),
                    holder: lease.holder.clone(),
                    holder_core_node: core_node(),
                    name: lease.name.clone(),
                    open: lease.open,
                    giver: ::std::string::String::new(),
                    giver_core_node: ::std::string::String::new(),
                    receiver: ::std::string::String::new(),
                    receiver_core_node: ::std::string::String::new(),
                })
                .collect(),
            options: ::std::vec::Vec::new(),
            documents: stack
                .documents
                .iter()
                .map(|document| $document {
                    name: document.name.clone(),
                    tag: document.tag.clone(),
                    sha256: document.sha256.clone(),
                    document: document.document.clone(),
                })
                .collect(),
            nodes: stack
                .nodes
                .iter()
                .map(|node| $node {
                    name: node.name.clone(),
                    tag: node.tag.clone(),
                    endpoints: node
                        .endpoints
                        .iter()
                        .map(|endpoint| $node_endpoint {
                            slot: endpoint.slot.clone(),
                            contract: endpoint.contract.clone(),
                            contract_tag: endpoint.contract_tag.clone(),
                        })
                        .collect(),
                    machines: ::std::vec![$machine {
                        core_node: core_node(),
                        manifest_sha256: node.manifest_sha256.clone(),
                        commit: node.commit.clone(),
                    }],
                    instances: state
                        .robots
                        .iter()
                        .flat_map(|robot| {
                            robot
                                .instances
                                .iter()
                                .filter(|instance| {
                                    instance.node == node.name && instance.node_tag == node.tag
                                })
                                .map(|instance| $node_instance {
                                    instance: instance.id.clone(),
                                    core_node: core_node(),
                                    robot: robot.name.clone(),
                                })
                        })
                        .collect(),
                })
                .collect(),
        }
    }};
}

/// Serves the `changes` of the [`ScriptedFleet`] `fleet` on `changes`, the
/// action of the fleet mock of the harness of the node that expands it
/// (`peppygen::mock::deps::fleet::Mock::changes`), until the mock stops.
/// Each goal of the node starts a follow ([`ScriptedFleet::follow`]), whose
/// feedback is each step it gives, its listing first: a listing of the
/// fleet's [`ScriptedStack`]. A silent fleet accepts the goal and gives it
/// nothing. A loss fails the goal with `resource_unavailable` and
/// [`FOLLOW_LOST`]; a cancel of the node ends it cancelled for
/// [`FOLLOW_CANCELLED`], and a later goal of the node for
/// [`FOLLOW_REPLACED`]: each goal runs while the next is taken, as the
/// daemon takes them. Gives the task that serves.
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
            RobotLeasesChangesActionFeedbackMessageListingDocumentsItem as ListedDocument,
            RobotLeasesChangesActionFeedbackMessageListingLeasesItem as ListedLease,
            RobotLeasesChangesActionFeedbackMessageListingNodesItem as ListedNode,
            RobotLeasesChangesActionFeedbackMessageListingNodesItemEndpointsItem as ListedEndpoint,
            RobotLeasesChangesActionFeedbackMessageListingNodesItemInstancesItem as ListedNodeInstance,
            RobotLeasesChangesActionFeedbackMessageListingNodesItemMachinesItem as ListedMachine,
            RobotLeasesChangesActionFeedbackMessageListingRobotsItem as ListedRobot,
            RobotLeasesChangesActionFeedbackMessageListingRobotsItemContractsItem as ListedContract,
            RobotLeasesChangesActionFeedbackMessageListingRobotsItemInstancesItem as ListedInstance,
        };
        use peppygen::mock::deps::fleet::changes::FailureKind;
        use $crate::test_support::fleet::{
            FOLLOW_CANCELLED, FOLLOW_LOST, FOLLOW_REPLACED, FleetStep, FollowStep, IDLE,
            ScriptedFleet,
        };

        let mut changes = $changes;
        let fleet: ScriptedFleet = ::std::clone::Clone::clone($fleet);
        let stack = fleet.stack();
        let feedback = ::std::sync::Arc::new(move |step: &FleetStep| FeedbackMessage {
            change: step.change.as_str().to_owned(),
            robot: step.robot.clone(),
            revision: step.state.revision,
            listing: $crate::__scripted_listing!(&stack, &step.state, Listing {
                ListedRobot, ListedInstance, ListedContract, ListedLease,
                ListedDocument, ListedNode, ListedEndpoint, ListedMachine, ListedNodeInstance,
            }),
        });
        ::tokio::spawn(async move {
            let mut goals = ::tokio::task::JoinSet::new();
            while let Ok(pending) = changes.next_goal(IDLE).await {
                let Ok(goal) = pending.accept().await else {
                    continue;
                };
                let mut follow = fleet.follow();
                let feedback = ::std::sync::Arc::clone(&feedback);
                goals.spawn(async move {
                    loop {
                        let next = ::tokio::select! {
                            () = goal.cancel_signal() => {
                                let _ = goal.complete_cancelled(FOLLOW_CANCELLED).await;
                                break;
                            }
                            next = follow.next() => next,
                        };
                        let step = match next {
                            FollowStep::Change(step) => step,
                            FollowStep::Lost => {
                                let _ = goal
                                    .fail(FailureKind::ResourceUnavailable, FOLLOW_LOST)
                                    .await;
                                break;
                            }
                            FollowStep::Replaced => {
                                let _ = goal.complete_cancelled(FOLLOW_REPLACED).await;
                                break;
                            }
                        };
                        if goal.publish_feedback(&feedback(&step)).await.is_err() {
                            break;
                        }
                    }
                });
            }
            while goals.join_next().await.is_some() {}
        })
    }};
}

/// Serves the `check_move` of the [`ScriptedFleet`] `fleet` on
/// `check_move`, the service of the fleet mock of the harness of the node
/// that expands it (`peppygen::mock::deps::fleet::Mock::check_move`), until
/// the mock stops: each request gets [`ScriptedFleet::check_move`] of what
/// it calls or the robot it names ([`MoveAsk::of_request`]). Gives the task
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

/// Serves each request of `$service`, the service `$member` of the fleet
/// mock of the node that expands it, with `$call` on the fleet `$fleet` and
/// the request `$request`: a yes, or the refusal it gives, whose kinds
/// `$kind` the member names. Gives the task that serves.
#[doc(hidden)]
#[macro_export]
macro_rules! __serve_fleet_lease_call {
    ($member:ident, $service:expr, $fleet:expr, [$($kind:ident),+],
     |$scripted:ident, $request:ident| $call:expr) => {{
        use peppygen::mock::deps::fleet::$member::FailureKind;
        use $crate::test_support::fleet::{IDLE, LeaseRefusalKind, ScriptedFleet};

        let service = $service;
        let $scripted: ScriptedFleet = ::std::clone::Clone::clone($fleet);
        ::tokio::spawn(async move {
            while let Ok(($request, responder)) = service.next_request(IDLE).await {
                let _ = match $call {
                    Ok(()) => responder.respond().await,
                    Err(refusal) => {
                        let kind = match refusal.kind {
                            $(LeaseRefusalKind::$kind => FailureKind::$kind,)+
                            other => ::std::unreachable!(
                                "the fleet refuses a {} with {:?}, which it names no kind of",
                                ::std::stringify!($member),
                                other
                            ),
                        };
                        responder.respond_failure(kind, refusal.message).await
                    }
                };
            }
        })
    }};
}

/// Serves the `take` of the [`ScriptedFleet`] `fleet` on `take`, the service
/// of the fleet mock of the harness of the node that expands it
/// (`peppygen::mock::deps::fleet::Mock::take`), until the mock stops: each
/// request gets [`ScriptedFleet::take`] of the robot and the name it gives.
/// Gives the task that serves.
#[macro_export]
macro_rules! serve_fleet_take {
    ($take:expr, $fleet:expr $(,)?) => {
        $crate::__serve_fleet_lease_call!(
            take,
            $take,
            $fleet,
            [Halted, Leased],
            |fleet, request| { fleet.take(&request.robot, &request.name) }
        )
    };
}

/// Serves the `release` of the [`ScriptedFleet`] `fleet` on `release`, as
/// [`serve_fleet_take!`](crate::serve_fleet_take) serves `take`, with
/// [`ScriptedFleet::release`].
#[macro_export]
macro_rules! serve_fleet_release {
    ($release:expr, $fleet:expr $(,)?) => {
        $crate::__serve_fleet_lease_call!(
            release,
            $release,
            $fleet,
            [NotLeased],
            |fleet, request| { fleet.release(&request.robot) }
        )
    };
}

/// Serves the `open` of the [`ScriptedFleet`] `fleet` on `open`, as
/// [`serve_fleet_take!`](crate::serve_fleet_take) serves `take`, with
/// [`ScriptedFleet::open_by_the_client`].
#[macro_export]
macro_rules! serve_fleet_open {
    ($open:expr, $fleet:expr $(,)?) => {
        $crate::__serve_fleet_lease_call!(
            open,
            $open,
            $fleet,
            [Halted, NotLeased],
            |fleet, request| fleet.open_by_the_client(&request.robot)
        )
    };
}

/// Serves the `close` of the [`ScriptedFleet`] `fleet` on `close`, as
/// [`serve_fleet_take!`](crate::serve_fleet_take) serves `take`, with
/// [`ScriptedFleet::close_by_the_client`].
#[macro_export]
macro_rules! serve_fleet_close {
    ($close:expr, $fleet:expr $(,)?) => {
        $crate::__serve_fleet_lease_call!(
            close,
            $close,
            $fleet,
            [NotLeased, AttemptFailed],
            |fleet, request| fleet.close_by_the_client(&request.robot)
        )
    };
}

/// Serves the `lease` of the [`ScriptedFleet`] `fleet` on `lease`, the
/// action of the fleet mock of the harness of the node that expands it
/// (`peppygen::mock::deps::fleet::Mock::lease`), until the mock stops. Each
/// goal of the node starts a `lease` goal of the client
/// ([`ScriptedFleet::lease_goal`]), whose feedback is each event it gives;
/// its end ends the goal cancelled for [`LEASE_GOAL_ENDED`], and a cancel of
/// the node ends it cancelled for [`LEASE_GOAL_CANCELLED`]. Gives the task
/// that serves.
#[macro_export]
macro_rules! serve_fleet_lease {
    ($lease:expr, $fleet:expr $(,)?) => {{
        use peppygen::consumed_actions::fleet::lease::FeedbackMessage;
        use $crate::test_support::fleet::{
            IDLE, LEASE_GOAL_CANCELLED, LEASE_GOAL_ENDED, LeaseGoalStep, ScriptedFleet,
        };

        let mut lease = $lease;
        let fleet: ScriptedFleet = ::std::clone::Clone::clone($fleet);
        ::tokio::spawn(async move {
            while let Ok(pending) = lease.next_goal(IDLE).await {
                let Ok(goal) = pending.accept().await else {
                    continue;
                };
                let mut events = fleet.lease_goal();
                loop {
                    let next = ::tokio::select! {
                        () = goal.cancel_signal() => {
                            let _ = goal.complete_cancelled(LEASE_GOAL_CANCELLED).await;
                            break;
                        }
                        next = events.next() => next,
                    };
                    let LeaseGoalStep::Event(event) = next else {
                        let _ = goal.complete_cancelled(LEASE_GOAL_ENDED).await;
                        break;
                    };
                    let feedback = FeedbackMessage {
                        event: event.event.as_str().to_owned(),
                        robot: event.robot,
                        giver: ::std::string::String::new(),
                        giver_core_node: ::std::string::String::new(),
                        cause: event.cause,
                    };
                    if goal.publish_feedback(&feedback).await.is_err() {
                        break;
                    }
                }
            }
        })
    }};
}

/// Serves the `list` of the [`ScriptedFleet`] `fleet` on `list`, the service
/// of the fleet mock of the harness of the node that expands it
/// (`peppygen::mock::deps::fleet::Mock::list`), until the mock stops: each
/// request gets the listing of the fleet as it stands now, as
/// [`serve_fleet_changes!`](crate::serve_fleet_changes) lists it. Gives the
/// task that serves.
#[macro_export]
macro_rules! serve_fleet_list {
    ($list:expr, $fleet:expr $(,)?) => {{
        use peppygen::consumed_services::fleet::list::{
            ResponseData, ResponseDataDocumentsItem, ResponseDataLeasesItem, ResponseDataNodesItem,
            ResponseDataNodesItemEndpointsItem, ResponseDataNodesItemInstancesItem,
            ResponseDataNodesItemMachinesItem, ResponseDataRobotsItem,
            ResponseDataRobotsItemContractsItem, ResponseDataRobotsItemInstancesItem,
        };
        use $crate::test_support::fleet::{IDLE, ScriptedFleet};

        let list = $list;
        let fleet: ScriptedFleet = ::std::clone::Clone::clone($fleet);
        let stack = fleet.stack();
        ::tokio::spawn(async move {
            while let Ok(responder) = list.next_request(IDLE).await {
                let listing = $crate::__scripted_listing!(
                    &stack,
                    &fleet.now(),
                    ResponseData {
                        ResponseDataRobotsItem,
                        ResponseDataRobotsItemInstancesItem,
                        ResponseDataRobotsItemContractsItem,
                        ResponseDataLeasesItem,
                        ResponseDataDocumentsItem,
                        ResponseDataNodesItem,
                        ResponseDataNodesItemEndpointsItem,
                        ResponseDataNodesItemMachinesItem,
                        ResponseDataNodesItemInstancesItem,
                    }
                );
                let _ = responder.respond(listing).await;
            }
        })
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROBOT: &str = "alpha";
    const BY: &str = "mcp_inst";
    const CLIENT: &str = "commander_inst";
    const DIRECTOR: &str = "director_inst";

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
    /// loss as `None`, until it has none to give now. A follow that a later
    /// one replaced fails the test: a test reads that end with [`next_now`].
    async fn given(follow: &mut Follow) -> Vec<Option<(ChangeKind, u64)>> {
        let mut given = Vec::new();
        while let Some(next) = next_now(follow).await {
            match next {
                FollowStep::Change(step) => given.push(Some((step.change, step.state.revision))),
                FollowStep::Lost => {
                    given.push(None);
                    return given;
                }
                FollowStep::Replaced => {
                    panic!("a later follow replaced the follow after {given:?}")
                }
            }
        }
        given
    }

    /// The event and the robot of each event `goal` gives now, its end as
    /// `None`, until it has none to give now.
    async fn events_now(goal: &mut LeaseGoal) -> Vec<Option<(LeaseEventKind, String, String)>> {
        let mut given = Vec::new();
        loop {
            let next = tokio::select! {
                biased;
                next = goal.next() => next,
                () = std::future::ready(()) => return given,
            };
            let LeaseGoalStep::Event(event) = next else {
                given.push(None);
                return given;
            };
            given.push(Some((event.event, event.robot, event.cause)));
        }
    }

    fn halted_refusal() -> ScriptedRefusal {
        ScriptedRefusal {
            kind: MoveRefusalKind::Halted,
            message: "the stack is halted (by mcp_inst): no move until the halt is cleared"
                .to_owned(),
        }
    }

    /// The fleet of alpha and bravo on a stack whose client is [`CLIENT`],
    /// bravo running the instance `bravo_arm`.
    fn of_the_client() -> ScriptedFleet {
        let bravo = ScriptedRobot {
            instances: vec![ScriptedInstance {
                name: "arm".to_owned(),
                id: "bravo_arm".to_owned(),
                node: "arm_node".to_owned(),
                node_tag: "v1".to_owned(),
            }],
            ..ScriptedRobot::named("bravo")
        };
        let stack = ScriptedStack {
            client: Some(CLIENT.to_owned()),
            ..ScriptedStack::default()
        };
        ScriptedFleet::launch(stack, vec![ScriptedRobot::named(ROBOT), bravo])
    }

    fn lease(robot: &str, holder: &str, name: &str, open: bool) -> ScriptedLease {
        ScriptedLease {
            robot: robot.to_owned(),
            holder: holder.to_owned(),
            name: name.to_owned(),
            open,
        }
    }

    fn refused(kind: LeaseRefusalKind, message: &str) -> Result<(), LeaseRefusal> {
        Err(LeaseRefusal {
            kind,
            message: message.to_owned(),
        })
    }

    fn move_refused(kind: MoveRefusalKind, message: &str) -> Option<ScriptedRefusal> {
        Some(ScriptedRefusal {
            kind,
            message: message.to_owned(),
        })
    }

    #[test]
    fn each_step_moves_the_revision_on_and_a_halt_ends_the_lease() {
        let fleet = ScriptedFleet::open(ROBOT);
        assert_eq!(
            fleet.now(),
            FleetState {
                revision: 1,
                halted_by: None,
                robots: vec![ScriptedRobot::named(ROBOT)],
                leases: Vec::new(),
            }
        );
        fleet.start_lease("director_inst", "run 7");
        assert_eq!(fleet.now().revision, 2);
        fleet.halt(BY);
        let halted = fleet.now();
        assert_eq!(
            (halted.revision, halted.halted_by.as_deref(), halted.leases),
            (4, Some(BY), Vec::new()),
            "the halt, then the end of the lease"
        );
        fleet.halt("peppy-cli");
        assert_eq!(fleet.now().revision, 4, "a second halt changes nothing");
        assert_eq!(fleet.now().halted_by.as_deref(), Some(BY));
        fleet.clear_halt();
        fleet.clear_halt();
        let cleared = fleet.now();
        assert_eq!((cleared.revision, cleared.halted_by), (5, None));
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
        MoveAsk::Called(instance.to_owned())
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
                refusal: move_refused(
                    MoveRefusalKind::Leased,
                    "robot `alpha` is leased by director_inst under the name `run 7`"
                ),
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
        assert_eq!(
            fleet.calls(),
            ["check_move backbone_inst", "check_move alpha"]
        );
    }

    #[test]
    fn a_take_is_refused_during_a_halt_and_under_another_clients_lease_and_holds_otherwise() {
        let fleet = of_the_client();
        fleet.start_lease_of("bravo", DIRECTOR, "run 7");
        assert_eq!(fleet.take(ROBOT, "the KER"), Ok(()));
        assert_eq!(fleet.now().revision, 3);
        assert_eq!(
            fleet.now().lease_of(ROBOT),
            Some(&lease(ROBOT, CLIENT, "the KER", false))
        );
        assert_eq!(fleet.take(ROBOT, "again"), Ok(()));
        assert_eq!(
            fleet.now().revision,
            3,
            "a take of the client's own lease changes nothing"
        );
        assert_eq!(
            fleet.take("bravo", "the KER"),
            refused(
                LeaseRefusalKind::Leased,
                "robot `bravo` is leased by director_inst under the name `run 7`"
            )
        );
        fleet.halt("operator");
        assert_eq!(
            fleet.take(ROBOT, "the KER"),
            refused(
                LeaseRefusalKind::Halted,
                "the stack is halted (by operator), so a lease of robot `alpha` is refused \
                 until the halt is cleared"
            )
        );
        assert_eq!(
            fleet.calls(),
            [
                "take alpha the KER",
                "take alpha again",
                "take bravo the KER",
                "take alpha the KER"
            ]
        );
    }

    #[test]
    #[should_panic(expected = "names its client")]
    fn a_take_on_a_stack_with_no_client_fails_the_test() {
        let _ = ScriptedFleet::open(ROBOT).take(ROBOT, "the KER");
    }

    #[tokio::test]
    async fn a_release_ends_the_clients_lease_with_its_event_and_is_refused_without_one() {
        let fleet = of_the_client();
        let mut goal = fleet.lease_goal();
        fleet.take(ROBOT, "the KER").unwrap();
        assert_eq!(fleet.release(ROBOT), Ok(()));
        assert_eq!(fleet.now().leases, []);
        assert_eq!(
            events_now(&mut goal).await,
            [Some((
                LeaseEventKind::LeaseEnd,
                ROBOT.to_owned(),
                "commander_inst released it".to_owned()
            ))]
        );
        assert_eq!(
            fleet.release(ROBOT),
            refused(
                LeaseRefusalKind::NotLeased,
                "commander_inst holds no lease of robot `alpha`: its lease ended: \
                 commander_inst released it"
            )
        );
        fleet.start_lease_of("bravo", DIRECTOR, "run 7");
        assert_eq!(
            fleet.release("bravo"),
            refused(
                LeaseRefusalKind::NotLeased,
                "commander_inst holds no lease of robot `bravo`: it never held the lease"
            ),
            "another client's lease is no lease of the client"
        );
        assert_eq!(
            fleet.calls(),
            [
                "take alpha the KER",
                "release alpha",
                "release alpha",
                "release bravo"
            ]
        );
    }

    #[test]
    fn the_client_opens_and_closes_only_its_own_lease_and_no_lease_during_a_halt() {
        let fleet = of_the_client();
        assert_eq!(
            fleet.open_by_the_client(ROBOT),
            refused(
                LeaseRefusalKind::NotLeased,
                "commander_inst holds no lease of robot `alpha`: it never held the lease"
            )
        );
        fleet.take(ROBOT, "run 7").unwrap();
        assert_eq!(fleet.open_by_the_client(ROBOT), Ok(()));
        assert_eq!(fleet.open_by_the_client(ROBOT), Ok(()));
        assert_eq!(
            fleet.now().lease_of(ROBOT).map(|lease| lease.open),
            Some(true)
        );
        assert_eq!(fleet.now().revision, 3, "a second open changes nothing");
        assert_eq!(fleet.close_by_the_client(ROBOT), Ok(()));
        assert_eq!(
            fleet.now().lease_of(ROBOT).map(|lease| lease.open),
            Some(false)
        );
        fleet.refuse_closes();
        fleet.open_by_the_client(ROBOT).unwrap();
        assert_eq!(
            fleet.close_by_the_client(ROBOT),
            refused(LeaseRefusalKind::AttemptFailed, CLOSE_REFUSED)
        );
        assert_eq!(
            fleet.now().lease_of(ROBOT).map(|lease| lease.open),
            Some(true),
            "a refused close leaves the lease open"
        );
        fleet.halt("operator");
        assert_eq!(
            fleet.open_by_the_client(ROBOT),
            refused(
                LeaseRefusalKind::Halted,
                "the stack is halted (by operator), so opening the lease of robot `alpha` is \
                 refused until the halt is cleared"
            )
        );
        assert_eq!(
            fleet.calls(),
            [
                "open alpha",
                "take alpha run 7",
                "open alpha",
                "open alpha",
                "close alpha",
                "open alpha",
                "close alpha",
                "open alpha"
            ]
        );
    }

    #[test]
    fn another_clients_lease_opens_and_closes_as_its_holder_says() {
        let fleet = ScriptedFleet::open(ROBOT);
        fleet.start_lease(DIRECTOR, "run 7");
        fleet.open_lease(ROBOT);
        fleet.open_lease(ROBOT);
        assert_eq!(
            fleet.now().lease_of(ROBOT),
            Some(&lease(ROBOT, DIRECTOR, "run 7", true))
        );
        assert_eq!(fleet.now().revision, 3);
        assert_eq!(fleet.check_move(ask_of("backbone_inst")).refusal, None);
        fleet.close_lease(ROBOT);
        assert_eq!(fleet.now().revision, 4);
        assert_eq!(
            fleet
                .check_move(ask_of("backbone_inst"))
                .refusal
                .map(|refusal| refusal.kind),
            Some(MoveRefusalKind::Leased)
        );
    }

    #[tokio::test]
    async fn a_check_of_the_client_reads_its_lease_goal_and_how_its_lease_ended() {
        let fleet = of_the_client();
        let by_robot = MoveAsk::Robot(ROBOT.to_owned());
        assert_eq!(
            fleet.check_move(by_robot.clone()).refusal,
            None,
            "a client with no lease goal is no lease holder"
        );
        let goal = fleet.lease_goal();
        assert_eq!(
            fleet.check_move(by_robot.clone()).refusal,
            move_refused(
                MoveRefusalKind::NotLeased,
                "commander_inst holds no lease of robot `alpha`: it never held the lease"
            )
        );
        fleet.take(ROBOT, "the KER").unwrap();
        assert_eq!(
            fleet.check_move(by_robot.clone()).refusal,
            None,
            "its own lease"
        );
        fleet.end_lease(ROBOT, "a stack reset");
        assert_eq!(
            fleet.check_move(by_robot.clone()).refusal,
            move_refused(
                MoveRefusalKind::NotLeased,
                "commander_inst holds no lease of robot `alpha`: its lease ended: a stack reset"
            )
        );
        drop(goal);
        assert_eq!(
            fleet.check_move(by_robot).refusal,
            None,
            "the client is no lease holder once its goal ends"
        );
    }

    #[test]
    fn a_check_of_an_instance_reads_the_robot_that_runs_it() {
        let fleet = of_the_client();
        fleet.start_lease_of("bravo", DIRECTOR, "run 7");
        assert_eq!(
            fleet
                .check_move(ask_of("bravo_arm"))
                .refusal
                .map(|refusal| refusal.kind),
            Some(MoveRefusalKind::Leased)
        );
        assert_eq!(
            fleet.check_move(ask_of("elsewhere_inst")).refusal,
            None,
            "an instance that no robot runs moves no robot"
        );
    }

    #[test]
    fn a_check_of_a_call_reads_the_robot_of_its_endpoint() {
        let fleet = of_the_client();
        fleet.start_lease_of("bravo", DIRECTOR, "run 7");
        let refused = |called: &str| fleet.check_move(ask_of(called)).refusal.is_some();
        assert!(refused("bravo_arm/limb"), "the robot runs the instance");
        assert!(refused("simulation_inst/arms/bravo.left"));
        assert!(!refused("simulation_inst/arms/alpha.left"));
        assert!(!refused("simulation_inst/arms/left"), "no robot's endpoint");
    }

    #[tokio::test]
    async fn a_halt_ends_every_lease_and_the_clients_goal_gives_the_end_of_its_own() {
        let fleet = of_the_client();
        let mut goal = fleet.lease_goal();
        fleet.take(ROBOT, "the KER").unwrap();
        fleet.start_lease_of("bravo", DIRECTOR, "run 7");
        let mut follow = fleet.follow();
        fleet.halt(BY);
        assert_eq!(fleet.now().leases, []);
        assert_eq!(
            given(&mut follow).await,
            [
                Some((ChangeKind::Listing, 3)),
                Some((ChangeKind::HaltStart, 4)),
                Some((ChangeKind::LeaseEnd, 5)),
                Some((ChangeKind::LeaseEnd, 6))
            ]
        );
        assert_eq!(
            events_now(&mut goal).await,
            [Some((
                LeaseEventKind::LeaseEnd,
                ROBOT.to_owned(),
                "the stack is halted (by mcp_inst)".to_owned()
            ))],
            "the end of the client's lease alone"
        );
    }

    #[tokio::test]
    async fn an_end_of_a_lease_tells_its_holder_alone() {
        let fleet = of_the_client();
        let mut goal = fleet.lease_goal();
        fleet.start_lease_of("bravo", DIRECTOR, "run 7");
        fleet.end_lease("bravo", "a stack reset");
        fleet.take(ROBOT, "the KER").unwrap();
        fleet.end_lease(ROBOT, "a stack reset");
        assert_eq!(fleet.now().leases, []);
        assert_eq!(
            events_now(&mut goal).await,
            [Some((
                LeaseEventKind::LeaseEnd,
                ROBOT.to_owned(),
                "a stack reset".to_owned()
            ))]
        );
    }

    #[test]
    #[should_panic(expected = "robot `alpha` has no lease to end")]
    fn an_end_of_no_lease_fails_the_test() {
        ScriptedFleet::open(ROBOT).end_lease(ROBOT, "a stack reset");
    }

    #[tokio::test]
    async fn a_lease_goal_gives_the_events_after_its_start_until_the_fleet_ends_it() {
        let fleet = of_the_client();
        fleet.take(ROBOT, "the KER").unwrap();
        fleet.end_lease(ROBOT, "before the goal");
        let mut goal = fleet.lease_goal();
        fleet.take(ROBOT, "the KER").unwrap();
        fleet.end_lease(ROBOT, "a stack reset");
        fleet.end_lease_goal();
        assert_eq!(
            events_now(&mut goal).await,
            [
                Some((
                    LeaseEventKind::LeaseEnd,
                    ROBOT.to_owned(),
                    "a stack reset".to_owned()
                )),
                None
            ]
        );
        let mut later = fleet.lease_goal();
        assert_eq!(events_now(&mut later).await, [], "a later goal runs on");
    }

    #[tokio::test]
    async fn a_lease_that_ends_at_its_take_gives_its_start_and_its_end_and_no_event() {
        let fleet = of_the_client();
        let mut goal = fleet.lease_goal();
        let mut follow = fleet.follow();
        fleet.end_leases_at_take();
        assert_eq!(fleet.take(ROBOT, "run r1"), Ok(()));
        assert_eq!(
            given(&mut follow).await,
            [
                Some((ChangeKind::Listing, 1)),
                Some((ChangeKind::LeaseStart, 2)),
                Some((ChangeKind::LeaseEnd, 3))
            ]
        );
        assert_eq!(events_now(&mut goal).await, []);
    }

    #[tokio::test]
    async fn a_robot_joins_and_leaves_the_stack_in_steps() {
        let fleet = ScriptedFleet::open(ROBOT);
        let mut follow = fleet.follow();
        fleet.leave(ROBOT);
        assert_eq!(fleet.now().robots, []);
        let physical = ScriptedRobot {
            kind: RobotKind::Physical,
            ..ScriptedRobot::named(ROBOT)
        };
        fleet.join(physical.clone());
        assert_eq!(fleet.now().robots, [physical]);
        assert_eq!(
            given(&mut follow).await,
            [
                Some((ChangeKind::Listing, 1)),
                Some((ChangeKind::Removal, 2)),
                Some((ChangeKind::Join, 3))
            ]
        );
    }

    #[test]
    #[should_panic(expected = "robot `alpha` is on the stack already")]
    fn a_join_of_a_listed_robot_fails_the_test() {
        ScriptedFleet::open(ROBOT).join(ScriptedRobot::named(ROBOT));
    }

    #[test]
    #[should_panic(expected = "robot `alpha` leaves with no lease")]
    fn a_robot_that_leaves_with_a_lease_fails_the_test() {
        let fleet = ScriptedFleet::open(ROBOT);
        fleet.start_lease(DIRECTOR, "run 7");
        fleet.leave(ROBOT);
    }

    #[tokio::test]
    async fn the_wait_for_a_state_ends_once_the_fleet_stands_so() {
        let fleet = ScriptedFleet::open(ROBOT);
        let waiting = tokio::spawn({
            let fleet = fleet.clone();
            async move { fleet.stands(|state| state.halted_by.is_some()).await }
        });
        fleet.start_lease(DIRECTOR, "run 7");
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        fleet.halt(BY);
        let halted = waiting.await.expect("the wait ends");
        assert_eq!(halted.revision, 4);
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
                    robots: vec![ScriptedRobot::named(ROBOT)],
                    leases: Vec::new(),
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
        fleet.start_lease("director_inst", "run 7");
        assert_eq!(given(&mut follow).await, [], "the hold keeps a later step");
        fleet.release_feed();
        assert_eq!(
            given(&mut follow).await,
            [
                Some((ChangeKind::HaltStart, 2)),
                Some((ChangeKind::HaltEnd, 3)),
                Some((ChangeKind::LeaseStart, 4))
            ]
        );
    }

    #[tokio::test]
    async fn a_follows_listing_reads_the_steps_the_feed_holds() {
        let fleet = ScriptedFleet::open(ROBOT);
        fleet.hold_feed();
        fleet.halt(BY);
        let mut follow = fleet.follow();
        assert_eq!(
            given(&mut follow).await,
            [Some((ChangeKind::Listing, 2))],
            "a follow's listing reads the fleet as it stands"
        );
        fleet.clear_halt();
        assert_eq!(given(&mut follow).await, [], "the hold keeps a later step");
        fleet.release_feed();
        assert_eq!(given(&mut follow).await, [Some((ChangeKind::HaltEnd, 3))]);
    }

    #[tokio::test]
    async fn a_later_follow_ends_the_follow_that_runs_after_its_listing() {
        let fleet = ScriptedFleet::open(ROBOT);
        let mut first = fleet.follow();
        assert_eq!(given(&mut first).await, [Some((ChangeKind::Listing, 1))]);
        let mut unread = fleet.follow();
        let mut later = fleet.follow();
        fleet.halt(BY);
        assert_eq!(
            next_now(&mut first).await,
            Some(FollowStep::Replaced),
            "a later follow ends the follow that runs before its next step"
        );
        assert_eq!(
            next_now(&mut unread)
                .await
                .map(|next| matches!(next, FollowStep::Change(_))),
            Some(true),
            "a replaced follow gives its listing first"
        );
        assert_eq!(next_now(&mut unread).await, Some(FollowStep::Replaced));
        assert_eq!(
            given(&mut later).await,
            [
                Some((ChangeKind::Listing, 1)),
                Some((ChangeKind::HaltStart, 2))
            ],
            "the latest follow runs on"
        );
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
        assert_eq!(
            given(&mut running).await,
            [
                Some((ChangeKind::Listing, 1)),
                Some((ChangeKind::HaltStart, 2))
            ],
            "a follow that runs gives on"
        );
        let mut silent = fleet.follow();
        assert_eq!(given(&mut silent).await, [], "no listing and no step");
        fleet.answer_again();
        assert_eq!(given(&mut silent).await, [None]);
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
