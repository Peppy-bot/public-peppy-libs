//! The halt of the stack as a robot's backbone reads it: the gate that holds
//! the robot while the stack is halted and while the backbone has no fleet
//! listing, fed by the backbone's follow of robot_leases' `changes` and by
//! its `check_move` answers, the reason and the refusal each hold gives, and
//! the follow of `changes` itself.
//!
//! Each feedback of `changes` gives the listing after its change, and the
//! listing says whether the stack is halted and which client halted it. The
//! gate keeps the newest reading of the halt: the listing that starts each
//! follow starts the order of revisions afresh, and a later change counts
//! when its revision is later than the newest reading's. A `check_move`
//! answer reads the stack clear at its revision unless it is refused with
//! `halted`, and counts as a change at that revision, so a halted feedback of
//! that revision or earlier changes nothing: the daemon refuses every move
//! with `halted` during a halt, and a `leased` or `not_leased` refusal
//! answers for the robot's lease. A `halted` refusal names no client, and the
//! feed gives the halt and the client that made it. A check counts only
//! under the follow it was asked under: the revisions
//! of a daemon start again at its boot (peppy
//! `crates/core-node-internal/src/services/fleet/book.rs:173-174`), and
//! peppy's MCP server drops a clearance whose follow changed
//! (`crates/mcp-server-internal/src/moves.rs:140-143`).
//!
//! The gate holds the robot while the newest reading says the stack is
//! halted, and while it has no reading: from its start until the first
//! listing, and from each loss of the feed until the listing of the next
//! follow, as a lock of ROS twist_mux counts as locked before its first
//! message and once its topic is silent for its timeout (twist_mux a8225e2
//! `include/twist_mux/topic_handle.hpp:85, 109-113, 285-288`). Each write
//! that starts or ends the hold gives its [`HoldEdge`], the start with the
//! state it holds in, so the backbone acts once at each, and
//! [`serve_once_listed`] starts a node's servers at the gate's first listing
//! ([`HaltGate::first_listing`]), for a backbone that serves nothing before
//! it.
//!
//! [`follow_changes`] follows `changes` into the gate, again a second after a
//! start that failed and after each follow that ended, and a gate takes one
//! follow ([`SecondFollow`]); [`follow_fleet_changes!`](crate::follow_fleet_changes)
//! runs it on a node's generated `fleet` types. [`confirm_halt`] asks
//! `check_move` while the gate reads the stack halted and counts the answer
//! under the follow it was asked under;
//! [`confirm_fleet_halt!`](crate::confirm_fleet_halt) asks it by the node's
//! own instance.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use thiserror::Error;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::latched_log::LatchedLog;
use crate::robot_leases::{ChangeKind, MoveRefusalKind, UnknownChangeKind, UnknownMoveRefusalKind};

/// Why a backbone holds its robot while it has no fleet listing: the
/// message of the `resource_unavailable` refusal that robot_stop's fleet
/// hold states.
pub const NO_LISTING_REASON: &str = "the backbone has no fleet listing: it holds the robot until \
     the daemon answers; after a restart of the coordinator's daemon, launch the robot on its \
     machine again from the coordinator (`peppy stack launch LAUNCHER --place NAME@CORE_NODE`, or \
     `--join OPTION:NAME@CORE_NODE` for a robot that joined); `peppy fleet list` tells whether the \
     stack is halted or the backbone has no fleet listing";

/// How long a follow of `changes` waits for the daemon to answer its start
/// and its cancel: the 2 s of waldo_commander's and xr_commander's calls of
/// the fleet.
pub const FOLLOW_CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// How long a follow of `changes` waits after a start that failed, and after
/// a follow that ended, before it starts again.
const FOLLOW_RETRY: Duration = Duration::from_secs(1);

/// How a halt of the stack by the client `by` is said:
/// `the stack is halted by <by> until peppy fleet clear-halt`, and
/// `the stack is halted until peppy fleet clear-halt` for an empty `by`.
pub fn halt_reason(by: &str) -> String {
    if by.is_empty() {
        return "the stack is halted until peppy fleet clear-halt".to_string();
    }
    format!("the stack is halted by {by} until peppy fleet clear-halt")
}

/// What one answer of the daemon reads of the halt: the revision of the
/// fleet it reads, and the client that halted the stack, `None` while the
/// stack is not halted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HaltReading {
    pub revision: u64,
    pub halted_by: Option<String>,
}

/// What a follow of `changes` gives the gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeedEvent {
    /// The listing that starts a follow.
    Listing(HaltReading),
    /// A later change, with the listing after it.
    Change(HaltReading),
    /// The follow ended or failed.
    Lost,
}

impl FeedEvent {
    /// The event of a `changes` feedback that names `change`, made at
    /// `revision` (for `listing`, the revision of the listing), with the
    /// `halted` and `halted_by` of the listing after it.
    fn parse(
        change: &str,
        revision: u64,
        halted: bool,
        halted_by: &str,
    ) -> Result<Self, UnknownChangeKind> {
        let reading = HaltReading {
            revision,
            halted_by: halted.then(|| halted_by.to_string()),
        };
        Ok(match ChangeKind::parse(change)? {
            ChangeKind::Listing => Self::Listing(reading),
            _ => Self::Change(reading),
        })
    }
}

/// A `check_move` answer: the revision of the fleet it reads, and the kind
/// of its refusal, `None` when it allows the move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MoveCheck {
    revision: u64,
    refusal: Option<MoveRefusalKind>,
}

impl MoveCheck {
    /// The answer at `revision` whose refusal names `failure_kind`, `None`
    /// when it allows the move.
    fn parse(revision: u64, failure_kind: Option<&str>) -> Result<Self, UnknownMoveRefusalKind> {
        Ok(Self {
            revision,
            refusal: failure_kind.map(MoveRefusalKind::parse).transpose()?,
        })
    }

    /// What the answer reads of the halt: the stack clear at its revision,
    /// unless it is refused with `halted`.
    fn reading(self) -> Option<HaltReading> {
        (self.refusal != Some(MoveRefusalKind::Halted)).then_some(HaltReading {
            revision: self.revision,
            halted_by: None,
        })
    }
}

/// The follow of `changes` a `check_move` is asked under, read from the gate
/// before the ask ([`HaltGate::ticket`]): the gate's count of the listings of
/// its feed, each the start of a follow. A loss needs no count of its own: the
/// gate has no reading after it until the listing of the next follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FollowTicket(u64);

/// Whether the gate holds the robot, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HaltState {
    /// The stack is not halted: the robot moves.
    Clear,
    /// The client `by` halted the stack.
    Halted { by: String },
    /// The gate has no fleet listing: from its start until the first
    /// listing, and from each loss of the feed until the listing of the next
    /// follow.
    NoListing,
}

impl HaltState {
    /// The refusal of a goal while the gate holds in this state: `halted`
    /// while the stack is halted and `resource_unavailable` with
    /// [`NO_LISTING_REASON`] while the gate has no listing, as robot_stop's
    /// fleet hold states; `None` while the stack is clear.
    pub fn refusal(&self) -> Option<HoldRefusal> {
        match self {
            Self::Clear => None,
            Self::Halted { by } => Some(HoldRefusal {
                kind: HoldRefusalKind::Halted,
                message: halt_reason(by),
            }),
            Self::NoListing => Some(HoldRefusal {
                kind: HoldRefusalKind::ResourceUnavailable,
                message: NO_LISTING_REASON.to_string(),
            }),
        }
    }

    /// Why the gate holds the robot, as a refusal of a goal or a stop of a
    /// move says it; `None` while the stack is clear.
    pub fn hold_reason(&self) -> Option<String> {
        self.refusal().map(|refusal| refusal.message)
    }
}

/// The failure kind a goal is refused with while the gate holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldRefusalKind {
    /// The stack is halted.
    Halted,
    /// The gate has no fleet listing.
    ResourceUnavailable,
}

/// The refusal of a goal while the gate holds: its failure kind and its
/// message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldRefusal {
    pub kind: HoldRefusalKind,
    pub message: String,
}

/// A start or an end of the gate's hold of the robot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoldEdge {
    /// The hold starts, in the state it holds in, `Halted` or `NoListing`:
    /// the robot stops moving.
    Entered(HaltState),
    /// The hold ends: the robot may move again.
    Cleared,
}

impl HoldEdge {
    /// The edge from a gate that `held` to `feed`, `None` when the hold did
    /// not change.
    fn between(held: bool, feed: &Feed) -> Option<Self> {
        match (held, feed.holds()) {
            (false, true) => Some(Self::Entered(feed.state())),
            (true, false) => Some(Self::Cleared),
            _ => None,
        }
    }
}

/// What the gate keeps of its feed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Feed {
    /// The newest reading of the halt; none from the gate's start until the
    /// first listing, and from each loss of the feed until the listing of
    /// the next follow.
    newest: Option<HaltReading>,
    /// Whether a listing came since the gate's start.
    listed: bool,
    /// The listings since the gate's start: the follow a check is asked
    /// under.
    generation: u64,
}

impl Feed {
    /// The feed after `event`.
    fn after(self, event: FeedEvent) -> Self {
        let a_listing = matches!(event, FeedEvent::Listing(_));
        let listed = self.listed || a_listing;
        let newest = match event {
            FeedEvent::Listing(listing) => Some(listing),
            FeedEvent::Change(change) => self.newest.map(|newest| newer(newest, change)),
            FeedEvent::Lost => None,
        };
        Self {
            newest,
            listed,
            generation: self.generation + u64::from(a_listing),
        }
    }

    /// The feed after `check`, asked under `ticket`: a check asked under an
    /// earlier follow changes nothing.
    fn confirmed(self, ticket: FollowTicket, check: MoveCheck) -> Self {
        match check.reading() {
            Some(reading) if ticket.0 == self.generation => self.after(FeedEvent::Change(reading)),
            _ => self,
        }
    }

    fn state(&self) -> HaltState {
        match &self.newest {
            None => HaltState::NoListing,
            Some(HaltReading {
                halted_by: Some(by),
                ..
            }) => HaltState::Halted { by: by.clone() },
            Some(HaltReading {
                halted_by: None, ..
            }) => HaltState::Clear,
        }
    }

    fn holds(&self) -> bool {
        !matches!(
            self.newest,
            Some(HaltReading {
                halted_by: None,
                ..
            })
        )
    }
}

/// `reading` when its revision is later than the `newest` reading's, else
/// `newest`.
fn newer(newest: HaltReading, reading: HaltReading) -> HaltReading {
    if reading.revision > newest.revision {
        return reading;
    }
    newest
}

/// The halt gate that a node's tasks share: its follow of `changes` and its
/// goal handlers write it, and its goal handlers and loops read it. Clones
/// share one gate. A new gate has no listing, so it holds the robot, and it
/// takes one follow of `changes` for its life ([`follow_changes`]).
#[derive(Clone, Debug)]
pub struct HaltGate {
    feed: watch::Sender<Feed>,
    /// Whether a follow of `changes` feeds the gate.
    followed: Arc<AtomicBool>,
}

impl Default for HaltGate {
    fn default() -> Self {
        Self {
            feed: watch::Sender::new(Feed::default()),
            followed: Arc::default(),
        }
    }
}

impl HaltGate {
    /// Counts `event` of the follow of `changes`, and gives the edge of the
    /// hold it crosses.
    #[must_use = "a node acts once at each edge of its hold"]
    pub fn follow(&self, event: FeedEvent) -> Option<HoldEdge> {
        self.step(|feed| feed.after(event))
    }

    /// The follow a `check_move` asked now is asked under, for
    /// [`HaltGate::confirm`].
    fn ticket(&self) -> FollowTicket {
        FollowTicket(self.feed.borrow().generation)
    }

    /// Counts a `check_move` answer, asked under `ticket`, as a change at its
    /// revision when it reads the stack clear and the gate still follows as
    /// it did at the ticket, and gives the edge of the hold it crosses: a
    /// clear later than the newest reading ends the hold.
    #[must_use = "a node acts once at each edge of its hold"]
    fn confirm(&self, ticket: FollowTicket, check: MoveCheck) -> Option<HoldEdge> {
        self.step(|feed| feed.confirmed(ticket, check))
    }

    /// Whether the gate holds the robot now, and why.
    pub fn state(&self) -> HaltState {
        self.feed.borrow().state()
    }

    /// Whether the gate holds the robot now.
    pub fn holds(&self) -> bool {
        self.feed.borrow().holds()
    }

    /// Resolves once the feed has given the gate its first listing, at once
    /// for a gate that has had one, whatever came after it.
    pub async fn first_listing(&self) {
        self.feed
            .subscribe()
            .wait_for(|feed| feed.listed)
            .await
            .map(drop)
            .expect("the gate holds the sender of the receiver it waits on");
    }

    /// Takes the gate's one follow of `changes`; [`SecondFollow`] once a
    /// follow took it.
    fn take_follow(&self) -> Result<(), SecondFollow> {
        if self.followed.swap(true, Ordering::SeqCst) {
            return Err(SecondFollow);
        }
        Ok(())
    }

    /// Steps the feed to `after` it, and gives the edge of the hold it
    /// crosses, with the state after it.
    fn step(&self, after: impl FnOnce(Feed) -> Feed) -> Option<HoldEdge> {
        let mut edge = None;
        self.feed.send_modify(|feed| {
            let held = feed.holds();
            *feed = after(std::mem::take(feed));
            edge = HoldEdge::between(held, feed);
        });
        edge
    }
}

/// A `changes` feedback, as a follow reads it: its change, its revision, and
/// the halt of the listing after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangeFeedback {
    pub change: String,
    pub revision: u64,
    pub halted: bool,
    pub halted_by: String,
}

/// The daemon's `changes`, as a node's generated code reaches it, for
/// [`follow_changes`]: [`follow_fleet_changes!`](crate::follow_fleet_changes)
/// gives it over the node's `fleet` types.
pub trait ChangesSource: Send + Sync {
    type Follow: ChangesFollow;

    /// Starts a follow: the goal the daemon accepted, or why it did not
    /// start.
    fn start(&self) -> impl Future<Output = Result<Self::Follow, String>> + Send;
}

/// A follow of `changes` that the daemon accepted.
pub trait ChangesFollow: Send {
    /// The next feedback, or why the follow ended.
    fn next(&mut self) -> impl Future<Output = Result<ChangeFeedback, String>> + Send;

    /// Cancels the follow, which a follow that ended answers with nothing to
    /// cancel.
    fn cancel(self) -> impl Future<Output = ()> + Send;
}

/// A second follow of `changes` into one gate, which the gate refuses: the
/// daemon keeps one follow of `changes` per node process (peppy
/// `FleetBook::follow`), so a second follow of the same process ends the
/// first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error(
    "this halt gate follows the fleet's changes already: follow them once per node process, and \
     share that one gate with every task that reads the halt"
)]
pub struct SecondFollow;

/// The follow of `source` into `gate`, which takes the gate's one follow:
/// the future that follows until it is dropped, or [`SecondFollow`] once
/// another follow took the gate. The future counts each feedback of a
/// follow, then the loss of the feed and the cancel of the follow when it
/// ends, and starts a new follow a second after a follow that ended or a
/// start that failed. A feedback whose change robot_leases does not name is
/// logged and skipped. `after_each` runs after each feedback and each loss
/// the gate counts, with the edge of the hold it crossed, which is logged
/// once, and a panic of it ends the follow; a start that fails and a follow
/// that ends are logged once per run.
pub fn follow_changes<S, F>(
    source: S,
    gate: HaltGate,
    after_each: impl FnMut(Option<HoldEdge>) -> F + Send,
) -> Result<impl Future<Output = ()> + Send, SecondFollow>
where
    S: ChangesSource,
    F: Future<Output = ()> + Send,
{
    gate.take_follow()?;
    Ok(follow(source, gate, after_each))
}

/// The follow of [`follow_changes`], of a gate it took.
async fn follow<S, F>(
    source: S,
    gate: HaltGate,
    mut after_each: impl FnMut(Option<HoldEdge>) -> F + Send,
) where
    S: ChangesSource,
    F: Future<Output = ()> + Send,
{
    let failing = LatchedLog::warn("the follow of the fleet's changes");
    loop {
        match source.start().await {
            Ok(mut follow) => {
                let ended = loop {
                    let feedback = match follow.next().await {
                        Ok(feedback) => feedback,
                        Err(why) => break why,
                    };
                    failing.success();
                    match FeedEvent::parse(
                        &feedback.change,
                        feedback.revision,
                        feedback.halted,
                        &feedback.halted_by,
                    ) {
                        Ok(event) => after_each(logged(gate.follow(event))).await,
                        Err(unknown) => warn!("the follow of the fleet's changes: {unknown}"),
                    }
                };
                failing.failure(format_args!("the follow ended: {ended}"));
                after_each(logged(gate.follow(FeedEvent::Lost))).await;
                follow.cancel().await;
            }
            Err(why) => failing.failure(format_args!("the daemon did not start it: {why}")),
        }
        tokio::time::sleep(FOLLOW_RETRY).await;
    }
}

/// `edge`, once logged: the start of the hold with its reason, and its end.
fn logged(edge: Option<HoldEdge>) -> Option<HoldEdge> {
    match &edge {
        Some(HoldEdge::Entered(state)) => {
            let reason = state.hold_reason().expect("an entered hold holds");
            warn!("the fleet hold starts: {reason}");
        }
        Some(HoldEdge::Cleared) => info!("the fleet hold ends"),
        None => {}
    }
    edge
}

/// While `gate` reads the stack halted, counts in it the `check_move` answer
/// that `ask` gives, as the revision it reads and the failure kind of its
/// refusal, under the follow it was asked under, and gives the edge of the
/// hold it crosses, which is logged once: a goal sent after a clear that the
/// follow has not given yet is then admitted. While the gate reads the stack
/// clear or has no listing, it asks nothing and gives `None`. An ask with no
/// answer, or an answer whose failure kind robot_leases does not name, is
/// logged and leaves the gate as it is.
pub async fn confirm_halt<F>(gate: &HaltGate, ask: impl FnOnce() -> F) -> Option<HoldEdge>
where
    F: Future<Output = Result<(u64, Option<String>), String>>,
{
    if !matches!(gate.state(), HaltState::Halted { .. }) {
        return None;
    }
    let ticket = gate.ticket();
    let (revision, failure_kind) = match ask().await {
        Ok(answer) => answer,
        Err(why) => {
            warn!("the fleet's check_move gave no answer: {why}");
            return None;
        }
    };
    match MoveCheck::parse(revision, failure_kind.as_deref()) {
        Ok(check) => logged(gate.confirm(ticket, check)),
        Err(unknown) => {
            warn!("the fleet's check_move: {unknown}");
            None
        }
    }
}

/// Serves from the first listing of `gate` on, a listing of a halted stack
/// too, until `stopped` resolves: runs `serve()`, the servers of a node that
/// moves or stops its robot, whose goal handlers refuse each goal while the
/// gate holds. Starts nothing when `stopped` resolves first, and gives once
/// `serve()` ends or `stopped` resolves.
pub async fn serve_once_listed<F>(
    stopped: impl Future<Output = ()>,
    gate: &HaltGate,
    serve: impl FnOnce() -> F,
) where
    F: Future<Output = ()>,
{
    let mut stopped = std::pin::pin!(stopped);
    tokio::select! {
        biased;
        () = &mut stopped => return,
        () = gate.first_listing() => {}
    }
    info!("the first fleet listing came: the node serves");
    tokio::select! {
        biased;
        () = stopped => {}
        () = serve() => {}
    }
}

/// While the [`HaltGate`] `gate` reads the stack halted, asks the daemon's
/// `check_move` whether the robot of the node that expands it may move, by
/// the node's own instance, within [`FOLLOW_CALL_TIMEOUT`], through its
/// generated `peppygen::consumed_services::fleet::check_move`, and counts the
/// answer in `gate` ([`confirm_halt`]); `runner` is the node's `NodeRunner`,
/// or an `Arc` of it. Gives the future that resolves to the edge of the hold
/// the answer crosses, `None` with no ask while the gate does not read the
/// stack halted.
///
/// ```ignore
/// let edge = control_core::confirm_fleet_halt!(runner, gate).await;
/// ```
#[macro_export]
macro_rules! confirm_fleet_halt {
    ($runner:expr, $gate:expr $(,)?) => {
        async {
            use peppygen::consumed_services::fleet::check_move;

            let runner: &peppygen::NodeRunner = &$runner;
            let gate: &$crate::halt::HaltGate = &$gate;
            $crate::halt::confirm_halt(gate, || async move {
                let instance =
                    ::std::borrow::ToOwned::to_owned(runner.processor().bound_instance_id());
                let asked = check_move::Request::new(::std::option::Option::Some(instance), None);
                let answer = check_move::poll(
                    runner,
                    check_move::bound_producer(runner),
                    $crate::halt::FOLLOW_CALL_TIMEOUT,
                    asked,
                )
                .await
                .map_err(|e| ::std::string::ToString::to_string(&e))?;
                let failure_kind = answer.data.refusal.map(|refusal| refusal.failure_kind);
                ::std::result::Result::Ok((answer.data.revision, failure_kind))
            })
            .await
        }
    };
}

/// Follows the daemon's `changes` into the [`HaltGate`] `gate` until the node
/// stops ([`follow_changes`]), on the daemon target `fleet` of the node that
/// expands it, through its generated `peppygen::consumed_actions::fleet::changes`;
/// `runner` is the node's `Arc<peppygen::NodeRunner>`, and `after_each` runs
/// after each feedback and each loss the gate counts, with the edge of the
/// hold it crossed. Gives the future that follows, or `peppygen::Error::Node`
/// of [`SecondFollow`] once another follow took the gate.
///
/// The daemon keeps one follow of `changes` per process (peppy
/// `FleetBook::follow`), so a second follow of the same process, this one's
/// or any other, ends the first, and each restart a second later ends the
/// other, the gate falling to [`HaltState::NoListing`] at each turn: follow
/// once per node process, and share the gate.
///
/// ```ignore
/// let following = control_core::follow_fleet_changes!(runner.clone(), gate.clone(), |edge| async move {
///     if let Some(HoldEdge::Entered(state)) = edge { /* end every move */ }
/// })?;
/// tokio::spawn(following);
/// ```
#[macro_export]
macro_rules! follow_fleet_changes {
    ($runner:expr, $gate:expr, $after_each:expr $(,)?) => {{
        use peppygen::consumed_actions::fleet::changes;
        use $crate::halt::{ChangeFeedback, ChangesFollow, ChangesSource, FOLLOW_CALL_TIMEOUT};

        struct Source {
            runner: ::std::sync::Arc<peppygen::NodeRunner>,
            daemon: peppygen::ProducerRef,
        }

        struct Follow(changes::ActionHandle);

        impl ChangesSource for Source {
            type Follow = Follow;

            fn start(
                &self,
            ) -> impl ::std::future::Future<
                Output = ::std::result::Result<Follow, ::std::string::String>,
            > + Send {
                let runner = ::std::sync::Arc::clone(&self.runner);
                let daemon = ::std::clone::Clone::clone(&self.daemon);
                async move {
                    let goal = changes::ActionHandle::fire_goal(
                        &runner,
                        &daemon,
                        FOLLOW_CALL_TIMEOUT,
                        peppygen::DEFAULT_FEEDBACK_BOUND,
                    )
                    .await
                    .map_err(|e| ::std::string::ToString::to_string(&e))?;
                    match &goal.refusal {
                        ::std::option::Option::Some(refusal) => ::std::result::Result::Err(
                            ::std::format!("the daemon refused it: {refusal}"),
                        ),
                        ::std::option::Option::None => ::std::result::Result::Ok(Follow(goal)),
                    }
                }
            }
        }

        impl ChangesFollow for Follow {
            fn next(
                &mut self,
            ) -> impl ::std::future::Future<
                Output = ::std::result::Result<ChangeFeedback, ::std::string::String>,
            > + Send {
                async move {
                    let feedback = self
                        .0
                        .on_next_feedback_message()
                        .await
                        .map_err(|e| ::std::string::ToString::to_string(&e))?;
                    ::std::result::Result::Ok(ChangeFeedback {
                        change: feedback.change,
                        revision: feedback.revision,
                        halted: feedback.listing.halted,
                        halted_by: feedback.listing.halted_by,
                    })
                }
            }

            fn cancel(self) -> impl ::std::future::Future<Output = ()> + Send {
                async move {
                    let _ = self.0.cancel_goal(FOLLOW_CALL_TIMEOUT).await;
                }
            }
        }

        let runner: ::std::sync::Arc<peppygen::NodeRunner> = $runner;
        let source = Source {
            daemon: ::std::clone::Clone::clone(changes::bound_producer(&runner)),
            runner: ::std::sync::Arc::clone(&runner),
        };
        let stopping = ::std::clone::Clone::clone(runner.cancellation_token());
        $crate::halt::follow_changes(source, $gate, $after_each)
            .map(|follow| async move {
                ::tokio::select! {
                    () = stopping.cancelled() => {}
                    () = follow => {}
                }
            })
            .map_err(|second| peppygen::Error::Node(::std::boxed::Box::new(second)))
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use hegel::TestCase;
    use hegel::generators as gs;
    use tokio::time::Instant;

    use crate::sync::lock_ignoring_poison;
    use crate::test_support::unit::Logged;

    const BY: &str = "mcp_inst";

    fn reading(revision: u64, halted_by: Option<&str>) -> HaltReading {
        HaltReading {
            revision,
            halted_by: halted_by.map(str::to_string),
        }
    }

    fn listing(revision: u64, halted_by: Option<&str>) -> FeedEvent {
        FeedEvent::Listing(reading(revision, halted_by))
    }

    fn change(revision: u64, halted_by: Option<&str>) -> FeedEvent {
        FeedEvent::Change(reading(revision, halted_by))
    }

    fn check(revision: u64, refusal: Option<MoveRefusalKind>) -> MoveCheck {
        MoveCheck { revision, refusal }
    }

    fn halted() -> HaltState {
        HaltState::Halted { by: BY.to_string() }
    }

    fn entered_halted() -> Option<HoldEdge> {
        Some(HoldEdge::Entered(halted()))
    }

    /// A gate that follows a listing of `halted_by` at `revision`.
    fn listed(revision: u64, halted_by: Option<&str>) -> HaltGate {
        let gate = HaltGate::default();
        let _ = gate.follow(listing(revision, halted_by));
        gate
    }

    /// Counts `check` in `gate` as asked now.
    fn confirm_now(gate: &HaltGate, check: MoveCheck) -> Option<HoldEdge> {
        gate.confirm(gate.ticket(), check)
    }

    /// Whether `gate` has had its first listing: its wait resolves at the
    /// first poll.
    async fn has_first_listing(gate: &HaltGate) -> bool {
        tokio::select! {
            biased;
            () = gate.first_listing() => true,
            () = std::future::ready(()) => false,
        }
    }

    #[test]
    fn the_halt_reason_names_the_client_and_the_clear() {
        assert_eq!(
            halt_reason(BY),
            "the stack is halted by mcp_inst until peppy fleet clear-halt"
        );
        assert_eq!(
            halt_reason(""),
            "the stack is halted until peppy fleet clear-halt"
        );
    }

    #[test]
    fn each_holding_state_gives_the_refusal_the_contracts_state() {
        assert_eq!(HaltState::Clear.refusal(), None);
        assert_eq!(HaltState::Clear.hold_reason(), None);
        assert_eq!(
            halted().refusal(),
            Some(HoldRefusal {
                kind: HoldRefusalKind::Halted,
                message: halt_reason(BY)
            })
        );
        assert_eq!(halted().hold_reason(), Some(halt_reason(BY)));
        let no_listing = "the backbone has no fleet listing: it holds the robot until the daemon \
                          answers; after a restart of the coordinator's daemon, launch the robot \
                          on its machine again from the coordinator (`peppy stack launch LAUNCHER \
                          --place NAME@CORE_NODE`, or `--join OPTION:NAME@CORE_NODE` for a robot \
                          that joined); `peppy fleet list` tells whether the stack is halted or \
                          the backbone has no fleet listing";
        assert_eq!(
            HaltState::NoListing.refusal(),
            Some(HoldRefusal {
                kind: HoldRefusalKind::ResourceUnavailable,
                message: no_listing.to_string()
            })
        );
        assert_eq!(
            HaltState::NoListing.hold_reason().as_deref(),
            Some(no_listing)
        );
    }

    #[test]
    fn a_new_gate_holds_for_want_of_a_listing() {
        let gate = HaltGate::default();
        assert_eq!(gate.state(), HaltState::NoListing);
        assert!(gate.holds());
    }

    #[test]
    fn a_clear_listing_ends_the_hold_and_a_halt_starts_it_in_its_state() {
        let gate = HaltGate::default();
        assert_eq!(gate.follow(listing(1, None)), Some(HoldEdge::Cleared));
        assert_eq!(gate.state(), HaltState::Clear);
        assert!(!gate.holds());
        assert_eq!(gate.follow(change(2, Some(BY))), entered_halted());
        assert_eq!(gate.state(), halted());
        assert!(gate.holds());
        assert_eq!(gate.follow(change(3, None)), Some(HoldEdge::Cleared));
    }

    #[test]
    fn a_write_that_keeps_the_hold_gives_no_edge() {
        let gate = HaltGate::default();
        assert_eq!(
            gate.follow(listing(1, Some(BY))),
            None,
            "a halted first listing keeps the hold"
        );
        assert_eq!(gate.state(), halted());
        assert_eq!(gate.follow(change(2, Some(BY))), None);
        assert_eq!(
            gate.follow(FeedEvent::Lost),
            None,
            "a loss of a halted feed keeps the hold"
        );
        assert_eq!(gate.state(), HaltState::NoListing);
        assert_eq!(gate.follow(listing(3, None)), Some(HoldEdge::Cleared));
        assert_eq!(gate.follow(change(4, None)), None);
    }

    #[test]
    fn a_change_no_later_than_the_newest_reading_changes_nothing() {
        let gate = listed(5, None);
        assert_eq!(gate.follow(change(5, Some(BY))), None);
        assert_eq!(gate.follow(change(4, Some(BY))), None);
        assert_eq!(gate.state(), HaltState::Clear);
        assert_eq!(gate.follow(change(6, Some(BY))), entered_halted());
    }

    #[test]
    fn a_change_with_no_listing_changes_nothing() {
        let gate = HaltGate::default();
        assert_eq!(gate.follow(change(3, None)), None);
        assert_eq!(gate.state(), HaltState::NoListing);
        let _ = gate.follow(listing(4, None));
        let _ = gate.follow(FeedEvent::Lost);
        assert_eq!(gate.follow(change(5, None)), None);
        assert_eq!(gate.state(), HaltState::NoListing);
    }

    #[test]
    fn a_lost_feed_holds_in_no_listing_until_the_listing_of_the_next_follow() {
        let gate = listed(1, None);
        assert_eq!(
            gate.follow(FeedEvent::Lost),
            Some(HoldEdge::Entered(HaltState::NoListing))
        );
        assert_eq!(gate.state(), HaltState::NoListing);
        assert_eq!(gate.follow(listing(2, None)), Some(HoldEdge::Cleared));
        assert_eq!(gate.state(), HaltState::Clear);
    }

    #[test]
    fn each_listing_starts_the_order_of_revisions_afresh() {
        let gate = listed(9, Some(BY));
        assert_eq!(
            gate.follow(listing(2, None)),
            Some(HoldEdge::Cleared),
            "a listing counts whatever its revision"
        );
        assert_eq!(
            gate.follow(change(3, Some(BY))),
            entered_halted(),
            "a change after the listing of revision 2 counts"
        );
    }

    #[test]
    fn a_check_not_refused_halted_reads_the_stack_clear_at_its_revision() {
        for refusal in [
            None,
            Some(MoveRefusalKind::Leased),
            Some(MoveRefusalKind::NotLeased),
        ] {
            let gate = listed(3, Some(BY));
            assert_eq!(
                confirm_now(&gate, check(5, refusal)),
                Some(HoldEdge::Cleared),
                "{refusal:?}"
            );
            assert_eq!(gate.state(), HaltState::Clear, "{refusal:?}");
            assert_eq!(
                gate.follow(change(4, Some(BY))),
                None,
                "a halt older than the check: {refusal:?}"
            );
            assert_eq!(
                gate.follow(change(5, Some(BY))),
                None,
                "a halt of the check's revision: {refusal:?}"
            );
            assert_eq!(
                gate.follow(change(6, Some(BY))),
                entered_halted(),
                "{refusal:?}"
            );
        }
    }

    #[test]
    fn a_check_refused_halted_changes_nothing() {
        let clear = listed(3, None);
        assert_eq!(
            confirm_now(&clear, check(5, Some(MoveRefusalKind::Halted))),
            None
        );
        assert_eq!(clear.state(), HaltState::Clear);
        assert_eq!(
            clear.follow(change(4, Some(BY))),
            entered_halted(),
            "the newest reading stays at revision 3"
        );
        let halted_gate = listed(3, Some(BY));
        assert_eq!(
            confirm_now(&halted_gate, check(5, Some(MoveRefusalKind::Halted))),
            None
        );
        assert_eq!(halted_gate.state(), halted());
        assert_eq!(
            halted_gate.follow(change(4, None)),
            Some(HoldEdge::Cleared),
            "the newest reading stays at revision 3"
        );
    }

    #[test]
    fn a_check_no_later_than_the_newest_reading_changes_nothing() {
        let gate = listed(5, Some(BY));
        assert_eq!(confirm_now(&gate, check(5, None)), None);
        assert_eq!(confirm_now(&gate, check(4, None)), None);
        assert_eq!(gate.state(), halted());
    }

    #[test]
    fn a_check_with_no_listing_changes_nothing() {
        let gate = HaltGate::default();
        assert_eq!(confirm_now(&gate, check(5, None)), None);
        assert_eq!(gate.state(), HaltState::NoListing);
    }

    #[test]
    fn a_check_asked_under_an_earlier_follow_changes_nothing() {
        for restart in [listing(1, Some(BY)), FeedEvent::Lost] {
            let gate = listed(7, Some(BY));
            let ticket = gate.ticket();
            let _ = gate.follow(restart.clone());
            let _ = gate.follow(listing(1, Some(BY)));
            assert_eq!(
                gate.confirm(ticket, check(9, None)),
                None,
                "a check of the follow before {restart:?}, which a restarted daemon's revisions \
                 pass"
            );
            assert_eq!(gate.state(), halted());
            assert_eq!(confirm_now(&gate, check(9, None)), Some(HoldEdge::Cleared));
        }
        let gate = listed(7, Some(BY));
        let ticket = gate.ticket();
        let _ = gate.follow(change(8, Some(BY)));
        assert_eq!(
            gate.confirm(ticket, check(9, None)),
            Some(HoldEdge::Cleared),
            "a change keeps the follow"
        );
    }

    #[test]
    fn clones_share_one_gate() {
        let gate = HaltGate::default();
        let _ = gate.clone().follow(listing(1, None));
        assert_eq!(gate.state(), HaltState::Clear);
    }

    #[test]
    fn a_feedback_parses_into_the_event_of_its_change() {
        assert_eq!(
            FeedEvent::parse("listing", 3, true, BY),
            Ok(listing(3, Some(BY)))
        );
        assert_eq!(
            FeedEvent::parse("halt_end", 4, false, ""),
            Ok(change(4, None))
        );
        assert_eq!(
            FeedEvent::parse("lease_start", 5, false, BY),
            Ok(change(5, None)),
            "a client names no halt while the stack is not halted"
        );
        assert_eq!(
            FeedEvent::parse("halt", 6, true, BY),
            Err(UnknownChangeKind("halt".to_string()))
        );
    }

    #[test]
    fn a_check_parses_its_refusal_kind() {
        assert_eq!(MoveCheck::parse(5, None), Ok(check(5, None)));
        assert_eq!(
            MoveCheck::parse(5, Some("leased")),
            Ok(check(5, Some(MoveRefusalKind::Leased)))
        );
        assert_eq!(
            MoveCheck::parse(5, Some("rejected")),
            Err(UnknownMoveRefusalKind("rejected".to_string()))
        );
    }

    #[tokio::test]
    async fn the_first_listing_ends_the_wait_and_a_later_loss_does_not_undo_it() {
        let gate = HaltGate::default();
        assert!(!has_first_listing(&gate).await);
        let _ = gate.follow(FeedEvent::Lost);
        let _ = gate.follow(change(1, None));
        assert!(
            !has_first_listing(&gate).await,
            "a loss and a change are no listing"
        );
        let waiting = tokio::spawn({
            let gate = gate.clone();
            async move { gate.first_listing().await }
        });
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        let _ = gate.follow(listing(2, Some(BY)));
        tokio::task::yield_now().await;
        assert!(
            waiting.is_finished(),
            "the wait ends at the first listing, halted or not"
        );
        let _ = gate.follow(FeedEvent::Lost);
        assert!(has_first_listing(&gate).await);
    }

    /// A feedback of `change` at `revision`, halted by `halted_by`.
    fn feedback(change: &str, revision: u64, halted_by: Option<&str>) -> ChangeFeedback {
        ChangeFeedback {
            change: change.to_string(),
            revision,
            halted: halted_by.is_some(),
            halted_by: halted_by.unwrap_or_default().to_string(),
        }
    }

    /// What a scripted follow gives: each feedback, then the end that ends it;
    /// a follow with no end waits on after its last feedback.
    type Script = (Vec<ChangeFeedback>, Option<&'static str>);

    /// A daemon's `changes` whose starts take, in turn, each of `starts`: a
    /// follow of its script, or the reason a start fails. A start past the
    /// last waits. Each start's time is kept, and each cancel counted.
    #[derive(Clone, Default)]
    struct ScriptedChanges {
        starts: Arc<Mutex<VecDeque<Result<Script, &'static str>>>>,
        started_at: Arc<Mutex<Vec<Instant>>>,
        cancels: Arc<Mutex<usize>>,
    }

    struct ScriptedFollow {
        feedback: VecDeque<ChangeFeedback>,
        end: Option<&'static str>,
        cancels: Arc<Mutex<usize>>,
    }

    impl ChangesSource for ScriptedChanges {
        type Follow = ScriptedFollow;

        async fn start(&self) -> Result<ScriptedFollow, String> {
            lock_ignoring_poison(&self.started_at).push(Instant::now());
            let next = lock_ignoring_poison(&self.starts).pop_front();
            let Some(start) = next else {
                return std::future::pending().await;
            };
            let (feedback, end) = start.map_err(str::to_string)?;
            Ok(ScriptedFollow {
                feedback: feedback.into(),
                end,
                cancels: Arc::clone(&self.cancels),
            })
        }
    }

    impl ChangesFollow for ScriptedFollow {
        async fn next(&mut self) -> Result<ChangeFeedback, String> {
            if let Some(feedback) = self.feedback.pop_front() {
                return Ok(feedback);
            }
            match self.end {
                Some(end) => Err(end.to_string()),
                None => std::future::pending().await,
            }
        }

        async fn cancel(self) {
            *lock_ignoring_poison(&self.cancels) += 1;
        }
    }

    #[tokio::test]
    async fn a_confirm_counts_the_answer_under_the_ticket_read_before_the_ask() {
        let (logged, _capture) = Logged::capture();
        let gate = listed(3, Some(BY));
        let edge = confirm_halt(&gate, || async { Ok((5, None)) }).await;
        assert_eq!(edge, Some(HoldEdge::Cleared));
        assert_eq!(gate.state(), HaltState::Clear);
        assert_eq!(logged.lines_holding("the fleet hold ends"), 1);
        let leased = listed(3, Some(BY));
        assert_eq!(
            confirm_halt(&leased, || async { Ok((5, Some("leased".to_string()))) }).await,
            Some(HoldEdge::Cleared),
            "a leased refusal answers for the lease"
        );
        let refollowed = listed(3, Some(BY));
        let edge = confirm_halt(&refollowed, || {
            let _ = refollowed.follow(listing(1, Some(BY)));
            async { Ok((5, None)) }
        })
        .await;
        assert_eq!(
            edge, None,
            "a follow that starts during the ask makes its answer stale"
        );
        assert_eq!(refollowed.state(), halted());
    }

    #[tokio::test]
    async fn a_confirm_with_no_answer_or_an_unknown_kind_leaves_the_gate_as_it_is() {
        let (logged, _capture) = Logged::capture();
        let gate = listed(3, Some(BY));
        assert_eq!(
            confirm_halt(&gate, || async { Err("the daemon is gone".to_string()) }).await,
            None
        );
        assert_eq!(
            logged.lines_holding("the fleet's check_move gave no answer: the daemon is gone"),
            1
        );
        assert_eq!(
            confirm_halt(&gate, || async { Ok((5, Some("rejected".to_string()))) }).await,
            None
        );
        assert_eq!(
            logged.lines_holding("check_move refusal kind 'rejected' is none of robot_leases'"),
            1
        );
        assert_eq!(
            confirm_halt(&gate, || async { Ok((5, Some("halted".to_string()))) }).await,
            None
        );
        assert_eq!(gate.state(), halted());
    }

    #[tokio::test]
    async fn a_confirm_asks_nothing_while_the_gate_does_not_read_the_stack_halted() {
        for gate in [listed(3, None), HaltGate::default()] {
            let state = gate.state();
            let asked = Arc::new(Mutex::new(0));
            let edge = confirm_halt(&gate, || {
                *lock_ignoring_poison(&asked) += 1;
                async { Ok((5, None)) }
            })
            .await;
            assert_eq!(edge, None, "{state:?}");
            assert_eq!(*lock_ignoring_poison(&asked), 0, "{state:?}");
            assert_eq!(gate.state(), state);
        }
    }

    #[test]
    fn the_follow_waits_a_second_before_it_follows_again() {
        assert_eq!(FOLLOW_RETRY, Duration::from_secs(1));
    }

    #[test]
    fn a_gate_takes_one_follow_and_refuses_a_second() {
        let follow_of = |gate: &HaltGate| {
            follow_changes(ScriptedChanges::default(), gate.clone(), |_edge| {
                std::future::ready(())
            })
        };
        let gate = HaltGate::default();
        assert!(follow_of(&gate).is_ok());
        assert!(matches!(follow_of(&gate), Err(SecondFollow)));
        assert!(
            matches!(follow_of(&gate.clone()), Err(SecondFollow)),
            "a clone shares the gate's one follow"
        );
        assert!(
            follow_of(&HaltGate::default()).is_ok(),
            "another gate takes a follow of its own"
        );
        assert_eq!(
            SecondFollow.to_string(),
            "this halt gate follows the fleet's changes already: follow them once per node \
             process, and share that one gate with every task that reads the halt"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_panic_of_after_each_ends_the_follow_with_it() {
        let changes = ScriptedChanges::default();
        lock_ignoring_poison(&changes.starts).extend([Ok((
            vec![feedback("listing", 1, None)],
            Some("the daemon ended it"),
        ))]);
        let follow = follow_changes(
            changes.clone(),
            HaltGate::default(),
            |_edge| -> std::future::Ready<()> { panic!("the node's callback fails") },
        );
        let following = tokio::spawn(follow.expect("a new gate takes its follow"));
        let ended = tokio::time::timeout(FOLLOW_RETRY * 10, following)
            .await
            .expect("the panic ends the follow")
            .expect_err("the follow ends in the panic");
        assert!(ended.is_panic());
        assert_eq!(
            lock_ignoring_poison(&changes.started_at).len(),
            1,
            "no follow starts after the panic"
        );
    }

    /// A start of servers that serve until they are dropped, which marks
    /// `started`.
    fn marking(started: &Arc<AtomicBool>) -> impl FnOnce() -> std::future::Pending<()> + use<> {
        let started = Arc::clone(started);
        move || {
            started.store(true, Ordering::SeqCst);
            std::future::pending()
        }
    }

    #[tokio::test]
    async fn the_servers_run_from_the_first_fleet_listing_until_the_node_stops() {
        let gate = HaltGate::default();
        let started = Arc::new(AtomicBool::new(false));
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let serving = tokio::spawn({
            let (gate, start) = (gate.clone(), marking(&started));
            async move {
                let stopped = async {
                    let _ = stopped.await;
                };
                serve_once_listed(stopped, &gate, start).await;
            }
        });
        tokio::task::yield_now().await;
        let _ = gate.follow(FeedEvent::Lost);
        tokio::task::yield_now().await;
        assert!(
            !serving.is_finished() && !started.load(Ordering::SeqCst),
            "a loss of the feed before the first listing starts nothing"
        );
        let _ = gate.follow(listing(1, Some("peppy-cli")));
        tokio::task::yield_now().await;
        assert!(
            started.load(Ordering::SeqCst),
            "a listing of a halted stack starts the servers too: they refuse the goals"
        );
        assert!(!serving.is_finished());
        stop.send(()).expect("the serving waits on its stop");
        tokio::task::yield_now().await;
        assert!(serving.is_finished(), "the stop ends the serving");
    }

    #[tokio::test]
    async fn a_node_that_stops_before_its_first_listing_starts_no_server() {
        let started = Arc::new(AtomicBool::new(false));
        let serving = tokio::spawn({
            let start = marking(&started);
            async move {
                serve_once_listed(std::future::ready(()), &HaltGate::default(), start).await;
            }
        });
        tokio::task::yield_now().await;
        assert!(serving.is_finished() && !started.load(Ordering::SeqCst));
    }

    #[tokio::test(start_paused = true)]
    async fn the_follow_counts_each_feedback_and_follows_again_a_second_after_an_end_or_a_failed_start()
     {
        let (logged, _capture) = Logged::capture();
        let changes = ScriptedChanges::default();
        lock_ignoring_poison(&changes.starts).extend([
            Err("the daemon is not up"),
            Ok((
                vec![
                    feedback("listing", 1, None),
                    feedback("halt", 2, Some(BY)),
                    feedback("halt_start", 3, Some(BY)),
                ],
                Some("the daemon ended it"),
            )),
            Err("the daemon is gone"),
            Ok((
                vec![feedback("listing", 4, None)],
                Some("the daemon ended it again"),
            )),
        ]);
        let gate = HaltGate::default();
        let edges = Arc::new(Mutex::new(Vec::new()));
        let follow = follow_changes(changes.clone(), gate.clone(), {
            let edges = Arc::clone(&edges);
            move |edge| {
                lock_ignoring_poison(&edges).push(edge);
                std::future::ready(())
            }
        });
        let following = tokio::spawn(follow.expect("a new gate takes its follow"));
        tokio::time::sleep(FOLLOW_RETRY * 6).await;
        let started_at = lock_ignoring_poison(&changes.started_at).clone();
        let waits: Vec<Duration> = started_at
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        assert_eq!(
            waits,
            [FOLLOW_RETRY, FOLLOW_RETRY, FOLLOW_RETRY, FOLLOW_RETRY],
            "after the failed first start, after the end of the first follow, after the failed \
             start, and after the end of the second follow"
        );
        assert_eq!(
            *lock_ignoring_poison(&edges),
            [
                Some(HoldEdge::Cleared),
                entered_halted(),
                None,
                Some(HoldEdge::Cleared),
                Some(HoldEdge::Entered(HaltState::NoListing))
            ],
            "the listing, the halt, the loss of the halted feed, the next listing and its loss; \
             the unknown change is skipped"
        );
        assert_eq!(gate.state(), HaltState::NoListing);
        assert_eq!(*lock_ignoring_poison(&changes.cancels), 2);
        assert_eq!(
            logged.lines_holding("fleet change 'halt' is none of robot_leases'"),
            1
        );
        assert_eq!(
            logged.lines_holding(&format!("the fleet hold starts: {}", halt_reason(BY))),
            1
        );
        assert_eq!(
            logged.lines_holding(&format!("the fleet hold starts: {NO_LISTING_REASON}")),
            1
        );
        assert_eq!(logged.lines_holding("the fleet hold ends"), 2);
        assert_eq!(
            logged.lines_holding("the follow of the fleet's changes failing"),
            3,
            "the failed first start, the end of the first follow, and the end of the second \
             follow each start a run, and the failed start after the first end is in its run"
        );
        assert_eq!(
            logged.lines_holding("the daemon did not start it: the daemon is not up"),
            1
        );
        assert_eq!(
            logged.lines_holding("the follow ended: the daemon ended it"),
            2
        );
        assert_eq!(logged.lines_holding("the daemon is gone"), 0);
        following.abort();
    }

    /// One write of the property test: an event of the feed, or a check with
    /// the write before which its ticket was read.
    #[derive(Clone, Debug)]
    enum Write {
        Feed(FeedEvent),
        Check { check: MoveCheck, asked_at: usize },
    }

    /// Where the last listing among `writes` stands, 0 when none is a
    /// listing.
    fn last_listing(writes: &[Write]) -> usize {
        writes
            .iter()
            .rposition(|write| matches!(write, Write::Feed(FeedEvent::Listing(_))))
            .unwrap_or(0)
    }

    /// The latest revision that `writes` name from their last listing on, 0
    /// when they name none: the revision a change or a check is drawn around.
    fn latest_revision(writes: &[Write]) -> u64 {
        writes[last_listing(writes)..]
            .iter()
            .filter_map(|write| match write {
                Write::Feed(FeedEvent::Listing(read) | FeedEvent::Change(read)) => {
                    Some(read.revision)
                }
                Write::Check { check, .. } => Some(check.revision),
                Write::Feed(FeedEvent::Lost) => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// The write after `earlier`: a listing at any revision, a loss, a change
    /// one before, at or one after the latest revision since the last
    /// listing, or a check at or one after that revision, a listing twice as
    /// often as a loss and a change or a check three times as often, so the
    /// gate mostly has a listing and its follows run long. A check allows the
    /// move or names each refusal kind as often as each other, and reads its
    /// ticket at any write since the last listing as often as at any write.
    fn draw_write(tc: &TestCase, earlier: &[Write]) -> Write {
        let at = earlier.len();
        let latest = latest_revision(earlier);
        let draw_halted_by = || {
            tc.draw(gs::optional(gs::sampled_from(&[BY, "peppy-cli"][..])))
                .map(str::to_string)
        };
        match tc.draw(gs::integers::<u8>().max_value(8)) {
            0 | 1 => Write::Feed(FeedEvent::Listing(HaltReading {
                revision: tc.draw(gs::integers::<u64>().max_value(8)),
                halted_by: draw_halted_by(),
            })),
            2 => Write::Feed(FeedEvent::Lost),
            3..=5 => Write::Feed(FeedEvent::Change(HaltReading {
                revision: (latest + tc.draw(gs::integers::<u64>().max_value(2))).saturating_sub(1),
                halted_by: draw_halted_by(),
            })),
            _ => Write::Check {
                check: MoveCheck {
                    revision: latest + tc.draw(gs::integers::<u64>().max_value(1)),
                    refusal: tc.draw(gs::sampled_from(
                        &[
                            None,
                            Some(MoveRefusalKind::Halted),
                            Some(MoveRefusalKind::Leased),
                            Some(MoveRefusalKind::NotLeased),
                        ][..],
                    )),
                },
                asked_at: if tc.draw(gs::booleans()) {
                    tc.draw(
                        gs::integers::<usize>()
                            .min_value((last_listing(earlier) + 1).min(at))
                            .max_value(at),
                    )
                } else {
                    tc.draw(gs::integers::<usize>().max_value(at))
                },
            },
        }
    }

    fn restarts(write: &Write) -> bool {
        matches!(write, Write::Feed(FeedEvent::Listing(_) | FeedEvent::Lost))
    }

    /// The state the writes give, read off them whole: no listing when the
    /// last listing or loss is a loss or there is none; else the reading of
    /// the latest revision among that listing, the changes after it and the
    /// checks after it not refused `halted` whose ticket was read after it,
    /// each check a clear, and the first of them at that revision.
    fn state_of_writes(writes: &[Write]) -> HaltState {
        let Some(restart) = writes.iter().rposition(restarts) else {
            return HaltState::NoListing;
        };
        let Write::Feed(FeedEvent::Listing(first)) = &writes[restart] else {
            return HaltState::NoListing;
        };
        let later = writes[restart + 1..]
            .iter()
            .filter_map(|write| match write {
                Write::Feed(FeedEvent::Change(read)) => Some(read.clone()),
                Write::Check { check, asked_at }
                    if check.refusal != Some(MoveRefusalKind::Halted) && *asked_at > restart =>
                {
                    Some(reading(check.revision, None))
                }
                Write::Feed(_) | Write::Check { .. } => None,
            });
        let newest = later.fold(first.clone(), |newest, read| {
            if read.revision > newest.revision {
                read
            } else {
                newest
            }
        });
        match newest.halted_by {
            Some(by) => HaltState::Halted { by },
            None => HaltState::Clear,
        }
    }

    // Over any writes, the gate's state is the newest reading since the last
    // listing, a check counting only when its ticket was read since then,
    // each write gives the edge of the change of the hold it makes, with the
    // state it holds in, and no other, and the first listing's wait resolves
    // once a listing came.
    #[hegel::test(test_cases = 200)]
    fn the_gate_keeps_the_newest_reading_and_marks_each_change_of_its_hold(tc: TestCase) {
        let count = tc.draw(gs::integers::<usize>().max_value(60));
        let writes = (0..count).fold(Vec::new(), |mut writes, _| {
            let write = draw_write(&tc, &writes);
            writes.push(write);
            writes
        });
        let gate = HaltGate::default();
        let mut tickets = Vec::new();
        for (at, write) in writes.iter().enumerate() {
            tickets.push(gate.ticket());
            let held = gate.holds();
            let edge = match write.clone() {
                Write::Feed(event) => gate.follow(event),
                Write::Check { check, asked_at } => gate.confirm(tickets[asked_at], check),
            };
            let state = state_of_writes(&writes[..=at]);
            assert_eq!(gate.state(), state);
            assert_eq!(gate.holds(), state != HaltState::Clear);
            let expected_edge = match (held, gate.holds()) {
                (false, true) => Some(HoldEdge::Entered(state)),
                (true, false) => Some(HoldEdge::Cleared),
                _ => None,
            };
            assert_eq!(edge, expected_edge);
        }
        let any_listing = writes
            .iter()
            .any(|write| matches!(write, Write::Feed(FeedEvent::Listing(_))));
        assert_eq!(gate.feed.borrow().listed, any_listing);
    }
}
