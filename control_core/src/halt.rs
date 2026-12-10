//! The halt of the stack as a robot's backbone reads it: the gate that holds
//! the robot while the stack is halted and while the backbone has no fleet
//! listing, fed by the backbone's follow of robot_leases' `changes` and by
//! its `check_move` answers, and the reason each hold gives.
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
//! feed gives the halt and the client that made it.
//!
//! The gate holds the robot while the newest reading says the stack is
//! halted, and while it has no reading: from its start until the first
//! listing, and from each loss of the feed until the listing of the next
//! follow, as a lock of ROS twist_mux counts as locked before its first
//! message and once its topic is silent for its timeout (twist_mux a8225e2
//! `include/twist_mux/topic_handle.hpp:85, 109-113, 285-288`). Each write
//! that starts or ends the hold gives its [`HoldEdge`], so the backbone acts
//! once at each, and [`HaltGate::first_listing`] resolves at the first
//! listing, for a backbone that serves nothing before it.

use tokio::sync::watch;

use crate::robot_leases::{ChangeKind, MoveRefusalKind, UnknownChangeKind, UnknownMoveRefusalKind};

/// Why a backbone holds its robot while it has no fleet listing.
pub const NO_LISTING_REASON: &str =
    "the backbone has no fleet listing: it holds the robot until the daemon answers";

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
    pub fn parse(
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
pub struct MoveCheck {
    pub revision: u64,
    pub refusal: Option<MoveRefusalKind>,
}

impl MoveCheck {
    /// The answer at `revision` whose refusal names `failure_kind`, `None`
    /// when it allows the move.
    pub fn parse(
        revision: u64,
        failure_kind: Option<&str>,
    ) -> Result<Self, UnknownMoveRefusalKind> {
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
    /// Whether the gate holds the robot: in every state but
    /// [`HaltState::Clear`].
    pub fn holds(&self) -> bool {
        *self != Self::Clear
    }

    /// Why the gate holds the robot, as a refusal of a goal or a stop of a
    /// move says it; `None` while the stack is clear.
    pub fn hold_reason(&self) -> Option<String> {
        match self {
            Self::Clear => None,
            Self::Halted { by } => Some(halt_reason(by)),
            Self::NoListing => Some(NO_LISTING_REASON.to_string()),
        }
    }
}

/// A start or an end of the gate's hold of the robot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldEdge {
    /// The hold starts: the robot stops moving.
    Entered,
    /// The hold ends: the robot may move again.
    Cleared,
}

impl HoldEdge {
    /// The edge from a gate that `held` to one that `holds`, `None` when the
    /// hold did not change.
    fn between(held: bool, holds: bool) -> Option<Self> {
        match (held, holds) {
            (false, true) => Some(Self::Entered),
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
}

impl Feed {
    /// The feed after `event`.
    fn after(self, event: FeedEvent) -> Self {
        let listed = self.listed || matches!(event, FeedEvent::Listing(_));
        let newest = match event {
            FeedEvent::Listing(listing) => Some(listing),
            FeedEvent::Change(change) => self.newest.map(|newest| newer(newest, change)),
            FeedEvent::Lost => None,
        };
        Self { newest, listed }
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
/// share one gate. A new gate has no listing, so it holds the robot.
#[derive(Clone, Debug)]
pub struct HaltGate(watch::Sender<Feed>);

impl Default for HaltGate {
    fn default() -> Self {
        Self(watch::Sender::new(Feed::default()))
    }
}

impl HaltGate {
    /// Counts `event` of the follow of `changes`, and gives the edge of the
    /// hold it crosses.
    #[must_use = "a node acts once at each edge of its hold"]
    pub fn follow(&self, event: FeedEvent) -> Option<HoldEdge> {
        self.step(|feed| feed.after(event))
    }

    /// Counts a `check_move` answer as a change at its revision when it
    /// reads the stack clear, and gives the edge of the hold it crosses: a
    /// clear later than the newest reading ends the hold.
    #[must_use = "a node acts once at each edge of its hold"]
    pub fn confirm(&self, check: MoveCheck) -> Option<HoldEdge> {
        check
            .reading()
            .and_then(|reading| self.follow(FeedEvent::Change(reading)))
    }

    /// Whether the gate holds the robot now, and why.
    pub fn state(&self) -> HaltState {
        self.0.borrow().state()
    }

    /// Whether the gate holds the robot now.
    pub fn holds(&self) -> bool {
        self.0.borrow().holds()
    }

    /// Resolves once the feed has given the gate its first listing, at once
    /// for a gate that has had one, whatever came after it.
    pub async fn first_listing(&self) {
        self.0
            .subscribe()
            .wait_for(|feed| feed.listed)
            .await
            .map(drop)
            .expect("the gate holds the sender of the receiver it waits on");
    }

    /// Steps the feed to `after` it, and gives the edge of the hold it
    /// crosses.
    fn step(&self, after: impl FnOnce(Feed) -> Feed) -> Option<HoldEdge> {
        let mut edge = None;
        self.0.send_modify(|feed| {
            let held = feed.holds();
            *feed = after(std::mem::take(feed));
            edge = HoldEdge::between(held, feed.holds());
        });
        edge
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use hegel::TestCase;
    use hegel::generators as gs;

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

    /// A gate that follows a listing of `halted_by` at `revision`.
    fn listed(revision: u64, halted_by: Option<&str>) -> HaltGate {
        let gate = HaltGate::default();
        let _ = gate.follow(listing(revision, halted_by));
        gate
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
    fn a_new_gate_holds_for_want_of_a_listing() {
        let gate = HaltGate::default();
        assert_eq!(gate.state(), HaltState::NoListing);
        assert!(gate.holds());
        assert!(gate.state().holds());
        assert_eq!(
            gate.state().hold_reason().as_deref(),
            Some("the backbone has no fleet listing: it holds the robot until the daemon answers")
        );
    }

    #[test]
    fn a_clear_listing_ends_the_hold_and_a_halt_starts_it() {
        let gate = HaltGate::default();
        assert_eq!(gate.follow(listing(1, None)), Some(HoldEdge::Cleared));
        assert_eq!(gate.state(), HaltState::Clear);
        assert!(!gate.holds());
        assert_eq!(gate.state().hold_reason(), None);
        assert_eq!(gate.follow(change(2, Some(BY))), Some(HoldEdge::Entered));
        assert_eq!(gate.state(), halted());
        assert!(gate.holds());
        assert_eq!(gate.state().hold_reason(), Some(halt_reason(BY)));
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
        assert_eq!(gate.follow(change(6, Some(BY))), Some(HoldEdge::Entered));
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
    fn a_lost_feed_holds_until_the_listing_of_the_next_follow() {
        let gate = listed(1, None);
        assert_eq!(gate.follow(FeedEvent::Lost), Some(HoldEdge::Entered));
        assert_eq!(gate.state(), HaltState::NoListing);
        assert_eq!(
            gate.state().hold_reason().as_deref(),
            Some(NO_LISTING_REASON)
        );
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
            Some(HoldEdge::Entered),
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
                gate.confirm(check(5, refusal)),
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
                Some(HoldEdge::Entered),
                "{refusal:?}"
            );
        }
    }

    #[test]
    fn a_check_refused_halted_changes_nothing() {
        let clear = listed(3, None);
        assert_eq!(clear.confirm(check(5, Some(MoveRefusalKind::Halted))), None);
        assert_eq!(clear.state(), HaltState::Clear);
        assert_eq!(
            clear.follow(change(4, Some(BY))),
            Some(HoldEdge::Entered),
            "the newest reading stays at revision 3"
        );
        let halted_gate = listed(3, Some(BY));
        assert_eq!(
            halted_gate.confirm(check(5, Some(MoveRefusalKind::Halted))),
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
        assert_eq!(gate.confirm(check(5, None)), None);
        assert_eq!(gate.confirm(check(4, None)), None);
        assert_eq!(gate.state(), halted());
    }

    #[test]
    fn a_check_with_no_listing_changes_nothing() {
        let gate = HaltGate::default();
        assert_eq!(gate.confirm(check(5, None)), None);
        assert_eq!(gate.state(), HaltState::NoListing);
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
        waiting
            .await
            .expect("the wait ends at the first listing, halted or not");
        let _ = gate.follow(FeedEvent::Lost);
        assert!(has_first_listing(&gate).await);
    }

    /// One write of the property test: an event of the feed, or a check.
    #[derive(Clone, Debug)]
    enum Write {
        Feed(FeedEvent),
        Check(MoveCheck),
    }

    fn draw_write(tc: &TestCase) -> Write {
        let revision = tc.draw(gs::integers::<u64>().max_value(8));
        let draw_reading = || HaltReading {
            revision,
            halted_by: tc
                .draw(gs::optional(gs::sampled_from(&[BY, "peppy-cli"][..])))
                .map(str::to_string),
        };
        match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => Write::Feed(FeedEvent::Listing(draw_reading())),
            1 => Write::Feed(FeedEvent::Change(draw_reading())),
            2 => Write::Feed(FeedEvent::Lost),
            _ => Write::Check(MoveCheck {
                revision,
                refusal: tc.draw(gs::optional(gs::sampled_from(
                    &[
                        MoveRefusalKind::Halted,
                        MoveRefusalKind::Leased,
                        MoveRefusalKind::NotLeased,
                    ][..],
                ))),
            }),
        }
    }

    /// The state the writes give, read off them whole: no listing when the
    /// last listing or loss is a loss or there is none; else the reading of
    /// the latest revision among that listing, the changes after it and the
    /// checks after it not refused `halted`, each check a clear, and the
    /// first of them at that revision.
    fn state_of_writes(writes: &[Write]) -> HaltState {
        let Some(restart) = writes.iter().rposition(|write| {
            matches!(write, Write::Feed(FeedEvent::Listing(_) | FeedEvent::Lost))
        }) else {
            return HaltState::NoListing;
        };
        let Write::Feed(FeedEvent::Listing(first)) = &writes[restart] else {
            return HaltState::NoListing;
        };
        let later = writes[restart + 1..]
            .iter()
            .filter_map(|write| match write {
                Write::Feed(FeedEvent::Change(read)) => Some(read.clone()),
                Write::Check(check) if check.refusal != Some(MoveRefusalKind::Halted) => {
                    Some(reading(check.revision, None))
                }
                Write::Feed(_) | Write::Check(_) => None,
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
    // listing, each write gives the edge of the change of the hold it makes
    // and no other, and the first listing's wait resolves once a listing
    // came.
    #[hegel::test]
    fn the_gate_keeps_the_newest_reading_and_marks_each_change_of_its_hold(tc: TestCase) {
        let count = tc.draw(gs::integers::<usize>().max_value(40));
        let writes: Vec<Write> = (0..count).map(|_| draw_write(&tc)).collect();
        let gate = HaltGate::default();
        for (at, write) in writes.iter().enumerate() {
            let held = gate.holds();
            let edge = match write.clone() {
                Write::Feed(event) => gate.follow(event),
                Write::Check(check) => gate.confirm(check),
            };
            let state = state_of_writes(&writes[..=at]);
            assert_eq!(gate.state(), state);
            assert_eq!(gate.holds(), state != HaltState::Clear);
            assert_eq!(gate.state().holds(), gate.holds());
            let expected_edge = match (held, gate.holds()) {
                (false, true) => Some(HoldEdge::Entered),
                (true, false) => Some(HoldEdge::Cleared),
                _ => None,
            };
            assert_eq!(edge, expected_edge);
        }
        let any_listing = writes
            .iter()
            .any(|write| matches!(write, Write::Feed(FeedEvent::Listing(_))));
        assert_eq!(gate.0.borrow().listed, any_listing);
    }
}
