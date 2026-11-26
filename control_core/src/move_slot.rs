//! A single-flight move slot: a handler claims it when it admits a goal, so
//! the part the slot guards runs one goal at a time and a second goal is
//! refused while the first runs. The claim gives the [`SlotRelease`], the one
//! way to free the slot, which the goal carries from its admission and then
//! the move that runs it, so every end of the goal frees the slot, an end
//! before the goal reaches the loop that runs it included.
//!
//! A holder that is no goal of the slot, such as a goal of another part that
//! needs this part to keep still, holds it ([`MoveSlot::hold`]) by its words,
//! which a claim or a hold the slot then refuses gives ([`Busy::Held`]).
//!
//! A stop that finds the slot claimed and no goal of it in its loop came
//! between the admission of the goal and the loop's take of it. The stop
//! marks the slot ([`MoveSlot::stop_unstarted`]), and the loop ends the goal
//! cancelled for the stop's reason when it takes the goal
//! ([`MoveSlot::take_stop`]).

use std::sync::{Arc, Mutex};

use crate::sync::lock_ignoring_poison;

/// Who holds a move slot.
#[derive(Debug, Default, PartialEq)]
enum Holder {
    /// Nothing holds the slot.
    #[default]
    Free,
    /// An admitted goal holds the slot.
    Goal,
    /// An admitted goal holds the slot, and a stop came, for this reason,
    /// before the loop that runs the goal took it.
    StoppedGoal(String),
    /// A holder that is no goal of the slot holds it, by its words.
    Held(&'static str),
}

/// Who holds a slot that refused a claim or a hold, as the slot's lock read
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Busy {
    /// An admitted goal holds the slot.
    Goal,
    /// A holder that is no goal of the slot holds it, by these words: who it
    /// is and what the refused caller waits for.
    Held(&'static str),
}

impl Busy {
    /// The words of the refusal: the holder's, or `goal`, the refused
    /// caller's words for a slot that a goal holds.
    pub fn words(self, goal: &'static str) -> &'static str {
        match self {
            Self::Goal => goal,
            Self::Held(holder) => holder,
        }
    }
}

/// A move slot, shared by the handlers that claim it and the loop that runs
/// the claimed goal.
#[derive(Clone, Default)]
pub struct MoveSlot(Arc<Mutex<Holder>>);

impl MoveSlot {
    /// Run `change` on who holds the slot. Every holder is a whole state, so a
    /// lock that a panic poisoned holds one too.
    fn with_holder<T>(&self, change: impl FnOnce(&mut Holder) -> T) -> T {
        change(&mut lock_ignoring_poison(&self.0))
    }

    /// Take the free slot for `taker`, giving the release that frees it, or
    /// who holds it.
    fn take(&self, taker: Holder) -> Result<SlotRelease, Busy> {
        self.with_holder(|holder| match *holder {
            Holder::Free => {
                *holder = taker;
                Ok(SlotRelease(self.clone()))
            }
            Holder::Goal | Holder::StoppedGoal(_) => Err(Busy::Goal),
            Holder::Held(words) => Err(Busy::Held(words)),
        })
    }

    /// Claim the slot for an admitted goal, which carries the release the
    /// claim gives, or who holds it.
    pub fn claim(&self) -> Result<SlotRelease, Busy> {
        self.take(Holder::Goal)
    }

    /// Hold the slot by `holder`, the holder's words, which every claim and
    /// hold the slot refuses gives until the release this gives drops; or
    /// who holds it.
    pub fn hold(&self, holder: &'static str) -> Result<SlotRelease, Busy> {
        self.take(Holder::Held(holder))
    }

    /// The words of the holder that holds the slot, or `None` while the
    /// slot is free or a goal holds it.
    pub fn held_by(&self) -> Option<&'static str> {
        self.with_holder(|holder| match *holder {
            Holder::Held(words) => Some(words),
            Holder::Free | Holder::Goal | Holder::StoppedGoal(_) => None,
        })
    }

    /// Whether a goal or a holder holds the slot.
    pub fn is_claimed(&self) -> bool {
        self.with_holder(|holder| *holder != Holder::Free)
    }

    /// Whether a goal holds the slot, marked by a stop or not.
    pub fn goal_holds(&self) -> bool {
        self.with_holder(|holder| matches!(holder, Holder::Goal | Holder::StoppedGoal(_)))
    }

    /// Free the slot. The mark of a stop goes with the goal that held it.
    fn release(&self) {
        self.with_holder(|holder| *holder = Holder::Free);
    }

    /// Mark the goal that holds the slot as stopped for `reason`, which names
    /// the stop: for a stop that ended no goal of this slot, so the goal is
    /// admitted and its loop has not taken it. A free slot and one a holder
    /// holds get no mark, and a goal that an earlier stop marked keeps that
    /// stop's reason. Whether this stop marked a goal.
    pub fn stop_unstarted(&self, reason: &str) -> bool {
        self.with_holder(|holder| {
            let unstarted = *holder == Holder::Goal;
            if unstarted {
                *holder = Holder::StoppedGoal(reason.to_string());
            }
            unstarted
        })
    }

    /// The reason of the stop that came before the loop took the goal
    /// that holds the slot, or `None` when no stop came. The mark is taken:
    /// the goal still holds the slot, for its caller to end it, which drops
    /// its release.
    #[must_use]
    pub fn take_stop(&self) -> Option<String> {
        self.with_holder(|holder| match std::mem::take(holder) {
            Holder::StoppedGoal(reason) => {
                *holder = Holder::Goal;
                Some(reason)
            }
            unmarked => {
                *holder = unmarked;
                None
            }
        })
    }
}

/// The claim or the hold of a move slot, which frees the slot on drop. A
/// goal, or the move that runs it, holds the one its claim gave for its
/// lifetime, so no end of it (success, failure, cancel, or a move that never
/// starts) leaves the slot claimed; a holder holds the one its hold gave for
/// as long as it holds the slot.
#[must_use = "dropping a SlotRelease frees its move slot"]
pub struct SlotRelease(MoveSlot);

impl Drop for SlotRelease {
    fn drop(&mut self) {
        self.0.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOLDER: &str = "a goal of another part holds this one: wait for it to end";

    /// Claims the free `slot`, as the admission of a goal does.
    fn claimed(slot: &MoveSlot) -> SlotRelease {
        slot.claim().expect("a free slot is claimed")
    }

    #[test]
    fn a_slot_is_claimed_once_until_its_release_drops() {
        let slot = MoveSlot::default();
        let release = claimed(&slot);
        assert!(slot.is_claimed());
        assert_eq!(
            slot.claim().err(),
            Some(Busy::Goal),
            "a claimed slot refuses a second claim"
        );
        assert!(slot.is_claimed(), "the refused claim frees nothing");
        drop(release);
        assert!(
            !slot.is_claimed(),
            "the release frees the slot on drop, so no move terminal can leak it"
        );
        let _again = claimed(&slot);
    }

    #[test]
    fn a_stop_marks_the_goal_that_holds_the_slot_and_the_mark_is_taken_once() {
        let slot = MoveSlot::default();
        let _release = claimed(&slot);
        assert_eq!(slot.take_stop(), None, "no stop came");
        assert!(
            slot.stop_unstarted("stopped: the operator asked"),
            "the stop marks the goal"
        );
        assert!(slot.is_claimed(), "the stopped goal still holds the slot");
        assert_eq!(
            slot.claim().err(),
            Some(Busy::Goal),
            "a stopped goal refuses a second claim"
        );
        assert!(slot.goal_holds(), "the stopped goal is a goal");
        assert_eq!(
            slot.take_stop(),
            Some("stopped: the operator asked".to_string())
        );
        assert_eq!(slot.take_stop(), None, "the mark is taken once");
        assert!(
            slot.is_claimed(),
            "the goal holds the slot until its release"
        );
    }

    #[test]
    fn a_stop_marks_no_free_slot_and_keeps_the_reason_of_the_first_stop() {
        let slot = MoveSlot::default();
        assert!(
            !slot.stop_unstarted("stopped: first"),
            "a free slot holds no goal to mark"
        );
        assert!(!slot.is_claimed(), "a stop claims nothing");
        let _release = claimed(&slot);
        assert_eq!(slot.take_stop(), None, "the stop came before the goal");

        assert!(slot.stop_unstarted("stopped: first"));
        assert!(
            !slot.stop_unstarted("stopped: second"),
            "a goal an earlier stop marked is not marked again"
        );
        assert_eq!(slot.take_stop(), Some("stopped: first".to_string()));
    }

    #[test]
    fn the_release_of_a_stopped_goal_leaves_no_mark_for_the_next_goal() {
        let slot = MoveSlot::default();
        let release = claimed(&slot);
        assert!(slot.stop_unstarted("stopped"));
        drop(release);
        assert!(!slot.is_claimed());
        let _next = claimed(&slot);
        assert_eq!(slot.take_stop(), None, "the next goal is not stopped");
    }

    #[test]
    fn a_held_slot_refuses_a_claim_and_a_hold_in_its_holders_words_until_its_release_drops() {
        let slot = MoveSlot::default();
        assert_eq!(slot.held_by(), None, "a free slot has no holder");
        let release = slot.hold(HOLDER).expect("a free slot is held");
        assert!(slot.is_claimed(), "a held slot reads claimed");
        assert!(!slot.goal_holds(), "no goal holds a held slot");
        assert_eq!(slot.held_by(), Some(HOLDER));
        assert_eq!(slot.claim().err(), Some(Busy::Held(HOLDER)));
        assert_eq!(Busy::Held(HOLDER).words("a goal runs"), HOLDER);
        assert_eq!(slot.hold("another holder").err(), Some(Busy::Held(HOLDER)));
        assert_eq!(
            slot.held_by(),
            Some(HOLDER),
            "the refusals change no holder"
        );
        drop(release);
        assert!(!slot.is_claimed(), "the release frees the slot");
        assert_eq!(slot.held_by(), None);
        let _goal = claimed(&slot);
        assert!(slot.goal_holds());
    }

    #[test]
    fn a_slot_a_goal_holds_refuses_a_hold_naming_the_goal() {
        let slot = MoveSlot::default();
        assert!(!slot.goal_holds(), "no goal holds a free slot");
        let _goal = claimed(&slot);
        assert_eq!(slot.hold(HOLDER).err(), Some(Busy::Goal));
        assert_eq!(Busy::Goal.words("a goal runs"), "a goal runs");
        assert_eq!(slot.held_by(), None, "the goal holds the slot");
        assert!(slot.stop_unstarted("stopped"));
        assert_eq!(
            slot.hold(HOLDER).err(),
            Some(Busy::Goal),
            "a goal a stop marked still holds the slot"
        );
    }

    #[test]
    fn a_stop_marks_no_slot_a_holder_holds() {
        let slot = MoveSlot::default();
        let _held = slot.hold(HOLDER).expect("a free slot is held");
        assert!(
            !slot.stop_unstarted("stopped"),
            "a holder is no goal for the stop to mark"
        );
        assert_eq!(slot.take_stop(), None);
        assert_eq!(slot.held_by(), Some(HOLDER), "the stop leaves the holder");
    }

    #[test]
    fn a_slot_whose_lock_a_panic_poisoned_still_claims_and_releases() {
        let slot = MoveSlot::default();
        let poisoner = slot.clone();
        let panicked = std::thread::spawn(move || {
            let _held = poisoner.0.lock().expect("a fresh lock");
            panic!("a holder panics with the lock held");
        })
        .join();
        assert!(panicked.is_err(), "the holder panicked");
        assert!(slot.0.is_poisoned());
        let release = claimed(&slot);
        drop(release);
        assert!(!slot.is_claimed());
    }
}
