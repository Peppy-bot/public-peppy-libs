//! robot_leases' terms that its lease holders share: the events of the
//! `lease` goal's feedback, and the failure kinds of a `check_move` refusal.

use thiserror::Error;

/// The event of a `lease` goal's feedback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseEventKind {
    /// A lease is offered to the goal's sender.
    Offer,
    /// An offer to the sender ends.
    OfferEnd,
    /// A lease of the sender ends.
    LeaseEnd,
    /// A lease that the sender offered comes back to it.
    LeaseBack,
}

/// An event that names none of the `lease` goal's events.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error(
    "lease event '{0}' is none of robot_leases': {values}",
    values = LeaseEventKind::ALL.map(LeaseEventKind::as_str).join(", ")
)]
pub struct UnknownLeaseEventKind(pub String);

impl LeaseEventKind {
    /// Every event, in robot_leases' order.
    const ALL: [Self; 4] = [Self::Offer, Self::OfferEnd, Self::LeaseEnd, Self::LeaseBack];

    /// The value robot_leases names it by.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Offer => "offer",
            Self::OfferEnd => "offer_end",
            Self::LeaseEnd => "lease_end",
            Self::LeaseBack => "lease_back",
        }
    }

    /// The event a feedback message names `value`.
    pub fn parse(value: &str) -> Result<Self, UnknownLeaseEventKind> {
        Self::ALL
            .into_iter()
            .find(|event| event.as_str() == value)
            .ok_or_else(|| UnknownLeaseEventKind(value.to_string()))
    }
}

/// The failure kind of a `check_move` refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveRefusalKind {
    /// The stack is halted: the daemon refuses every move.
    Halted,
    /// Another client holds the lease of the robot and has not opened it.
    Leased,
    /// The sender is a lease holder and holds no lease of the robot.
    NotLeased,
}

/// A failure kind that names none of `check_move`'s refusal kinds.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error(
    "check_move refusal kind '{0}' is none of robot_leases': {values}",
    values = MoveRefusalKind::ALL.map(MoveRefusalKind::as_str).join(", ")
)]
pub struct UnknownMoveRefusalKind(pub String);

impl MoveRefusalKind {
    /// Every kind, in robot_leases' order.
    const ALL: [Self; 3] = [Self::Halted, Self::Leased, Self::NotLeased];

    /// The value robot_leases names it by.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Halted => "halted",
            Self::Leased => "leased",
            Self::NotLeased => "not_leased",
        }
    }

    /// The kind a `check_move` refusal names `value`.
    pub fn parse(value: &str) -> Result<Self, UnknownMoveRefusalKind> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.as_str() == value)
            .ok_or_else(|| UnknownMoveRefusalKind(value.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_events_are_robot_leases_in_its_order() {
        assert_eq!(
            LeaseEventKind::ALL.map(LeaseEventKind::as_str),
            ["offer", "offer_end", "lease_end", "lease_back"]
        );
    }

    #[test]
    fn each_event_of_robot_leases_parses_and_no_other() {
        for event in LeaseEventKind::ALL {
            assert_eq!(LeaseEventKind::parse(event.as_str()), Ok(event));
        }
        assert_eq!(
            LeaseEventKind::parse("lease_start")
                .unwrap_err()
                .to_string(),
            "lease event 'lease_start' is none of robot_leases': offer, offer_end, \
             lease_end, lease_back"
        );
    }

    #[test]
    fn the_refusal_kinds_are_check_moves_in_its_order() {
        assert_eq!(
            MoveRefusalKind::ALL.map(MoveRefusalKind::as_str),
            ["halted", "leased", "not_leased"]
        );
    }

    #[test]
    fn each_refusal_kind_of_check_move_parses_and_no_other() {
        for kind in MoveRefusalKind::ALL {
            assert_eq!(MoveRefusalKind::parse(kind.as_str()), Ok(kind));
        }
        assert_eq!(
            MoveRefusalKind::parse("rejected").unwrap_err().to_string(),
            "check_move refusal kind 'rejected' is none of robot_leases': halted, leased, \
             not_leased"
        );
    }
}
