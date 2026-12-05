//! robot_leases' terms that its lease holders share: the events of the
//! `lease` goal's feedback, and the failure kind of a refusal during a halt.

use thiserror::Error;

/// The failure kind that the daemon gives a `take` and a `check_move`
/// while the stack is halted.
pub const HALTED: &str = "halted";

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
}
