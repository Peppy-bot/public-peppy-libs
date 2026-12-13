//! robot_leases' terms that its clients share: the events of the `lease`
//! goal's feedback, the changes of the `changes` goal's feedback, and the
//! failure kinds of a `check_move` refusal.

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

/// The change of a `changes` goal's feedback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    /// The listing that starts the goal's feedback.
    Listing,
    /// A robot joins the stack.
    Join,
    /// A robot leaves the stack.
    Removal,
    /// The software of a robot stops.
    SoftwareStop,
    /// The software of a robot starts.
    SoftwareStart,
    /// A client takes the lease of a robot.
    LeaseStart,
    /// The lease of a robot ends.
    LeaseEnd,
    /// The holder of a lease opens it.
    LeaseOpen,
    /// The holder of a lease closes it.
    LeaseClose,
    /// The holder of a lease offers it to another client.
    OfferStart,
    /// An offer of a lease ends.
    OfferEnd,
    /// A lease changes holder.
    HolderChange,
    /// A client halts the stack.
    HaltStart,
    /// The halt of the stack ends.
    HaltEnd,
}

/// A change that names none of the `changes` goal's changes.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[error(
    "fleet change '{0}' is none of robot_leases': {values}",
    values = ChangeKind::ALL.map(ChangeKind::as_str).join(", ")
)]
pub struct UnknownChangeKind(pub String);

impl ChangeKind {
    /// Every change, in robot_leases' order.
    const ALL: [Self; 14] = [
        Self::Listing,
        Self::Join,
        Self::Removal,
        Self::SoftwareStop,
        Self::SoftwareStart,
        Self::LeaseStart,
        Self::LeaseEnd,
        Self::LeaseOpen,
        Self::LeaseClose,
        Self::OfferStart,
        Self::OfferEnd,
        Self::HolderChange,
        Self::HaltStart,
        Self::HaltEnd,
    ];

    /// The value robot_leases names it by.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Listing => "listing",
            Self::Join => "join",
            Self::Removal => "removal",
            Self::SoftwareStop => "software_stop",
            Self::SoftwareStart => "software_start",
            Self::LeaseStart => "lease_start",
            Self::LeaseEnd => "lease_end",
            Self::LeaseOpen => "lease_open",
            Self::LeaseClose => "lease_close",
            Self::OfferStart => "offer_start",
            Self::OfferEnd => "offer_end",
            Self::HolderChange => "holder_change",
            Self::HaltStart => "halt_start",
            Self::HaltEnd => "halt_end",
        }
    }

    /// The change a feedback message names `value`.
    pub fn parse(value: &str) -> Result<Self, UnknownChangeKind> {
        Self::ALL
            .into_iter()
            .find(|change| change.as_str() == value)
            .ok_or_else(|| UnknownChangeKind(value.to_string()))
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
    fn the_changes_are_robot_leases_in_its_order() {
        assert_eq!(
            ChangeKind::ALL.map(ChangeKind::as_str),
            [
                "listing",
                "join",
                "removal",
                "software_stop",
                "software_start",
                "lease_start",
                "lease_end",
                "lease_open",
                "lease_close",
                "offer_start",
                "offer_end",
                "holder_change",
                "halt_start",
                "halt_end",
            ]
        );
    }

    #[test]
    fn each_change_of_robot_leases_parses_and_no_other() {
        for change in ChangeKind::ALL {
            assert_eq!(ChangeKind::parse(change.as_str()), Ok(change));
        }
        assert_eq!(
            ChangeKind::parse("halt").unwrap_err().to_string(),
            "fleet change 'halt' is none of robot_leases': listing, join, removal, \
             software_stop, software_start, lease_start, lease_end, lease_open, lease_close, \
             offer_start, offer_end, holder_change, halt_start, halt_end"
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
