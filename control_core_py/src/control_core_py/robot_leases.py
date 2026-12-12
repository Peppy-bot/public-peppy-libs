"""robot_leases' terms that its clients share: the events of the `lease` goal's feedback, the
changes of the `changes` goal's feedback, and the failure kinds of a `check_move` refusal.
control_core::robot_leases' `LeaseEventKind`, `ChangeKind` and `MoveRefusalKind` in Python, each
parsed with the message of its Rust twin."""

from __future__ import annotations

from enum import StrEnum


class UnknownLeaseEventKind(ValueError):
    """An event that names none of the `lease` goal's events."""


class UnknownChangeKind(ValueError):
    """A change that names none of the `changes` goal's changes."""


class UnknownMoveRefusalKind(ValueError):
    """A failure kind that names none of `check_move`'s refusal kinds."""


def _parse[Kind: StrEnum](kinds: type[Kind], value: str, unknown: type[ValueError], what: str) -> Kind:
    """The member of `kinds` that robot_leases names `value`; `unknown` names `what` and every
    value of `kinds`, in robot_leases' order, for any other value."""
    kind = next((kind for kind in kinds if kind.value == value), None)
    if kind is None:
        raise unknown(f"{what} '{value}' is none of robot_leases': {', '.join(kinds)}")
    return kind


class LeaseEventKind(StrEnum):
    """The event of a `lease` goal's feedback, in robot_leases' order."""

    # A lease is offered to the goal's sender.
    OFFER = "offer"
    # An offer to the sender ends.
    OFFER_END = "offer_end"
    # A lease of the sender ends.
    LEASE_END = "lease_end"
    # A lease that the sender offered comes back to it.
    LEASE_BACK = "lease_back"

    @classmethod
    def parse(cls, value: str) -> LeaseEventKind:
        """The event a feedback message names `value`."""
        return _parse(cls, value, UnknownLeaseEventKind, "lease event")


class ChangeKind(StrEnum):
    """The change of a `changes` goal's feedback, in robot_leases' order."""

    # The listing that starts the goal's feedback.
    LISTING = "listing"
    # A robot joins the stack.
    JOIN = "join"
    # A robot leaves the stack.
    REMOVAL = "removal"
    # The software of a robot stops.
    SOFTWARE_STOP = "software_stop"
    # The software of a robot starts.
    SOFTWARE_START = "software_start"
    # A client takes the lease of a robot.
    LEASE_START = "lease_start"
    # The lease of a robot ends.
    LEASE_END = "lease_end"
    # The holder of a lease opens it.
    LEASE_OPEN = "lease_open"
    # The holder of a lease closes it.
    LEASE_CLOSE = "lease_close"
    # The holder of a lease offers it to another client.
    OFFER_START = "offer_start"
    # An offer of a lease ends.
    OFFER_END = "offer_end"
    # A lease changes holder.
    HOLDER_CHANGE = "holder_change"
    # A client halts the stack.
    HALT_START = "halt_start"
    # The halt of the stack ends.
    HALT_END = "halt_end"

    @classmethod
    def parse(cls, value: str) -> ChangeKind:
        """The change a feedback message names `value`."""
        return _parse(cls, value, UnknownChangeKind, "fleet change")


class MoveRefusalKind(StrEnum):
    """The failure kind of a `check_move` refusal, in robot_leases' order."""

    # The stack is halted: the daemon refuses every move.
    HALTED = "halted"
    # Another client holds the lease of the robot and has not opened it.
    LEASED = "leased"
    # The sender is a lease holder and holds no lease of the robot.
    NOT_LEASED = "not_leased"

    @classmethod
    def parse(cls, value: str) -> MoveRefusalKind:
        """The kind a `check_move` refusal names `value`."""
        return _parse(cls, value, UnknownMoveRefusalKind, "check_move refusal kind")
