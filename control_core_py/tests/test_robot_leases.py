"""Tests of control_core_py.robot_leases, the cases of control_core::robot_leases' for its lease
events, change kinds and refusal kinds."""

import pytest

from control_core_py.robot_leases import (
    ChangeKind,
    LeaseEventKind,
    MoveRefusalKind,
    UnknownChangeKind,
    UnknownLeaseEventKind,
    UnknownMoveRefusalKind,
)


def test_the_events_are_robot_leases_in_its_order():
    assert [event.value for event in LeaseEventKind] == [
        "offer",
        "offer_end",
        "lease_end",
        "lease_back",
    ]


def test_each_event_of_robot_leases_parses_and_no_other():
    for event in LeaseEventKind:
        assert LeaseEventKind.parse(event.value) is event
    with pytest.raises(UnknownLeaseEventKind) as refused:
        LeaseEventKind.parse("lease_start")
    assert str(refused.value) == (
        "lease event 'lease_start' is none of robot_leases': offer, offer_end, lease_end, lease_back"
    )


def test_the_changes_are_robot_leases_in_its_order():
    assert [change.value for change in ChangeKind] == [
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


def test_each_change_of_robot_leases_parses_and_no_other():
    for change in ChangeKind:
        assert ChangeKind.parse(change.value) is change
    with pytest.raises(UnknownChangeKind) as refused:
        ChangeKind.parse("halt")
    assert str(refused.value) == (
        "fleet change 'halt' is none of robot_leases': listing, join, removal, software_stop, "
        "software_start, lease_start, lease_end, lease_open, lease_close, offer_start, offer_end, "
        "holder_change, halt_start, halt_end"
    )


def test_the_refusal_kinds_are_check_moves_in_its_order():
    assert [kind.value for kind in MoveRefusalKind] == ["halted", "leased", "not_leased"]


def test_each_refusal_kind_of_check_move_parses_and_no_other():
    for kind in MoveRefusalKind:
        assert MoveRefusalKind.parse(kind.value) is kind
    with pytest.raises(UnknownMoveRefusalKind) as refused:
        MoveRefusalKind.parse("rejected")
    assert str(refused.value) == (
        "check_move refusal kind 'rejected' is none of robot_leases': halted, leased, not_leased"
    )
