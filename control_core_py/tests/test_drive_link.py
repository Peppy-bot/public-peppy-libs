"""Tests of control_core_py.drive_link, the cases of control_core::drive_link's."""

from control_core_py.drive_link import FLEET_HOLD_CAUSES


def test_the_fleet_hold_names_both_its_causes_and_how_to_tell_them_apart():
    assert FLEET_HOLD_CAUSES == (
        "the stack is halted, or the base's node has no fleet listing: peppy fleet list tells which"
    )
