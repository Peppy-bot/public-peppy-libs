from pathlib import Path

import pytest

from camera_core_py.controls import VALUE_UNAVAILABLE, SettingError, setpoint_of_request

# The refusals camera_core::controls gives in the same words: a mode, a
# setpoint, its field and the message on each line, tab-separated.
REFUSALS = (
    Path(__file__).resolve().parents[2]
    / "camera_core"
    / "tests"
    / "fixtures"
    / "auto_manual_refusals.tsv"
)


def _shared_refusals() -> list[list[str]]:
    lines = REFUSALS.read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines if not line.startswith("#")]


@pytest.mark.parametrize(
    ("mode", "setpoint", "field", "message"), _shared_refusals()
)
def test_each_refusal_of_the_shared_table_gives_its_message(mode, setpoint, field, message):
    with pytest.raises(SettingError) as refused:
        setpoint_of_request(mode, int(setpoint) if setpoint else None, field)
    assert str(refused.value) == message


def test_auto_mode_without_a_setpoint_is_the_auto_setting():
    assert setpoint_of_request("auto", None, "value") is None


@pytest.mark.parametrize("setpoint", [0, 4600, -3])
def test_manual_mode_takes_its_setpoint_zero_included(setpoint):
    assert setpoint_of_request("manual", setpoint, "value") == setpoint


def test_a_control_with_no_value_to_report_answers_minus_one():
    assert VALUE_UNAVAILABLE == -1
