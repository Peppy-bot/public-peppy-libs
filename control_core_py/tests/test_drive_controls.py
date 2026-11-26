"""Tests of control_core_py.drive_controls: its band is control_core's."""

import re
from pathlib import Path

from control_core_py.drive_controls import STICK_REST_BAND

STICK_RS = Path(__file__).resolve().parents[2] / "control_core" / "src" / "drive_controls" / "stick.rs"


def test_the_rest_band_is_control_cores():
    (rust,) = re.findall(r"pub const STICK_REST_BAND: f64 = ([0-9.]+);", STICK_RS.read_text())
    assert STICK_REST_BAND == float(rust)
