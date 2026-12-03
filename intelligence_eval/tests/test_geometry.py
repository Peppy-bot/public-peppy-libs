import math

import pytest

from intelligence_eval.geometry import Circle, Rect, clearance, fit_line, segment_position, tilt_deg, yaw_of, yaw_quaternion


def test_clearance_between_shapes():
    assert clearance(Circle(0, 0, 0.1), Circle(0.3, 0, 0.1)) == pytest.approx(0.1)
    assert clearance(Circle(0, 0, 0.1), Circle(0.15, 0, 0.1)) == pytest.approx(-0.05)
    assert clearance(Rect(0, 0, 0.1, 0.05), Circle(0.3, 0, 0.1)) == pytest.approx(0.1)
    assert clearance(Circle(0.3, 0, 0.1), Rect(0, 0, 0.1, 0.05)) == pytest.approx(0.1)
    assert clearance(Rect(0, 0, 0.1, 0.1), Rect(0.3, 0.3, 0.1, 0.1)) == pytest.approx(math.hypot(0.1, 0.1))
    assert clearance(Rect(0, 0, 0.1, 0.1), Rect(0.15, 0, 0.1, 0.1)) < 0


def test_quaternions():
    assert tilt_deg(yaw_quaternion(1.0)) == pytest.approx(0.0, abs=1e-9)
    assert yaw_of(yaw_quaternion(1.0)) == pytest.approx(1.0)
    half = math.radians(30) / 2
    assert tilt_deg((math.sin(half), 0, 0, math.cos(half))) == pytest.approx(30.0)


def test_fit_line_and_segment():
    _, direction, along, across = fit_line([(0, 0), (0.1, 0.0), (0.2, 0.01)])
    assert abs(direction[0]) > 0.99
    assert max(across) < 0.01
    assert sorted(along)[2] - sorted(along)[0] == pytest.approx(0.2, abs=1e-3)
    t, distance = segment_position((0.5, 0.1), (0, 0), (1, 0))
    assert t == pytest.approx(0.5)
    assert distance == pytest.approx(0.1)
