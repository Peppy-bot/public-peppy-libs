"""Validation helpers shared by Python peppy nodes' parsing of their
parameters and of the fields of a request."""

from __future__ import annotations

import math

from control_core_py.geometry import display


def require_positive(name: str, value: float) -> float:
    """The value as a float. Coerced, not just checked: a whole-number f64
    parameter can arrive as a Python int, and int-typed floats leak into
    isinstance-checking APIs downstream."""
    if not _is_positive_finite(value):
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return float(value)


def require_positive_if_given(name: str, value: float | None, when_absent: str) -> float | None:
    """The value of the `$optional` field `name` of a request as a float, or
    None when the request leaves it out, which gives `when_absent`, such as
    "no bound". The refusal names the field and its value and says to leave it
    out for `when_absent`, in the words of control_core's
    PositiveFinite::parse_optional_field."""
    if value is None:
        return None
    if not _is_positive_finite(value):
        rule = "above 0" if math.isfinite(value) else "a finite number"
        shown = display(float(value))
        raise ValueError(f"`{name}` must be {rule}, got {shown}: leave it out for {when_absent}")
    return float(value)


def require_rate(name: str, value: int, max_hz: int) -> int:
    """A whole-hertz rate within the caller's ceiling.

    `max_hz` is the fastest the thing being paced can actually run. Only the
    caller knows it, so only the caller can state it, and the refusal quotes
    the bound it was given rather than one invented here.
    """
    if not 0 < value <= max_hz:
        raise ValueError(f"{name} must be in 1..={max_hz}, got {value}")
    return value


def require_non_empty(name: str, value: str) -> str:
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


def _is_positive_finite(value: float) -> bool:
    return math.isfinite(value) and value > 0.0
