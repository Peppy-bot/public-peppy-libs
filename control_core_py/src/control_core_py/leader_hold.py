"""Which leader a follower follows on its leader slots: the first leader whose
setpoint is noted holds every slot the hold covers, and another leader's
setpoints are dropped until the holder has been silent for the window.
control_core::leader_hold in Python."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Generic, TypeVar

from control_core_py.params import require_positive

Leader = TypeVar("Leader", bound=Hashable)


@dataclass(frozen=True)
class _Holding(Generic[Leader]):
    """The leader that holds, and the newest time it streamed."""

    leader: Leader
    newest_s: float


class LeaderHold(Generic[Leader]):
    """The leader that holds a follower's leader slots, on one clock whose
    readings share the window's unit (a node passes `time.monotonic()`
    seconds). A leader is any hashable key; a node keys each setpoint by its
    producer. No leader holds at first."""

    def __init__(self, window_s: float) -> None:
        self._window_s = require_positive("window_s", window_s)
        self._holding: _Holding[Leader] | None = None

    def keeps(self, leader: Leader, now_s: float) -> bool:
        """Whether `note` would keep `leader`'s setpoint at `now_s`: when no
        leader holds, when `leader` holds, or when the holder's newest time
        is more than the window before `now_s`. Changes nothing."""
        holding = self._holding
        if holding is None or holding.leader == leader:
            return True
        return not self._streams(holding.newest_s, now_s)

    def note(self, leader: Leader, now_s: float) -> bool:
        """Note `leader`'s setpoint, which arrived at `now_s`: True when it is
        kept, by the rule of `keeps`. A kept setpoint of the holder moves its
        newest time to the later of that time and `now_s`, so a setpoint noted
        late never moves it back; one of another leader makes that leader the
        holder, its newest time `now_s`. A dropped setpoint changes nothing."""
        if not self.keeps(leader, now_s):
            return False
        holding = self._holding
        newest_s = now_s
        if holding is not None and holding.leader == leader:
            newest_s = max(holding.newest_s, now_s)
        self._holding = _Holding(leader, newest_s)
        return True

    def _streams(self, newest_s: float, now_s: float) -> bool:
        """Whether a leader whose newest time is `newest_s` streams at
        `now_s`: until more than the window passes with no setpoint. A newest
        time after `now_s` streams, as one at `now_s` does
        (control_core::StreamWindow)."""
        return now_s - newest_s <= self._window_s
