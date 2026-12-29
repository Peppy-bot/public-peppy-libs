"""The three pairing slots of a simulation engine, and what each pair names.

An engine declares one slot per kind of pair, each holding any number of
pairs: `arms` and `grippers` for the limbs it follows and `bases` for the
wheels of the robots' bases it follows. Nothing in a slot's name says which
robot, limb or base a pair is, so every pair is read for it:

- its robot is the copy the pair carries, the name the robot attached under.
  A pair with no copy belongs to a robot launched outside one, and outside a
  copy there is one robot in the scene for it to belong to;
- a limb pair's limb is the link the pair comes from on the robot's side, so
  a backbone names its downstream links after its limbs (`left_arm`, `arm`),
  and a base pair's base is named the same way, by the link its base node
  pairs it from, `base` (BASE_NAME).

A new robot, limb or base therefore changes no engine's interface. The
cameras and the lidars of a robot are endpoints of the engine and hold no
pair (sim_robot_core.sensors).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

ARMS = "arms"
GRIPPERS = "grippers"
BASES = "bases"
SLOTS = (ARMS, GRIPPERS, BASES)

# The name a robot answers to for its base, in base_state and on its base
# pair: the link its base node pairs its wheels from.
BASE_NAME = "base"


def part_of(member) -> str:
    """The limb a limb pair drives, or the base a base pair drives: the link
    it comes from on the robot's side."""
    return member.info.peer_link_id


@dataclass(frozen=True)
class Held:
    """What one robot holds, or what one model can hold, on the three slots:
    the limb and base names, by slot."""

    arms: frozenset = frozenset()
    grippers: frozenset = frozenset()
    bases: frozenset = frozenset()

    def of_slot(self, slot: str) -> frozenset:
        return getattr(self, slot)

    def is_empty(self) -> bool:
        return not any(self.of_slot(slot) for slot in SLOTS)

    def describe(self) -> str:
        """Every name, slot by slot, for a refusal that names both lists."""
        return ", ".join(f"{slot} {sorted(self.of_slot(slot))}" for slot in SLOTS)


class PairTable:
    """Reads the members of the three slots into robots, limbs and bases.

    `members` gives, per slot, the callable that returns the slot's live
    members (a generated `peers(node_runner)` bound to the runner), and
    `sole_robot` the name of the only robot in the scene when there is
    exactly one, which is the robot a pair with no copy belongs to."""

    def __init__(
        self,
        members: dict[str, Callable[[], Iterable]],
        sole_robot: Callable[[], Optional[str]],
    ) -> None:
        missing = sorted(set(SLOTS) - set(members))
        if missing:
            raise ValueError(f"the pair table needs every slot, and lacks {missing}")
        self._members = dict(members)
        self._sole_robot = sole_robot

    def _robot_of(self, member) -> Optional[str]:
        return member.copy or self._sole_robot()

    def pair_of(self, slot: str, peer) -> Optional[tuple[str, str]]:
        """The (robot, name) of the pair `peer` is the other end of, or None
        when the slot no longer holds it or no robot answers for it."""
        for member in self._members[slot]():
            if member.info != peer:
                continue
            robot = self._robot_of(member)
            return None if robot is None else (robot, part_of(member))
        return None

    def peer_of(self, slot: str, robot: str, name: str):
        """The peer of the pair this robot holds for `name` on `slot`, or None
        while it holds none."""
        for member in self._members[slot]():
            if self._robot_of(member) == robot and part_of(member) == name:
                return member.info
        return None

    def held(self) -> dict[str, Held]:
        """What every robot holding at least one pair holds, by robot."""
        names: dict[str, dict[str, set[str]]] = {}
        for slot in SLOTS:
            for member in self._members[slot]():
                robot = self._robot_of(member)
                if robot is None:
                    continue
                names.setdefault(robot, {}).setdefault(slot, set()).add(part_of(member))
        return {
            robot: Held(**{slot: frozenset(by_slot.get(slot, ())) for slot in SLOTS})
            for robot, by_slot in names.items()
        }

    def held_by(self, robot: str) -> Held:
        """What `robot` holds, which is nothing for a robot with no pair."""
        return self.held().get(robot, Held())
