"""The robots standing in the scene.

A robot is reserved when its attach goal is admitted and stands once the
engine has put it on the stage, so a limb commanded while the scene is still
recompiling keeps its latest setpoint until the robot stands. Each robot's
limbs and base reach it through its own pairs, and the copy the engine reads
on a pair is the name the robot attached under, which is how one robot's
parts are told from another's. Its cameras and lidars are endpoints that the
copy names (`Robot.copy`).

A robot's limbs and base reach it once their nodes are up, however long that
takes, and until the first of them does its stay is its attach goal's. From
then on it stays while its pairs are the ones its model asks for: the pairs
dissolve when its nodes stop, and a robot that has not held them for its pair
grace time leaves the scene.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from sim_robot_core.models import ModelEntry


@dataclass(frozen=True)
class Caller:
    """Who attached a robot: the instance peppy delivered the message from,
    on the core node it runs on. That pair is unique across the mesh, so two
    stacks whose instances happen to share a name never reach each other's
    robot."""

    core_node: str
    instance_id: str

    def __str__(self) -> str:
        return f"{self.instance_id}@{self.core_node}"


def _copy_of(name: str, caller: Caller) -> str | None:
    """The copy that `caller` attaches a robot as under `name`, or None for a
    robot outside one."""
    return None if name == caller.instance_id else name


class StillJoining(ValueError):
    """The refusal of a caller re-attaching its own robot while the robot
    still joins: the same attach takes the robot over once it stands, so the
    caller can send it again. Every other refusal of `Registry.admit` is a
    plain ValueError, and stays until the scene changes."""


@dataclass
class Robot:
    """One robot in the scene. It is stood once the engine has put it on the
    stage, and until then it takes no command."""

    name: str
    # What a robot of its model is made of: the limbs and the base its pairs
    # drive, and the cameras and the lidars it offers.
    entry: ModelEntry
    caller: Caller
    stood: bool = False
    # When this robot last held the pairs its model asks for, or when a limb
    # or its base first reached it while they never were; None until one does,
    # so no pair grace time runs while its nodes are still starting.
    last_paired_s: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def model(self) -> str:
        return self.entry.model

    @property
    def copy(self) -> str | None:
        """The copy the robot runs as, which its endpoints are named by, or
        None for a robot launched outside one: its initializer attaches it
        under its own instance id."""
        return _copy_of(self.name, self.caller)

    def standing(self) -> bool:
        with self.lock:
            return self.stood

    def pair_grace_ran_out(self, now_s: float, pair_grace_s: float) -> bool:
        """Whether the robot's pairs have not been its model's for the pair
        grace time. A robot no limb or base ever reached has no pair grace time
        running: its stay is its goal's."""
        with self.lock:
            last = self.last_paired_s
        return last is not None and now_s - last > pair_grace_s


class Registry:
    """The robots in the scene, by the name each stands under."""

    def __init__(self) -> None:
        self._robots: dict[str, Robot] = {}
        self._lock = threading.Lock()

    def admit(self, name: str, entry: ModelEntry, caller: Caller) -> bool:
        """Admits this caller's robot under `name`, and says whether it was
        already standing. Raises ValueError when a robot of another caller
        stands under the name, when this caller stands another robot, when
        this caller re-attaches its robot as another model, or when both this
        robot and one in the scene run outside a copy, since neither has a
        name that tells its cameras from the other's, and StillJoining when
        this caller re-attaches its robot while the robot still joins.

        A caller re-attaching the robot it already stands is re-registering
        the same live copy: the robot stays exactly as it is and the new goal
        hosts it, which is what an initializer that died and came back does.

        No pair grace time runs yet: the robot stays for as long as the goal
        admitting it does, until a limb or its base first reaches it."""
        if not name:
            raise ValueError("a robot stands under the name of the copy it runs as")
        with self._lock:
            held = self._robots.get(name)
            if held is not None:
                if held.caller != caller:
                    raise ValueError(
                        f"a robot of {held.caller} already stands as '{name}'"
                    )
                if held.model != entry.model:
                    raise ValueError(
                        f"{caller} stands '{name}' as {held.model}; attach as that "
                        "model, or remove the copy first"
                    )
                if not held.standing():
                    raise StillJoining(
                        f"{caller} is already joining '{name}'; it stands in a moment"
                    )
                return True
            for other in self._robots.values():
                if other.caller == caller:
                    raise ValueError(
                        f"{caller} already stands a robot in this scene, as '{other.name}'"
                    )
                if _copy_of(name, caller) is None and other.copy is None:
                    raise ValueError(
                        f"'{other.name}' stands outside a robot copy, and a scene takes one such "
                        "robot: launch this robot as a copy of a fleet"
                    )
            self._robots[name] = Robot(name=name, entry=entry, caller=caller)
            return False

    def stand(self, name: str) -> None:
        """Records that the engine has stood the reserved robot."""
        robot = self.of_name(name)
        if robot is None:
            return
        with robot.lock:
            robot.stood = True

    def release(self, name: str) -> Robot | None:
        """Gives a name back. Returns the robot that stood under it."""
        with self._lock:
            return self._robots.pop(name, None)

    def of_name(self, name: str) -> Robot | None:
        with self._lock:
            return self._robots.get(name)

    def of_caller(self, caller: Caller) -> Robot | None:
        with self._lock:
            return next(
                (robot for robot in self._robots.values() if robot.caller == caller),
                None,
            )

    def robots(self) -> list[Robot]:
        with self._lock:
            return list(self._robots.values())

    def standing(self) -> dict[str, Robot]:
        """The robots the engine has stood, by name, for the thread that runs
        the physics."""
        with self._lock:
            return {
                name: robot for name, robot in self._robots.items() if robot.standing()
            }

    def sole_name(self) -> str | None:
        """The name of the only robot in the scene, when there is exactly
        one. A limb pair carries no copy for a robot launched outside one,
        and outside a copy there is one robot for it to belong to."""
        with self._lock:
            if len(self._robots) != 1:
                return None
            return next(iter(self._robots))

    def note_paired(self, names: set[str], now_s: float) -> None:
        """Records that each named robot holds the pairs its model asks for
        now, which is what keeps it in the scene."""
        for name in names:
            robot = self.of_name(name)
            if robot is None:
                continue
            with robot.lock:
                robot.last_paired_s = now_s

    def note_driven_part_reached(self, name: str, now_s: float) -> None:
        """Starts the named robot's pair grace time the first time a limb or
        its base reaches it: from then on its pairs are held to being its
        model's."""
        robot = self.of_name(name)
        if robot is None:
            return
        with robot.lock:
            if robot.last_paired_s is None:
                robot.last_paired_s = now_s

    def renew(self, now_s: float) -> None:
        """Starts again the pair grace time of every robot whose pair grace
        time runs. The scene takes no commands while it is being changed, so
        the robots already in it get their full pair grace time from the
        moment it takes them again; a robot no limb or base reached yet has no
        pair grace time to start again."""
        for robot in self.robots():
            with robot.lock:
                if robot.last_paired_s is not None:
                    robot.last_paired_s = now_s
