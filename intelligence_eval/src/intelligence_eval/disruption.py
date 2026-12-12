"""The controlled disruptions of T6, injected by the evaluator through the
simulation while the director works.

The evaluator watches the task's item at about 5 Hz. When the item first
stands `lift_threshold_m` over its start (the robot lifted it), it waits
`delay_s` and then:

- `slip`: moves the item back onto the table at another free reachable spot
  (the gripper is then empty, as if the item had slipped out);
- `moved_target`: moves the container to another free reachable spot.

A free spot keeps 3 cm from every other object's footprint, 12 cm from where
the item is now (the arm is there) and, for the container, 12 cm from where
the container stood. The spot is drawn from the scenario's own seed.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from typing import TYPE_CHECKING

from .assets import asset, asset_by_id
from .judge import table_top_z
from .snapshot import ObjectState, Snapshot
from .worlds import CONTAINER_REGION, ITEM_REGION, Region

if TYPE_CHECKING:
    from .sim import Sim

POLL_S = 0.2
GRID_M = 0.01
GAP_M = 0.03
AWAY_FROM_ARM_M = 0.12
AWAY_FROM_START_M = 0.12


def footprint_radius(state: ObjectState) -> float:
    """The radius of the circle that covers the object's footprint: half its
    bounds for a round asset, half their diagonal otherwise."""
    half_x, half_y = state.half_extent_xy
    spec = asset_by_id(state.asset_id)
    if spec is not None and spec.shape == "round":
        return max(half_x, half_y)
    return math.hypot(half_x, half_y)


def free_spot(
    snapshot: Snapshot,
    radius: float,
    region: Region,
    rng: random.Random,
    *,
    ignore: set[str],
    avoid: list[tuple[float, float, float]],
) -> tuple[float, float] | None:
    """A random spot in `region` whose circle of `radius` keeps `GAP_M` from
    every dynamic object but `ignore`, and from each (x, y, distance) of `avoid`."""
    others = [state for state in snapshot.dynamic() if state.name not in ignore]
    candidates = []
    steps_x = int(round((region.xmax - region.xmin) / GRID_M))
    steps_y = int(round((region.ymax - region.ymin) / GRID_M))
    for i in range(steps_x + 1):
        x = region.xmin + i * GRID_M
        for j in range(steps_y + 1):
            y = region.ymin + j * GRID_M
            if any(math.hypot(x - ax, y - ay) < distance for ax, ay, distance in avoid):
                continue
            if all(math.hypot(x - other.centre_xy[0], y - other.centre_xy[1]) - footprint_radius(other) - radius >= GAP_M for other in others):
                candidates.append((round(x, 3), round(y, 3)))
    return rng.choice(candidates) if candidates else None


def spot_region(name_asset_key: str) -> Region:
    return CONTAINER_REGION if asset(name_asset_key).relation is not None else ITEM_REGION


def moved_object(disruption: dict) -> str:
    return disruption["item"] if disruption["kind"] == "slip" else disruption["container"]


def unmoved_reference(initial: Snapshot, record: dict | None) -> Snapshot:
    """The world the judge's unmoved check compares the final world with:
    the initial world, with the object that an injected disruption
    (`record`, as `run_disruption` gives it) moved where it put it."""
    if not record or not record.get("injected") or not record.get("after"):
        return initial
    reference = Snapshot(initial.sim_time, dict(initial.objects))
    reference.objects[record["moved"]] = ObjectState.from_dict(record["after"])
    return reference


def disruption_spot(disruption: dict, current: Snapshot, initial: Snapshot, asset_keys: dict[str, str]) -> tuple[float, float] | None:
    """Where the disruption puts the object it moves, given the world
    `current` at the moment of the injection; None when no spot is free."""
    item = disruption["item"]
    moved = moved_object(disruption)
    rng = random.Random(disruption["spot_seed"])
    item_xy = current[item].centre_xy
    avoid = [(item_xy[0], item_xy[1], AWAY_FROM_ARM_M), (initial[moved].centre_xy[0], initial[moved].centre_xy[1], AWAY_FROM_START_M)]
    # A moved target keeps clear of the item's footprint too: in validation
    # the item stands on the table, live it hangs in the hand right above.
    ignore = {item, moved} if moved == item else {moved}
    return free_spot(current, footprint_radius(initial[moved]), spot_region(asset_keys[moved]), rng, ignore=ignore, avoid=avoid)


async def run_disruption(sim: "Sim", disruption: dict, initial: Snapshot, asset_keys: dict[str, str], stop: asyncio.Event) -> dict:
    """Watch for the lift and inject the disruption once; returns its record."""
    item = disruption["item"]
    container = disruption["container"]
    record: dict = {"kind": disruption["kind"], "triggered": False, "injected": False}
    start_z = initial[item].centre[2]
    started = time.monotonic()
    polls = 0
    while not stop.is_set():
        try:
            state = await sim.object_state(item)
        except Exception as error:
            record.setdefault("poll_errors", []).append(f"{type(error).__name__}: {error}")
            if len(record["poll_errors"]) > 20:
                return record
            await asyncio.sleep(POLL_S)
            continue
        polls += 1
        lifted = state.centre[2] - start_z
        if lifted > disruption["lift_threshold_m"]:
            record.update(triggered=True, lifted_m=round(lifted, 4), trigger_wall_s=round(time.monotonic() - started, 2), polls=polls)
            break
        try:
            await asyncio.wait_for(stop.wait(), timeout=POLL_S)
        except asyncio.TimeoutError:
            pass
    if not record["triggered"]:
        record["polls"] = polls
        return record
    await asyncio.sleep(disruption["delay_s"])
    record.update(await inject(sim, disruption, initial, asset_keys))
    record["injected_wall_s"] = round(time.monotonic() - started, 2)
    return record


async def inject(sim: "Sim", disruption: dict, initial: Snapshot, asset_keys: dict[str, str]) -> dict:
    """Move the item (`slip`) or the container (`moved_target`) to a free
    spot now; returns what was moved, from where, to where, and its state a
    moment later."""
    item = disruption["item"]
    container = disruption["container"]
    record: dict = {"injected": False}
    try:
        record["injected_sim_time"] = await sim.now()
        current = await sim.snapshot()
        moved = moved_object(disruption)
        state = current[moved]
        spot = disruption_spot(disruption, current, initial, asset_keys)
        if spot is None:
            record["error"] = "no free spot for the disruption"
            return record
        # The origin keeps its offset from the bounds' centre and bottom.
        reference = initial[moved]
        position = [
            spot[0] + reference.position[0] - reference.centre_xy[0],
            spot[1] + reference.position[1] - reference.centre_xy[1],
            table_top_z(current) + reference.position[2] - reference.bottom_z + 0.003,
        ]
        orientation = list(reference.orientation) if moved == item else None
        await sim.move_object(moved, position, orientation)
        record.update(injected=True, moved=moved, spot=list(spot), moved_from=[round(v, 4) for v in state.position], moved_to=[round(v, 4) for v in position])
        await asyncio.sleep(0.3)
        record["after"] = (await sim.object_state(moved)).to_dict()
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    return record
