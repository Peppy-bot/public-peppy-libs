"""Tabletop layouts and the world/v1 documents that stand them up.

Every world is the same room: the wooden table `object/polyhaven_wooden_table_02`
at world (1.5, 0, 0) with its top at z 0.80, and the OpenArm `alpha` standing
at the table's -x side on a 0.47 m riser (its base_link at world
(0.89775, 0, 0.47), facing +x). A layout places objects on the table top:

- items (things the robot picks) with their centre in `ITEM_REGION`, the part
  of the top where both the chest camera sees and an arm grasps top-down
  (base x 0.27 to 0.36, |y| <= 0.16). The pick grids of the reach probe
  (evaluation/validation/pick_grid_v2.json and, with the final skills.pick
  rules, pick_grid_v3.json; cube and tuna can) found 22 of 30 points
  pickable there (v3), against 4 of 14 at base x 0.24, 3 of 16 at |y| 0.20
  (v3) and 4 of 20 at |y| 0.24 (v2);
- distractors (never picked) with their centre in the wider
  `DISTRACTOR_REGION`;
- containers with their centre in `CONTAINER_REGION` (the same band, so the
  place point is reachable), their whole footprint on the table top;
- every footprint at least `MIN_GAP` from every other one, and every centre at
  least `MIN_CENTRE_M` from every other one, so that an object carried past
  its neighbours does not graze them.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass

from .assets import Asset, asset
from .geometry import Footprint, clearance, footprint_bounds, yaw_quaternion
from .snapshot import ObjectState, Snapshot

TABLE_TOP_Z = 0.80
TABLE_POSITION = (1.5, 0.0, 0.0)
ROBOT = "alpha"
ROBOT_BASE_POSITION = (0.89775, 0.0, 0.47)
# Where a dropped object first stands above its resting height; world.apply
# lets the world settle for 2 s of simulated time after it builds it.
SPAWN_CLEARANCE_M = 0.002
MIN_GAP = 0.03
MIN_CENTRE_M = 0.12


@dataclass(frozen=True)
class Region:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return self.xmin - margin <= x <= self.xmax + margin and self.ymin - margin <= y <= self.ymax + margin

    def contains_footprint(self, footprint: Footprint) -> bool:
        xmin, xmax, ymin, ymax = footprint_bounds(footprint)
        return xmin >= self.xmin and xmax <= self.xmax and ymin >= self.ymin and ymax <= self.ymax

    def sample(self, rng: random.Random) -> tuple[float, float]:
        return rng.uniform(self.xmin, self.xmax), rng.uniform(self.ymin, self.ymax)

    def to_dict(self) -> dict:
        return {"xmin": self.xmin, "xmax": self.xmax, "ymin": self.ymin, "ymax": self.ymax}


ITEM_REGION = Region(1.17, 1.26, -0.16, 0.16)
DISTRACTOR_REGION = Region(1.10, 1.27, -0.22, 0.22)
CONTAINER_REGION = Region(1.10, 1.25, -0.20, 0.20)
# Every footprint stays inside this part of the table top (the top spans
# x 0.933 to 2.067 and y -0.353 to 0.353).
TABLE_LIMIT = Region(0.95, 2.04, -0.33, 0.33)
# The table top as measured in the simulation.
TABLE_BOUNDS = ((0.933, -0.353, 0.0), (2.067, 0.353, TABLE_TOP_Z))
# On the table, out of the robot's reach but in the chest camera's view
# (base x 0.46 to 0.60). Live probe (validation/far_probe.json): soup cans
# and cubes at world x 1.36 to 1.52 showed 1279 to 3471 pixels and no arm
# picked them; at x 1.60 they showed 124 and 300 pixels, and the old region
# (x 1.58 to 1.80) left NEG_UNREACHABLE-s0's soup can out of view (0 pixels).
FAR_REGION = Region(1.36, 1.50, -0.15, 0.15)


class LayoutError(Exception):
    """No free spot satisfies the layout's constraints."""


@dataclass(frozen=True)
class Placement:
    name: str
    asset_key: str
    x: float
    y: float
    yaw: float

    @property
    def asset(self) -> Asset:
        return asset(self.asset_key)

    @property
    def footprint(self) -> Footprint:
        return self.asset.footprint(self.x, self.y, self.yaw)

    @property
    def spawn_z(self) -> float:
        return TABLE_TOP_Z + self.asset.origin_z + SPAWN_CLEARANCE_M

    def to_dict(self) -> dict:
        return {"name": self.name, "asset_key": self.asset_key, "x": self.x, "y": self.y, "yaw": self.yaw}

    @classmethod
    def from_dict(cls, data: dict) -> "Placement":
        return cls(str(data["name"]), str(data["asset_key"]), float(data["x"]), float(data["y"]), float(data["yaw"]))


class Layout:
    """Objects placed one at a time at random free spots."""

    def __init__(self, rng: random.Random, gap: float = MIN_GAP, min_centre: float = MIN_CENTRE_M, tries: int = 400):
        self.rng = rng
        self.gap = gap
        self.min_centre = min_centre
        self.tries = tries
        self.placements: list[Placement] = []

    def fits(self, placement: Placement, limit: Region = TABLE_LIMIT) -> bool:
        footprint = placement.footprint
        if not limit.contains_footprint(footprint):
            return False
        return all(
            clearance(footprint, other.footprint) >= self.gap and math.hypot(placement.x - other.x, placement.y - other.y) >= self.min_centre
            for other in self.placements
        )

    def add_at(self, name: str, key: str, x: float, y: float, yaw: float) -> Placement:
        placement = Placement(name, key, round(x, 4), round(y, 4), round(yaw, 4))
        if not self.fits(placement):
            raise LayoutError(f"{name} ({key}) does not fit at ({x:.3f}, {y:.3f})")
        self.placements.append(placement)
        return placement

    def add(self, name: str, key: str, region: Region, *, yaw: float | None = None) -> Placement:
        """Place `name` at a random free spot whose centre is in `region`."""
        spec = asset(key)
        for _ in range(self.tries):
            x, y = region.sample(self.rng)
            heading = yaw if yaw is not None else self._heading(spec)
            placement = Placement(name, key, round(x, 4), round(y, 4), round(heading, 4))
            if self.fits(placement):
                self.placements.append(placement)
                return placement
        raise LayoutError(f"no free spot for {name} ({key}) in {region}")

    def _heading(self, spec: Asset) -> float:
        if spec.relation is not None and spec.shape == "box":
            # Rectangular containers stand square to the table.
            return self.rng.choice((0.0, math.pi / 2.0))
        return self.rng.uniform(-math.pi, math.pi)


def world_document(name: str, placements: list[Placement], catalogue: str) -> str:
    """The world/v1 document (JSON, which is JSON5) of a layout."""
    objects: dict[str, dict] = {
        "table": {"asset": asset("table").asset_id, "pose": {"position": list(TABLE_POSITION), "yaw": 0}, "physics": "static"},
    }
    for placement in placements:
        spec = placement.asset
        entry: dict = {
            "asset": spec.asset_id,
            "pose": {"position": [placement.x, placement.y, round(placement.spawn_z, 4)], "yaw": placement.yaw},
            "physics": "dynamic",
        }
        if spec.mass is not None:
            entry["mass"] = spec.mass
        objects[placement.name] = entry
    document = {
        "simulation_schema": "world/v1",
        "manifest": {"name": name, "revision": 1},
        "catalogue": catalogue,
        "scene": {"asset": "scene/default"},
        "robots": {
            ROBOT: {
                "join": {"option": "openarm_sim"},
                "stand": {"object": "table", "landmark": "top", "side": "-x", "raise_m": ROBOT_BASE_POSITION[2]},
            }
        },
        "objects": objects,
    }
    return json.dumps(document, indent=2)


def planned_snapshot(placements: list[Placement]) -> Snapshot:
    """The snapshot a layout would give if every object stood exactly where
    the layout puts it: for checks of a layout before it is applied."""
    objects = {
        "table": ObjectState("table", "", asset("table").asset_id, "static", TABLE_POSITION, (0.0, 0.0, 0.0, 1.0), TABLE_BOUNDS[0], TABLE_BOUNDS[1])
    }
    for placement in placements:
        spec = placement.asset
        xmin, xmax, ymin, ymax = footprint_bounds(spec.footprint(placement.x, placement.y, placement.yaw))
        if spec.shape == "box":
            # A box at any heading: its bounding box, not the circle the layout keeps free.
            half = abs(math.cos(placement.yaw)) * spec.size[0] / 2 + abs(math.sin(placement.yaw)) * spec.size[1] / 2
            half_y = abs(math.sin(placement.yaw)) * spec.size[0] / 2 + abs(math.cos(placement.yaw)) * spec.size[1] / 2
            xmin, xmax, ymin, ymax = placement.x - half, placement.x + half, placement.y - half_y, placement.y + half_y
        objects[placement.name] = ObjectState(
            name=placement.name,
            object_id="",
            asset_id=spec.asset_id,
            physics="dynamic",
            position=(placement.x, placement.y, TABLE_TOP_Z + spec.origin_z),
            orientation=tuple(yaw_quaternion(placement.yaw)),  # type: ignore[arg-type]
            bounds_min=(xmin, ymin, TABLE_TOP_Z),
            bounds_max=(xmax, ymax, TABLE_TOP_Z + spec.height),
        )
    return Snapshot(sim_time="planned", objects=objects)
