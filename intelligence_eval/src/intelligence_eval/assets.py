"""The pinned assets of the scenarios and what the evaluator knows of them.

Sizes are the catalogue's own "local X/Y/Z dimensions at scale 1" (from
`scene.get_asset`); `origin_z` is the height of the asset's origin above its
lowest point (0 for the assets whose origin is at the bottom centre, half the
size for the primitive cube and ball, whose origin is their centre). The
judges never use these numbers for the outcome: they measure the live
bounding boxes. The scenario generator uses them to lay objects out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import Circle, Footprint, Rect


@dataclass(frozen=True)
class Asset:
    key: str
    asset_id: str
    # The noun a user would use for it.
    noun: str
    size: tuple[float, float, float]
    # "round" (a cylinder, a sphere or a fruit) or "box".
    shape: str
    origin_z: float = 0.0
    # The mass the world document gives it; None for the catalogue's default.
    mass: float | None = None
    colour: str = ""
    kind: str = ""
    # The jaws open 0.148 m; the evaluator keeps graspable items at or under
    # 0.10 m across their narrow side.
    graspable: bool = True
    # Containers: "on" (things rest on it) or "in" (things go inside it).
    relation: str | None = None
    # For an "in" container: the radius of its opening.
    opening_radius: float | None = None
    # True when the object has one upright pose (a can, a mug, a container):
    # the judges then count a tilt of more than 20 degrees as knocked over.
    # Fruit, balls and cubes rest on any side.
    upright: bool = False

    @property
    def height(self) -> float:
        return self.size[2]

    @property
    def width(self) -> float:
        """The narrow horizontal side."""
        return min(self.size[0], self.size[1])

    def footprint(self, x: float, y: float, yaw: float) -> Footprint:
        """The footprint for layout: a circle for round assets and for boxes at
        any heading (the circumscribed circle), a rectangle for a box at a
        heading that is a multiple of 90 degrees."""
        sx, sy, _ = self.size
        if self.shape == "round":
            return Circle(x, y, max(sx, sy) / 2.0)
        quarter_turns = yaw / (math.pi / 2.0)
        if abs(quarter_turns - round(quarter_turns)) < 1e-6:
            if round(quarter_turns) % 2:
                sx, sy = sy, sx
            return Rect(x, y, sx / 2.0, sy / 2.0)
        return Circle(x, y, math.hypot(sx, sy) / 2.0)


ASSETS: dict[str, Asset] = {
    asset.key: asset
    for asset in (
        # Items.
        Asset("apple", "object/ycb_apple", "apple", (0.075, 0.075, 0.072), "round", colour="red", kind="fruit"),
        Asset("lemon", "object/ycb_lemon", "lemon", (0.061, 0.059, 0.053), "round", colour="yellow", kind="fruit"),
        Asset("cube", "object/cube", "red block", (0.05, 0.05, 0.05), "box", origin_z=0.025, mass=0.05, colour="red", kind="block"),
        Asset("ball", "object/ball", "blue ball", (0.06, 0.06, 0.06), "round", origin_z=0.03, mass=0.05, colour="blue", kind="ball"),
        Asset("tuna_can", "object/ycb_tuna_fish_can", "tuna can", (0.086, 0.086, 0.034), "round", kind="can", upright=True),
        Asset("soup_can", "object/ycb_tomato_soup_can", "soup can", (0.068, 0.068, 0.102), "round", kind="can", upright=True),
        # No family uses the bean can: world.apply refuses it off the table's
        # centre line, where the ready arms would sink into it.
        Asset("bean_can", "object/polyhaven_long_life_food_beans", "bean can", (0.088, 0.088, 0.148), "round", kind="can", upright=True),
        Asset("meat_can", "object/ycb_potted_meat_can", "potted meat can", (0.102, 0.060, 0.084), "box", kind="can", upright=True),
        Asset("mug", "object/ycb_mug", "mug", (0.117, 0.093, 0.081), "box", mass=0.118, kind="kitchen", graspable=False, upright=True),
        Asset("box", "object/simready_nvidia_box_cube_a01", "cardboard box", (0.105, 0.106, 0.105), "box", kind="box", graspable=False, upright=True),
        # Containers.
        Asset("plate", "object/ycb_plate", "plate", (0.260, 0.261, 0.027), "round", mass=0.3, kind="container", graspable=False, relation="on", upright=True),
        Asset(
            "bowl", "object/ycb_bowl", "bowl", (0.161, 0.161, 0.055), "round", kind="container", graspable=False, relation="in", opening_radius=0.0726, upright=True
        ),
        Asset("tray", "object/simready_palatialsim_d00880", "tray", (0.168, 0.248, 0.030), "box", kind="container", graspable=False, relation="on", upright=True),
        # The table every world stands on.
        Asset("table", "object/polyhaven_wooden_table_02", "table", (1.134, 0.706, 0.80), "box", kind="furniture", graspable=False),
    )
}

CONTAINERS = ("plate", "bowl", "tray")


BY_ASSET_ID: dict[str, Asset] = {spec.asset_id: spec for spec in ASSETS.values()}


def asset(key: str) -> Asset:
    return ASSETS[key]


def asset_by_id(asset_id: str) -> Asset | None:
    """The pinned asset of a catalogue id, with or without its @version."""
    return BY_ASSET_ID.get(asset_id.split("@", 1)[0])
