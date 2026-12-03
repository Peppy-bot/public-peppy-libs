"""Synthetic ground truth for the offline tests."""

from __future__ import annotations

import math

from intelligence_eval.assets import asset
from intelligence_eval.geometry import yaw_quaternion
from intelligence_eval.snapshot import ObjectState, Snapshot
from intelligence_eval.worlds import TABLE_BOUNDS, TABLE_POSITION

TOP = 0.7995


def table() -> ObjectState:
    low, high = TABLE_BOUNDS
    return ObjectState("table", "obj_table", asset("table").asset_id, "static", TABLE_POSITION, (0.0, 0.0, 0.0, 1.0), (low[0], low[1], 0.0), (high[0], high[1], TOP))


def obj(name: str, key: str, x: float, y: float, bottom: float = TOP, *, tilt_deg: float = 0.0, yaw: float = 0.0) -> ObjectState:
    spec = asset(key)
    sx, sy, sz = spec.size
    if tilt_deg:
        half = math.radians(tilt_deg) / 2.0
        orientation = (math.sin(half), 0.0, 0.0, math.cos(half))
    else:
        orientation = tuple(yaw_quaternion(yaw))
    return ObjectState(
        name=name,
        object_id=f"obj_{name}",
        asset_id=spec.asset_id,
        physics="dynamic",
        position=(x, y, bottom + spec.origin_z),
        orientation=orientation,  # type: ignore[arg-type]
        bounds_min=(x - sx / 2, y - sy / 2, bottom),
        bounds_max=(x + sx / 2, y + sy / 2, bottom + sz),
    )


def snap(*states: ObjectState, time: str = "t") -> Snapshot:
    objects = {"table": table()}
    objects.update({state.name: state for state in states})
    return Snapshot(sim_time=time, objects=objects)
