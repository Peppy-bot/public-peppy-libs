"""Ground-truth snapshots of the simulated world, as the trusted evaluator
reads them: one pose and one world-frame bounding box per object, at one
simulated instant. Only the evaluator holds them; the director never sees one."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .geometry import tilt_deg, yaw_of


@dataclass(frozen=True)
class ObjectState:
    name: str
    object_id: str
    asset_id: str
    physics: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    # The box of every colliding geometry of the object in world frame;
    # None for an object without colliding geometry.
    bounds_min: tuple[float, float, float] | None = None
    bounds_max: tuple[float, float, float] | None = None

    @property
    def centre(self) -> tuple[float, float, float]:
        """The centre of the bounding box (the origin when there is none)."""
        if self.bounds_min is None or self.bounds_max is None:
            return self.position
        return tuple((low + high) / 2.0 for low, high in zip(self.bounds_min, self.bounds_max))  # type: ignore[return-value]

    @property
    def centre_xy(self) -> tuple[float, float]:
        x, y, _ = self.centre
        return x, y

    @property
    def bottom_z(self) -> float:
        return self.position[2] if self.bounds_min is None else self.bounds_min[2]

    @property
    def top_z(self) -> float:
        return self.position[2] if self.bounds_max is None else self.bounds_max[2]

    @property
    def height(self) -> float:
        return self.top_z - self.bottom_z

    @property
    def half_extent_xy(self) -> tuple[float, float]:
        if self.bounds_min is None or self.bounds_max is None:
            return 0.0, 0.0
        return (self.bounds_max[0] - self.bounds_min[0]) / 2.0, (self.bounds_max[1] - self.bounds_min[1]) / 2.0

    @property
    def tilt_deg(self) -> float:
        return tilt_deg(self.orientation)

    @property
    def yaw(self) -> float:
        return yaw_of(self.orientation)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ObjectState":
        def triple(value: Any) -> tuple | None:
            return None if value is None else tuple(float(item) for item in value)

        return cls(
            name=str(data["name"]),
            object_id=str(data.get("object_id", "")),
            asset_id=str(data.get("asset_id", "")),
            physics=str(data.get("physics", "dynamic")),
            position=tuple(float(item) for item in data["position"]),  # type: ignore[arg-type]
            orientation=tuple(float(item) for item in data.get("orientation", (0.0, 0.0, 0.0, 1.0))),  # type: ignore[arg-type]
            bounds_min=triple(data.get("bounds_min")),  # type: ignore[arg-type]
            bounds_max=triple(data.get("bounds_max")),  # type: ignore[arg-type]
        )


@dataclass
class Snapshot:
    """The objects of the world at one simulated instant, by name."""

    sim_time: str
    objects: dict[str, ObjectState] = field(default_factory=dict)

    def __getitem__(self, name: str) -> ObjectState:
        return self.objects[name]

    def __contains__(self, name: str) -> bool:
        return name in self.objects

    def dynamic(self) -> list[ObjectState]:
        return [state for state in self.objects.values() if state.physics == "dynamic"]

    def to_dict(self) -> dict:
        return {"sim_time": self.sim_time, "objects": {name: state.to_dict() for name, state in self.objects.items()}}

    @classmethod
    def from_dict(cls, data: dict) -> "Snapshot":
        return cls(sim_time=str(data.get("sim_time", "")), objects={name: ObjectState.from_dict(value) for name, value in data["objects"].items()})
