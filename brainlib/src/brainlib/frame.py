"""One camera capture as the worker and the host both hold it.

A `Frame` is what `robot.capture` gives: the colour picture, the depth picture of
the same capture index when the camera carries depth, the pinhole intrinsics of
each, and where the camera's optical frame stood in the robot frame at the
capture time. The optical frame follows the camera convention of the robot's
contracts: +X to the right of the picture, +Y down it, +Z along the view.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics of one stream, in pixels of a `width` x `height` picture."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = "none"
    distortion: tuple[float, ...] = ()

    def scaled_to(self, width: int, height: int) -> "Intrinsics":
        """The same camera for a picture resized to `width` x `height`."""
        sx = width / self.width
        sy = height / self.height
        return Intrinsics(
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
            distortion_model=self.distortion_model,
            distortion=self.distortion,
        )

    def to_wire(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "distortion_model": self.distortion_model,
            "distortion": list(self.distortion),
        }

    @classmethod
    def from_wire(cls, data: dict) -> "Intrinsics":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            distortion_model=str(data.get("distortion_model", "none")),
            distortion=tuple(float(value) for value in data.get("distortion", ())),
        )


@dataclass(frozen=True)
class Frame:
    """One capture of one camera.

    `rgb` is H x W x 3 uint8 in RGB order. `depth` is h x w float32 in meters,
    NaN where the camera measured nothing, aligned to the colour viewpoint
    (it can have a lower resolution than `rgb`; `depth_intrinsics` describes
    it), or None for a colour-only camera. `T_base_camera` is the 4 x 4
    transform that maps a point of the optical frame `frame_id` to the robot
    frame `robot_frame` at `timestamp`.
    """

    camera: str
    frame_id: str
    robot_frame: str
    timestamp: str
    capture_index: int
    rgb: np.ndarray
    color_intrinsics: Intrinsics
    T_base_camera: np.ndarray
    depth: np.ndarray | None = None
    depth_intrinsics: Intrinsics | None = None
    carried_by: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_depth(self) -> bool:
        return self.depth is not None

    def to_wire(self) -> dict:
        """The frame as plain values; arrays stay numpy arrays for the pipe codec."""
        return {
            "camera": self.camera,
            "frame_id": self.frame_id,
            "robot_frame": self.robot_frame,
            "timestamp": self.timestamp,
            "capture_index": self.capture_index,
            "rgb": self.rgb,
            "color_intrinsics": self.color_intrinsics.to_wire(),
            "T_base_camera": np.asarray(self.T_base_camera, dtype=np.float64),
            "depth": self.depth,
            "depth_intrinsics": None if self.depth_intrinsics is None else self.depth_intrinsics.to_wire(),
            "carried_by": self.carried_by,
            "notes": list(self.notes),
        }

    @classmethod
    def from_wire(cls, data: dict) -> "Frame":
        depth_intrinsics = data.get("depth_intrinsics")
        return cls(
            camera=str(data["camera"]),
            frame_id=str(data["frame_id"]),
            robot_frame=str(data["robot_frame"]),
            timestamp=str(data["timestamp"]),
            capture_index=int(data["capture_index"]),
            rgb=np.asarray(data["rgb"], dtype=np.uint8),
            color_intrinsics=Intrinsics.from_wire(data["color_intrinsics"]),
            T_base_camera=np.asarray(data["T_base_camera"], dtype=np.float64),
            depth=None if data.get("depth") is None else np.asarray(data["depth"], dtype=np.float32),
            depth_intrinsics=None if depth_intrinsics is None else Intrinsics.from_wire(depth_intrinsics),
            carried_by=str(data.get("carried_by", "")),
            notes=tuple(data.get("notes", ())),
        )
