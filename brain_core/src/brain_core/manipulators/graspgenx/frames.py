"""The grasps of the grasp service as candidates of a grab, in the brain's
grasp frame.

Each grasp of the service is already the pose of the arm's tcp (`grasp.py`):
its origin the grasp point, +Z the approach, +Y the axis the jaws close
on, as a position and a unit quaternion [x, y, z, w]. The service takes
the GraspGenX gripper frame to this frame with the `base_to_grasp` of its
gripper profile.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from control_core_py.geometry import quaternion_of, rotation_of

from ...ports import Quat, Vec3

# The grasps a grab keeps: a score of at least MIN_SCORE, the TOP_COUNT
# best. On the VLA box (2026-12-08) the first grasp the arm reached was the
# 6th of an apple's.
MIN_SCORE = 0.7
TOP_COUNT = 20
# Two boxes around the open OpenArm v2 gripper in the tcp frame, each as
# (min, max): the body with the roots of the fingers, and the ends of the
# open fingers beyond it. They are the boxes around the vertices of
# `assets/proc_grippers/openarm_v2/coll_mesh.obj` of GraspGenX, moved into
# the tcp frame by the `base_to_grasp` of
# `grasp_service/gripper_profiles/openarm_v2.toml`: a point (x, y, z) of the
# GraspGenX gripper frame stands at (-(y + 0.0014), x, z - 0.16) in the tcp
# frame. The open fingers reach 1.33 cm short of the tcp along the
# approach; they reach 1.0 cm beyond it only when they close on nothing.
GRIPPER_BOXES = (
    ((-0.0465, -0.0827, -0.16), (0.0305, 0.0823, -0.0494)),
    ((-0.0274, -0.0904, -0.0494), (0.0275, 0.0903, -0.0133)),
)
# The corners of those boxes, (4, 16) homogeneous.
_BOX_CORNERS_TCP = np.array(
    [[x, y, z, 1.0] for low, high in GRIPPER_BOXES for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
).T
# A half turn about the tcp +Z: a gripper with two fingers holds the same
# grasp after it.
HALF_TURN = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass(frozen=True)
class Candidate:
    """One grasp a grab may take, in the robot frame: its index in the
    answer, its score, the tcp pose as a 4x4 matrix, that pose as a point
    and a unit quaternion [x, y, z, w], and whether it is the answer's
    grasp turned a half turn about its approach."""

    index: int
    score: float
    tcp: np.ndarray = field(compare=False, repr=False)
    position: Vec3
    orientation: Quat
    turned: bool = False

    def half_turned(self) -> Candidate:
        """The same grasp turned a half turn about its approach."""
        tcp = self.tcp @ HALF_TURN
        position, orientation = pose_of(tcp)
        return Candidate(self.index, self.score, tcp, position, orientation, not self.turned)

    @property
    def lowest_z(self) -> float:
        """The lowest z of the boxes around the open gripper at this pose."""
        return float((self.tcp @ _BOX_CORNERS_TCP)[2].min())

    @property
    def approach(self) -> Vec3:
        """The unit approach of the grasp, the tcp +Z, in the robot frame."""
        return tuple(float(value) for value in self.tcp[:3, 2])

    def describe(self) -> str:
        position = ", ".join(f"{value:.3f}" for value in self.position)
        orientation = ", ".join(f"{value:.4f}" for value in self.orientation)
        approach = ", ".join(f"{value:.2f}" for value in self.approach)
        turned = ", turned a half turn" if self.turned else ""
        return f"score {self.score:.3f}{turned}, position [{position}], approach [{approach}], quaternion [x, y, z, w] [{orientation}]"


def tcp_matrix(position, orientation) -> np.ndarray:
    """The 4x4 pose of a point and a unit quaternion [x, y, z, w]."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_of(tuple(float(value) for value in orientation))
    matrix[:3, 3] = position
    return matrix


def pose_of(matrix: np.ndarray) -> tuple[Vec3, Quat]:
    """The point and the unit quaternion [x, y, z, w] of a 4x4 pose."""
    rotation = tuple(tuple(float(value) for value in row[:3]) for row in matrix[:3])
    q = np.asarray(quaternion_of(rotation), dtype=np.float64)
    q /= np.linalg.norm(q)
    position = tuple(float(value) for value in matrix[:3, 3])
    return position, tuple(float(value) for value in q)


def best_candidates(
    positions: np.ndarray, orientations: np.ndarray, scores: np.ndarray, *, min_score: float = MIN_SCORE, count: int = TOP_COUNT,
) -> list[Candidate]:
    """The `count` grasps at or above `min_score`, the highest score first,
    each with the position and the quaternion of its grasp as they are."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    order = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] >= min_score][:count]
    candidates = []
    for index in order:
        position = tuple(float(value) for value in positions[index])
        orientation = tuple(float(value) for value in orientations[index])
        candidates.append(Candidate(index, float(scores[index]), tcp_matrix(position, orientation), position, orientation))
    return candidates
