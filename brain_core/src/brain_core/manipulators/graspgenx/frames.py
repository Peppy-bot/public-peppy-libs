"""From a GraspGenX grasp to the brain's grasp frame.

A GraspGenX grasp is the pose of the gripper base, the origin of the
OpenArm v2's ee_base_link, with +Z the approach and +X the closing axis.
The brain's grasp frame is the arm's tcp (`grasp.py`): +Z the approach, +Y
the closing axis, its origin the grasp point.

`T_FIX` is the tcp in the GraspGenX frame, `base_rotation @ T_ee_tcp`:

- `base_rotation`, `[[0, 1, 0], [1, 0, 0], [0, 0, -1]]` with no translation,
  from `assets/proc_grippers/openarm_v2/config.json` of GraspGenX, is the
  ee_base_link in the GraspGenX frame (the config wizard draws each link at
  `base_T @ link_pose`);
- `T_ee_tcp` is the joint `openarm_*_tcp_joint` of
  `robot_description/models/openarm_v2/openarm_v2.urdf`: xyz
  (-0.0014, 0, -0.16), rpy (0, pi, 0), the same for both arms.

So `T_robot_tcp = T_robot_graspgenx @ T_FIX`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from control_core_py.geometry import quaternion_of

from ...ports import Quat, Vec3

T_FIX = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, -0.0014],
        [0.0, 0.0, 1.0, 0.16],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
# The grasps a grab keeps: a confidence of at least MIN_SCORE, the
# TOP_COUNT best.
MIN_SCORE = 0.7
TOP_COUNT = 5


@dataclass(frozen=True)
class Candidate:
    """One grasp a grab may take, in the robot frame: its index in the
    reply, its confidence, the tcp pose as a 4x4 matrix, and that pose as a
    point and a unit quaternion [x, y, z, w]."""

    index: int
    score: float
    tcp: np.ndarray = field(compare=False, repr=False)
    position: Vec3
    orientation: Quat

    def describe(self) -> str:
        position = ", ".join(f"{value:.3f}" for value in self.position)
        orientation = ", ".join(f"{value:.4f}" for value in self.orientation)
        return f"score {self.score:.3f}, position [{position}], quaternion [x, y, z, w] [{orientation}]"


def tcp_poses(grasps: np.ndarray) -> np.ndarray:
    """The tcp pose of each GraspGenX grasp, (K, 4, 4), in the frame of the
    grasps."""
    return np.asarray(grasps, dtype=np.float64).reshape(-1, 4, 4) @ T_FIX


def pose_of(matrix: np.ndarray) -> tuple[Vec3, Quat]:
    """The point and the unit quaternion [x, y, z, w] of a 4x4 pose."""
    rotation = tuple(tuple(float(value) for value in row[:3]) for row in matrix[:3])
    q = np.asarray(quaternion_of(rotation), dtype=np.float64)
    q /= np.linalg.norm(q)
    position = tuple(float(value) for value in matrix[:3, 3])
    return position, tuple(float(value) for value in q)


def best_candidates(
    grasps: np.ndarray, scores: np.ndarray, *, min_score: float = MIN_SCORE, count: int = TOP_COUNT, preference=None,
) -> list[Candidate]:
    """The `count` grasps at or above `min_score`, each as its tcp pose: the
    highest `preference` first (the score itself when none), the higher
    score first between two of one preference."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    preference = scores if preference is None else np.asarray(preference, dtype=np.float64).reshape(-1)
    poses = tcp_poses(grasps)
    order = [int(i) for i in np.lexsort((-scores, -preference)) if scores[i] >= min_score][:count]
    candidates = []
    for index in order:
        position, orientation = pose_of(poses[index])
        candidates.append(Candidate(index, float(scores[index]), poses[index], position, orientation))
    return candidates
