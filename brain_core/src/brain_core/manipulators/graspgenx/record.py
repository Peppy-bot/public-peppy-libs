"""The record of each GraspGenX call: one .npz file in the record folder,
for the viewer and as a fixture.

The file holds `points`, the request's points (N, 3) float32 in the robot
frame; `grasps` and `confidences`, the raw reply; `tcp_poses`, every grasp
as the tcp (`frames.T_FIX`); `top`, the indices of the kept grasps, best
first; `item_id` and `gripper`. Its name starts with the time it was
written in nanoseconds, so the names sort in the order of the calls. The
file is written under a temporary name first and then renamed, so a reader
never sees half a file.

The folder is GRASPGENX_RECORD_DIR. No record is written when it is unset.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .client import GraspReply
from .frames import Candidate, tcp_poses

def record_dir_from(environ=os.environ) -> Optional[Path]:
    """The record folder GRASPGENX_RECORD_DIR names, none when it is unset
    or empty."""
    folder = environ.get("GRASPGENX_RECORD_DIR", "")
    return Path(folder) if folder else None


def write_record(
    folder: Path, now_ns: int, item_id: str, gripper: str, points: np.ndarray, reply: GraspReply, top: Sequence[Candidate]
) -> Path:
    """Writes the record of one call into `folder` and returns its path."""
    folder.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", item_id)
    path = folder / f"{now_ns}_{safe_id}.npz"
    partial = path.with_suffix(".npz.part")
    with open(partial, "wb") as file:
        np.savez(
            file,
            points=np.asarray(points, dtype=np.float32),
            grasps=reply.grasps,
            confidences=reply.confidences,
            tcp_poses=tcp_poses(reply.grasps),
            top=np.asarray([candidate.index for candidate in top], dtype=np.int64),
            item_id=np.asarray(item_id),
            gripper=np.asarray(gripper),
        )
    os.replace(partial, path)
    return path
