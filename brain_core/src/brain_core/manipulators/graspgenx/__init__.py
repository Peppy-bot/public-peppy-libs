"""The GraspGenX manipulator: a grab that moves the arm straight to a
grasp the GraspGenX grasp service proposes for the item's depth points."""

from .client import GraspGenXError
from .manipulator import GraspGenXManipulator

__all__ = ["GraspGenXError", "GraspGenXManipulator"]
