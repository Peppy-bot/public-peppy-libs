"""The boxes around the open gripper in the tcp frame."""

import numpy as np

from brain_core.manipulators.graspgenx.frames import GRIPPER_BOXES


def test_the_tcp_boxes_are_the_graspgenx_boxes_moved_by_the_old_fix():
    # The boxes around coll_mesh.obj in the GraspGenX gripper frame, and
    # base_to_grasp of the openarm_v2 profile of the grasp service.
    graspgenx_boxes = (
        ((-0.0827, -0.0319, 0.0), (0.0823, 0.0451, 0.1106)),
        ((-0.0904, -0.0289, 0.1106), (0.0903, 0.0260, 0.1467)),
    )
    base_to_grasp = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, -0.0014], [0.0, 0.0, 1.0, 0.16], [0.0, 0.0, 0.0, 1.0]])
    for (low, high), (tcp_low, tcp_high) in zip(graspgenx_boxes, GRIPPER_BOXES):
        corners = np.array([[x, y, z, 1.0] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]).T
        moved = (np.linalg.inv(base_to_grasp) @ corners)[:3]
        np.testing.assert_allclose(moved.min(axis=1), tcp_low, atol=1e-12)
        np.testing.assert_allclose(moved.max(axis=1), tcp_high, atol=1e-12)
