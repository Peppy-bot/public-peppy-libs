"""The grasps of the grasp service as candidates of a grab: the boxes
around the open gripper in the tcp frame, the half turn and the order of
the grasps."""

import math

import numpy as np
import pytest
from control_core_py.geometry import quaternion_of, rotate

from brain_core.manipulators.graspgenx.frames import GRIPPER_BOXES, best_candidates

DOWN_ROTATION = np.diag([-1.0, 1.0, -1.0])  # tcp +Z down
SIDE_ROTATION = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # approach +x, closing axis +z


def quaternion(rotation) -> tuple:
    return tuple(float(value) for value in quaternion_of(tuple(tuple(float(v) for v in row) for row in rotation)))


def one_candidate(position, rotation):
    [candidate] = best_candidates(np.array([position]), np.array([quaternion(rotation)]), np.array([0.9]))
    return candidate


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


def test_a_candidate_keeps_the_position_and_the_orientation_of_its_grasp():
    tilted = np.array([[math.cos(0.3), 0.0, math.sin(0.3)], [0.0, 1.0, 0.0], [-math.sin(0.3), 0.0, math.cos(0.3)]]) @ DOWN_ROTATION
    q = quaternion(tilted)
    candidate = one_candidate((0.3, 0.1, 0.6), tilted)
    assert candidate.position == (0.3, 0.1, 0.6) and candidate.orientation == q and not candidate.turned
    np.testing.assert_allclose(candidate.tcp[:3, :3], tilted, atol=1e-12)
    np.testing.assert_allclose(candidate.tcp[:3, 3], (0.3, 0.1, 0.6), atol=1e-12)
    np.testing.assert_allclose(candidate.approach, rotate(q, (0.0, 0.0, 1.0)), atol=1e-12)


def test_a_half_turn_keeps_the_point_and_the_approach_and_turns_the_closing_axis():
    candidate = one_candidate((0.0, 0.0, 0.0), np.eye(3))
    turned = candidate.half_turned()
    assert turned.turned and not turned.half_turned().turned
    np.testing.assert_allclose(turned.position, candidate.position, atol=1e-12)
    np.testing.assert_allclose(turned.approach, candidate.approach, atol=1e-12)
    np.testing.assert_allclose(turned.tcp[:3, 1], -candidate.tcp[:3, 1], atol=1e-12)
    np.testing.assert_allclose(turned.half_turned().tcp, candidate.tcp, atol=1e-12)


def test_the_lowest_point_of_the_open_gripper_from_above_is_its_finger_ends_and_from_the_side_its_half_width():
    from_above = one_candidate((0.0, 0.0, 0.5), DOWN_ROTATION)
    # The finger ends stand 0.16 - 0.1467 m back from the tcp along the approach.
    assert from_above.lowest_z == pytest.approx(0.5 + 0.16 - 0.1467)
    from_the_side = one_candidate((0.0, 0.0, 0.5), SIDE_ROTATION)
    assert from_the_side.lowest_z == pytest.approx(0.5 - 0.0904, abs=2e-3)


def test_the_kept_grasps_are_the_best_at_or_above_the_score_best_first():
    positions = np.zeros((7, 3))
    orientations = np.tile((0.0, 0.0, 0.0, 1.0), (7, 1))
    scores = np.array([0.5, 0.95, 0.7, 0.8, 0.99, 0.69, 0.75])
    kept = best_candidates(positions, orientations, scores, min_score=0.7, count=5)
    assert [candidate.index for candidate in kept] == [4, 1, 3, 6, 2]
    assert best_candidates(positions, orientations, scores, min_score=0.96) == best_candidates(positions, orientations, scores)[:1]
    assert best_candidates(positions, orientations, np.full(7, 0.1)) == []
