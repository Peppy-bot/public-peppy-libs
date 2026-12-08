# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the goal nearby scenarios of the ROS reference harness.

Each scenario is IsGoalNearby's proximity_threshold and max_robot_pose_search_dist, the
trees' 4 m and 1.5 m (nav2_bt_navigator behavior_trees
navigate_through_poses_w_replanning_and_recovery.xml:22), the paths, each pose x and y in
meters and a heading in radians, and the ticks, each the index of its path and the base's
pose, in one frame. A tick whose path is another than the tick before's runs on a new plan
of the planner, whose search starts over:

- goal_nearby_there_and_back: a path 2.5 m out along x and back the same way, its poses
  every 5 cm; a base beside the way there, where TruncatePathLocal takes each pose's twin
  on the way back, the later of two equally near poses, and the goal is not near until
  the path left is shorter than 4 m; a base at the turn; and a base beside the way back,
  where IsGoalNearby's search reaches each twin;
- goal_nearby_edges: on a path of poses a quarter meter apart, 4 m long, a base at its
  start, where the path left is the threshold to the last bit; a base equally near two
  poses; a base far ahead, past the search's reach; a base that goes back; on the same
  poses as a new path, the base again, where the search starts over; and on a path that
  holds one pose twice, a base nearest that pose, where IsGoalNearby finds the second and
  TruncatePathLocal's path starts at the first.

Run it from any directory:

    uv run ros_reference/tools/draw_goal_nearby.py
"""

import math

from drawing import write

# The trees' IsGoalNearby (navigate_through_poses_w_replanning_and_recovery.xml:22).
PROXIMITY_THRESHOLD = 4.0
MAX_ROBOT_POSE_SEARCH_DIST = 1.5
# A planner's spacing of poses, in meters, and a spacing whose sums are exact.
SPACING = 0.05
QUARTER = 0.25
# How far beside the path a base stands, in meters.
BESIDE = 0.02


def along_x(xs):
    return [[x, 0.0, 0.0] for x in xs]


def there_and_back(length, spacing):
    """A path out along x from the origin to `length` and back the same way, the turn's pose
    held once."""
    out = round(length / spacing)
    there = [[i * spacing, 0.0, 0.0] for i in range(out + 1)]
    back = [[i * spacing, 0.0, math.pi] for i in range(out - 1, -1, -1)]
    return there + back


def scenario(name, paths, ticks):
    write(name, {
        "kind": "goal_nearby",
        "proximity_threshold": PROXIMITY_THRESHOLD,
        "max_robot_pose_search_dist": MAX_ROBOT_POSE_SEARCH_DIST,
        "paths": paths,
        "ticks": [{"path": path, "base": base} for path, base in ticks],
    })


def tick_there_and_back():
    there = [[x, BESIDE, 0.0] for x in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)]
    turn = [[2.45, BESIDE, math.pi / 2]]
    back = [[x, -BESIDE, math.pi] for x in (2.0, 1.2, 0.4)]
    ticks = [(0, base) for base in there + turn + back]
    scenario("goal_nearby_there_and_back", [there_and_back(2.5, SPACING)], ticks)


def edges():
    line = along_x([i * QUARTER for i in range(17)])
    doubled = along_x([0.0, 0.25, 0.5, 0.5, 0.75, 1.0, 1.25])
    ticks = [
        (0, [0.0, 0.1, 0.0]),
        (0, [0.125, 0.1, 0.0]),
        (0, [3.5, 0.0, 0.0]),
        (0, [0.5, 0.0, 0.0]),
        (1, [0.5, 0.0, 0.0]),
        (2, [0.55, 0.05, 0.0]),
    ]
    scenario("goal_nearby_edges", [line, line, doubled], ticks)


def main():
    tick_there_and_back()
    edges()


if __name__ == "__main__":
    main()
