# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the path progress scenarios of the ROS reference harness.

Each scenario is the navigator's search_window, its default of 2 m (nav2_bt_navigator
src/navigators/navigate_through_poses.cpp:49), the paths, each pose x and y in meters and a
heading in radians, and the ticks of one navigation from its start, each the index of the
path on the blackboard, or null for none, and the base's pose, in one frame:

- path_progress_out_and_back: the out-and-back route's smoothed path, out 1.5 m along x
  and back, named by planned_by (draw_path_through_poses.py), and a base at each cell of
  the way there out to 0.3 m and back to the start, as the navigator's base drove on that
  route;
- path_progress_replans: on a path of poses a quarter meter apart, a base whose segment is
  found, one far ahead within the window, and one that goes back; then a path of the same
  count of poses and last position, whose search goes on; a tick with no path; another
  count with the same last position, where a base stands equally near two segments; the
  same count with another last position, where a base finds the segment that starts at
  exactly the window's distance along the path; a path of one pose; and the first path
  again with a base past the window.

Run it from any directory:

    uv run ros_reference/tools/draw_path_progress.py
"""

import math

from draw_path_through_poses import OUT_AND_BACK_PLANNED, ROUTE_RESOLUTION
from drawing import write

# The navigators' search_window (navigate_through_poses.cpp:49).
SEARCH_WINDOW = 2.0
# A spacing of poses whose sums are exact, in meters.
QUARTER = 0.25
# How many of the out-and-back route's cells the base drives out along it: 0.3 m.
CELLS_OUT = 6


def along_x(xs, y=0.0):
    return [[x, y, 0.0] for x in xs]


def scenario(name, paths, ticks):
    write(name, {
        "kind": "path_progress",
        "search_window": SEARCH_WINDOW,
        "paths": paths,
        "ticks": [{"path": path, "base": base} for path, base in ticks],
    })


def out_and_back():
    out = [[k * ROUTE_RESOLUTION, 0.0, 0.0] for k in range(CELLS_OUT + 1)]
    back = [[k * ROUTE_RESOLUTION, 0.0, math.pi] for k in range(CELLS_OUT - 1, -1, -1)]
    bases = [(0, base) for base in out + back]
    scenario("path_progress_out_and_back", [OUT_AND_BACK_PLANNED], bases)


def replans():
    quarters = [i * QUARTER for i in range(13)]
    first = along_x(quarters)
    same_ends = [first[0], *along_x(quarters[1:-1], y=0.1), first[-1]]
    halves = along_x([i * 2 * QUARTER for i in range(7)])
    moved_end = [*halves[:-1], [halves[-1][0], 0.5, 0.0]]
    ticks = [
        (0, [1.1, 0.1, 0.0]),
        (0, [2.9, 0.0, 0.0]),
        (0, [0.5, 0.0, 0.0]),
        (1, [0.5, 0.0, 0.0]),
        (None, [0.5, 0.0, 0.0]),
        (1, [0.5, 0.0, 0.0]),
        (2, [0.5, 0.1, 0.0]),
        (3, [2.25, 0.0, 0.0]),
        (4, [1.0, 1.0, 0.0]),
        (0, [2.9, 0.0, 0.0]),
    ]
    scenario("path_progress_replans", [first, same_ends, halves, moved_end, along_x([1.0])],
             ticks)


def main():
    out_and_back()
    replans()


if __name__ == "__main__":
    main()
