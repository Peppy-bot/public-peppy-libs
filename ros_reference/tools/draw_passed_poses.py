# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the passed poses scenarios of the ROS reference harness.

Each scenario is the radius of Nav2's RemovePassedGoals node, in meters, the goals in their
order, and the base's pose at each tick of the node, each pose x and y in meters and a
heading in radians, in one frame. The goals a tick leaves are the goals the next tick
reads:

- passed_poses_drive: a base that drives past three goals to a fourth; a tick with no goal
  within the radius, a tick with the first goal within it, a tick with the first two goals
  left within it, and a tick with the last goal within it;
- passed_poses_edges: a tick with the second goal within the radius and the first beyond
  it, a tick with the first goal at exactly the radius, and a tick with the one goal left
  within it. The radius and the offset of the base from the first goal at the second tick
  are 5, 3 and 4 eighths of a meter, so the distance is the radius to the last bit.

Run it from any directory:

    uv run ros_reference/tools/draw_passed_poses.py
"""

from drawing import write


def scenario(name, radius, goals, ticks):
    write(name, {"kind": "passed_poses", "radius": radius, "goals": goals, "ticks": ticks})


def drive():
    goals = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 0.5, 0.8], [2.5, 2.0, 1.5]]
    ticks = [[0.0, 0.0, 0.0], [0.7, 0.05, 0.1], [2.2, 0.2, 0.8], [2.45, 1.8, 1.5]]
    scenario("passed_poses_drive", 0.5, goals, ticks)


def edges():
    goals = [[1.375, 1.5, 0.0], [3.0, 1.5, 0.0]]
    ticks = [[2.8, 1.4, 0.0], [1.0, 1.0, 0.9], [3.1, 1.6, 0.0]]
    scenario("passed_poses_edges", 0.625, goals, ticks)


def main():
    drive()
    edges()


if __name__ == "__main__":
    main()
