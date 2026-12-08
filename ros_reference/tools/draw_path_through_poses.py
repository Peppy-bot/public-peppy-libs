# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the path through poses scenarios of the ROS reference harness.

Each scenario is what a Smac 2D scenario plans on, a cost grid, the footprint of a base and
Smac 2D's planner and smoother parameters, as draw_smac_2d.py draws them, and the plans
through poses: a start and the goals to pass through in their order, each x and y in meters
and a heading in radians. Every planner plans with a goal tolerance of 0, so each leg ends
on its goal:

- path_through_poses_open_floor: a free floor; a plan to one goal, a plan through three
  goals along a row, a plan through three goals with a turn at each, a plan through two
  goals in one cell, whose second leg is one pose, and a plan of no goal. The leg to the
  one goal and the first two legs of the plan with turns each hold 13 poses and a corner,
  four cells or more from the grid's edge, a leg that Smac's smoother smooths: it leaves a
  leg of 11 poses or fewer as its search gave it, and a leg on which the footprint at a
  pose reaches off the grid or onto an obstacle;
- path_through_poses_walls: two walls that leave a gap at opposite ends, a block and a
  square that a wall closes off, each ringed by cost; a plan whose second goal lies inside
  the block, a plan whose second goal lies in the closed square, a plan whose first goal
  does, and a plan through three goals around the walls;
- path_through_poses_out_and_back, the out-and-back route: a free floor of 5 m a side in
  cells of 5 cm, centered on the start, as a base's grid of the floor centers on the base;
  a plan out to a goal 1.5 m ahead along x and back to the start, turned to face back. The
  scenarios of the other kinds that run on that route name it by planned_by
  (`OUT_AND_BACK_PLANNED`), and take its grid, its costs and the smoothed path its
  reference plans.

Each grid's origin is a multiple of 1/8 m, as draw_smac_2d.py gives its own.

Run it from any directory:

    uv run ros_reference/tools/draw_path_through_poses.py
"""

import math

from draw_smac_2d import LETHAL, SMOOTHER, Grid, planner
from drawing import write

# The half side, in cells, of the block a goal lies inside, and of the square of free cells
# a wall closes off.
BLOCK = 1
CLOSED = 2
OUT_AND_BACK = "path_through_poses_out_and_back"
# The field of another kind's scenario that takes the out-and-back route's grid, costs or
# path.
OUT_AND_BACK_PLANNED = {"planned_by": OUT_AND_BACK}
# The side of the out-and-back route's floor in cells, and the cells' side in meters.
ROUTE_CELLS = 100
ROUTE_RESOLUTION = 0.05
# How far ahead along x the out-and-back route's far goal lies from its start, in meters.
OUT_AND_BACK_FAR_M = 1.5


def scenario(name, grid, plans, blocked=()):
    """Writes the scenario `name`, whose plans start and pass through goals on passable
    cells but for the points `blocked`."""
    parameters = planner()
    ends = [end for plan in plans for end in (plan["start"], *plan["goals"])]
    grid.require_passable(name, ends, parameters["allow_unknown"], blocked)
    write(name, {
        "kind": "path_through_poses",
        **grid.planned_on(parameters, SMOOTHER),
        "plans": plans,
    })


def open_floor():
    grid = Grid(32, 22, [-1.5, -1.0])
    shared = grid.center(26, 15)
    plans = [
        {"start": [*grid.center(4, 4), 0.0], "goals": [[*grid.center(16, 8), 1.0]]},
        {"start": [*grid.center(4, 17), 0.0],
         "goals": [[*grid.center(9, 17), 0.0], [*grid.center(14, 17), 0.0],
                   [*grid.center(19, 17), 0.0]]},
        {"start": [*grid.center(4, 12), 0.0],
         "goals": [[*grid.center(16, 16), 0.3], [*grid.center(20, 4), -math.pi / 2],
                   [*grid.center(27, 6), 0.3]]},
        {"start": [*grid.center(22, 12), 0.3],
         "goals": [[*shared, 0.4], [shared[0] + 0.01, shared[1] - 0.015, 1.2]]},
        {"start": [*grid.center(4, 4), 0.0], "goals": []},
    ]
    scenario("path_through_poses_open_floor", grid, plans)


def walls():
    grid = Grid(36, 22, [-1.75, -1.125])
    grid.fill(10, 0, 10, 13, LETHAL)
    grid.fill(22, 8, 22, 21, LETHAL)
    block = (2, 18)
    grid.fill(block[0] - BLOCK, block[1] - BLOCK, block[0] + BLOCK, block[1] + BLOCK, LETHAL)
    closed = (30, 16)
    grid.ring(*closed, CLOSED)
    grid.inflate()
    start = [*grid.center(5, 10), 0.0]
    near = [*grid.center(6, 5), 0.0]
    plans = [
        {"start": start, "goals": [near, [*grid.center(*block), 0.0]]},
        {"start": start, "goals": [near, [*grid.center(*closed), 0.0]]},
        {"start": start, "goals": [[*grid.center(*closed), 0.0], near]},
        {"start": start,
         "goals": [[*grid.center(16, 18), 0.0], [*grid.center(16, 8), -math.pi / 2],
                   [*grid.center(27, 4), 0.0]]},
    ]
    scenario("path_through_poses_walls", grid, plans, blocked=[grid.center(*block)])


def out_and_back():
    half = ROUTE_CELLS * ROUTE_RESOLUTION / 2
    grid = Grid(ROUTE_CELLS, ROUTE_CELLS, [-half, -half], resolution=ROUTE_RESOLUTION)
    plans = [{"start": [0.0, 0.0, 0.0],
              "goals": [[OUT_AND_BACK_FAR_M, 0.0, 0.0], [0.0, 0.0, math.pi]]}]
    scenario(OUT_AND_BACK, grid, plans)


def main():
    open_floor()
    walls()
    out_and_back()


if __name__ == "__main__":
    main()
