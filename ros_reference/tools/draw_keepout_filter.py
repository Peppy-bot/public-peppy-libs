# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the keepout filter scenario of the ROS reference harness.

The scenario is a cost grid of 5 cm cells, its costs, the masks the cases filter it with,
each an occupancy grid whose origin single precision holds, and the cases. The costs hold
free cells, drawn costs between free and lethal, a lethal block and a patch of unknown
cells. A mask holds two zones of 100 (cost 254), a patch of 50 (cost 127) and unknown
cells elsewhere, its cell side in single precision, as an occupancy grid holds it. Each
case is the filter's parameters, the mask it reads, where the grid's frame lies in the
mask's (null for the mask's own frame, else x, y and a yaw), the window of cells the
filter runs over, and the base's pose in the grid's frame. The override cost is 200,
bringup's (nav2_bringup params/nav2_params.yaml:257-258); the cases:

- whole: the mask in the grid's frame, over the whole grid, the override off, the base
  outside every zone;
- window: the same over a window inside the grid, the override on, the base outside;
- inside_override: the base inside a zone with the override on, so each cell the mask
  raises takes the override cost;
- inside_no_override: the same with the override off;
- other_frame: the grid's frame turned and moved in the mask's, the base inside a zone of
  the mask with the override on;
- coarse: a mask of 0.2 m cells that covers part of the grid, over the whole grid.

Run it from any directory:

    uv run ros_reference/tools/draw_keepout_filter.py
    uv run ros_reference/tools/draw_keepout_filter.py --drawn 200

The second draws more costs between free and lethal for a local run, which the README
describes.
"""

import struct

from drawing import generator, options, write

NAME = "keepout_filter_cases"
FREE = 0
LETHAL = 254
UNKNOWN = 255
RESOLUTION = 0.05
SIZE_X = 24
SIZE_Y = 20
# The costs between free and lethal the grid draws.
DRAWN_COSTS = 40
# Bringup's override cost.
LETHAL_OVERRIDE_COST = 200


def single(x):
    """`x` rounded to single precision, as an occupancy grid holds its cell side."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def grid(size_x, size_y, resolution, origin):
    return {"size_x": size_x, "size_y": size_y, "resolution": resolution, "origin": origin}


def filled(values, low, high, value):
    """Sets the cells from column and row `low` to `high`, both included, to `value`."""
    for y in range(low[1], high[1] + 1):
        for x in range(low[0], high[0] + 1):
            values[y][x] = value


def costs(rng, drawn):
    values = [[FREE] * SIZE_X for _ in range(SIZE_Y)]
    for _ in range(drawn):
        values[rng.randrange(SIZE_Y)][rng.randrange(SIZE_X)] = rng.randint(1, 253)
    filled(values, (14, 2), (16, 4), LETHAL)
    filled(values, (3, 12), (6, 15), UNKNOWN)
    return values


def mask(mask_grid, zones):
    values = [[-1] * mask_grid["size_x"] for _ in range(mask_grid["size_y"])]
    for low, high, value in zones:
        filled(values, low, high, value)
    return {"grid": mask_grid, "values": values}


def filter_parameters(override):
    return {
        "enabled": True,
        "filter_info_topic": "keepout_filter_info",
        "transform_tolerance": 0.1,
        "override_lethal_cost": override,
        "lethal_override_cost": LETHAL_OVERRIDE_COST,
    }


def case(mask_index, override, base, window=None, mask_from_grid=None):
    return {
        "filter": filter_parameters(override),
        "mask": mask_index,
        "mask_from_grid": mask_from_grid,
        "window": window or [0, 0, SIZE_X, SIZE_Y],
        "base": base,
    }


def main():
    parser = options(__doc__, DRAWN_COSTS, "costs between free and lethal drawn in the grid")
    drawn = parser.parse_args().drawn
    rng = generator(NAME)
    # Mask 0 lies over the grid and past its low corner by 5 and 3 cells.
    fine = mask(grid(28, 24, single(RESOLUTION), [-0.25, -0.15625]), [
        ((9, 6), (14, 12), 100),
        ((18, 15), (24, 20), 100),
        ((4, 15), (10, 18), 50),
    ])
    # Mask 1, of 0.2 m cells, covers the grid's upper right part.
    coarse = mask(grid(5, 4, single(0.2), [0.5, 0.375]), [
        ((0, 0), (1, 1), 100),
        ((3, 2), (4, 3), 50),
    ])
    inside = [0.3, 0.25, 0.5]
    outside = [1.05, 0.15, 0.0]
    cases = [
        case(0, False, outside),
        case(0, True, outside, window=[4, 3, 19, 16]),
        case(0, True, inside),
        case(0, False, inside),
        case(0, True, [0.375, 0.4375, -1.0], mask_from_grid=[0.125, -0.25, 0.4]),
        case(1, False, outside),
    ]
    write(NAME, {
        "kind": "keepout_filter",
        "grid": grid(SIZE_X, SIZE_Y, RESOLUTION, [0.0, 0.0]),
        "costs": costs(rng, drawn),
        "masks": [fine, coarse],
        "cases": cases,
    })


if __name__ == "__main__":
    main()
