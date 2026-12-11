# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the speed filter scenario of the ROS reference harness.

The scenario is a speed mask, the paths its cases send, and the cases that run the speed
filter on the mask. The mask is an
occupancy grid of 0.1 m cells, its cell side in single precision, as an occupancy grid
holds it: 0, no limit, outside its zones, a zone of 30 and one of 60 along a corridor, and
a patch of unknown cells (-1). Each case is the filter's parameters, the absolute limit's
base and multiplier, in single precision as the filter's info message holds them, and its
updates, each the index of the path it sends or null, the base's pose and its measured
speed in m/s. A limit
is `value * multiplier + base`. The filter's lookahead values are Nav2's defaults
(speed_filter.cpp:75-82); the cases:

- at_pose: no lookahead, the base driven through no limit, both zones, the unknown patch,
  which keeps the limit, off the mask, which keeps it too, and back to no limit;
- lookahead: a path along the corridor, the base at speeds whose stopping distance reaches
  a zone ahead or falls short of it, within the lookahead's bounds and clamped to them;
- hold: a zone ahead found at a high speed holds the lookahead distance while the base
  slows, until the limit under the base equals the limit ahead;
- new_path: a base far along a path, whose lookahead finds a zone ahead, then the base
  near the path's start, where the search, which starts at the segment found before,
  still finds that zone, then a new path that sends the search back to its first
  segment.

Run it from any directory:

    uv run ros_reference/tools/draw_speed_filter.py
"""

import struct

from drawing import write

NAME = "speed_filter_cases"
RESOLUTION = 0.1
SIZE_X = 40
SIZE_Y = 12
# Nav2's lookahead defaults.
MAX_DECEL = -0.5
MIN_LOOKAHEAD = 0.3
MAX_LOOKAHEAD = 5.0


def single(x):
    """`x` rounded to single precision."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def speed_mask():
    values = [[0] * SIZE_X for _ in range(SIZE_Y)]

    def fill(low, high, value):
        for y in range(low[1], high[1] + 1):
            for x in range(low[0], high[0] + 1):
                values[y][x] = value

    fill((12, 2), (17, 9), 30)
    fill((26, 2), (31, 9), 60)
    fill((20, 9), (22, 11), -1)
    return {
        "grid": {"size_x": SIZE_X, "size_y": SIZE_Y, "resolution": single(RESOLUTION),
                 "origin": [0.0, 0.0]},
        "values": values,
    }


def filter_parameters(lookahead):
    return {
        "enabled": True,
        "filter_info_topic": "speed_filter_info",
        "transform_tolerance": 0.1,
        "speed_limit_topic": "speed_limit",
        "enable_path_lookahead": lookahead,
        "max_decel": MAX_DECEL,
        "min_lookahead": MIN_LOOKAHEAD,
        "max_lookahead": MAX_LOOKAHEAD,
        "path_topic": "plan",
        "odom_topic": "odom",
    }


def corridor(x0, x1, y, spacing=0.1):
    """The poses every `spacing` along the line at `y` from `x0` to `x1`, heading +x."""
    count = round((x1 - x0) / spacing)
    return [[x0 + (x1 - x0) * i / count, y, 0.0] for i in range(count + 1)]


# The one path the cases send: along the corridor, through both zones.
CORRIDOR = 0


def update(pose, speed, path=None):
    return {"path": path, "pose": pose, "speed": speed}


def case(lookahead, updates):
    return {
        "filter": filter_parameters(lookahead),
        "base": single(0.0),
        "multiplier": single(0.01),
        "updates": updates,
    }


def main():
    paths = [corridor(0.25, 3.85, 0.55)]
    cases = [
        case(False, [
            update([0.55, 0.55, 0.0], 0.0),
            update([1.25, 0.55, 0.0], 0.3),
            update([1.75, 0.35, 0.3], 0.3),
            update([2.15, 1.05, 0.0], 0.3),
            update([2.45, 0.55, 0.0], 0.3),
            update([2.85, 0.55, 0.0], 0.3),
            update([4.5, 0.55, 0.0], 0.3),
            update([3.65, 0.55, 0.0], 0.3),
        ]),
        case(True, [
            update([0.35, 0.55, 0.0], 0.2, CORRIDOR),
            update([0.65, 0.57, 0.0], 0.7),
            update([0.65, 0.57, 0.0], 0.9),
            update([0.65, 0.57, 0.0], 3.0),
            update([1.95, 0.55, 0.0], 0.5),
            update([2.35, 0.53, 0.0], 0.8),
            update([3.75, 0.55, 0.0], 0.8),
        ]),
        case(True, [
            update([0.65, 0.55, 0.0], 0.9, CORRIDOR),
            update([0.75, 0.55, 0.0], 0.4),
            update([0.95, 0.55, 0.0], 0.2),
            update([1.25, 0.55, 0.0], 0.1),
            update([1.55, 0.55, 0.0], 0.1),
        ]),
        case(True, [
            update([2.55, 0.55, 0.0], 0.5, CORRIDOR),
            update([0.45, 0.55, 0.0], 0.5),
            update([0.45, 0.55, 0.0], 0.5, CORRIDOR),
            update([0.55, 0.55, 0.0], 0.9),
        ]),
    ]
    write(NAME, {"kind": "speed_filter", "mask": speed_mask(), "paths": paths, "cases": cases})


if __name__ == "__main__":
    main()
