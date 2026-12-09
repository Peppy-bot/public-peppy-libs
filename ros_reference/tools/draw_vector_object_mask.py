# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the vector object mask scenario of the ROS reference harness.

Each case is the vector object server's resolution, default value and overlay, and the
polygons it draws in their order, each with its value and its points, x and y in meters.
Every coordinate is a whole number of 2^-6 m below 2^10 m, which single precision holds,
so the server's single precision subtractions of two points are exact. The cases:

- seq, max and min: a rectangle, a triangle that overlaps it, and a concave L that overlaps
  both, of three values, at the server's resolution of 5 cm, overlaid in their order, by
  the greater value and by the lesser value; min adds a polygon of the unknown value, which
  changes no cell, and starts from unknown cells, which every known value replaces;
- edges: cells of 0.25 m, a side that single precision holds, with polygons whose edges run
  through rows and columns of cell centers: a square, a diamond whose vertices lie on cell
  centers, and a concave U whose inner edges do too;
- drawn: drawn polygons of four to seven vertices, which may cross themselves, of drawn
  values, overlaid in their order.

Run it from any directory:

    uv run ros_reference/tools/draw_vector_object_mask.py
    uv run ros_reference/tools/draw_vector_object_mask.py --drawn 40

The second draws a large set for a local run, which the README describes.
"""

from drawing import generator, options, write

NAME = "vector_object_mask_polygons"
# The unit of every coordinate, in meters: 2^-6.
STEP = 1 / 64
# The vector object server's default resolution, in meters.
RESOLUTION = 0.05
EDGE_RESOLUTION = 0.25
UNKNOWN = -1
# The polygons the drawn case draws.
DRAWN_POLYGONS = 3


def at(*points):
    """`points`, each coordinate given in steps of 2^-6 m, in meters."""
    return [[x * STEP, y * STEP] for x, y in points]


def polygon(value, points):
    return {"value": value, "points": points}


def case(overlay, resolution, default_value, polygons):
    return {
        "resolution": resolution,
        "default_value": default_value,
        "overlay": overlay,
        "polygons": polygons,
    }


# A rectangle, a triangle over its right end, and a concave L over both.
OVERLAPPING = [
    polygon(100, at((0, 0), (40, 0), (40, 24), (0, 24))),
    polygon(40, at((28, 8), (60, 12), (34, 44))),
    polygon(70, at((12, 16), (20, 16), (20, 36), (52, 36), (52, 44), (12, 44))),
]


def drawn_polygon(rng):
    count = rng.randint(4, 7)
    points = at(*((rng.randint(-48, 48), rng.randint(-48, 48)) for _ in range(count)))
    return polygon(rng.randint(0, 100), points)


def main():
    parser = options(__doc__, DRAWN_POLYGONS, "polygons drawn in the drawn case")
    drawn = parser.parse_args().drawn
    rng = generator(NAME)
    cases = [
        case("seq", RESOLUTION, UNKNOWN, OVERLAPPING),
        case("max", RESOLUTION, 0, OVERLAPPING),
        case("min", RESOLUTION, UNKNOWN,
             [*OVERLAPPING, polygon(UNKNOWN, at((4, 4), (56, 4), (56, 40)))]),
        case("seq", EDGE_RESOLUTION, 0, [
            polygon(100, at((0, 0), (72, 0), (72, 40), (0, 40))),
            polygon(50, at((40, 8), (56, 24), (40, 40), (24, 24))),
            polygon(30, at((88, 8), (136, 8), (136, 56), (120, 56), (120, 24), (104, 24),
                           (104, 56), (88, 56))),
        ]),
        case("seq", RESOLUTION, UNKNOWN, [drawn_polygon(rng) for _ in range(drawn)]),
    ]
    write(NAME, {"kind": "vector_object_mask", "cases": cases})


if __name__ == "__main__":
    main()
