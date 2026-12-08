# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the controller server scenarios of the ROS reference harness.

Each scenario names its scene, the pure pursuit scenario whose cost grid, footprint, plugin
parameters and plan its follow runs on, and gives the plan it follows in place of the
scene's, or null, the controller server's failure_tolerance in seconds, the time the follow
starts, in nanoseconds, and the steps the server runs, each at a time in nanoseconds with
the base's pose and its speed, as draw_pure_pursuit.py writes a step. A base on the scene's
plan stands on a pose of it, which this script reads from the scene's file:

- controller_server_open_floor: on the free floor, a base turned off the plan, on its
  straight run, on its arc, on its last run, within the goal's tolerance and at the goal's
  heading, where the follow ends reached;
- controller_server_no_progress: on the free floor, a base that stands with a valid command
  at each step, through the step at exactly movement_time_allowance after the first and one
  step more, where the follow fails for no progress;
- controller_server_reached_as_progress_runs_out: on the free floor, a base on the arc, then
  on the last run, then, past movement_time_allowance and less than
  required_movement_radius on, within the goal's tolerance at the goal's heading, where the
  follow ends reached;
- controller_server_closed_way: on the cluttered grid, with a failure tolerance of 0, a base
  on the arc, then where the arc ahead reaches the wall across the plan, where the first
  step with no valid command fails the follow;
- controller_server_closed_way_patience: the same wall with a failure tolerance of 0.3 s, a
  base at rest before it at each cycle of 20 Hz from the follow's start, through the step at
  exactly 0.3 s and one step more, where the follow fails for patience;
- controller_server_patience_starts_over: the same wall and tolerance, steps with no valid
  command up to exactly 0.3 s after the follow's start, a step of the base turned away from
  the plan, which turns in place, and steps with none up to exactly 0.3 s after it, where
  the follow goes on;
- controller_server_past_the_lookahead_point: on the free floor, a plan of two poses 1 m
  apart in place of the scene's, and one step of a base at rest 0.45 m past the first pose
  and 5 mm to the left of the line, facing along it, 0.05 m past the look-ahead point;
- controller_server_out_and_back: on the out-and-back route's scene, whose plan runs out
  1.5 m along x and back the same way, a base at each cell of the way there out to 0.5 m,
  facing along it at 0.15 m/s, each step at the time that speed takes it there: the step
  where the path handler takes the pose's twin on the way back, which its search reaches
  within half the floor's side along the plan, and the base turns back.

Run it from any directory:

    uv run ros_reference/tools/draw_controller_server.py
"""

import json
import math

from draw_path_through_poses import ROUTE_RESOLUTION
from draw_pure_pursuit import PROGRESS_CHECKER, SPACING, START_NS, STEP_NS
from drawing import SCENARIOS, write

OPEN_FLOOR = "pure_pursuit_open_floor"
CLUTTERED = "pure_pursuit_cluttered"
OUT_AND_BACK = "pure_pursuit_out_and_back"
# The failure tolerance of the scenarios that wait before the wall, in nanoseconds: six
# cycles of the controller server.
PATIENCE_NS = 6 * STEP_NS
# The simple progress checker's movement_time_allowance in both scenes, in nanoseconds.
ALLOWANCE_NS = round(PROGRESS_CHECKER["movement_time_allowance"] * 1e9)
AT_REST = [0.0, 0.0, 0.0]
# The speed of a base that drives along the plan.
AHEAD = [0.4, 0.0, 0.0]
# How far along the cluttered plan a base stands with the arc ahead of it clear, and how far
# along it stands where that arc reaches the wall, in meters. The path handler finds a base
# at either from the follow's first step, within its max_robot_pose_search_dist of 2 m.
CLEAR_M = 1.5
BEFORE_THE_WALL_M = 1.95
# How far a base that turns in place is turned off the plan, in radians, past the
# controller's rotate_to_heading_min_angle.
TURNED_AWAY = 1.2
# The speed of the base along the out-and-back route's way there, in m/s, the back-up
# speed of the botshare navigator's recoveries, and how far out it steps, in meters.
OUT_AND_BACK_SPEED = 0.15
OUT_AND_BACK_OUT_M = 0.5


def plan_of(scene):
    """The plan of the pure pursuit scenario `scene`, as its file holds it."""
    return json.loads((SCENARIOS / f"{scene}.json").read_text())["plan"]


def on(plan, distance):
    """The pose of `plan` at `distance` along it."""
    return plan[round(distance / SPACING)]


def step(after_ns, pose, speed):
    """A step `after_ns` after the follow starts."""
    return {"at_ns": START_NS + after_ns, "pose": pose, "speed": speed}


def scenario(name, scene, failure_tolerance, steps, plan=None):
    write(name, {
        "kind": "controller_server",
        "scene": scene,
        "plan": plan,
        "failure_tolerance": failure_tolerance,
        "start_ns": START_NS,
        "steps": steps,
    })


def open_floor():
    plan = plan_of(OPEN_FLOOR)
    x, y, heading = plan[-1]
    steps = [
        step(0, [*plan[0][:2], 1.8], AT_REST),
        step(STEP_NS, on(plan, 0.3), AHEAD),
        step(2 * STEP_NS, on(plan, 1.5), [0.3, 0.0, 0.3]),
        step(3 * STEP_NS, on(plan, 2.6), AHEAD),
        step(4 * STEP_NS, [x, y - 0.1, heading - 0.7], AT_REST),
        step(5 * STEP_NS, [x, y - 0.05, heading - 0.07], AT_REST),
    ]
    scenario("controller_server_open_floor", OPEN_FLOOR, 0.0, steps)


def no_progress():
    stands = on(plan_of(OPEN_FLOOR), 0.3)
    steps = [
        step(after_ns, stands, AT_REST)
        for after_ns in (0, ALLOWANCE_NS, ALLOWANCE_NS + STEP_NS)
    ]
    scenario("controller_server_no_progress", OPEN_FLOOR, 0.0, steps)


def reached_as_progress_runs_out():
    plan = plan_of(OPEN_FLOOR)
    x, y, heading = plan[-1]
    steps = [
        step(0, on(plan, 1.5), AHEAD),
        step(STEP_NS, plan[-9], AT_REST),
        step(ALLOWANCE_NS + 2 * STEP_NS, [x, y - 0.05, heading - 0.07], AT_REST),
    ]
    scenario("controller_server_reached_as_progress_runs_out", OPEN_FLOOR, 0.0, steps)


def closed_way():
    plan = plan_of(CLUTTERED)
    steps = [
        step(0, on(plan, CLEAR_M), AHEAD),
        step(STEP_NS, on(plan, BEFORE_THE_WALL_M), AHEAD),
    ]
    scenario("controller_server_closed_way", CLUTTERED, 0.0, steps)


def closed_way_patience():
    waits = on(plan_of(CLUTTERED), BEFORE_THE_WALL_M)
    cycles = PATIENCE_NS // STEP_NS + 1
    steps = [step(cycle * STEP_NS, waits, AT_REST) for cycle in range(1, cycles + 1)]
    scenario("controller_server_closed_way_patience", CLUTTERED, PATIENCE_NS / 1e9, steps)


def patience_starts_over():
    waits = on(plan_of(CLUTTERED), BEFORE_THE_WALL_M)
    turned = [*waits[:2], waits[2] + TURNED_AWAY]
    half = PATIENCE_NS // 2
    steps = [
        step(half, waits, AT_REST),
        step(PATIENCE_NS, waits, AT_REST),
        step(PATIENCE_NS + STEP_NS, turned, AT_REST),
        step(PATIENCE_NS + STEP_NS + half, waits, AT_REST),
        step(2 * PATIENCE_NS + STEP_NS, waits, AT_REST),
    ]
    scenario("controller_server_patience_starts_over", CLUTTERED, PATIENCE_NS / 1e9, steps)


def past_the_lookahead_point():
    plan = [[1.0, 2.0, 0.0], [2.0, 2.0, 0.0]]
    steps = [step(0, [1.45, 2.005, 0.0], AT_REST)]
    scenario("controller_server_past_the_lookahead_point", OPEN_FLOOR, 0.0, steps, plan)


def out_and_back():
    step_ns = round(ROUTE_RESOLUTION / OUT_AND_BACK_SPEED * 1e9)
    steps = [
        step(k * step_ns, [k * ROUTE_RESOLUTION, 0.0, 0.0], [OUT_AND_BACK_SPEED, 0.0, 0.0])
        for k in range(round(OUT_AND_BACK_OUT_M / ROUTE_RESOLUTION) + 1)
    ]
    scenario("controller_server_out_and_back", OUT_AND_BACK, 0.0, steps)


def main():
    open_floor()
    no_progress()
    reached_as_progress_runs_out()
    closed_way()
    closed_way_patience()
    patience_starts_over()
    past_the_lookahead_point()
    out_and_back()


if __name__ == "__main__":
    main()
