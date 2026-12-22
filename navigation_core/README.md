# navigation_core

What a mobile base needs to plan a path around what it sees and to drive it, ported from
Nav2 1.5.2. No ROS, hardware or messaging dependencies.

- `grid` holds the cost grid, Nav2's `Costmap2D`: one byte of cost a cell over square
  cells from an origin, Nav2's cost values (`FREE` 0, `INSCRIBED` 253, `LETHAL` 254,
  `UNKNOWN` 255), and a point's cell (`worldToMap`), a cell's center (`mapToWorld`) and a
  point's continuous cell coordinates (`worldToMapContinuous`); an origin or a far corner
  that single precision does not hold is refused, as Smac 2D places a grid's cells from
  the origin in single precision.
- `PaddedFootprint::new` pads a base's outline, `control_core::footprint::Footprint`, the
  outline base_state:v1's describe_base gives, as Nav2's `padFootprint` pads it, and gives
  the one footprint the cost grid, the planner, the controller, the stop and the collision
  checks take, as Nav2 hands them only its padded footprint; a padding that makes the
  outline cross itself is refused, naming the padding. A `PaddedFootprint` gives its
  inscribed and circumscribed radii as Nav2's `calculateMinAndMaxDistances` takes them,
  its vertices placed at a pose (`transformFootprint`), whether the base collides at a
  pose, and whether it holds a point of the base's frame (`holds`).
- `obstacles` keeps what the sensors see in an occupancy map, `LiveObstacles`: the points
  of depth frames and the hits of laser scans, each placed where the sensor stood at its
  time, the map's columns under the padded footprint cleared after each frame, and the map
  projected to a grid, each column marking every cell its square overlaps where Nav2's
  obstacle layer marks the cell of each point, a drop below the floor marked too; and, for
  each source, the points its newest frame saw, which the stop reads beside the grid.
- `saved_grid` reads a saved occupancy grid as Nav2's static layer takes a trinary map, from
  its image or from an occupancy grid's cells, and holds a map's extent as room_map:v1 gives
  it (`MapExtent`).
- `inflation` inflates a grid around its lethal cells, as Nav2's inflation layer does.
- `costmap` composes an obstacle layer, over a saved grid when one is loaded, and inflates
  them, as Nav2's layered cost map composes its layers.
- `zones` holds a map's zones (`Zone`): a name, keepout or speed with its `max_speed_m_s`,
  and a polygon (`ZonePolygon`) of three finite points or more in the map's frame, which
  `refuse_outside` refuses when a point of it lies outside a map's extent. A zone
  serializes to the record a map's zones file holds, and deserializes only from a record
  whose polygon and speed parse.
- `mask` holds a value a cell over a `GridGeometry` (`Mask`) and draws a polygon on it as
  Nav2's vector object server draws a shape (`Mask::put_fill`, `Shape::putFill`): the cells
  whose centers lie inside the polygon, each taking the polygon's value as the server's
  default overlay puts it, and nothing for a polygon that reaches off the cells.
  `keepout_mask` draws a map's keepout zones, occupied in a zone and unknown elsewhere, and
  `speed_mask` its speed zones, the zone's speed in a zone and no limit elsewhere, each zone
  over the ones before it.
- `filters` holds Nav2's keepout filter (`filters::keepout::KeepoutFilter`), which raises
  each cell of a cost grid to its mask cell's cost, the mask in the grid's frame or
  placed in another, and gives raised cells `lethal_override_cost` while
  `override_lethal_cost` holds and the base stands on a lethal mask cell; and its speed
  filter (`filters::speed::SpeedFilter`), which gives the speed limit of the mask cell
  under the base, or the least one along the path ahead within the base's stopping
  distance, keeping its limit on an unknown cell or off the mask.
- `goals` holds the poses a plan passes through, in their order, and drops the ones a base
  has passed as Nav2's RemovePassedGoals drops them.
- `path_geometry` measures a path as nav2_util measures it: `min_by`, the index of the
  least value, the last of equally low ones; `first_after_integrated_distance`, the end of
  the stretch of a path within a distance along it; `calculate_path_length`, a path's
  length from one of its poses; `distance_to_path_segment`, a point's distance to a
  segment; and `closest_segment`, `distance_from_path`'s segment nearest a point, searched
  forward from a segment within a distance along the path.
- `kept_path` decides whether a navigation keeps its path, as the branch of Nav2's default
  trees decides it. `GoalNearby` is IsGoalNearby on one plan: each tick finds the plan's
  pose nearest the base among those within `max_robot_pose_search_dist_m` along the plan
  from the pose the tick before found, or from the first pose of a new plan, the last of
  equally near poses, and finds the goal near when the plan from it is shorter than
  `proximity_threshold_m`. `truncate_local` is TruncatePathLocal at the trees' values: the
  plan from its pose nearest the base over the whole plan, the last of equally near poses.
  `closest_point_index` is ValidatePath's search of that path for the pose nearest the
  base, by distances in single precision, the first of equally near poses, and
  `checked_poses` gives the poses ValidatePath checks from there.
- `path_progress` gives the distance left along a navigation's path, as Nav2's navigators
  give it in their feedback (`PathProgress`): the segment nearest the base, searched
  forward within `search_window_m` along the path from the one found before, the first of
  equally near segments, and the path's length from that segment's first pose. A path of
  another count of poses with the same last position, or of another last position, starts
  the search over at its first segment, and a path of no pose gives no distance.
- `planner` holds Smac 2D's planner: `search`, its A* to the goal's cell, and `plan`, its
  path, smoothed by its smoother; and `plan_through`, the path through goals, its legs
  joined as Nav2's planner server joins them. Each search reads the caller's cancel checker
  once every `terminal_checking_interval` iterations, the first among them, and fails with
  `PlanError::Cancelled` once it reads true, as Smac throws `PlannerCancelled`; the legs of
  a plan through goals read one checker. The final approach also checks cancellation
  at each sampled pose.
- `path_handler` prunes a planner's path to the poses ahead of the base, as Nav2's
  controller server hands it to its controller (`GlobalPlan::prune`, the feasible path
  handler): the plan's frame placed in the cost grid's, the base read in the plan's frame
  for the pose nearest it, and the poses ahead and the plan's goal placed in the grid's
  frame, ending at the first placed off the grid. `GlobalPlan::closest_index` gives the
  index, among the plan's poses, of the pose the newest prune found.
- `goal_checker` judges whether the base reached the goal of the plan it follows, as
  Nav2's simple goal checker with `stateful` true judges it: once the position is reached,
  only the heading must still converge. Each `GlobalPlan` holds its own goal checker,
  which judges the position afresh, as Nav2's controller server resets its goal checker
  as it takes a new plan. A plan ahead longer than `path_length_tolerance_m`
  keeps the position unreached; Nav2's default of 1 m is the value to keep, so a base near
  a goal its plan still leads away from has not reached it, and the pruned plan ends at
  the goal whose heading the controller then turns the base to.
- `progress_checker` judges whether the base makes progress, as Nav2's simple progress
  checker judges it.
- `controller` is Nav2's regulated pure pursuit (`PurePursuit::compute`): the forward
  speed and turn rate that follow the pruned plan. `PurePursuit::set_speed_limit` is its
  `setSpeedLimit` with an absolute limit, which replaces `max_linear_vel_m_s` until none
  restores it; `Follow::set_speed_limit` hands a follow's controller the limit.
- `controller_server` runs a follow of a plan cycle by cycle (`Follow::step`), as Nav2's
  controller server runs one over the four above: the plan pruned, the goal judged, which
  ends the cycle when it is reached, the progress judged, and the command computed. With a
  failure tolerance of 0 the first cycle with no valid command fails the follow; above 0
  such a cycle has no command until none has been valid for longer than the tolerance. Each
  plan the follow takes holds its own goal checker, and the progress checker runs on across
  the plans.
- `stop` slows the commanded velocity so that, at each step of the projection the slowed
  velocity covers within a time, no point of a source's newest frame lies inside the
  padded footprint, as Nav2's collision monitor slows it in its approach mode, one point a
  contact, and the footprint's outline meets no lethal cell of the cost grid and no vertex
  lies off it, as Nav2's controller checks a pose (`footprintCostAtPose`); the first
  contact of either check times the slowing. The stop checks the scaled command again
  because its steps sample different poses. On contact it checks half the scaled speed
  and commands rest if that also reaches an obstacle. A missing or expired reading
  stops the base. The caller
  supplies the earlier of measurement and arrival to bound both ages (`Stop::reading_arrived`,
  `Stop::silent_sources`, `Stop::decide`), each reading the padded footprint and the
  sources of the `LiveObstacles` it is given. What it reads, `Occupied`, is what
  `LiveObstacles::occupied_seen_from` gives, the base and the map placed in the grid's
  frame by `GridPoses`: the points each source's newest frame saw, in the base's frame,
  and the cost grid with the base's pose on it. A decision before the stop's previous one
  comes from a clock that went back: every source then reads silent until its next
  reading. A reading that arrived after a decision's now counts from that decision, as
  control_core's limiter gives a setpoint after its tick's time that time, so it holds for
  at most the source timeout from the first decision that reads it, after a step back the
  stop finds and after one it does not; Nav2's monitor holds a stamp after now valid until
  the clock passes the stamp plus its source timeout.
- `behaviors` gives the command of one cycle of Nav2's Spin and DriveOnHeading, which
  BackUp drives backward (`SpinParams::rate`, `DriveOnHeadingParams::speed`): the turn
  rate of a turn in place and the speed of a drive along the heading, each slowed into
  its end, and none once the goal is reached.

Poses on the floor are `control_core::planar_pose::PlanarPose`s, a laser scan is
`camera_core::laser_scan::LaserScan`, and a body velocity is
`control_core::twist::PlanarTwist`.

## Quick start

```rust
use std::num::NonZeroU32;

use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use control_core::planar_pose::PlanarPose;
use control_core::footprint::Footprint;
use navigation_core::PaddedFootprint;
use navigation_core::grid::{CostGrid, FREE, GridGeometry};
use navigation_core::planner::{
    CostTravelMultiplier, PlannerParams, SearchParams, SmootherParams, plan,
};

let geometry = GridGeometry::new(200, 200, PositiveFinite::parse(0.05)?, [-5.0, -5.0])?;
let grid = CostGrid::filled(geometry, FREE);
let outline = Footprint::parse(&[[-0.22, -0.2], [0.22, -0.2], [0.22, 0.2], [-0.22, 0.2]])?;
let footprint = PaddedFootprint::new(&outline, NonNegativeFinite::parse(0.01)?)?;
let params = PlannerParams {
    search: SearchParams {
        cost_travel_multiplier: CostTravelMultiplier::parse(2.0)?,
        allow_unknown: true,
        max_iterations: NonZeroU32::new(1_000_000).unwrap(),
        terminal_checking_interval: NonZeroU32::new(5000).unwrap(),
    },
    use_final_approach_orientation: false,
    smoother: Some(SmootherParams {
        tolerance_m: NonNegativeFinite::parse(1e-10)?,
        max_iterations: NonZeroU32::new(1000).unwrap(),
        w_data: NonNegativeFinite::parse(0.2)?,
        w_smooth: NonNegativeFinite::parse(0.3)?,
        refinements: 2,
    }),
};
let start = PlanarPose::new(0.0, 0.0, 0.0)?;
let goal = PlanarPose::new(3.0, 1.5, 1.0)?;
let path = plan(&grid, &footprint, start, goal, &params, &|| false)?;
```

## The planner

`search` is Smac 2D's A* (`AStarAlgorithm<Node2D>::createPath`): 8-connected, a step costs
its length in cells, 1 or the square root of 2, times one plus `cost_travel_multiplier`
times the cost of the cell it enters over 252, and the heuristic is the straight-line
distance in cells from a cell's corner to the goal. A cell at or above `INSCRIBED` is an
obstacle for the base's center, and an unknown cell is passable only when `allow_unknown`
is true. The costs, the cell coordinates and `cost_travel_multiplier` are single precision
as Smac holds them, a multiplier beyond single precision's range refused, and the open set
gives the order of libstdc++'s `std::priority_queue`, which holds Smac's open set, so the
search expands Smac's cells in Smac's order and entries of equal cost come out as Smac's
do (`libstdcxx_heap`). The goal tolerance is 0, Smac's `tolerance` at 0: the search plans
to the goal's cell itself.

`plan` is `SmacPlanner2D::createPlan`: the cells' corners as poses in the grid's frame,
smoothed by Smac's smoother, the last pose on the goal, and the last heading the goal's,
or the last step's when `use_final_approach_orientation` is true. The smoother moves each
pose but the ends towards its unsmoothed place by `w_data` and towards its neighbors by
`w_smooth`, pass after pass, until the poses move less than `tolerance_m` in a pass; a
pass that puts a pose where the cost under the footprint's outline is above
`MAX_NON_OBSTACLE` and known, a lethal cell under the outline always among them, is undone
and ends the smoothing, and the iteration bound `max_iterations` ends it after one pass
fewer. A converged smoothing runs again from its result `refinements` times. A path of 11
poses or fewer is left as the search gives it.

When the caller requests a final heading, `plan_through` checks the turn at the goal.
It estimates the arrival direction over one padded footprint radius. If the turn
is blocked and the grid covers the turning circle, the planner checks approaches
behind the goal, starting on its heading line and working outward by half cells up
to one radius on either side. It samples each straight segment and turn at intervals
of at most half a cell of travel at the outer corner. A replacement keeps the goal
and all earlier legs, clears the padded outline and stays within the highest center
cost on the part it replaces. The search checks at most `max_iterations` candidate
samples. If it finds no such approach, the controller still checks the original path.

Before its search, the planner tests the start, then the goal, by the cost of its cell, as
Smac 2D's collision checker tests a cell for a base taken as its inscribed circle: a cell
at or above `INSCRIBED` is in collision, and an unknown cell is not while `allow_unknown`
is true. It fails with `StartOccupied` or `GoalOccupied` for a cell in collision, and with
`NoPath` when the search ends without reaching the goal's cell, its iteration bound
included. A start or a goal off the grid fails `StartOffGrid` or `GoalOffGrid`. These
failures follow base_navigation:v1's rule and depart from Smac 2D three ways: Smac 2D
never tests the start, and plans from one in collision; it returns the goal for a start
and a goal in one cell before any test, where both tests run here first; and it fails
`StartOccupied` for any search that ends after one iteration, where a free start walled in
fails `NoPath` here. The planner reads no clock: it runs as Smac 2D runs with a
`max_planning_time` no search reaches.

`plan_through` is `PlannerServer::computePlanThroughPoses` with `allow_partial_planning`
false: the path through `Goals`, the poses a plan passes through in their order, at least
one. Its first leg is `plan` from the start, and each later leg is `plan` from the last
pose of the path so far. The path holds the pose where two legs meet once, and a leg whose
start and goal share a cell adds its one pose. A leg that gives no path ends the plan with
a `LegError`: the place of its goal among the goals, and its `PlanError`.

`Goals::remove_passed` is `RemovePassedGoals::tick`: while more than one goal is left and
the first lies within a radius of the base, the first leaves, a goal at the radius among
them.

## The layers

`LiveObstacles` holds an `occupancy_map` voxel map in a frame fixed to the floor, its z up
from the floor, the `ObstacleHeights` that judge its voxels, the padded footprint, and the
count of the sources that give its frames. Each insert names its frame's source and places
the sensor by the base's pose on the floor at the frame's time and the sensor's pose on
the base. `insert_depth_frame` takes a `DepthImage` at the frame's time,
and `insert_laser_scan` a laser scan's hits, the base's poses at the scan's first and last
rays given as a `camera_core::laser_scan::Sweep`, each hit placed where the sensor stood
at its ray's time and traced from the sensor's origin at the first ray, as Nav2's
observation buffer traces a scan from the origin at its stamp. Nav2's obstacle layer
places every hit of a scan where the sensor stood at the scan's stamp; here a sensor that
moves while it sweeps places each hit where it measured it. Two more departures follow
from `occupancy_map`'s insert: every frame goes into the voxel map, where Nav2 skips an
observation whose sensor origin lies off its grid, and a point farther from the sensor
than the sensor's range in 3-D reads no return at the range, which clears its ray to the
range and marks nothing, where Nav2 marks each point within `obstacle_max_range` in the
plane, however far it lies in 3-D. A return farther from its sensor's origin than the
obstacle range, `obstacle_max_range_m`, by their distance in the plane, marks nothing, as
Nav2's obstacle layer marks no point farther than `obstacle_max_range` from the
observation's origin in the plane: its ray clears as a return's ray does, its voxel takes
nothing from it, and it takes no part in the votes of a drop. One range holds for every
source, given to `LiveObstacles::new`, and a source's newest points hold such a return as
any other, as Nav2's collision monitor keeps a point of its source at any distance past
its `min_range`. A depth sample of 0 and a ray that carries a mark of lidar_2d:v1 make no
point: a ray that met nothing frees and marks nothing, as Nav2's obstacle layer leaves it
with `inf_is_valid` false. After each frame, every voxel of the map's columns under the
padded footprint, at the base's pose at the frame's time, takes one miss's log-odds, as
the obstacle layer writes `FREE_SPACE` under its footprint, the columns found as Nav2's
`convexFillCells` finds the cells under a polygon, and none of them is a drop: the base
stands on floor there. A voxel the base stood on reads free, and the next frame that sees
an obstacle there marks it again, as the obstacle layer marks a cleared cell.
During a retry the navigator keeps the grid. A new ray can clear an obstacle it
passes through. An obstacle outside the new field of view remains marked.
`clear` empties the map and forgets the retained cells and visibility history.
It keeps each source's newest points, which the stop reads beside the grid, until
the source's next frame replaces them, as Nav2's collision monitor reads its sources'
newest points from their topics, which a clear of the cost map leaves as they are.

`DepthImage::read` keeps the bottom five rows of a depth image aligned with the cloud.
A camera faces forward when its optical axis points more forward than sideways.
Three adjacent columns with at least three low obstacle returns each within one voxel of
the camera's minimum depth mark the closest of those returns in each column. The returns
must be below the camera, inside the obstacle height band and outside the base.
When a strip reaches either side of the image, the grid reserves the cell one voxel
farther along the camera's horizontal axis, outside the base. The obstacle can
extend beyond that margin.
`LiveObstacles::obscured` reports a gap when at least three rows in each of a run of
columns lose sight of the floor or a low obstacle. The last observed lateral positions
must span at least one voxel. A column whose near obstacle remains in the grid
can lose sight of that obstacle while the rest of the image still supplies points.
An entirely blank image gets no such exception. A cloud
without pixel coordinates supplies no visibility evidence.

A return inside the base's unpadded outline is the robot's own body, judged in the base's
frame at the return's own time, where the sensor's pose on the base places it: its ray
clears free space up to it, and it marks nothing, so the body enters neither the map nor a
source's newest frame, however the base moves while a lidar sweeps. Nav2's obstacle layer
marks the body's returns as any other and frees them by its clearing under the padded
footprint at one pose, which leaves a body return lethal where the footprint's raster
leaves its cell out; and with each hit placed at its ray's time, a body hit that a lidar
measured late in the sweep of a moving base lies past the footprint at the sweep's first
ray, where the clearing runs.

The sensor marks a drop when rays pass through the floor plane and reach below
`max_step_down_m`. Each frame counts the rays through each column. At least three deep
rays must cross the column, outnumbering both the rays that fall short and the returns
in that column at or above the step limit combined. The range of a ray with no return
can establish a crossing.

A deep return through a confirmed crossing also votes for the wall or bottom where
it lands. At least three hits must outnumber short rays and returns near or above the
floor combined. Near the floor includes up to half a voxel below it.

A wall can hide the bottom of a drop. A crossing with no surface can also mark a
drop when at least three upper wall rays outnumber the short rays. Each must hit a
column with at least three returns near or above floor height. A lower surface
between half a voxel down and the step limit in another column within two cells of
the hit along each axis toward the crossing rules out that vote. A shallow trench
whose bottom is hidden can give the same readings.

The same frame can trace the upper wall from a confirmed drop through columns that
share an edge. Each column needs at least three rays crossing the floor and ending
more than half a voxel below it but no deeper than the step limit. These rays must
outnumber short rays, and the column must contain no return at or above the step
limit. A neighboring column with three deep hits but no majority marks the boundary
without extending it.

Correlated depth errors can produce false drops. A confirmed drop stays occupied through
automatic retries until the footprint clears the cell, the cell leaves the grid, the
operator clears the grid or the odometry restarts.

`project` gives the `ObstacleLayer` over a grid's geometry, the voxel map placed in the
grid's frame at a `PlanarPose`, and departs there from Nav2's obstacle layer, which marks
the cell of each point of an observation in its global frame. A voxel stands for every
point inside it, so a column of the voxel map marks every cell of the grid whose square
overlaps the column's square: on a grid of the map's own lattice, the column's own cell,
the cell of each point the column holds; on a grid turned against the map or finer than
it, every cell a point of its square stands in, up to four cells and more, where Nav2's
obstacle layer marks the cells of the points it saw alone. A cell is `LETHAL` where its
square overlaps the square of a column that holds an occupied voxel whose center lies from
`min_obstacle_height_m` to `max_obstacle_height_m`, both included, as Nav2's observation
buffer keeps a point, or of a drop's column; `FREE` where it overlaps the square of any
other column the map knows a voxel of; `UNKNOWN` otherwise. Two squares overlap when they
share more than a line or a point, which the separating axes of convex polygons decide
exactly, and each column's square stands a sliver in from the column's sides, so on a grid
of the map's own lattice a column marks its own cell alone. A placement that puts a corner
of a column's square at a point that is not finite fails with `PlacementNotFinite`; a
column whose square's extent on the grid's lattice is not finite marks no cell, the cells
of the grid that its square overlaps among them, as the overlap is decided on that extent.
`ObstacleHeights::parse` takes the heights with the side of the voxels,
`ObstacleHeightsParams`, and refuses a height of the band that is not a whole number of
voxels, at least one, naming the nearest whole values, so a voxel's center judges as its
points do, but for a point exactly at `max_obstacle_height_m`, which lies in the voxel
above the band and marks nothing where Nav2 keeps it, and the floor's own voxels, either
side of the floor, are no obstacle; `max_step_down_m` takes any height above the floor.
`LiveObstacles::new` makes its voxel map in a frame and over bounds, of the voxels the
heights judge and of no more columns on an axis than a cost grid's axis holds
(`MAX_AXIS_CELLS`), with the obstacle range, a `PositiveFinite` distance in the plane, and
`recentered` takes bounds of no more. `columns` is the grid of the voxel map's columns,
one cell a column: the grid a navigator plans on in the voxel map's frame. `recentered`
moves the map and the drops over other bounds, keeping what it knows of the columns both
hold, for a grid that moves with the base, and keeps each source's newest points as they
are.

For each source, `LiveObstacles` keeps the points its newest frame saw, in the map's frame
on the floor's plane, as the frame saw them before the clearing under the footprint: each
return of the frame but the robot's own body whose height lies in the band, both ends
included, as Nav2's collision monitor keeps a point of its point cloud source; and the
center of each column the frame's rays show a drop in, but for one whose center lies
inside the unpadded outline at the frame's base pose, floor the base stands on, which the
monitor has no counterpart of. A source's newest points hold whatever bounds the map
takes. `occupied_seen_from` gives what the stop reads: those points in the base's frame,
and a cost grid with the base's pose on it. Nav2's collision monitor reads each source's
newest points, which the obstacle layer's clearing under the footprint leaves as they are,
so an obstacle the padded footprint stands on, outside the unpadded outline, is a point the
stop reads, as it is one the monitor reads. A return inside the unpadded outline gives the
stop no point, where the monitor reads it: a real obstacle there does not hold the base,
where the monitor stops the base for it. A body whose surface lies on the outline scatters
returns across its edge, and those outside it hold the base, as they hold the monitor.

`PaddedFootprint::collides_at` checks one pose of base_navigation:v1's sweep, under which
a turn and a straight drive fail when the padded footprint placed at a step of the
controller meets an occupied cell: a lethal cell under the padded footprint's outline
collides, as does a vertex off the grid, which Nav2's `footprintCost` reads as lethal, and
a cell never seen counts as free, as base_navigation:v1 counts it, where Nav2's spin
collides on an unknown cell too. The cost under the outline reads lethal at the first edge
that holds a lethal cell, whatever the edges before it hold: Nav2's `footprintCost` ends
early only once its highest cost so far is lethal, so an unknown cell on an earlier edge
makes a later lethal cell read as unknown there. The smoother and the controller's arc
check read the same cost. The check reads the cells under the outline's edges alone, a
raster one cell thick, so a sweep checked at poses a step apart is sure to find every
lethal cell its footprint passes over only if no point of the outline moves farther than
the grid's cell from one checked pose to the next. A sweep that keeps that bound can still
pass a lethal cell: the raster moves by whole cells as its edges cross the lattice, so at
a step of under a cell, on a straight drive as on a turn, it can step over a lethal cell
of one cell. A step that moves the base's center a length along an arc of curvature kappa
moves a point of the outline about kappa times its distance from the arc's center times
that length, 1 + kappa |y| for a point beside the center at lateral offset y on the outer
side. Nav2 checks a sweep at poses alike: its arc check, and the controller's, which ports
it, step the center a cell along a drive whatever its curvature, and its spin and its
drive on a heading check the poses a cycle of their frequency apart.

`SavedGrid::from_image` reads a saved map's 8-bit gray image at the `MapThresholds` of its
YAML file, as nav2_map_server's `loadMapFromFile` reads a trinary map: each pixel's
occupancy `1 - p / 255`, occupied at or above `occupied_thresh`, free at or below
`free_thresh`, unknown between, each in single precision, the image's top row the grid's
last; and each cell's cost as Nav2's static layer takes a trinary map with unknown cells
tracked: `LETHAL`, `FREE` or `UNKNOWN`. A map as map_saver writes it in trinary mode,
pixels 0, 254 and 205 with thresholds 0.65 and 0.196, reads back lethal, free and unknown.

`SavedGrid::from_cells` reads an occupancy grid's cells of a trinary map, as room_map:v1's
map_grids carries them, row by row from the first cell at the resolution given: 0 `FREE`,
100 `LETHAL` and 255, the grid's -1 read unsigned, `UNKNOWN`, as Nav2's static layer takes
them with unknown cells tracked; another value is refused, naming its cell, and so is a
count of cells other than the columns times the rows. `MapExtent::parse` takes room_map's
extent, `[x_min, x_max, y_min, y_max]`, each edge finite and the least of each axis at or
below its greatest, and `contains` holds a point on its closed rectangle, the edges among
it.

`Inflation::inflate` inflates a grid as Nav2's inflation layer does, over the whole grid:
the distance from each cell to the nearest lethal cell by the single precision
Felzenszwalb-Huttenlocher transform, and the cost of each cell within
`inflation_radius_m` read from a table of 100 entries a cell. A cell's cost is `LETHAL`
on an obstacle, `INSCRIBED` within the footprint's inscribed radius of one, and beyond it
`252 * exp(-cost_scaling_factor * (d - inscribed radius))` at a distance `d` in meters,
truncated. A cell keeps the higher of its cost and the inflated one, and an unknown cell
takes the inflated one only at `INSCRIBED` or above; only lethal cells are obstacles.
`Inflation::parse` makes the inflation of a padded footprint from its `InflationParams`
and refuses an `inflation_radius_m` below the footprint's inscribed radius, 0 among them,
naming the least radius to give: a cell within the inscribed radius of an obstacle and
beyond the inflation radius keeps a cost below `INSCRIBED`, which the planner reads as
clear for the base's center. Nav2 warns on that radius and inflates; the comparison is
Nav2's, so a radius equal to the inscribed radius inflates.

`compose` builds a cost grid as Nav2's layered cost map does with unknown space tracked:
the saved grid's costs when a map is loaded, else every cell unknown, then the obstacle
layer's, where a layer's unknown cell changes nothing, any other cost replaces an unknown
cell and else the higher cost wins, then the inflation, when the grid takes one.

## Agreement with Nav2

Each parity test reads the scenarios of its kind of the
[ROS reference harness](../ros_reference) and the committed outputs of Nav2 1.5.2's
amd64 build, so it runs with no ROS on the machine.

- `tests/ros_reference_smac_2d.rs`: on the same cost grid, footprint, start, goal and
  parameters, a goal tolerance of 0, the A* path is Smac 2D's with its smoother off, cell
  for cell, its poses Smac's bit for bit, and the smoothed path at the same iteration
  bound lies within 1e-9 m of Smac's. It runs on amd64.
- `tests/ros_reference_path_through_poses.rs`: on the same cost grid, footprint, start,
  goals and parameters, the path of `plan_through` is the one the planner server's loop
  joins of Smac 2D's legs, pose for pose, its positions Smac's bit for bit with the
  smoother off and within 1e-9 m smoothed; a plan that a leg ends, ends at the same leg
  with Smac's failure; and goals of no pose are refused where the server refuses them. It
  runs on amd64.
- `tests/ros_reference_passed_poses.rs`: for the same goals, radius and base poses,
  `Goals::remove_passed` leaves after each tick the goals that Nav2's RemovePassedGoals
  node leaves, the last of the scenario's.
- `tests/ros_reference_goal_nearby.rs`: for the same paths, threshold, search distance and
  base poses, a new `GoalNearby` on each new path, each tick finds the goal near where
  Nav2's IsGoalNearby node does, at the pose it found, and `truncate_local`,
  `closest_point_index` and `checked_poses` start where TruncatePathLocal's path and
  ValidatePath's check start.
- `tests/ros_reference_path_progress.rs`: for the same paths, window and base poses, one
  navigation from its start, `PathProgress` gives at each tick the segment and the
  distance of Nav2's navigators' feedback, bit for bit, and none with no path. It runs on
  amd64.
- `tests/ros_reference_inflation.rs`: for the same costs, footprint, padding and
  parameters, the padded footprint and its inscribed radius are Nav2's, and the inflated
  grid of a radius at least that inscribed radius is that of Nav2's inflation layer, bit
  for bit; a radius below it is refused, in exactly the scenarios where Nav2 warns and
  inflates. It runs on amd64.
- `tests/ros_reference_obstacle_projection.rs`: for one depth frame's points, the lethal
  cells are those of Nav2's obstacle layer with its rays' clearing off and its footprint
  clearing on, the padded footprint at the same base pose, with voxels of the grid's
  cells, the band's ends on voxel boundaries, each of Nav2's points 0.1 mm or more from a
  cell's edge and the band's ends, and each point in the band inside the unpadded outline,
  or 0.1 mm or less past it, at its frame's base pose, the robot's own body, which marks
  nothing here, in a cell Nav2 holds not lethal.
- `tests/ros_reference_global_costmap.rs`: for the same saved map, points, footprint,
  padding, base pose and parameters, the saved map read from its image and from the
  occupancy grid's values that map_io gives, and the voxel map in the cost map's own frame,
  the cost grid is that of a Nav2 global cost map of a static, an obstacle and an inflation
  layer, bit for bit, the cells under the footprint
  cleared over the saved map's unknown cells and its walls kept. The obstacle layer under
  test frees a cell over a voxel its rays cleared, where Nav2's, with its rays' clearing
  off, leaves it unknown; the scenario keeps the saved map's unknown cells out of the
  camera's view, and the test checks that it does. It runs on amd64.
- `tests/ros_reference_pure_pursuit.rs`: for the same plan, pose, speed and cost grid,
  the plan in the cost grid's own frame and pruned by the controller server's path
  handler from the pose it found (`GlobalPlan::closest_index`), the command equals
  Nav2's regulated pure pursuit's within 1e-9, under each speed limit `set_speed_limit`
  takes before a step as RPP's `setSpeedLimit` does, and the goal and progress checkers
  decide as Nav2's.
- `tests/ros_reference_controller_server.rs`: for the same plan, poses, speeds, times, cost
  grid and failure tolerance, each cycle of `Follow::step` gives the command of Nav2's
  controller server within 1e-9, no command where the server sends zero velocity within
  its failure tolerance, the path handler's pose found at each cycle
  (`Follow::closest_index`), and at the step where the server ends the follow, the same
  ending: the goal reached, no progress, no valid command, or patience exceeded. On route
  (a), out 1.5 m and back, both take the way back 0.3 m out.
- `tests/ros_reference_vector_object_mask.rs`: for the same polygons, values and default
  value on the map Nav2's vector object server grows to them, `Mask::put_fill`
  draws the server's map, cell for cell, on coordinates that are whole numbers of 2^-6 m,
  where the server's single precision arithmetic is exact. It runs on amd64.
- `tests/ros_reference_keepout_filter.rs`: for the same costs, mask, placement of the
  grid's frame in the mask's, base and parameters, `KeepoutFilter` finds the base
  on a lethal mask cell where Nav2's keepout filter does and filters the grid to Nav2's
  costs, cell for cell. It runs on amd64.
- `tests/ros_reference_speed_filter.rs`: for the same mask, absolute limit, parameters,
  paths, base poses and measured speeds, `SpeedFilter` gives after each update the limit
  of Nav2's speed filter, bit for bit. It runs on amd64.
- `tests/ros_reference_collision_monitor.rs`: for the same points, read as a source's
  newest points on a free grid that holds every pose of the projection, padded footprint,
  velocity and clock, the source's readings stamped at their arrival, the stop slows and
  stops where Nav2's collision monitor in approach mode does, a stale source included; and
  on each step down within reach where the monitor, reading the depth points, lets the base
  go on, the stop on what `LiveObstacles` gives of the same points drives the base to rest
  before any of its points lies inside its footprint or its outline meets a lethal cell.

## Tests

`cargo test` runs the parity tests above and the properties and cases of each module on
drawn grids, maps, scenes and plans (`tests/planner.rs`, `tests/goals.rs`,
`tests/inflation.rs`, `tests/obstacles.rs`, `tests/controller.rs`, `tests/controller_server.rs`,
`tests/goal_checker.rs`, `tests/progress_checker.rs`, `tests/stop.rs`, `tests/behaviors.rs`,
`tests/path_geometry.rs`, `tests/kept_path.rs`, `tests/path_progress.rs`, `tests/mask.rs`,
`tests/keepout_filter.rs`, `tests/speed_filter.rs`).
