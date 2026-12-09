//! What a mobile base needs to plan a path around what it sees and to drive
//! it, ported from Nav2 1.5.2, with no ROS and no base:
//!
//! - [`grid`]: the cost grid, Nav2's `Costmap2D`, with Nav2's cost values.
//! - [`PaddedFootprint`]: a base's outline (`control_core::footprint::Footprint`)
//!   padded as Nav2 pads it, the footprint the cost grid, the planner, the
//!   controller, the stop and the collision checks take, with its inscribed
//!   and circumscribed radii.
//! - [`obstacles`]: what the sensors see, depth frames and laser scans kept in
//!   an occupancy map whose columns under the padded footprint are cleared
//!   after each frame, projected to a grid, each column marking every cell its
//!   square overlaps where Nav2's obstacle layer marks the cell of each point,
//!   a drop below the floor marked too, and the points each source's
//!   newest frame saw, which the stop reads.
//! - [`saved_grid`]: a saved occupancy grid as Nav2's static layer takes a
//!   trinary map, from its image or from an occupancy grid's cells, and a
//!   map's extent as room_map:v1 gives it.
//! - [`inflation`]: a grid inflated around its lethal cells, as Nav2's
//!   inflation layer inflates one.
//! - [`costmap`]: an obstacle layer, over a saved grid when one is loaded,
//!   composed and inflated as Nav2's layered cost map composes its layers.
//! - [`zones`]: a map's keepout and speed zones, each a polygon in the map's
//!   frame.
//! - [`mask`]: masks over a grid's cells with polygons drawn on them, as
//!   Nav2's vector object server draws its shapes, and the keepout and speed
//!   masks of a map's zones.
//! - [`filters`]: Nav2's keepout filter, which raises a cost grid's cells to
//!   its mask's cost, and its speed filter, which gives the speed limit under
//!   the base or the least one along the path ahead of it.
//! - [`goals`]: the poses a plan passes through, in their order, and the
//!   poses a base has passed dropped from them as Nav2's RemovePassedGoals
//!   drops them.
//! - [`path_geometry`]: a path's geometry as nav2_util measures it: the pose
//!   that minimizes a value, the stretch within a distance along a path, a
//!   path's length from a pose, and a point's distance to a segment.
//! - [`kept_path`]: whether a navigation keeps the path it has, as the
//!   branch of Nav2's default trees decides it: IsGoalNearby on the path left
//!   from the pose nearest the base, searched forward within a distance, then
//!   ValidatePath on the poses from the pose nearest the base over the whole
//!   path, as TruncatePathLocal cuts it.
//! - [`path_progress`]: the distance left along a navigation's path, as
//!   Nav2's navigators give it in their feedback.
//! - [`planner`]: Smac 2D's A* on a cost grid to the goal's cell
//!   ([`planner::search`]) and its path, smoothed by Smac's smoother
//!   ([`planner::plan`]), with the failures [`planner::PlanError`] names, and
//!   the path through goals, its legs joined as Nav2's planner server joins
//!   them ([`planner::plan_through`]).
//! - [`path_handler`]: a planner's path pruned to the poses ahead of the
//!   base, the nearest pose found in the plan's frame and the poses ahead and
//!   the goal placed in the cost grid's, as Nav2's controller server hands it
//!   to its controller, and the index of the pose found.
//! - [`goal_checker`]: whether the base reached the goal of the plan it
//!   follows, as Nav2's stateful goal checker judges it, each plan with its
//!   own checker.
//! - [`progress_checker`]: whether the base makes progress, as Nav2's
//!   progress checker judges it.
//! - [`controller`]: Nav2's regulated pure pursuit: the forward speed and
//!   turn rate that follow the pruned plan, slowed by its curvature, near
//!   obstacles and on the approach to the goal, a turn in place towards a
//!   heading far off the base's, and the footprint checked along the arc
//!   ahead.
//! - [`controller_server`]: a follow of a plan, cycle by cycle, as Nav2's
//!   controller server runs one over these four: the plan pruned, the goal
//!   judged, the progress judged and the command computed, with the server's
//!   failure tolerance for the cycles that have no valid command.
//! - [`stop`]: the commanded velocity slowed so that, at each step of the
//!   projection the slowed velocity covers within a time, no point of a
//!   source's newest frame lies inside the padded footprint, as Nav2's
//!   collision monitor slows it in its approach mode, and the footprint's
//!   outline meets no lethal cell of the cost grid and stays on it, as Nav2's
//!   controller checks a pose; and a stop while a source's readings stop
//!   arriving.
//! - [`behaviors`]: the command of a cycle of Nav2's Spin and DriveOnHeading:
//!   a turn in place and a drive ahead or back along the heading, each slowed
//!   into its end.
//!
//! Poses on the floor are `control_core::planar_pose::PlanarPose`s, and a body velocity
//! is a `control_core::twist::PlanarTwist`.
//!
//! Each module names the Nav2 file and function it ports, and keeps its
//! types and order of operations where the parity tests of the ROS reference
//! harness compare bits.
#![forbid(unsafe_code)]

pub mod behaviors;
pub mod controller;
pub mod controller_server;
pub mod costmap;
pub mod filters;
mod footprint;
pub mod goal_checker;
pub mod goals;
pub mod grid;
pub mod inflation;
pub mod kept_path;
pub mod mask;
pub mod obstacles;
pub mod path_geometry;
pub mod path_handler;
pub mod path_progress;
pub mod planner;
mod pose;
pub mod progress_checker;
mod raster;
pub mod saved_grid;
pub mod stop;
pub mod zones;

pub use footprint::{PaddedFootprint, PaddingError};
