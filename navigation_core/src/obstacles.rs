//! What a mobile base's sensors see, kept in a voxel map and projected to a
//! cost grid as Nav2 1.5.2's obstacle layer marks the points of its sensors
//! (nav2_costmap_2d plugins/obstacle_layer.cpp, src/observation_buffer.cpp).
//!
//! [`LiveObstacles`] holds an occupancy map, the voxel map, in a frame fixed
//! to the floor, its z up from the floor, and inserts each sensor frame into
//! it, as occupancy_map inserts a scan, the sensor placed by the base's pose
//! on the floor at the frame's time and the sensor's pose on the base. A
//! depth frame's points all stand at the frame's time. A laser scan's hits
//! each stand where the sensor stood at their ray's time
//! ([`LaserScan::placed_hits`]), the base's poses at the scan's first and
//! last rays given as a [`Sweep`], carried into the sensor's frame at the
//! first ray, from whose origin the map traces every ray, as the observation
//! buffer traces a scan from the sensor's origin at its stamp
//! (`ObservationBuffer::bufferCloud`). A depth sample of 0 and a ray that
//! carries a mark of lidar_2d:v1 make no point: a ray that met nothing frees
//! and marks nothing, as the obstacle layer leaves it with `inf_is_valid`
//! false (`ObstacleLayer::laserScanCallback`).
//!
//! Three departures from the obstacle layer's marking
//! (`ObstacleLayer::updateBounds`, obstacle_layer.cpp:512-581) follow from
//! occupancy_map's insert and from placing each hit at its ray's time:
//!
//! - The obstacle layer projects a scan in the scan's own frame
//!   (obstacle_layer.cpp:398), so laser_geometry's two transforms are the
//!   identity and every hit stands where the sensor stood at the scan's
//!   stamp; here each hit stands where the sensor stood at its own ray's
//!   time, so a sensor that moves while it sweeps places each hit where it
//!   measured it.
//! - The obstacle layer skips an observation whose sensor origin lies off its
//!   grid (obstacle_layer.cpp:516-519); here every frame goes into the voxel
//!   map, whose bounds clip its rays.
//! - occupancy_map reads a point farther from the sensor than the sensor's
//!   range, by their distance in 3-D, as no return at the range
//!   (`Scan::readings`), which clears its ray to the range and marks nothing;
//!   the obstacle layer marks the cell of each point within
//!   `obstacle_max_range` of the sensor's origin in the plane, however far it
//!   lies in 3-D.
//!
//! A return farther from its sensor's origin than the obstacle range,
//! `obstacle_max_range_m`, by their distance in the plane, marks nothing, as
//! the obstacle layer marks no point farther than `obstacle_max_range` from the
//! observation's origin in the plane (obstacle_layer.cpp:549-553): its ray
//! clears as a return's ray does, its voxel takes nothing from it, and it takes
//! no part in the votes of a drop. One range holds for every source, given to
//! [`LiveObstacles::new`]. A source's newest points hold such a return as any
//! other, as the collision monitor keeps a point of its source within its
//! heights at any distance past its `min_range` (src/pointcloud.cpp:160-176).
//!
//! A return inside the base's unpadded outline is the robot's own body, judged
//! in the base's frame at the return's own time, where the sensor's pose on
//! the base places it (a depth frame's point, or a laser scan's hit in the
//! sensor's frame at its ray's time): its ray clears free space up to it, and
//! it marks nothing, so the body enters neither the map nor a source's newest
//! frame, however the base moves while a lidar sweeps. Here the live obstacles
//! depart from the obstacle layer, which marks the body's returns as any other
//! and frees them by its clearing under the padded footprint at one pose
//! (`ObstacleLayer::updateCosts`), which leaves a body return lethal where the
//! footprint's raster leaves its cell out; and with each hit placed at its
//! ray's time, a body hit that a lidar measured late in the sweep of a moving
//! base lies past the footprint at the sweep's first ray, where the clearing
//! runs.
//!
//! After each frame, the voxels of every column under the padded footprint,
//! placed at the base's pose at the frame's time (at a laser scan's first
//! ray), take one miss's log-odds, as the obstacle layer writes `FREE_SPACE`
//! under its footprint (`ObstacleLayer::updateCosts`,
//! `Costmap2D::setConvexPolygonCost`), the columns found as Nav2 finds the
//! cells under a footprint, and none of them is a drop: the base stands on
//! floor there. A voxel the base stood on reads free, and the next frame that
//! sees an obstacle there marks it again, as the obstacle layer marks a
//! cleared cell.
//!
//! The sensor marks a drop when rays pass through the floor plane and reach below
//! `max_step_down_m`. Each frame counts the rays through each column. At least
//! three deep rays must cross the column, outnumbering both the rays that fall
//! short and the returns in that column at or above the step limit combined. The
//! range of a ray with no return can establish a crossing.
//!
//! A measured return through a confirmed crossing votes for the wall or bottom
//! below the limit where it lands. At least three hits must outnumber short rays
//! and surface returns within half a voxel of floor height or higher. Lower
//! returns on the same wall do not count against the hits.
//!
//! A wall can hide the bottom. Three upper-wall rays can mark an empty
//! crossing if they outnumber short readings. Their hits must share a column
//! with at least three floor-level or higher returns, with no lower surface
//! within two columns toward the crossing. A shallow trench whose
//! bottom is out of sight can give the same readings.
//!
//! From a confirmed drop the frame can trace an upper wall through edge-adjacent
//! columns with no surface. Each needs at least three measured rays crossing the
//! floor by more than half a voxel without passing the step limit, outnumbering
//! short readings. An adjacent column with three lower hits but no majority
//! marks the boundary without extending it.
//!
//! Correlated depth errors can produce false drops. A confirmed drop stays occupied
//! through automatic retries until the footprint clears the cell, the cell leaves
//! the grid, the operator clears the grid or the odometry restarts.
//!
//! [`LiveObstacles::project`] gives the obstacle layer over a grid, the voxel
//! map placed in the grid's frame, and departs there from the obstacle layer,
//! which marks the cell of each point of an observation in its global frame
//! (obstacle_layer.cpp:525-581). A voxel stands for every point inside it, so
//! a column of the voxel map marks every cell of the grid whose square
//! overlaps the column's square. On a grid of the map's own lattice that cell
//! is the column's own, the cell of each point the column holds; on a grid
//! turned against the map or finer than it, a column marks every cell a point
//! of its square stands in, up to four cells and more, where the obstacle
//! layer marks the cells of the points it saw alone. A cell is lethal where its
//! square overlaps the square of a column that holds an occupied voxel whose
//! center lies between `min_obstacle_height_m` and `max_obstacle_height_m`,
//! both included, as the observation buffer keeps a point, or of a drop's
//! column; free where it overlaps the square of any other column the map knows
//! a voxel of; and unknown otherwise. Two squares overlap when they share more
//! than a line or a point, which the separating axes of convex polygons decide
//! exactly: the two axes of the grid and the two of the turned square. Each
//! column's square stands a sliver in from the column's sides, so on a grid of
//! the map's own lattice a column's square overlaps the column's cell alone.
//! A placement that puts a corner of a column's square at a point that is not
//! finite is refused ([`PlacementNotFinite`]); a column whose square's extent
//! on the grid's lattice, its corners' offsets from the grid's origin over the
//! resolution, is not finite marks no cell, the cells of the grid that its
//! square overlaps among them, as the overlap is decided on that extent.
//!
//! Each height of the band is a whole number of the map's voxels, at least
//! one, so a voxel's center judges as its points do but one: a point exactly
//! at `max_obstacle_height_m` lies in the voxel above the band and marks
//! nothing, where the obstacle layer keeps it (obstacle_layer.cpp:535). The
//! floor's own voxels, either side of the floor, are no obstacle.
//! [`ObstacleHeights::parse`] takes the voxel's side with the heights
//! ([`ObstacleHeightsParams`]), and [`LiveObstacles::new`] makes its voxel map
//! of that side.
//! [`LiveObstacles::recentered`] moves the map and the drops over other
//! bounds, keeping what it knows of the columns both hold, for a grid that
//! moves with the base.
//!
//! Each frame comes from a source, sources 0 to one fewer than the count
//! [`LiveObstacles::new`] takes, the indexes the stop
//! ([`Stop`](crate::stop::Stop)) names them by, reading the count from the
//! live obstacles it decides with. For each source the live obstacles keep
//! the points its newest frame saw, in the map's frame on the floor's plane,
//! as the frame saw them before the clearing under the footprint: each return
//! of the frame but the robot's own body whose height lies in the band, both
//! ends included, as Nav2's collision monitor keeps a point of its point
//! cloud source (`PointCloud::getSourceData`, nav2_collision_monitor
//! src/pointcloud.cpp:174); and the center of each column the frame's rays
//! show a drop in, but for one whose center lies inside the unpadded outline
//! at the frame's base pose, floor the base stands on, which the monitor has
//! no counterpart of. A source's newest points hold whatever bounds the map
//! takes, as the monitor reads its sources' points whatever its cost map
//! holds. [`LiveObstacles::occupied_seen_from`] gives what the stop reads:
//! those points, and a cost grid. The monitor reads each source's newest
//! points (`CollisionMonitor::process`, collision_monitor_node.cpp:454;
//! `PointCloud::getSourceData`, src/pointcloud.cpp:107-117), and the obstacle
//! layer's clearing under the footprint sets the cost map's cells alone
//! (obstacle_layer.cpp:620-621), so an obstacle the padded footprint stands
//! on, outside the unpadded outline, is a point the stop reads, as it is one
//! the monitor reads. A return inside the unpadded outline is a point the
//! monitor reads and the stop does not, a real obstacle there among them, as
//! the stop's module gives it. [`LiveObstacles::clear`] empties the map and
//! forgets the drops, as base_navigation:v1's clear_grid empties the grid, and
//! keeps each source's newest points until the source's next frame replaces
//! them, as the monitor reads its sources' newest points from their topics,
//! which a clear of the cost map leaves as they are.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::ops::Range;

use camera_core::laser_scan::{LaserScan, Sweep};
use control_core::planar_pose::{PlanarPlacement, PlanarPose};
use control_core::positive_finite::PositiveFinite;
use frame_tree::FrameName;
use frame_tree::Transform;
use occupancy_map::{Bounds, KnownColumn, MapError, Reading, Scan, VoxelMap};
use rustc_hash::FxHashMap;

mod depth_edge;
use crate::footprint::PaddedFootprint;
use crate::grid::{Cell, CostGrid, FREE, GridError, GridGeometry, LETHAL, MAX_AXIS_CELLS, UNKNOWN};
use crate::raster::polygon_cells;
use crate::stop::{Occupied, UnknownSource};
use depth_edge::DepthEdge;
pub use depth_edge::DepthImage;

/// How far a height may lie from a whole number of voxels, in voxels: the
/// rounding of a height of meters over the voxel's side.
const WHOLE_VOXEL_TOLERANCE: f64 = 1e-9;

/// How far in from its column's sides the square of a column sets its
/// corners, as a share of the voxel's side: single precision's epsilon times
/// the most cells a grid's axis holds. A saved grid holds its resolution in
/// single precision, as an `OccupancyGrid` does, so its cells and the voxels
/// of the same side part by at most half that epsilon a cell, and its lattice
/// lies within half this share of the voxel lattice over any axis a grid
/// holds: the square of each column overlaps the column's own cell alone there,
/// as on a grid of the map's own lattice.
const COLUMN_SQUARE_INSET: f64 = f32::EPSILON as f64 * MAX_AXIS_CELLS as f64;

/// The fewest rays of one frame that read past the step's plane through a
/// column for the column to be a drop: three, so one or two wrong far readings
/// through a column that no other ray reads mark none, measured as the module
/// doc gives.
const MIN_RAYS_PAST_THE_STEP: u32 = 3;

/// Allow one unsampled cell between the wall and a visible landing.
const LANDING_REACH: u32 = 2;

/// The heights of a navigator's launch, in meters above the floor, and the
/// side of the voxels they judge, by a launch's names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstacleHeightsParams {
    /// The lowest height of an obstacle.
    pub min_obstacle_height_m: f64,
    /// The highest height of an obstacle.
    pub max_obstacle_height_m: f64,
    /// The deepest step down the base drives down, below the floor.
    pub max_step_down_m: f64,
    /// The side of the voxel map's voxels.
    pub voxel_m: PositiveFinite,
}

/// The heights, in meters above the floor, that judge the voxels of a side
/// `voxel_m` and the rays of a frame: an obstacle in an occupied voxel from
/// `min_obstacle_height_m` to `max_obstacle_height_m`, both included, each a
/// whole number of voxels, at least one, and a drop where rays read past the
/// plane `max_step_down_m` below the floor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstacleHeights {
    min_obstacle_height_m: f64,
    max_obstacle_height_m: f64,
    max_step_down_m: f64,
    voxel_m: PositiveFinite,
}

/// Why three heights judge no voxel.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum ObstacleHeightsError {
    #[error(
        "min_obstacle_height_m {min_obstacle_height_m}, max_obstacle_height_m \
         {max_obstacle_height_m} and max_step_down_m {max_step_down_m} are not all numbers: \
         give finite heights in meters"
    )]
    NotFinite {
        min_obstacle_height_m: f64,
        max_obstacle_height_m: f64,
        max_step_down_m: f64,
    },
    #[error(
        "min_obstacle_height_m {0} m is not above the floor: give the height up to which a \
         voxel counts as floor, above 0"
    )]
    FloorBand(f64),
    #[error(
        "max_obstacle_height_m {max_obstacle_height_m} m is not above min_obstacle_height_m \
         {min_obstacle_height_m} m: give the higher height as the maximum"
    )]
    Inverted {
        min_obstacle_height_m: f64,
        max_obstacle_height_m: f64,
    },
    #[error(
        "max_step_down_m {0} m is no step: give the deepest step the base drives down, above 0"
    )]
    StepDown(f64),
    #[error(
        "{name} {height_m} m lies within the floor's own voxels, {voxel_m} m either side of \
         the floor: give at least {voxel_m} m"
    )]
    WithinTheFloorVoxels {
        name: &'static str,
        height_m: f64,
        voxel_m: f64,
    },
    #[error(
        "{name} {height_m} m is not a whole number of the map's {voxel_m} m voxels, which judge \
         a height by their centers: give {lower_m} m or {upper_m} m"
    )]
    NotWholeVoxels {
        name: &'static str,
        height_m: f64,
        voxel_m: f64,
        lower_m: f64,
        upper_m: f64,
    },
}

impl ObstacleHeights {
    /// The heights of `params`, finite, a band above the floor of whole
    /// voxels, at least one, and a step down below it.
    pub fn parse(params: ObstacleHeightsParams) -> Result<Self, ObstacleHeightsError> {
        let ObstacleHeightsParams {
            min_obstacle_height_m,
            max_obstacle_height_m,
            max_step_down_m,
            voxel_m,
        } = params;
        let heights = [
            min_obstacle_height_m,
            max_obstacle_height_m,
            max_step_down_m,
        ];
        if !heights.iter().all(|h| h.is_finite()) {
            return Err(ObstacleHeightsError::NotFinite {
                min_obstacle_height_m,
                max_obstacle_height_m,
                max_step_down_m,
            });
        }
        if min_obstacle_height_m <= 0.0 {
            return Err(ObstacleHeightsError::FloorBand(min_obstacle_height_m));
        }
        if max_obstacle_height_m <= min_obstacle_height_m {
            return Err(ObstacleHeightsError::Inverted {
                min_obstacle_height_m,
                max_obstacle_height_m,
            });
        }
        if max_step_down_m <= 0.0 {
            return Err(ObstacleHeightsError::StepDown(max_step_down_m));
        }
        let heights = Self {
            min_obstacle_height_m,
            max_obstacle_height_m,
            max_step_down_m,
            voxel_m,
        };
        heights
            .band()
            .into_iter()
            .try_for_each(|(name, height_m)| whole_voxels(name, height_m, voxel_m.get()))?;
        Ok(heights)
    }

    pub fn min_obstacle_height_m(&self) -> f64 {
        self.min_obstacle_height_m
    }

    pub fn max_obstacle_height_m(&self) -> f64 {
        self.max_obstacle_height_m
    }

    pub fn max_step_down_m(&self) -> f64 {
        self.max_step_down_m
    }

    /// Whether `height_m` above the floor lies in the band, both ends
    /// included: an occupied voxel centered there, and a return of a frame
    /// there, are obstacles.
    fn is_obstacle(&self, height_m: f64) -> bool {
        (self.min_obstacle_height_m..=self.max_obstacle_height_m).contains(&height_m)
    }

    /// The height of the step's plane: `max_step_down_m` below the floor.
    fn step_plane_z(&self) -> f64 {
        -self.max_step_down_m
    }

    /// Each height of the band by the name a launch gives it.
    fn band(&self) -> [(&'static str, f64); 2] {
        [
            ("min_obstacle_height_m", self.min_obstacle_height_m),
            ("max_obstacle_height_m", self.max_obstacle_height_m),
        ]
    }
}

/// `height_m`, the height `name`, as a whole number of voxels of `voxel_m`,
/// at least one.
fn whole_voxels(
    name: &'static str,
    height_m: f64,
    voxel_m: f64,
) -> Result<(), ObstacleHeightsError> {
    let voxels = height_m / voxel_m;
    if voxels < 1.0 - WHOLE_VOXEL_TOLERANCE {
        return Err(ObstacleHeightsError::WithinTheFloorVoxels {
            name,
            height_m,
            voxel_m,
        });
    }
    if (voxels - voxels.round()).abs() > WHOLE_VOXEL_TOLERANCE {
        return Err(ObstacleHeightsError::NotWholeVoxels {
            name,
            height_m,
            voxel_m,
            lower_m: voxels.floor() * voxel_m,
            upper_m: voxels.ceil() * voxel_m,
        });
    }
    Ok(())
}

/// Why bounds keep no live obstacles.
#[derive(Debug, thiserror::Error)]
pub enum LiveObstaclesError {
    #[error(
        "the map holds {size_x} by {size_y} columns of voxels, more than {} on an axis, the \
         most a cost grid's axis holds: give the map narrower bounds or larger voxels",
        MAX_AXIS_CELLS
    )]
    TooManyColumns { size_x: u32, size_y: u32 },
    #[error(
        "the bounds put a corner of the map's columns at {0:?}, which single precision does \
         not hold, where the grid of the columns places its cells: give bounds nearer the \
         map's origin or smaller voxels"
    )]
    ColumnsPastSinglePrecision([f64; 2]),
    #[error(transparent)]
    Map(#[from] MapError),
}

/// A placement of the voxel map in a grid's frame that puts a corner of a
/// column's square at a point that is not finite.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error(
    "the voxel map placed in the grid's frame at x {} m, y {} m, yaw {} rad puts a column's \
     corner at a point that is not finite: give an x and a y that, moved by the map's extent, \
     stay finite",
    .grid_from_map.x(),
    .grid_from_map.y(),
    .grid_from_map.yaw()
)]
pub struct PlacementNotFinite {
    pub grid_from_map: PlanarPose,
}

/// The poses in a grid's frame by which the stop's points are read: where the
/// voxel map is placed, and where the base stands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridPoses {
    /// The voxel map's pose in the grid's frame.
    pub grid_from_map: PlanarPose,
    /// The base's pose in the grid's frame.
    pub base: PlanarPose,
}

/// The live obstacles of a mobile base: its voxel map, the heights that judge
/// its voxels and its rays, its padded footprint, the grid of the map's
/// columns, its retained drops and near obstacles, and the points each
/// source's newest frame saw.
#[derive(Debug, Clone)]
pub struct LiveObstacles {
    map: VoxelMap,
    heights: ObstacleHeights,
    footprint: PaddedFootprint,
    columns: GridGeometry,
    retained: BTreeSet<Cell>,
    edges: Vec<DepthEdge>,
    /// How far from its sensor's origin in the plane a return marks.
    obstacle_max_range_m: PositiveFinite,
    /// For each source, in order, the points its newest frame saw in the
    /// map's frame on the floor's plane, as the module gives them; none
    /// before its first frame.
    newest_points: Vec<Vec<[f64; 2]>>,
}

impl LiveObstacles {
    /// The live obstacles of an empty map in `frame`, a frame fixed to the
    /// floor, its z up from the floor, over `bounds`, of the voxels `heights`
    /// judge, each source's returns marking within `obstacle_max_range_m` of
    /// its origin in the plane, for a base of `padded_footprint` whose
    /// `sources` sources give its frames, sources 0 to `sources - 1`, with no
    /// drop and no frame. Bounds of more columns on an axis than a cost grid's
    /// axis holds, or whose columns reach past single precision's range, are
    /// refused.
    pub fn new(
        frame: FrameName,
        bounds: Bounds,
        heights: ObstacleHeights,
        obstacle_max_range_m: PositiveFinite,
        padded_footprint: PaddedFootprint,
        sources: NonZeroUsize,
    ) -> Result<Self, LiveObstaclesError> {
        let map = VoxelMap::new(frame, heights.voxel_m, bounds)?;
        Ok(Self {
            columns: columns_of(&map)?,
            map,
            heights,
            footprint: padded_footprint,
            retained: BTreeSet::new(),
            edges: vec![DepthEdge::default(); sources.get()],
            obstacle_max_range_m,
            newest_points: vec![Vec::new(); sources.get()],
        })
    }

    /// The live obstacles over `bounds`, in the map's frame: each voxel and
    /// each column the old bounds and the new hold keeps what the map knew of
    /// it, including any retained obstacle. New columns are unknown. Each
    /// source keeps its newest points and the view of its lower edge.
    /// Bounds of more columns on an axis than a cost grid's axis holds, or
    /// whose columns reach past single precision's range, are refused.
    pub fn recentered(&self, bounds: Bounds) -> Result<Self, LiveObstaclesError> {
        let map = self.map.recentered(bounds)?;
        let columns = columns_of(&map)?;
        let retained = self
            .retained
            .iter()
            .filter_map(|&cell| columns.cell_of(self.columns.center_of(cell)))
            .collect();
        Ok(Self {
            retained,
            edges: self.edges.clone(),
            newest_points: self.newest_points.clone(),
            columns,
            map,
            heights: self.heights,
            footprint: self.footprint.clone(),
            obstacle_max_range_m: self.obstacle_max_range_m,
        })
    }

    /// The grid of the voxel map's columns, one cell a column: the grid a
    /// navigator plans on in the voxel map's frame.
    pub fn columns(&self) -> GridGeometry {
        self.columns
    }

    /// The padded footprint of the base, which the stop projects.
    pub(crate) fn padded_footprint(&self) -> &PaddedFootprint {
        &self.footprint
    }

    /// How many sources give the frames, sources 0 to one fewer.
    pub(crate) fn sources(&self) -> usize {
        self.newest_points.len()
    }

    /// Whether a forward camera reports a gap that blocks forward motion.
    pub fn obscured(&self) -> bool {
        self.edges.iter().any(DepthEdge::obscured)
    }

    /// Inserts the points of a depth frame of `source`, in the sensor's frame,
    /// the base at `base` in the map's frame and the sensor at `sensor_on_base`
    /// in the base's frame at the frame's time, a point farther than
    /// `max_range_m` clearing to it as occupancy_map clears one, a return
    /// beyond the obstacle range clearing its ray and marking nothing, and a
    /// point inside the unpadded outline where `sensor_on_base` places it, the
    /// robot's own body, clearing its ray and marking nothing; keeps the points
    /// the frame saw as the source's newest; then clears the columns under the
    /// footprint at `base`. A forward camera's lower edge supplies the near
    /// obstacles the grid retains and the visible surfaces that a missing
    /// reading can obscure. An unknown source changes nothing.
    pub fn insert_depth_frame(
        &mut self,
        source: usize,
        image: &DepthImage,
        base: PlanarPose,
        sensor_on_base: Transform,
        max_range_m: PositiveFinite,
    ) -> Result<(), UnknownSource> {
        self.known_source(source)?;
        let mut edge = std::mem::take(&mut self.edges[source]);
        edge.observe(image, sensor_on_base, base, self, max_range_m);
        self.edges[source] = edge;
        let points = &image.points;
        let sensor = base.to_transform().compose(&sensor_on_base);
        let on_base: Vec<[f64; 2]> = points
            .iter()
            .map(|point| on_the_floor(sensor_on_base.apply(point.map(f64::from))))
            .collect();
        self.insert(source, points, &on_base, sensor, base, max_range_m);
        self.clear_footprint(base);
        Ok(())
    }

    /// Inserts the hits of a laser scan of `source`, the base at `base`'s poses
    /// in the map's frame at the times of the scan's first and last rays and
    /// the sensor at `sensor_on_base` in the base's frame, each hit placed at
    /// its ray's time and traced from the sensor's origin at the first ray, a
    /// hit beyond the obstacle range of the sensor's origin at the first ray
    /// clearing its ray and marking nothing, and a hit inside the unpadded
    /// outline where `sensor_on_base` places it at its ray's time, the robot's
    /// own body, clearing its ray and marking nothing; keeps the points the
    /// scan saw as the source's newest; then clears the columns under the
    /// footprint at the base's pose at the first ray, the scan's time. A source
    /// the live obstacles do not read is refused, and nothing changes.
    pub fn insert_laser_scan(
        &mut self,
        source: usize,
        scan: &LaserScan,
        base: Sweep<PlanarPose>,
        sensor_on_base: Transform,
        max_range_m: PositiveFinite,
    ) -> Result<(), UnknownSource> {
        self.known_source(source)?;
        let sensor = Sweep {
            first_ray: base.first_ray.to_transform().compose(&sensor_on_base),
            last_ray: base.last_ray.to_transform().compose(&sensor_on_base),
        };
        let to_first_ray = sensor.first_ray.inverse();
        let (points, on_base): (Vec<[f32; 3]>, Vec<[f64; 2]>) = scan
            .placed_hits(&sensor)
            .into_iter()
            .map(|hit| {
                (
                    to_first_ray.apply(hit.placed).map(|c| c as f32),
                    on_the_floor(sensor_on_base.apply(hit.in_sensor)),
                )
            })
            .unzip();
        self.insert(
            source,
            &points,
            &on_base,
            sensor.first_ray,
            base.first_ray,
            max_range_m,
        );
        self.clear_footprint(base.first_ray);
        Ok(())
    }

    /// Empties the map and forgets the retained hazards, as base_navigation:v1's
    /// clear_grid empties the grid, so the map projects to a grid with no
    /// obstacle. Each source's newest points, which the stop reads beside the
    /// grid, stay until the source's next frame replaces them.
    pub fn clear(&mut self) {
        self.map.clear();
        self.retained.clear();
        self.edges.fill_with(DepthEdge::default);
    }

    /// What the stop reads of a base at `poses.base` in the frame of `grid`,
    /// the map placed in that frame at `poses.grid_from_map`: each source's
    /// newest points, as the module gives them, in the base's frame, and
    /// `grid` with the base's pose on it.
    pub fn occupied_seen_from<'g>(&self, grid: &'g CostGrid, poses: GridPoses) -> Occupied<'g> {
        let GridPoses {
            grid_from_map,
            base,
        } = poses;
        let (to_grid, to_base) = (grid_from_map.placement(), base.placement());
        let points = self
            .newest_points
            .iter()
            .flatten()
            .map(|&point| to_base.apply_inverse(to_grid.apply(point)))
            .collect();
        Occupied { points, grid, base }
    }

    /// Nothing when the live obstacles read `source`, else its refusal.
    pub(crate) fn known_source(&self, source: usize) -> Result<(), UnknownSource> {
        let sources = self.newest_points.len();
        if source >= sources {
            return Err(UnknownSource {
                index: source,
                sources,
            });
        }
        Ok(())
    }

    /// The obstacle layer over a grid of `geometry`, the map placed in the
    /// grid's frame at `grid_from_map`, as the module gives it: every cell
    /// whose square overlaps the square of a column that holds an obstacle or
    /// is a drop lethal, every other cell whose square overlaps the square of
    /// a column the map knows a voxel of free. The map's frame and the grid's
    /// share the floor, so the pose is planar and the heights read the map's
    /// z. A placement that puts a corner of a column's square at a point that
    /// is not finite is refused.
    ///
    /// It reads the map one time, column by column
    /// ([`VoxelMap::known_columns`]), places each known column's square and
    /// each retained column, and marks the cells under them. A lethal cell stays lethal
    /// whatever other column's square overlaps it. On the grid of the map's
    /// columns at the identity, the grid the navigator's occupancy takes, a
    /// column's square overlaps the column's own cell alone, so it marks that
    /// cell and places no square: the identity places each corner with no
    /// rounding, and the rounding of a corner's offset on the lattice, under
    /// 1e-10 of a cell for the farthest column a map holds, lies far inside
    /// the square's inset ([`COLUMN_SQUARE_INSET`]).
    pub fn project(
        &self,
        grid_from_map: PlanarPose,
        geometry: GridGeometry,
    ) -> Result<ObstacleLayer, PlacementNotFinite> {
        let on_the_columns = grid_from_map == PlanarPose::IDENTITY && geometry == self.columns;
        let to_grid = grid_from_map.placement();
        let mut grid = CostGrid::filled(geometry, UNKNOWN);
        let costs = grid.costs_mut();
        let mut mark = |column: Cell, cost: u8| -> Result<(), PlacementNotFinite> {
            if on_the_columns {
                cover(&mut costs[geometry.index(column)], cost);
                return Ok(());
            }
            let cells = self
                .cells_under_column(column, &to_grid, &geometry)
                .ok_or(PlacementNotFinite { grid_from_map })?;
            for cell in cells {
                cover(&mut costs[geometry.index(cell)], cost);
            }
            Ok(())
        };
        let known = self.map.known_columns(|z| self.heights.is_obstacle(z));
        for KnownColumn {
            column: [x, y],
            occupied,
        } in known
        {
            let column = self
                .columns
                .cell(x, y)
                .expect("a column of the map is a cell of the grid of its columns");
            mark(column, if occupied { LETHAL } else { FREE })?;
        }
        for &column in &self.retained {
            mark(column, LETHAL)?;
        }
        Ok(ObstacleLayer { grid })
    }

    /// The cells of a grid of `geometry` whose squares overlap the square of
    /// the map's column `column`, placed in the grid's frame by `to_grid`,
    /// its corners [`COLUMN_SQUARE_INSET`] in from the column's sides; none
    /// when a corner is not finite ([`cells_overlapping`]).
    fn cells_under_column(
        &self,
        column: Cell,
        to_grid: &PlanarPlacement,
        geometry: &GridGeometry,
    ) -> Option<impl Iterator<Item = Cell> + use<>> {
        let [x, y] = self.columns.center_of(column);
        let half = self.columns.resolution_m() * (0.5 - COLUMN_SQUARE_INSET);
        let square = [[-half, -half], [half, -half], [half, half], [-half, half]]
            .map(|[dx, dy]| to_grid.apply([x + dx, y + dy]));
        cells_overlapping(geometry, square)
    }

    /// Inserts `points` of `source`'s frame as a scan in the map's own frame,
    /// the one scan occupancy_map's insert takes without a refusal, each point
    /// read one time ([`Scan::readings`]): each point of the robot's own body,
    /// whose place in the base's frame at its own time, `points_on_base` in
    /// the order of the points, lies inside the unpadded outline, and each
    /// reading beyond the obstacle range
    /// ([`LiveObstacles::within_obstacle_range`]) clearing its ray and marking
    /// nothing; marks the drops the frame's rays show
    /// ([`LiveObstacles::vote_for_drops`]); and keeps as the source's newest
    /// points the place on the floor's plane of each of its returns but the
    /// body's whose height lies in the band, as the collision monitor keeps a
    /// point of its source (src/pointcloud.cpp:174), and the center of each
    /// drop's column that, seen from the base at `base`, lies outside the
    /// unpadded outline.
    fn insert(
        &mut self,
        source: usize,
        points: &[[f32; 3]],
        points_on_base: &[[f64; 2]],
        sensor: Transform,
        base: PlanarPose,
        max_range_m: PositiveFinite,
    ) {
        assert_eq!(
            points.len(),
            points_on_base.len(),
            "each point of a frame has its place on the base"
        );
        let frame = self.map.frame().clone();
        let scan = Scan {
            frame: &frame,
            sensor,
            points,
            max_range_m,
        };
        let origin = sensor.position();
        let step_z = self.heights.step_plane_z();
        let (mut marking, mut clearing, mut newest_points) = (Vec::new(), Vec::new(), Vec::new());
        // The map hashes with FxHash, not with SipHash, the hasher of std:
        // SipHash resists keys that an attacker selects to collide, but it is
        // slow for small keys. These keys are the columns of the map where a
        // sensor's readings stand or cross the floor, which the bounds of the
        // map hold: neighbor readings give neighbor columns, not keys selected
        // to collide.
        let mut votes = FxHashMap::default();
        let mut deep_returns = Vec::new();
        let mut upper_returns = Vec::new();
        for (reading, &on_base) in scan.readings().zip(points_on_base) {
            let within_range = self.within_obstacle_range(origin, reading);
            if within_range {
                self.vote_for_drops(
                    &mut votes,
                    &mut deep_returns,
                    &mut upper_returns,
                    origin,
                    reading,
                    step_z,
                );
            }
            if self.footprint.outline_holds(on_base) {
                clearing.push(reading);
                continue;
            }
            if let Reading::Return([x, y, z]) = reading
                && self.heights.is_obstacle(z)
            {
                newest_points.push([x, y]);
            }
            if within_range {
                marking.push(reading);
            } else {
                clearing.push(reading);
            }
        }
        self.map
            .insert_clearing(&frame, origin, &marking, &clearing)
            .expect("readings in the map's own frame insert");
        // Only rays through a confirmed opening can mark the lower surface.
        // The crossing decision depends only on the first pass.
        for (crossing, hit) in deep_returns {
            if votes[&crossing].confirm_crossing() {
                votes.entry(hit).or_default().below += 1;
            }
        }
        for (crossing, hit) in upper_returns {
            if votes[&hit].level >= MIN_RAYS_PAST_THE_STEP
                && !self.has_landing(&votes, hit, crossing)
            {
                votes.get_mut(&crossing).unwrap().wall += 1;
            }
        }
        let drops = self.drop_columns(&votes);
        newest_points.extend(
            drops
                .iter()
                .map(|&column| self.columns.center_of(column))
                .filter(|&center| !self.footprint.outline_holds(base.apply_inverse(center))),
        );
        self.newest_points[source] = newest_points;
        self.retained.extend(drops);
    }

    /// A lower surface beside the wall, on the side facing the opening.
    fn has_landing(&self, votes: &FxHashMap<Cell, FloorVotes>, hit: Cell, crossing: Cell) -> bool {
        let toward = |from: u32, to: u32| {
            from.min(to).max(from.saturating_sub(LANDING_REACH))
                ..=from.max(to).min(from + LANDING_REACH)
        };
        toward(hit.x(), crossing.x()).any(|x| {
            toward(hit.y(), crossing.y())
                .filter_map(|y| self.columns.cell(x, y))
                .filter(|&cell| cell != hit)
                .filter_map(|cell| votes.get(&cell))
                .any(|vote| vote.surfaces > vote.level)
        })
    }

    fn drop_columns(&self, votes: &FxHashMap<Cell, FloorVotes>) -> BTreeSet<Cell> {
        let mut drops = BTreeSet::new();
        let mut frontier = Vec::new();
        for (&cell, evidence) in votes {
            if evidence.confirm_hit()
                || evidence.confirm_crossing()
                || (evidence.surfaces == 0 && evidence.majority(evidence.wall))
            {
                drops.insert(cell);
                frontier.push(cell);
            }
        }
        while let Some(cell) = frontier.pop() {
            for next in self.neighbors(cell) {
                let Some(vote) = votes.get(&next) else {
                    continue;
                };
                if vote.surfaces == 0 && vote.majority(vote.shallow) {
                    if drops.insert(next) {
                        frontier.push(next);
                    }
                } else if vote.below >= MIN_RAYS_PAST_THE_STEP {
                    drops.insert(next);
                }
            }
        }
        drops
    }

    fn neighbors(&self, cell: Cell) -> impl Iterator<Item = Cell> {
        [(1, 0), (-1, 0), (0, 1), (0, -1)]
            .into_iter()
            .filter_map(move |(dx, dy)| {
                self.columns.cell(
                    cell.x().checked_add_signed(dx)?,
                    cell.y().checked_add_signed(dy)?,
                )
            })
    }

    /// Whether `reading` lies within the obstacle range of the sensor at
    /// `origin` by their distance in the plane, the range included, as the
    /// obstacle layer keeps a point (obstacle_layer.cpp:549-553); a reading
    /// that is not a number lies beyond it.
    fn within_obstacle_range(&self, origin: [f64; 3], reading: Reading) -> bool {
        let (Reading::Return(at) | Reading::NoReturn(at)) = reading;
        (at[0] - origin[0]).hypot(at[1] - origin[1]) <= self.obstacle_max_range_m.get()
    }

    /// Adds to `votes` the votes ([`FloorVotes`]) of `reading`, of the sensor
    /// at `origin` and within the obstacle range, for the column it stands in
    /// at or above the step's plane at `step_z` and for the column where its
    /// ray crosses the floor's plane: a column shows a drop by the votes of a
    /// frame's readings.
    fn vote_for_drops(
        &self,
        votes: &mut FxHashMap<Cell, FloorVotes>,
        deep_returns: &mut Vec<(Cell, Cell)>,
        upper_returns: &mut Vec<(Cell, Cell)>,
        origin: [f64; 3],
        reading: Reading,
        step_z: f64,
    ) {
        let upper_wall = matches!(reading, Reading::Return([_, _, z])
            if z >= step_z && z < -0.5 * self.heights.voxel_m.get());
        let surface = surface_at(reading, step_z).and_then(|at| self.columns.cell_of(at));
        if let Some(cell) = surface {
            let vote = votes.entry(cell).or_default();
            vote.surfaces += 1;
            vote.level += u32::from(!upper_wall);
        }
        if upper_wall
            && let Some((at, _)) = read_through_floor(origin, reading, 0.)
            && let Some(cell) = self.columns.cell_of(at)
        {
            votes.entry(cell).or_default().shallow += 1;
            if let Some(hit) = surface {
                upper_returns.push((cell, hit));
            }
        }
        if let Some((crossing, read)) = read_through_floor(origin, reading, step_z)
            && let Some(cell) = self.columns.cell_of(crossing)
        {
            votes.entry(cell).or_default().count(read);
            if read == FloorRead::Past
                && let Reading::Return([x, y, _]) = reading
                && let Some(hit) = self.columns.cell_of([x, y])
            {
                deep_returns.push((cell, hit));
            }
        }
    }

    /// Clears every voxel of the columns under the footprint at `base`, and
    /// removes retained obstacles there, the base standing on floor there; none
    /// when a vertex lies off the map, as Nav2 then clears no cell.
    fn clear_footprint(&mut self, base: PlanarPose) {
        let Some(cells) = polygon_cells(&self.columns, &self.footprint.placed_at(base)) else {
            return;
        };
        for cell in &cells {
            self.retained.remove(cell);
        }
        self.map
            .clear_columns(cells.into_iter().map(|cell| [cell.x(), cell.y()]));
    }
}

/// `point` on the floor's plane: its x and y.
fn on_the_floor([x, y, _]: [f64; 3]) -> [f64; 2] {
    [x, y]
}

/// Where a return stands at or above the step's plane, on x and y: a surface
/// within the step of the floor or above it.
fn surface_at(reading: Reading, step_z: f64) -> Option<[f64; 2]> {
    match reading {
        Reading::Return([x, y, z]) if z >= step_z => Some([x, y]),
        _ => None,
    }
}

/// How a ray reads the floor's plane where its line crosses it.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FloorRead {
    /// Its reading lies below the step's plane.
    Past,
    /// It returned above the floor's plane, before the crossing.
    Short,
}

/// Where the line of the ray from `origin` to `reading` crosses the floor's
/// plane, and how the ray reads it there: past, for a reading below the step's
/// plane at `step_z`, a return or no return at the range, and short, for a
/// return above the floor's plane; none for any other reading, for a ray that
/// does not point down from above the floor, and for a reading that is not a
/// number.
fn read_through_floor(
    origin: [f64; 3],
    reading: Reading,
    step_z: f64,
) -> Option<([f64; 2], FloorRead)> {
    let (end, read) = match reading {
        Reading::Return(end) | Reading::NoReturn(end) if end[2] < step_z => (end, FloorRead::Past),
        Reading::Return(end) if end[2] > 0.0 => (end, FloorRead::Short),
        _ => return None,
    };
    if !(origin[2] > 0.0 && end[2] < origin[2]) {
        return None;
    }
    let along = origin[2] / (origin[2] - end[2]);
    Some((
        [0, 1].map(|i| origin[i] + along * (end[i] - origin[i])),
        read,
    ))
}

/// What the readings of one frame tell of one column: how many rays read past
/// the step's plane through its floor's plane, how many aimed there returned
/// short, above the floor's plane, and how many returns stand in it at or above
/// the step's plane, and how many hit below it through a confirmed crossing.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct FloorVotes {
    /// Crossings with a measured hit between half a voxel down and the step limit.
    shallow: u32,
    /// Upper crossings that end at a wall with no visible landing.
    wall: u32,
    below: u32,
    past: u32,
    short: u32,
    surfaces: u32,
    /// Surface returns at floor height or higher, allowing half a voxel.
    level: u32,
}

impl FloorVotes {
    fn count(&mut self, read: FloorRead) {
        match read {
            FloorRead::Past => self.past += 1,
            FloorRead::Short => self.short += 1,
        }
    }

    /// Whether rays confirm a crossing here: at least [`MIN_RAYS_PAST_THE_STEP`] rays
    /// read past the step's plane through it, more than returned short of it
    /// and stand in it together.
    fn confirm_crossing(self) -> bool {
        self.majority(self.past)
    }

    fn confirm_hit(self) -> bool {
        self.below >= MIN_RAYS_PAST_THE_STEP && self.below > self.short + self.level
    }

    fn majority(self, count: u32) -> bool {
        count >= MIN_RAYS_PAST_THE_STEP && count > self.short + self.surfaces
    }
}

/// The cells of `geometry` whose squares overlap the parallelogram of
/// `corners`, in order, in meters in the grid's frame, by more than a line or
/// a point: the cells within the corners' extent along each of the grid's
/// axes that no normal of the parallelogram's sides parts from it, as the
/// separating axes of two convex polygons find their overlap. None when a
/// corner is not finite. No cell when the parallelogram's extent on the
/// grid's lattice, its corners' offsets from the origin over the resolution,
/// is not finite, the cells of the grid that it overlaps among them, as the
/// separating axes decide the overlap on that extent.
fn cells_overlapping(
    geometry: &GridGeometry,
    corners: [[f64; 2]; 4],
) -> Option<impl Iterator<Item = Cell> + use<>> {
    if !all_finite(&corners) {
        return None;
    }
    let origin = geometry.origin();
    let resolution = geometry.resolution_m();
    let lattice = corners.map(|corner| [0, 1].map(|i| (corner[i] - origin[i]) / resolution));
    let cells_along = |axis: [f64; 2], size: u32| -> Range<u32> {
        let [low, high] = extent_along(axis, &lattice);
        let first = low.floor().max(0.0);
        let last = (high.ceil() - 1.0).min(f64::from(size) - 1.0);
        if first <= last {
            first as u32..last as u32 + 1
        } else {
            0..0
        }
    };
    let (xs, ys) = if all_finite(&lattice) {
        (
            cells_along([1.0, 0.0], geometry.size_x()),
            cells_along([0.0, 1.0], geometry.size_y()),
        )
    } else {
        (0..0, 0..0)
    };
    let normals = [[0, 1], [1, 2]].map(|[from, to]| {
        let [dx, dy] = [0, 1].map(|i| lattice[to][i] - lattice[from][i]);
        [-dy, dx]
    });
    let extents = normals.map(|normal| extent_along(normal, &lattice));
    let overlaps = move |x: u32, y: u32| {
        let (x, y) = (f64::from(x), f64::from(y));
        let cell = [[x, y], [x + 1.0, y], [x + 1.0, y + 1.0], [x, y + 1.0]];
        normals.iter().zip(extents).all(|(&normal, [low, high])| {
            let [cell_low, cell_high] = extent_along(normal, &cell);
            cell_low < high && low < cell_high
        })
    };
    let geometry = *geometry;
    Some(
        xs.flat_map(move |x| ys.clone().map(move |y| (x, y)))
            .filter(move |&(x, y)| overlaps(x, y))
            .map(move |(x, y)| geometry.cell(x, y).expect("an extent clamped to the grid")),
    )
}

/// Gives `cost`, the cost of a column over a cell, to `at`, the cell's cost,
/// unless the cell is lethal: a cell under a column that holds an obstacle or
/// is a drop stays lethal whatever other column covers it.
fn cover(at: &mut u8, cost: u8) {
    if *at != LETHAL {
        *at = cost;
    }
}

/// Whether every coordinate of `points` is finite.
fn all_finite(points: &[[f64; 2]]) -> bool {
    points
        .iter()
        .flatten()
        .all(|coordinate| coordinate.is_finite())
}

/// The least and the greatest of `points` along `axis`.
fn extent_along(axis: [f64; 2], points: &[[f64; 2]]) -> [f64; 2] {
    points
        .iter()
        .map(|point| point[0] * axis[0] + point[1] * axis[1])
        .fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], along| {
            [low.min(along), high.max(along)]
        })
}

/// The grid of `map`'s columns, one cell a column, when a grid's axis holds
/// as many cells as the map holds columns on each axis.
fn columns_of(map: &VoxelMap) -> Result<GridGeometry, LiveObstaclesError> {
    let columns = map.columns();
    GridGeometry::new(
        columns.size_x,
        columns.size_y,
        PositiveFinite::parse(columns.side_m).expect("a voxel's side lies above 0"),
        columns.origin,
    )
    .map_err(|error| match error {
        GridError::AxisTooLong { size_x, size_y } => {
            LiveObstaclesError::TooManyColumns { size_x, size_y }
        }
        GridError::Origin(corner) | GridError::Extent(corner) => {
            LiveObstaclesError::ColumnsPastSinglePrecision(corner)
        }
        error => panic!("a map's columns, one or more an axis from a finite corner: {error}"),
    })
}

/// A grid of what the sensors saw over each cell: [`LETHAL`] under an obstacle
/// or a drop, [`FREE`] where the map knows a voxel and none marks the cell,
/// and [`UNKNOWN`] where it knows none.
#[derive(Debug, Clone, PartialEq)]
pub struct ObstacleLayer {
    grid: CostGrid,
}

impl ObstacleLayer {
    pub fn grid(&self) -> &CostGrid {
        &self.grid
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use control_core::footprint::Footprint;
    use control_core::non_negative_finite::NonNegativeFinite;
    use frame_tree::UnitQuaternion;
    use hegel::TestCase;
    use hegel::generators as gs;
    use std::f64::consts::PI;
    use std::ops::RangeInclusive;

    fn odom() -> FrameName {
        FrameName::parse("odom").unwrap()
    }

    fn bounds() -> Bounds {
        Bounds {
            min: [-1.0, -1.0, -0.5],
            max: [1.0, 1.0, 1.0],
        }
    }

    fn square() -> PaddedFootprint {
        PaddedFootprint::new(
            &Footprint::parse(&[[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]).unwrap(),
            NonNegativeFinite::parse(0.0).unwrap(),
        )
        .unwrap()
    }

    fn twentieth() -> PositiveFinite {
        PositiveFinite::parse(0.05).unwrap()
    }

    /// An obstacle range of 5 m, past every column of [`bounds`] from a
    /// sensor over the map.
    fn past_the_map() -> PositiveFinite {
        PositiveFinite::parse(5.0).unwrap()
    }

    /// The band from 0.1 m to 0.5 m of voxels 0.05 m on a side, and a step of 0.1 m.
    fn heights() -> ObstacleHeights {
        ObstacleHeights::parse(ObstacleHeightsParams {
            min_obstacle_height_m: 0.1,
            max_obstacle_height_m: 0.5,
            max_step_down_m: 0.1,
            voxel_m: twentieth(),
        })
        .unwrap()
    }

    fn forward_image(near: usize, blank: usize, bad_rows: usize) -> DepthImage {
        forward_with_limit(near, blank, bad_rows, 0.17)
    }

    fn forward_with_limit(near: usize, blank: usize, bad_rows: usize, minimum: f64) -> DepthImage {
        use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
        let rays = PixelRays::of(
            &Pinhole::parse(&Intrinsics {
                width: 8,
                height: 8,
                fx: 8.,
                fy: 8.,
                cx: 3.5,
                cy: 3.5,
                distortion_model: "none",
                distortion: &[],
            })
            .unwrap(),
        );
        let mut pixels = Vec::new();
        for row in 0..8 {
            for col in 0..8 {
                let sample: u16 = if row < 4 || col < blank || row >= 8 - bad_rows {
                    0
                } else if col < near {
                    175
                } else {
                    (200.0 * 8.0 / (row as f64 - 3.5)).round() as u16
                };
                pixels.extend(sample.to_le_bytes());
            }
        }
        DepthImage::read(
            &pixels,
            &rays,
            0.001,
            DepthModel::Z,
            NonNegativeFinite::parse(minimum).unwrap(),
        )
        .unwrap()
    }

    fn front(x: f64) -> Transform {
        Transform::new(
            [x, 0., 0.2],
            frame_tree::UnitQuaternion::parse([-0.5, 0.5, -0.5, 0.5]).unwrap(),
        )
        .unwrap()
    }

    fn look(live: &mut LiveObstacles, image: DepthImage) -> bool {
        live.insert_depth_frame(0, &image, PlanarPose::IDENTITY, front(0.1), past_the_map())
            .unwrap();
        live.obscured()
    }

    #[test]
    fn a_missing_strip_requires_visible_support_and_clears_on_a_new_view() {
        let mut live = LiveObstacles::new(
            odom(),
            bounds(),
            heights(),
            past_the_map(),
            square(),
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        assert!(!look(&mut live, forward_image(0, 8, 0)));
        assert!(!look(&mut live, forward_image(0, 0, 0)));
        assert!(!look(&mut live, forward_image(0, 1, 0)));
        assert!(!look(&mut live, forward_image(0, 0, 2)));
        assert!(look(&mut live, forward_image(0, 5, 0)));
        live.insert_depth_frame(
            1,
            &forward_image(0, 0, 0),
            PlanarPose::IDENTITY,
            front(0.1),
            past_the_map(),
        )
        .unwrap();
        assert!(live.obscured());
        assert!(!look(&mut live, forward_image(0, 0, 0)));
    }

    #[test]
    fn the_edge_respects_both_ranges_and_the_rounding_of_the_near_limit() {
        let mut live = one_occupied_voxel();
        live.clear();
        live.obstacle_max_range_m = PositiveFinite::parse(0.15).unwrap();
        look(&mut live, forward_image(8, 0, 0));
        assert!(!look(&mut live, forward_image(0, 8, 0)));
        assert!(live.retained.is_empty());
        live.obstacle_max_range_m = past_the_map();
        // Every 175 mm Z sample is farther than 175 mm along its ray.
        live.insert_depth_frame(
            0,
            &forward_image(8, 0, 0),
            PlanarPose::IDENTITY,
            front(0.1),
            PositiveFinite::parse(0.175).unwrap(),
        )
        .unwrap();
        assert!(!look(&mut live, forward_image(0, 8, 0)));
        assert!(live.retained.is_empty());
        look(&mut live, forward_with_limit(8, 0, 0, 0.176));
        assert!(live.retained.is_empty());
        look(&mut live, forward_with_limit(8, 0, 0, 0.1754));
        assert!(!live.retained.is_empty());
    }

    #[test]
    fn a_partial_view_can_lose_a_near_obstacle_only_while_the_grid_holds_it() {
        let mut live = one_occupied_voxel();
        live.clear();
        assert!(!look(&mut live, forward_image(8, 0, 0)));
        assert!(!look(&mut live, forward_image(0, 5, 0)));
        live.retained.clear();
        assert!(look(&mut live, forward_image(0, 5, 0)));
    }

    #[test]
    fn a_near_strip_has_one_voxel_of_margin_only_at_a_cut_off_end() {
        let mut live = one_occupied_voxel();
        // At 175 mm depth the outermost pixel centers lie 77 mm to either side.
        for (near, blank, left, right) in [
            (8, 0, true, true),
            (7, 0, true, false),
            (8, 1, false, true),
            (7, 1, false, false),
        ] {
            live.clear();
            look(&mut live, forward_image(near, blank, 0));
            let marked = |y| {
                live.retained
                    .contains(&live.columns.cell_of([0.275, y]).unwrap())
            };
            assert_eq!((marked(0.125), marked(-0.125)), (left, right));
            assert!(!marked(0.175) && !marked(-0.175));
        }
    }

    #[test]
    fn a_supported_near_return_survives_a_blank_frame_before_the_next_step() {
        let mut live = one_occupied_voxel();
        let base = PlanarPose::IDENTITY;
        live.clear();
        live.insert_depth_frame(
            0,
            &forward_image(8, 0, 0),
            base,
            front(-0.175),
            past_the_map(),
        )
        .unwrap();
        look(&mut live, forward_image(2, 0, 0));
        look(&mut live, forward_image(8, 0, 2));
        assert!(live.retained.is_empty());
        look(&mut live, forward_image(8, 0, 0));
        assert!(look(&mut live, forward_image(0, 8, 0)));
        let mut shifted = bounds();
        shifted.min[0] += 0.25;
        shifted.max[0] += 0.25;
        let mut live = live.recentered(shifted).unwrap();
        assert!(live.obscured());
        let column = live.columns.cell_of([0.275, 0.01]).unwrap();
        assert!(lethal_columns(&live).contains(&(column.x(), column.y())));
        live.clear();
        assert!(lethal_columns(&live).is_empty());
        assert!(!live.obscured());
        assert!(!look(&mut live, forward_image(0, 8, 0)));
    }

    #[test]
    fn a_near_streak_in_one_row_of_a_far_wall_has_no_support() {
        use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
        let rays = PixelRays::of(
            &Pinhole::parse(&Intrinsics {
                width: 80,
                height: 60,
                fx: 100.,
                fy: 100.,
                cx: 39.5,
                cy: 29.5,
                distortion_model: "none",
                distortion: &[],
            })
            .unwrap(),
        );
        let mut live = one_occupied_voxel();
        live.clear();
        let mut samples = vec![300_u16; 80 * 60];
        samples[59 * 80 + 37..59 * 80 + 43].fill(175);
        let data: Vec<_> = samples.into_iter().flat_map(u16::to_le_bytes).collect();
        let image = DepthImage::read(
            &data,
            &rays,
            0.001,
            DepthModel::Z,
            NonNegativeFinite::parse(0.17).unwrap(),
        )
        .unwrap();
        look(&mut live, image);
        assert!(live.retained.is_empty());
    }

    /// The live obstacles of one occupied voxel, in the band, over the
    /// column from (0, 0) to (0.05, 0.05), seen from straight above.
    fn one_occupied_voxel() -> LiveObstacles {
        let mut live = LiveObstacles::new(
            odom(),
            bounds(),
            heights(),
            past_the_map(),
            square(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        let away = PlanarPose::new(-5.0, 0.0, 0.0).unwrap();
        let sensor_on_base = Transform::new([5.025, 0.025, 1.0], UnitQuaternion::IDENTITY).unwrap();
        live.insert_depth_frame(
            0,
            &vec![[0.0, 0.0, -0.7]].into(),
            away,
            sensor_on_base,
            PositiveFinite::parse(5.0).unwrap(),
        )
        .unwrap();
        live
    }

    // On grids of half the voxel's side, turned against the map, one column
    // marks exactly the cells whose squares share area with its square, each
    // share found apart from this code by clipping the cell against the square:
    // at a turn of 0.42237 rad, cell (101, 101), half under the square, among
    // them; at the pose (0.46, -0.42, 2.88), cell (418, 381), under it by
    // 0.85%, among them, and cell (415, 382), which the square never reaches,
    // not. Each set holds under a change of 1e-9 m in the square's side.
    #[test]
    fn a_column_marks_exactly_the_cells_its_square_overlaps() {
        let live = one_occupied_voxel();
        let half_a_voxel = PositiveFinite::parse(0.025).unwrap();
        let turned = (
            PlanarPose::new(0.0, 0.0, 0.42237).unwrap(),
            200,
            [-2.5, -2.5],
            vec![
                (99, 100),
                (99, 101),
                (99, 102),
                (100, 100),
                (100, 101),
                (100, 102),
                (101, 100),
                (101, 101),
                (101, 102),
            ],
        );
        let moved = (
            PlanarPose::new(0.46, -0.42, 2.88).unwrap(),
            800,
            [-10.0, -10.0],
            vec![
                (415, 381),
                (416, 381),
                (416, 382),
                (416, 383),
                (417, 381),
                (417, 382),
                (417, 383),
                (418, 381),
                (418, 382),
                (418, 383),
            ],
        );
        for (grid_from_map, size, origin, expected) in [turned, moved] {
            let geometry = GridGeometry::new(size, size, half_a_voxel, origin).unwrap();
            let layer = live.project(grid_from_map, geometry).unwrap();
            let lethal: BTreeSet<(u32, u32)> = geometry
                .cells()
                .filter(|&cell| layer.grid().cost(cell) == LETHAL)
                .map(|cell| (cell.x(), cell.y()))
                .collect();
            assert_eq!(lethal, expected.into_iter().collect(), "{grid_from_map:?}");
        }
    }

    // A cell that meets a square at a line or a point alone is not under it:
    // on a grid of 1 m cells, a square whose sides lie on cell boundaries
    // covers its own cells and not the cells beside it; a square turned an
    // eighth of a turn, its corners at the middles of cells' sides, covers the
    // five cells it shares area with and not the four whose corners touch it;
    // and one whose corner lies on a boundary between two cells' sides covers
    // the six cells it shares area with and not the cell its corner touches,
    // which only the grid's own axis parts from it.
    #[test]
    fn a_cell_that_meets_a_square_at_a_line_or_a_point_alone_is_not_under_it() {
        let geometry =
            GridGeometry::new(5, 5, PositiveFinite::parse(1.0).unwrap(), [0.0; 2]).unwrap();
        let cells = |corners| -> BTreeSet<(u32, u32)> {
            cells_overlapping(&geometry, corners)
                .unwrap()
                .map(|cell| (cell.x(), cell.y()))
                .collect()
        };
        let on_boundaries = [[1.0, 1.0], [3.0, 1.0], [3.0, 2.0], [1.0, 2.0]];
        assert_eq!(cells(on_boundaries), BTreeSet::from([(1, 1), (2, 1)]));
        let turned = [[1.5, 0.5], [2.5, 1.5], [1.5, 2.5], [0.5, 1.5]];
        assert_eq!(
            cells(turned),
            BTreeSet::from([(1, 0), (0, 1), (1, 1), (2, 1), (1, 2)])
        );
        let pointed = [[2.0, 0.5], [3.0, 1.5], [2.0, 2.5], [1.0, 1.5]];
        assert_eq!(
            cells(pointed),
            BTreeSet::from([(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)])
        );
    }

    // A square with a corner that is not finite overlaps no cell and is refused; a finite
    // placement whose corners lie past the largest double cells from the grid, on a grid of
    // 0.05 m cells, or past the grid, on a grid of 2 m cells, marks no cell, as does a
    // square standing on a corner at the origin of a grid of cells the least normal double
    // wide, which overlaps three of the grid's cells, and whose top corner alone lies past
    // the largest double cells up the grid's lattice, the corner neither side's normal is
    // drawn from; a map that knows no voxel places none, and its layer is unknown.
    #[test]
    fn a_placement_is_refused_only_where_a_corner_is_not_finite() {
        let live = one_occupied_voxel();
        let geometry = GridGeometry::new(40, 40, twentieth(), [-1.0, -1.0]).unwrap();
        for corner in [[f64::NAN, 0.0], [0.0, f64::INFINITY]] {
            let square = [corner, [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
            assert!(cells_overlapping(&geometry, square).is_none(), "{corner:?}");
        }
        let far = PlanarPose::new(f64::MAX, 0.0, 0.0).unwrap();
        let two_meters =
            GridGeometry::new(40, 40, PositiveFinite::parse(2.0).unwrap(), [-1.0, -1.0]).unwrap();
        for geometry in [geometry, two_meters] {
            let layer = live.project(far, geometry).unwrap();
            assert!(
                layer.grid().costs().iter().all(|&cost| cost == UNKNOWN),
                "{geometry:?}"
            );
        }
        let finest = GridGeometry::new(
            2,
            2,
            PositiveFinite::parse(f64::MIN_POSITIVE).unwrap(),
            [0.0; 2],
        )
        .unwrap();
        let standing = [[-2.0, 2.0], [0.0, 0.0], [2.0, 2.0], [0.0, 4.0]];
        assert_eq!(
            cells_overlapping(&finest, standing).map(Iterator::count),
            Some(0)
        );
        let empty = LiveObstacles::new(
            odom(),
            bounds(),
            heights(),
            past_the_map(),
            square(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        let layer = empty.project(far, geometry).unwrap();
        assert!(layer.grid().costs().iter().all(|&cost| cost == UNKNOWN));
    }

    /// The obstacle layer of `live` over a grid of `geometry`, the map placed at
    /// `grid_from_map`, by the plainest reading of the module's rule: each known voxel
    /// read on its own, its column gathered into a set of the known columns and, for an
    /// occupied voxel in the band, into a set of marked columns with the retained cells. Then
    /// each known column's cells free and each marked column's lethal, each column's square
    /// placed corner by corner through the pose, its cells collected
    /// ([`cells_overlapping_collected`]).
    fn layer_voxel_by_voxel(
        live: &LiveObstacles,
        grid_from_map: PlanarPose,
        geometry: GridGeometry,
    ) -> Result<CostGrid, PlacementNotFinite> {
        let mut known_columns = BTreeSet::new();
        let mut marked_columns = live.retained.clone();
        for key in live.map.known() {
            let [x, y, z] = live.map.center(key);
            let column = live
                .columns
                .cell_of([x, y])
                .expect("a voxel's center lies over its column");
            known_columns.insert(column);
            if live.map.is_occupied(key) && live.heights.is_obstacle(z) {
                marked_columns.insert(column);
            }
        }
        let mut grid = CostGrid::filled(geometry, UNKNOWN);
        for (columns, cost) in [(&known_columns, FREE), (&marked_columns, LETHAL)] {
            for &column in columns {
                let [x, y] = live.columns.center_of(column);
                let half = live.columns.resolution_m() * (0.5 - COLUMN_SQUARE_INSET);
                let square = [[-half, -half], [half, -half], [half, half], [-half, half]]
                    .map(|[dx, dy]| grid_from_map.apply([x + dx, y + dy]));
                let cells = cells_overlapping_collected(&geometry, square)
                    .ok_or(PlacementNotFinite { grid_from_map })?;
                for cell in cells {
                    grid.costs_mut()[geometry.index(cell)] = cost;
                }
            }
        }
        Ok(grid)
    }

    /// The cells of `geometry` whose squares overlap the parallelogram of `corners` by more
    /// than a line or a point, as [`cells_overlapping`] gives them, collected, each cell's
    /// overlap decided with the parallelogram's extent along each normal taken again.
    fn cells_overlapping_collected(
        geometry: &GridGeometry,
        corners: [[f64; 2]; 4],
    ) -> Option<Vec<Cell>> {
        if !all_finite(&corners) {
            return None;
        }
        let origin = geometry.origin();
        let resolution = geometry.resolution_m();
        let lattice = corners.map(|corner| [0, 1].map(|i| (corner[i] - origin[i]) / resolution));
        if !all_finite(&lattice) {
            return Some(Vec::new());
        }
        let cells_along = |axis: [f64; 2], size: u32| -> Option<RangeInclusive<u32>> {
            let [low, high] = extent_along(axis, &lattice);
            let first = low.floor().max(0.0);
            let last = (high.ceil() - 1.0).min(f64::from(size) - 1.0);
            (first <= last).then_some(first as u32..=last as u32)
        };
        let (Some(xs), Some(ys)) = (
            cells_along([1.0, 0.0], geometry.size_x()),
            cells_along([0.0, 1.0], geometry.size_y()),
        ) else {
            return Some(Vec::new());
        };
        let normals = [[0, 1], [1, 2]].map(|[from, to]| {
            let [dx, dy] = [0, 1].map(|i| lattice[to][i] - lattice[from][i]);
            [-dy, dx]
        });
        let overlaps = |x: u32, y: u32| {
            let (x, y) = (f64::from(x), f64::from(y));
            let cell = [[x, y], [x + 1.0, y], [x + 1.0, y + 1.0], [x, y + 1.0]];
            normals.iter().all(|&normal| {
                let [cell_low, cell_high] = extent_along(normal, &cell);
                let [low, high] = extent_along(normal, &lattice);
                cell_low < high && low < cell_high
            })
        };
        Some(
            xs.flat_map(|x| ys.clone().map(move |y| (x, y)))
                .filter(|&(x, y)| overlaps(x, y))
                .map(|(x, y)| geometry.cell(x, y).expect("an extent clamped to the grid"))
                .collect(),
        )
    }

    /// A drawn number from `low` to `high`.
    fn between(tc: &TestCase, low: f64, high: f64) -> f64 {
        tc.draw(gs::floats().min_value(low).max_value(high))
    }

    /// Live obstacles of drawn bounds, voxels and band, after drawn frames of drawn points
    /// from drawn sensors on drawn base poses, the points of a frame about a drawn spot, at
    /// heights in the band or anywhere from below the step to above the band, with drawn
    /// drops beside the drops the frames show, some in columns the map knows no voxel of.
    fn drawn_live_obstacles(tc: &TestCase) -> LiveObstacles {
        let voxel_m = tc.draw(gs::sampled_from([0.03, 0.05, 0.1].as_slice()));
        let voxels =
            |most: u8| f64::from(tc.draw(gs::integers::<u8>().min_value(1).max_value(most)));
        let min_obstacle_height_m = voxels(3) * voxel_m;
        let heights = ObstacleHeights::parse(ObstacleHeightsParams {
            min_obstacle_height_m,
            max_obstacle_height_m: min_obstacle_height_m + voxels(6) * voxel_m,
            max_step_down_m: voxels(4) * voxel_m,
            voxel_m: PositiveFinite::parse(voxel_m).unwrap(),
        })
        .unwrap();
        let low = [between(tc, -1.5, 0.0), between(tc, -1.5, 0.0)];
        let high = low.map(|at| at + between(tc, 0.0, 2.0));
        let bounds = Bounds {
            min: [low[0], low[1], between(tc, -0.6, -0.05)],
            max: [high[0], high[1], between(tc, 0.05, 0.8)],
        };
        let range = PositiveFinite::parse(between(tc, 0.5, 5.0)).unwrap();
        let mut live =
            LiveObstacles::new(odom(), bounds, heights, range, square(), NonZeroUsize::MIN)
                .unwrap();
        for _ in 0..tc.draw(gs::integers::<usize>().max_value(6)) {
            let base = PlanarPose::new(
                between(tc, low[0] - 0.5, high[0] + 0.5),
                between(tc, low[1] - 0.5, high[1] + 0.5),
                between(tc, -PI, PI),
            )
            .unwrap();
            let sensor_z = between(tc, 0.05, 1.0);
            let sensor_on_base = Transform::new(
                [between(tc, -0.3, 0.3), between(tc, -0.3, 0.3), sensor_z],
                UnitQuaternion::IDENTITY,
            )
            .unwrap();
            let (lowest, highest) = if tc.draw(gs::booleans()) {
                (heights.min_obstacle_height_m, heights.max_obstacle_height_m)
            } else {
                (-1.0, 0.8)
            };
            let spot = [
                between(tc, -1.5, 1.5),
                between(tc, -1.5, 1.5),
                between(tc, lowest, highest) - sensor_z,
            ];
            let spread = between(tc, 0.01, 1.0);
            let points: Vec<[f32; 3]> = (0..tc.draw(gs::integers::<usize>().max_value(120)))
                .map(|_| spot.map(|at| (at + between(tc, -spread, spread)) as f32))
                .collect();
            live.insert_depth_frame(0, &points.into(), base, sensor_on_base, past_the_map())
                .unwrap();
        }
        let columns = live.columns();
        for _ in 0..tc.draw(gs::integers::<usize>().max_value(6)) {
            let x = tc.draw(gs::integers::<u32>().max_value(columns.size_x() - 1));
            let y = tc.draw(gs::integers::<u32>().max_value(columns.size_y() - 1));
            live.retained.insert(columns.cell(x, y).unwrap());
        }
        live
    }

    /// A drawn projection of `live`'s map: the grid of its columns at the identity, the
    /// navigator's occupancy, in a quarter of the draws; else that grid or a grid of a drawn
    /// size, side and origin, at the identity, at a small move and turn, or at a move by
    /// any finite distance.
    fn drawn_projection(tc: &TestCase, live: &LiveObstacles) -> (PlanarPose, GridGeometry) {
        if tc.draw(gs::integers::<u8>().max_value(3)) == 0 {
            return (PlanarPose::IDENTITY, live.columns());
        }
        let geometry = if tc.draw(gs::booleans()) {
            live.columns()
        } else {
            let size = || tc.draw(gs::integers::<u32>().min_value(1).max_value(80));
            GridGeometry::new(
                size(),
                size(),
                PositiveFinite::parse(between(tc, 0.01, 0.3)).unwrap(),
                [between(tc, -2.5, 1.0), between(tc, -2.5, 1.0)],
            )
            .unwrap()
        };
        let reach = match tc.draw(gs::integers::<u8>().max_value(3)) {
            0 => return (PlanarPose::IDENTITY, geometry),
            1 | 2 => 1.0,
            _ => f64::MAX,
        };
        let grid_from_map = PlanarPose::new(
            between(tc, -reach, reach),
            between(tc, -reach, reach),
            between(tc, -PI, PI),
        )
        .unwrap();
        (grid_from_map, geometry)
    }

    // The layer of a projection is the plainest reading of the module's rule
    // (`layer_voxel_by_voxel`), cell for cell, and a placement is refused by both or by
    // neither: on drawn maps, voxels and bands after drawn frames and with drawn drops, on
    // the grid of the map's columns or a drawn grid, at the identity or at a drawn
    // placement.
    #[hegel::test(test_cases = 1000)]
    fn a_projection_is_the_plain_projection_cell_for_cell(tc: TestCase) {
        let live = drawn_live_obstacles(&tc);
        let (grid_from_map, geometry) = drawn_projection(&tc, &live);
        assert_eq!(
            live.project(grid_from_map, geometry)
                .map(|layer| layer.grid),
            layer_voxel_by_voxel(&live, grid_from_map, geometry),
        );
    }

    // The stop's points of the newest frame are its returns placed in the grid's frame and
    // seen from the base: the one return, at (0.025, 0.025) in the map's frame, placed a
    // quarter turn about (1, 0) and seen from a base at (0.975, 0) heading along x, stands at
    // (0, 0.025), and the stop reads the grid it is given with the base on it. Live obstacles
    // recentered over bounds that hold the return, and over bounds that do not, keep it, as
    // the monitor reads a source's points whatever its cost map holds; a frame of a source
    // the live obstacles do not read is refused and changes nothing.
    #[test]
    fn the_newest_frame_points_are_placed_and_kept() {
        let mut live = one_occupied_voxel();
        let free = CostGrid::filled(live.columns(), FREE);
        let grid_from_map = PlanarPose::new(1.0, 0.0, std::f64::consts::FRAC_PI_2).unwrap();
        let base = PlanarPose::new(0.975, 0.0, 0.0).unwrap();
        let poses = GridPoses {
            grid_from_map,
            base,
        };
        let occupied = live.occupied_seen_from(&free, poses);
        assert!(std::ptr::eq(occupied.grid, &free) && occupied.base == base);
        let seen = |live: &LiveObstacles| live.occupied_seen_from(&free, poses).points;
        let at_the_return = |points: &[[f64; 2]]| matches!(points, [[x, y]] if x.abs() < 1e-12 && (y - 0.025).abs() < 1e-12);
        let points = seen(&live);
        assert!(at_the_return(&points), "{points:?}");
        for min_x in [0.0, 2.0] {
            let moved = live
                .recentered(Bounds {
                    min: [min_x, -1.0, -0.5],
                    max: [min_x + 2.0, 1.0, 1.0],
                })
                .unwrap();
            assert!(at_the_return(&seen(&moved)), "{:?}", seen(&moved));
        }
        let away = PlanarPose::new(-5.0, 0.0, 0.0).unwrap();
        let elsewhere = Transform::new([5.5, 0.5, 1.0], UnitQuaternion::IDENTITY).unwrap();
        let refused = live
            .insert_depth_frame(
                1,
                &vec![[0.0, 0.0, -0.7]].into(),
                away,
                elsewhere,
                PositiveFinite::parse(5.0).unwrap(),
            )
            .unwrap_err();
        assert_eq!(
            refused,
            UnknownSource {
                index: 1,
                sources: 1
            }
        );
        assert_eq!(seen(&live), points);
        let lethal = |live: &LiveObstacles| {
            let layer = live.project(PlanarPose::IDENTITY, live.columns()).unwrap();
            layer.grid().costs().to_vec()
        };
        assert_eq!(lethal(&live), lethal(&one_occupied_voxel()));
    }

    // A frame's newest points are its returns' own places on the floor's plane whose heights
    // lie in the band, both ends included, as the monitor keeps a point: of four returns
    // over (0.01, 0.04), off its column's center, at 0.075 m, just above 0.1 m, at 0.5 m and
    // at 0.525 m, the two between the band's ends, the one at 0.5 m among them, which lies in
    // the voxel above the band and marks no cell.
    #[test]
    fn the_newest_points_are_the_returns_in_the_band_where_they_stand() {
        let mut live = LiveObstacles::new(
            odom(),
            bounds(),
            heights(),
            past_the_map(),
            square(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        let away = PlanarPose::new(-5.0, 0.0, 0.0).unwrap();
        let sensor_on_base = Transform::new([5.01, 0.04, 1.0], UnitQuaternion::IDENTITY).unwrap();
        live.insert_depth_frame(
            0,
            &vec![
                [0.0, 0.0, -0.925],
                [0.0, 0.0, -0.9],
                [0.0, 0.0, -0.5],
                [0.0, 0.0, -0.475],
            ]
            .into(),
            away,
            sensor_on_base,
            PositiveFinite::parse(5.0).unwrap(),
        )
        .unwrap();
        let points = &live.newest_points[0];
        assert_eq!(points.len(), 2, "{points:?}");
        for &[x, y] in points {
            assert!(
                (x - 0.01).abs() < 1e-12 && (y - 0.04).abs() < 1e-12,
                "{points:?}"
            );
        }
        let layer = live.project(PlanarPose::IDENTITY, live.columns()).unwrap();
        let lethal = layer.grid().costs().iter().filter(|&&cost| cost == LETHAL);
        assert_eq!(lethal.count(), 1);
    }

    // A grid whose last cells end inside a column's square marks the one cell
    // of the square it holds, (19, 19); a grid that ends a sliver before the
    // square, the square within the cell past its last, marks none, every
    // cell unknown.
    #[test]
    fn a_grid_that_ends_at_a_column_marks_only_the_cells_it_holds() {
        let live = one_occupied_voxel();
        let through = GridGeometry::new(20, 20, twentieth(), [-0.975, -0.975]).unwrap();
        let layer = live.project(PlanarPose::IDENTITY, through).unwrap();
        let lethal: Vec<Cell> = through
            .cells()
            .filter(|&cell| layer.grid().cost(cell) == LETHAL)
            .collect();
        assert_eq!(lethal, vec![through.cell(19, 19).unwrap()]);
        let before = GridGeometry::new(20, 20, twentieth(), [-1.0, -1.0]).unwrap();
        let layer = live.project(PlanarPose::IDENTITY, before).unwrap();
        assert!(layer.grid().costs().iter().all(|&cost| cost == UNKNOWN));
    }

    #[test]
    fn heights_want_numbers_a_band_above_the_floor_and_a_step() {
        assert!(matches!(
            ObstacleHeights::parse(ObstacleHeightsParams {
                min_obstacle_height_m: f64::NAN,
                max_obstacle_height_m: 0.5,
                max_step_down_m: 0.1,
                voxel_m: twentieth()
            }),
            Err(ObstacleHeightsError::NotFinite { .. })
        ));
        assert_eq!(
            ObstacleHeights::parse(ObstacleHeightsParams {
                min_obstacle_height_m: 0.0,
                max_obstacle_height_m: 0.5,
                max_step_down_m: 0.1,
                voxel_m: twentieth()
            }),
            Err(ObstacleHeightsError::FloorBand(0.0))
        );
        assert!(matches!(
            ObstacleHeights::parse(ObstacleHeightsParams {
                min_obstacle_height_m: 0.5,
                max_obstacle_height_m: 0.5,
                max_step_down_m: 0.1,
                voxel_m: twentieth()
            }),
            Err(ObstacleHeightsError::Inverted { .. })
        ));
        assert_eq!(
            ObstacleHeights::parse(ObstacleHeightsParams {
                min_obstacle_height_m: 0.1,
                max_obstacle_height_m: 0.5,
                max_step_down_m: 0.0,
                voxel_m: twentieth()
            }),
            Err(ObstacleHeightsError::StepDown(0.0))
        );
        let heights = heights();
        assert!(heights.is_obstacle(0.1) && heights.is_obstacle(0.5));
        assert!(!heights.is_obstacle(0.075) && !heights.is_obstacle(0.525));
        assert_eq!(heights.step_plane_z(), -0.1);
    }

    // A ray down from above the floor reads the floor's plane where its line
    // crosses it: past, for a return or a ray with no return that ends below
    // the step's plane, and short, for a return above the floor's plane, the
    // crossing then beyond the return along the ray.
    #[test]
    fn a_ray_down_reads_the_floor_plane_where_its_line_crosses_it() {
        let origin = [0.0, 0.0, 1.0];
        let step_z = -0.5;
        for (reading, read) in [
            (Reading::Return([4.0, 2.0, -1.0]), FloorRead::Past),
            (Reading::NoReturn([4.0, 2.0, -1.0]), FloorRead::Past),
            (Reading::Return([1.0, 0.5, 0.5]), FloorRead::Short),
        ] {
            assert_eq!(
                read_through_floor(origin, reading, step_z),
                Some(([2.0, 1.0], read)),
                "{reading:?}"
            );
        }
    }

    // A return on the floor or within the step below it, a ray with no return
    // that ends above the step's plane, a ray that points level or up, a sensor
    // at or below the floor and a reading that is not a number read nothing of
    // the floor's plane.
    #[test]
    fn a_ray_that_reads_neither_past_the_step_nor_above_the_floor_reads_nothing() {
        let origin = [0.0, 0.0, 1.0];
        let step_z = -0.5;
        for reading in [
            Reading::Return([2.0, 0.0, 0.0]),
            Reading::Return([2.0, 0.0, -0.5]),
            Reading::NoReturn([2.0, 0.0, -0.2]),
            Reading::Return([1.0, 0.0, 1.0]),
            Reading::Return([1.0, 0.0, 1.5]),
            Reading::Return([f64::NAN, 0.0, f64::NAN]),
            Reading::NoReturn([f64::NAN; 3]),
        ] {
            assert_eq!(
                read_through_floor(origin, reading, step_z),
                None,
                "{reading:?}"
            );
        }
        for below in [0.0, -0.2] {
            assert_eq!(
                read_through_floor([0.0, 0.0, below], Reading::Return([1.0, 0.0, -1.0]), step_z),
                None
            );
        }
    }

    // A return at or above the step's plane stands in its column; one below it,
    // a ray with no return and a reading that is not a number stand nowhere.
    #[test]
    fn a_surface_stands_where_a_return_lies_at_or_above_the_step_plane() {
        let step_z = -0.1;
        assert_eq!(
            surface_at(Reading::Return([1.0, 2.0, 0.0]), step_z),
            Some([1.0, 2.0])
        );
        assert_eq!(
            surface_at(Reading::Return([1.0, 2.0, -0.1]), step_z),
            Some([1.0, 2.0])
        );
        assert_eq!(
            surface_at(Reading::Return([1.0, 2.0, 0.4]), step_z),
            Some([1.0, 2.0])
        );
        for reading in [
            Reading::Return([1.0, 2.0, -0.2]),
            Reading::NoReturn([1.0, 2.0, 0.0]),
            Reading::Return([1.0, 2.0, f64::NAN]),
        ] {
            assert_eq!(surface_at(reading, step_z), None, "{reading:?}");
        }
    }

    // A column is a drop where at least three rays of a frame read past the
    // step's plane through it, more than returned short and stand in it
    // together: two past alone, or as many short or standing as past, marks
    // none.
    #[test]
    fn a_drop_needs_three_rays_past_outnumbering_those_short_and_standing() {
        let votes = |past: u32, short: u32, surfaces: u32| {
            FloorVotes {
                past,
                short,
                surfaces,
                ..Default::default()
            }
            .confirm_crossing()
        };
        assert!(!votes(2, 0, 0) && !votes(3, 3, 0) && !votes(5, 0, 5) && !votes(4, 2, 2));
        assert!(votes(3, 0, 0) && votes(3, 2, 0) && votes(5, 2, 2) && votes(9, 0, 8));
        let mut counted = FloorVotes::default();
        for read in [FloorRead::Past, FloorRead::Short, FloorRead::Past] {
            counted.count(read);
        }
        assert_eq!(
            counted,
            FloorVotes {
                past: 2,
                short: 1,
                ..Default::default()
            }
        );
    }

    // A height of the band off the voxels names the whole values either side of
    // it, and one within the floor's voxels names the least it may be, while the
    // step, a plane the rays read, takes any height above the floor; live
    // obstacles keep a map of the voxels the heights judge.
    #[test]
    fn the_band_heights_are_whole_voxels_of_the_map() {
        let refused = ObstacleHeights::parse(ObstacleHeightsParams {
            min_obstacle_height_m: 0.12,
            max_obstacle_height_m: 0.5,
            max_step_down_m: 0.1,
            voxel_m: twentieth(),
        })
        .unwrap_err();
        let ObstacleHeightsError::NotWholeVoxels {
            name,
            lower_m,
            upper_m,
            ..
        } = refused
        else {
            panic!("{refused:?}");
        };
        assert_eq!(name, "min_obstacle_height_m");
        assert!((lower_m - 0.1).abs() < 1e-12 && (upper_m - 0.15).abs() < 1e-12);
        assert_eq!(
            ObstacleHeights::parse(ObstacleHeightsParams {
                min_obstacle_height_m: 0.05,
                max_obstacle_height_m: 0.5,
                max_step_down_m: 0.1,
                voxel_m: PositiveFinite::parse(0.1).unwrap()
            }),
            Err(ObstacleHeightsError::WithinTheFloorVoxels {
                name: "min_obstacle_height_m",
                height_m: 0.05,
                voxel_m: 0.1,
            })
        );
        for step_m in [0.03, 0.12] {
            assert!(
                ObstacleHeights::parse(ObstacleHeightsParams {
                    min_obstacle_height_m: 0.1,
                    max_obstacle_height_m: 0.5,
                    max_step_down_m: step_m,
                    voxel_m: twentieth()
                })
                .is_ok()
            );
        }
        let whole = heights();
        let live = LiveObstacles::new(
            odom(),
            bounds(),
            whole,
            past_the_map(),
            square(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        assert_eq!(live.columns().resolution_m(), 0.05);
        assert_eq!(live.columns().origin(), [-1.0, -1.0]);
        let moved = live
            .recentered(Bounds {
                min: [0.0, -1.0, -0.5],
                max: [2.0, 1.0, 1.0],
            })
            .unwrap();
        assert_eq!(moved.columns().origin(), [0.0, -1.0]);
    }

    // A map of more columns on an axis than a cost grid's axis holds keeps no
    // live obstacles, and live obstacles take no bounds of so many columns:
    // each is refused, naming the map's columns.
    #[test]
    fn a_map_of_more_columns_an_axis_than_a_grid_holds_is_refused() {
        let tenth = PositiveFinite::parse(0.1).unwrap();
        let half_m = f64::from(MAX_AXIS_CELLS / 2 + 1) * tenth.get();
        let long = Bounds {
            min: [-half_m, 0.0, -0.5],
            max: [half_m, 0.05, 1.0],
        };
        let heights = ObstacleHeights::parse(ObstacleHeightsParams {
            min_obstacle_height_m: 0.1,
            max_obstacle_height_m: 0.5,
            max_step_down_m: 0.1,
            voxel_m: tenth,
        })
        .unwrap();
        let too_many = |refused: LiveObstaclesError| {
            assert!(
                matches!(
                    refused,
                    LiveObstaclesError::TooManyColumns { size_x, size_y: 1 }
                        if size_x > MAX_AXIS_CELLS
                ),
                "{refused:?}"
            );
        };
        too_many(
            LiveObstacles::new(
                odom(),
                long,
                heights,
                past_the_map(),
                square(),
                NonZeroUsize::MIN,
            )
            .unwrap_err(),
        );
        let live = LiveObstacles::new(
            odom(),
            bounds(),
            heights,
            past_the_map(),
            square(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        too_many(live.recentered(long).unwrap_err());
    }

    // Columns of voxels 1e35 m wide reach past single precision's range: a
    // map whose first column starts past it, at 1e39 m, and one whose column
    // starts below f32::MAX and ends past it, give no grid of columns, each
    // refused saying what to give; a map at 1e37 m gives one.
    #[test]
    fn columns_past_single_precision_are_refused() {
        let side = PositiveFinite::parse(1e35).unwrap();
        let columns_at = |x: f64| {
            let one_voxel = Bounds {
                min: [x, 0.0, 0.0],
                max: [x, 0.0, 0.0],
            };
            columns_of(&VoxelMap::new(FrameName::parse("odom").unwrap(), side, one_voxel).unwrap())
        };
        for x in [1e39, 3.4025e38] {
            let refused = columns_at(x).unwrap_err();
            assert!(
                matches!(refused, LiveObstaclesError::ColumnsPastSinglePrecision(_))
                    && refused
                        .to_string()
                        .starts_with("the bounds put a corner of the map's columns at")
                    && refused
                        .to_string()
                        .ends_with("give bounds nearer the map's origin or smaller voxels"),
                "{refused:?}"
            );
        }
        assert!(columns_at(1e37).is_ok());
    }

    /// The live obstacles over [`bounds`] whose returns mark within
    /// `obstacle_max_range_m` of their sensor in the plane, after one depth
    /// frame of `points` from a sensor at `sensor` in the map's frame, its axes
    /// the map's, the base off the map.
    fn seen_within(
        obstacle_max_range_m: f64,
        sensor: [f64; 3],
        points: &[[f32; 3]],
    ) -> LiveObstacles {
        let range = PositiveFinite::parse(obstacle_max_range_m).unwrap();
        let mut live = LiveObstacles::new(
            odom(),
            bounds(),
            heights(),
            range,
            square(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        let away = PlanarPose::new(-5.0, 0.0, 0.0).unwrap();
        let [x, y, z] = sensor;
        let sensor_on_base = Transform::new([x + 5.0, y, z], UnitQuaternion::IDENTITY).unwrap();
        live.insert_depth_frame(
            0,
            &points.to_vec().into(),
            away,
            sensor_on_base,
            past_the_map(),
        )
        .unwrap();
        live
    }

    /// The lethal columns of `live` on the grid of its columns.
    fn lethal_columns(live: &LiveObstacles) -> Vec<(u32, u32)> {
        let layer = live.project(PlanarPose::IDENTITY, live.columns()).unwrap();
        live.columns()
            .cells()
            .filter(|&cell| layer.grid().cost(cell) == LETHAL)
            .map(|cell| (cell.x(), cell.y()))
            .collect()
    }

    // A return marks within the obstacle range by its distance from the sensor's origin in
    // the plane, the range included, as the obstacle layer keeps a point: a return in the
    // band 1 m from the sensor in the plane and 1.18 m in 3-D marks its column, (22, 20),
    // with a range of 1 m, and no column with a range a nanometer shorter. The stop reads
    // the return as one of the source's newest points with either range.
    #[test]
    fn a_return_marks_within_the_obstacle_range_by_its_distance_in_the_plane() {
        let sensor = [-0.875, 0.025, 0.9];
        let ahead = [[1.0, 0.0, -0.625]];
        let at_the_range = seen_within(1.0, sensor, &ahead);
        assert_eq!(lethal_columns(&at_the_range), vec![(22, 20)]);
        let just_short = seen_within(1.0 - 1e-9, sensor, &ahead);
        assert_eq!(lethal_columns(&just_short), Vec::new());
        for live in [at_the_range, just_short] {
            assert_eq!(live.newest_points[0].len(), 1, "{:?}", live.newest_points);
        }
    }

    // Rays vote for a drop only where their readings lie within the obstacle range by
    // their distance in the plane: three returns of a floor 0.325 m down, 1 m from a sensor
    // 0.3 m up in the plane and 1.18 m in 3-D, read past the step's plane where their line
    // crosses the floor's plane, column (12, 20), and at the hit, (22, 20),
    // and none with a range a nanometer shorter.
    #[test]
    fn rays_vote_for_a_drop_only_within_the_obstacle_range_in_the_plane() {
        let sensor = [-0.875, 0.025, 0.3];
        let lower_floor = [[1.0, 0.0, -0.625]; 3];
        assert_eq!(
            lethal_columns(&seen_within(1.0, sensor, &lower_floor)),
            vec![(12, 20), (22, 20)]
        );
        assert_eq!(
            lethal_columns(&seen_within(1.0 - 1e-9, sensor, &lower_floor)),
            Vec::new()
        );
    }

    #[test]
    fn isolated_lower_returns_need_a_confirmed_crossing_and_their_own_majority() {
        let sensor = [-0.875, 0.025, 0.3];
        let down = [1.0, 0.0, -0.625];
        let across = [1.5, 0.0, -0.9375];
        let floor = [1.0, 0.0, -0.3];
        let lip = [0.48, 0.0, -0.3];
        let marks = |points: &[[f32; 3]]| lethal_columns(&seen_within(2.0, sensor, points));
        assert_eq!(marks(&[down, down, across]), [(12, 20)]);
        assert_eq!(marks(&[down, down, down, floor, floor, floor]), [(12, 20)]);
        assert!(marks(&[down, down, down, lip, lip, lip]).is_empty());
        assert_eq!(marks(&[down, down, down]), [(12, 20), (22, 20)]);
    }

    #[test]
    fn a_measured_wall_needs_three_hits_beside_a_confirmed_lower_surface() {
        let sensor = [-0.875, 0.025, 0.3];
        let marks = |count| {
            // All low rays cross the floor at the same point.
            let mut points = vec![[1.0, 0.0, -0.625]; 3];
            points.extend([[1.05, 0.0, -0.3]; 3]);
            points.extend([[1.10, 0.0, -0.3]; 3]);
            points.extend([[1.10, 0.0, -0.6875]; 3]);
            points.extend(std::iter::repeat_n([1.05, 0.0, -0.65625], count));
            lethal_columns(&seen_within(2.0, sensor, &points))
        };
        assert_eq!(marks(2), [(12, 20), (22, 20)]);
        assert_eq!(marks(3), [(12, 20), (22, 20), (23, 20)]);
    }

    #[test]
    fn a_hit_in_the_crossing_column_can_support_a_wall() {
        let sensor = [-0.875, 0.025, 0.8];
        let mut points = vec![[0.11, 0.0, -1.0]; 3];
        points.extend([[0.15, 0.0, -0.8]; 3]);
        points.extend([[0.15, 0.0, -1.25]; 3]);
        assert_eq!(
            lethal_columns(&seen_within(2.0, sensor, &points)),
            [(4, 20), (5, 20)]
        );
    }

    #[test]
    fn upper_wall_returns_do_not_hide_a_measured_drop_in_the_same_column() {
        let marks = |z| {
            let mut points = vec![[1.0, 0.0, -0.625]; 3];
            points.extend([[1.0, 0.0, z]; 3]);
            lethal_columns(&seen_within(2.0, [-0.875, 0.025, 0.3], &points))
        };
        assert_eq!(marks(-0.375), [(12, 20), (22, 20)]);
        assert_eq!(marks(-0.31), [(12, 20)]);
    }

    #[test]
    fn a_wall_can_run_across_the_view() {
        let mut points = vec![[1.0, 0.0, -0.625]; 3];
        points.extend([[1.0, 0.05, -0.625]; 3]);
        points.extend([[1.0, 0.05, -0.3]; 3]);
        assert_eq!(
            lethal_columns(&seen_within(2.0, [-0.875, 0.025, 0.3], &points)),
            [(12, 20), (22, 20), (22, 21)]
        );
    }

    #[test]
    fn upper_wall_readings_need_an_unbroken_connection_to_a_drop() {
        let marks =
            |points: &[[f32; 3]]| lethal_columns(&seen_within(2.0, [-0.875, 0.025, 0.3], points));
        let mut points = vec![[0.675, 0.0, -0.375]; 3];
        points.extend([[0.7375, 0.0, -0.375]; 3]);
        assert!(marks(&points).is_empty());
        points.extend([[1.0, 0.0, -0.625]; 3]);
        assert_eq!(marks(&points), [(12, 20), (13, 20), (14, 20), (22, 20)]);
        points.push([0.54, 0.0, -0.3]);
        assert_eq!(marks(&points), [(12, 20), (22, 20)]);
    }

    #[test]
    fn an_upper_wall_can_hide_the_bottom_until_a_landing_is_visible() {
        let marks =
            |points: &[[f32; 3]]| lethal_columns(&seen_within(2.0, [-0.875, 0.025, 0.3], points));
        let wall = [1., 0., -0.375];
        let top = [1., 0., -0.3];
        let mut points = vec![top, top, top, wall, wall];
        assert!(marks(&points).is_empty());
        points.push(wall);
        assert_eq!(marks(&points), [(18, 20)]);
        points.push([1.05, 0., -0.375]);
        assert_eq!(marks(&points), [(18, 20)]);
        points.push([0.9, 0., -0.375]);
        assert!(marks(&points).is_empty());
    }

    /// Count crossings and lower hits in separate passes over an ordered map.
    fn drops_by_ordered_votes(
        live: &LiveObstacles,
        origin: [f64; 3],
        readings: &[Reading],
    ) -> BTreeSet<Cell> {
        let step_z = live.heights.step_plane_z();
        let mut votes: BTreeMap<Cell, FloorVotes> = BTreeMap::new();
        let mut walls = Vec::new();
        let within_range = readings
            .iter()
            .filter(|&&reading| live.within_obstacle_range(origin, reading));
        for &reading in within_range {
            if let Reading::Return([x, y, z]) = reading
                && z >= step_z
                && let Some(cell) = live.columns.cell_of([x, y])
            {
                let v = votes.entry(cell).or_default();
                v.surfaces += 1;
                if z >= -live.columns.resolution_m() / 2. {
                    v.level += 1;
                }
            }
            if let Reading::Return(end) = reading
                && (step_z..-live.columns.resolution_m() / 2.).contains(&end[2])
                && let Some((at, FloorRead::Past)) = read_through_floor(origin, reading, 0.)
                && let Some(cell) = live.columns.cell_of(at)
            {
                if let Some(hit) = live.columns.cell_of([end[0], end[1]]) {
                    walls.push((cell, hit));
                }
                votes.entry(cell).or_default().shallow += 1;
            }
            if let Some((crossing, read)) = read_through_floor(origin, reading, step_z)
                && let Some(cell) = live.columns.cell_of(crossing)
            {
                votes.entry(cell).or_default().count(read);
            }
        }
        let mut drops: BTreeSet<_> = votes
            .iter()
            .filter(|(_, votes)| votes.confirm_crossing())
            .map(|(&cell, _)| cell)
            .collect();
        let mut hits = BTreeMap::new();
        for &reading in readings {
            let Reading::Return([x, y, z]) = reading else {
                continue;
            };
            if z >= step_z || !live.within_obstacle_range(origin, reading) {
                continue;
            }
            if let Some((at, FloorRead::Past)) = read_through_floor(origin, reading, step_z)
                && let Some(lip) = live.columns.cell_of(at)
                && drops.contains(&lip)
                && let Some(bottom) = live.columns.cell_of([x, y])
            {
                *hits.entry(bottom).or_insert(0u32) += 1;
            }
        }
        for (&bottom, &count) in &hits {
            let evidence = votes.get(&bottom).copied().unwrap_or_default();
            if count >= 3 && count > evidence.short + evidence.level {
                drops.insert(bottom);
            }
        }
        for (cell, hit) in walls {
            let between =
                |v: u32, h: u32, c: u32| v.abs_diff(h) <= 2 && (h.min(c)..=h.max(c)).contains(&v);
            let landing = votes.iter().any(|(&other, v)| {
                other != hit
                    && v.level < v.surfaces
                    && between(other.x(), hit.x(), cell.x())
                    && between(other.y(), hit.y(), cell.y())
            });
            if votes[&hit].level >= 3 && !landing {
                let v = votes.get_mut(&cell).unwrap();
                v.wall += 1;
                if v.surfaces == 0 && v.wall >= 3 && v.wall > v.short {
                    drops.insert(cell);
                }
            }
        }
        let touches = |cell: Cell, drops: &BTreeSet<Cell>| {
            drops
                .iter()
                .any(|d| cell.x().abs_diff(d.x()) + cell.y().abs_diff(d.y()) == 1)
        };
        loop {
            let count = drops.len();
            for (&cell, v) in &votes {
                if v.surfaces == 0 && v.shallow >= 3 && v.shallow > v.short && touches(cell, &drops)
                {
                    drops.insert(cell);
                }
            }
            if drops.len() == count {
                break;
            }
        }
        let edge: Vec<_> = hits
            .into_iter()
            .filter(|&(cell, count)| count >= 3 && touches(cell, &drops))
            .map(|(cell, _)| cell)
            .collect();
        drops.extend(edge);
        drops
    }

    /// Each coordinate of `points` as its bits.
    fn bits(points: &[[f64; 2]]) -> Vec<[u64; 2]> {
        points.iter().map(|point| point.map(f64::to_bits)).collect()
    }

    // Drawn frames of a sensor on a base over the map, at a drawn obstacle range, whose
    // points stand on the floor, in the band, above it, below the step's plane and past the
    // map, inside the base's outline and outside it, each repeated a drawn number of times,
    // as the neighbor pixels of a depth frame read one surface. Each frame gives the drops
    // that its votes, counted in an ordered map, give, and keeps as the source's newest
    // points its returns in the band outside the outline and then the center of each drop
    // outside it, in the order of the cells, bit for bit, whatever the order in which the
    // map of the votes gives its columns.
    #[hegel::test(test_cases = 50)]
    fn a_frame_gives_the_drops_of_its_votes_counted_in_order(tc: TestCase) {
        let obstacle_max_range_m: f64 = tc.draw(gs::floats().min_value(0.5).max_value(3.0));
        let mut live = LiveObstacles::new(
            odom(),
            bounds(),
            heights(),
            PositiveFinite::parse(obstacle_max_range_m).unwrap(),
            square(),
            NonZeroUsize::MIN,
        )
        .unwrap();
        let [x, y]: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-0.5).max_value(0.5)));
        let yaw: f64 = tc.draw(gs::floats().min_value(-3.1).max_value(3.1));
        let base = PlanarPose::new(x, y, yaw).unwrap();
        let [x, y]: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-0.2).max_value(0.2)));
        let z: f64 = tc.draw(gs::floats().min_value(0.2).max_value(0.9));
        let sensor_on_base = Transform::new([x, y, z], UnitQuaternion::IDENTITY).unwrap();
        let sensor = base.to_transform().compose(&sensor_on_base);
        let to_sensor = sensor.inverse();
        let mut points = Vec::new();
        for _ in 0..tc.draw(gs::integers::<usize>().max_value(25)) {
            let [x, y]: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-1.3).max_value(1.3)));
            let z: f64 = tc.draw(gs::floats().min_value(-0.5).max_value(0.8));
            let point = to_sensor.apply([x, y, z]);
            for _ in 0..tc.draw(gs::integers::<usize>().min_value(1).max_value(4)) {
                let nudge: [f64; 3] =
                    tc.draw(gs::arrays(gs::floats().min_value(-0.001).max_value(0.001)));
                points.push(std::array::from_fn(|i| (point[i] + nudge[i]) as f32));
            }
        }
        let on_base: Vec<[f64; 2]> = points
            .iter()
            .map(|point| on_the_floor(sensor_on_base.apply(point.map(f64::from))))
            .collect();
        let max_range_m = PositiveFinite::parse(2.0).unwrap();
        let frame = odom();
        let readings: Vec<Reading> = Scan {
            frame: &frame,
            sensor,
            points: &points,
            max_range_m,
        }
        .readings()
        .collect();
        let drops = drops_by_ordered_votes(&live, sensor.position(), &readings);
        let mut newest_points: Vec<[f64; 2]> = readings
            .iter()
            .zip(&on_base)
            .filter(|(_, on_base)| !live.footprint.outline_holds(**on_base))
            .filter_map(|(reading, _)| match *reading {
                Reading::Return([x, y, z]) if live.heights.is_obstacle(z) => Some([x, y]),
                _ => None,
            })
            .collect();
        newest_points.extend(
            drops
                .iter()
                .map(|&column| live.columns.center_of(column))
                .filter(|&center| !live.footprint.outline_holds(base.apply_inverse(center))),
        );
        live.insert(0, &points, &on_base, sensor, base, max_range_m);
        assert_eq!(live.retained, drops);
        assert_eq!(bits(&live.newest_points[0]), bits(&newest_points));
    }
}
