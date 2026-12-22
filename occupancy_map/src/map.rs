//! The voxel map: a bounded grid of OctoMap log-odds, a voxel no ray has
//! reached unknown, a scan inserted point by point by the label a filter
//! gives each, by the rules of MoveIt's point cloud updater (moveit2 2.15.2
//! `PointCloudOctomapUpdater::cloudMsgCallback`), and the voxels a collision
//! object intersects cleared.

use collision_geometry::gjk::Support;
use collision_geometry::shapes::{PlacedMesh, PlacedShape};
use control_core::positive_finite::PositiveFinite;
use frame_tree::FrameName;
use frame_tree::Transform;
use nalgebra::{Point3, Vector3};
use rustc_hash::FxHashSet;

use crate::grid::Grid;
use crate::key::{Key, TREE_VOXELS, VoxelSize};
use crate::ray::walk_ray;
use crate::scan_updates::{ScanUpdate, ScanUpdates};
use crate::sensor_model::{SensorModel, occupied};

/// The most voxels a map holds, a gibibyte of log-odds and a quarter of a
/// gibibyte of the bytes of an insert (`ScanUpdates`): a map that fits in
/// memory.
const MAX_VOXELS: usize = 1 << 28;

/// The distance within which a shape touches a voxel's box: ten times the gap at which
/// GJK counts two bodies as touching, 1e-10 m. GJK measures a face that touches a voxel's
/// face as a gap of rounding, 2e-17 m for a box from 10 cm on a grid of 10 cm voxels, and
/// no inside test can place a point on the surface.
pub const TOUCH_M: f64 = 1e-9;

/// How far beyond the bounds of a shape, and of a mesh's triangle, a voxel's box is
/// measured against it: twice `TOUCH_M`, so a voxel `TOUCH_M` away lies well within it
/// past the rounding of a coordinate divided by the voxel size, 1e-13 m at the edge of a
/// tree of 2 cm voxels.
const REACH_M: f64 = 2.0 * TOUCH_M;

/// The region a map holds, in its frame: the voxels from the one holding
/// `min` to the one holding `max`, both included.
#[derive(Clone, Copy)]
pub struct Bounds {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// Why a map cannot be built.
#[derive(Debug, thiserror::Error)]
pub enum MapError {
    #[error(
        "the bounds' corner {corner:?} lies outside the voxel tree, which holds {TREE_VOXELS} \
         voxels from the origin on each side of each axis, {reach_m} m at {voxel_m} m voxels: \
         give bounds within {reach_m} m of the origin or use larger voxels"
    )]
    OutsideTree {
        corner: [f64; 3],
        voxel_m: f64,
        reach_m: f64,
    },
    #[error(
        "the bounds' minimum {min:?} lies above their maximum {max:?} on an axis: give the \
         lower corner as the minimum"
    )]
    Inverted { min: [f64; 3], max: [f64; 3] },
    #[error(
        "the bounds hold {voxels} voxels, more than the {MAX_VOXELS} a map holds: use larger \
         voxels or smaller bounds"
    )]
    TooLarge { voxels: u128 },
}

/// Why a scan does not go into a map: it, or a shape it cuts out, stands in
/// another frame than the map's.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum InsertError {
    #[error(
        "the scan's sensor stands in frame \"{scan}\" and the map is in \"{map}\": give the \
         sensor's pose in \"{map}\""
    )]
    ScanFrame { scan: FrameName, map: FrameName },
    #[error(
        "a scan's filter stands in frame \"{filter}\" and the map is in \"{map}\": place \
         the filter in \"{map}\""
    )]
    FilterFrame { filter: FrameName, map: FrameName },
}

/// What a filter makes of a point of a scan, as MoveIt's updaters label each point or
/// pixel (moveit2 2.15.2, `mesh_filter_base.hpp` 72-79, and the labels of
/// `point_containment_filter::ShapeMask`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointLabel {
    /// What the sensor sees, MoveIt's background: the point marks its voxel, and its ray
    /// clears.
    Hit,
    /// The robot, or an object the scan cuts out, seeing itself, MoveIt's model and
    /// far-clip labels: the point's voxel takes the lowest log-odds, and its ray clears.
    CutOut,
    /// A point the filter leaves out, MoveIt's shadow and near-clip labels: it marks and
    /// clears nothing.
    Ignored,
}

/// A filter of a scan's points that labels each: what the scan's sensor reads of the
/// robot's own body, and of the objects the scan cuts out.
pub trait ScanFilter {
    /// The frame the filter stands in.
    fn frame(&self) -> &FrameName;

    /// The label of each of `points`, in their order: the points of a scan in its
    /// sensor's frame, whose sensor stands at `sensor` in the filter's frame.
    fn labels(&self, sensor: &Transform, points: &[[f32; 3]]) -> Vec<PointLabel>;
}

/// The box of one voxel, as GJK measures it.
pub struct VoxelBox {
    center: Point3<f64>,
    half: f64,
}

impl VoxelBox {
    /// The center and the radius of the sphere through the box's corners.
    pub fn bounding_sphere(&self) -> (Point3<f64>, f64) {
        (self.center, self.half * 3.0_f64.sqrt())
    }
}

impl Support for VoxelBox {
    fn core_support(&self, dir: &Vector3<f64>) -> Point3<f64> {
        self.center + dir.map(|d| if d < 0.0 { -self.half } else { self.half })
    }
}

/// The corners of the box from `min` to `max` grown by `REACH_M` on each side.
fn reach((min, max): (Point3<f64>, Point3<f64>)) -> ([f64; 3], [f64; 3]) {
    (
        min.map(|c| c - REACH_M).into(),
        max.map(|c| c + REACH_M).into(),
    )
}

/// What `VoxelMap::mesh_intersecting` knows of a voxel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    /// Not yet measured.
    Unknown,
    /// Gathered into the region being joined.
    Joined,
    /// A triangle of the mesh touches its box.
    Surface,
    /// Its box lies wholly inside the mesh.
    Inside,
    /// Its box lies wholly outside the mesh.
    Outside,
}

/// The storage indices of `grid` of the region of `Unknown` cells joined by their
/// faces to the one at `start`, each marked `Joined` in `cells`.
fn join_region(grid: &Grid, start: usize, cells: &mut [Cell]) -> Vec<usize> {
    let mut region = vec![start];
    cells[start] = Cell::Joined;
    let mut next = 0;
    while let Some(&index) = region.get(next) {
        next += 1;
        for neighbor in grid.face_neighbors(index) {
            if cells[neighbor] == Cell::Unknown {
                cells[neighbor] = Cell::Joined;
                region.push(neighbor);
            }
        }
    }
    region
}

/// Decides each region of `Unknown` cells of `grid` joined by their faces, whose voxels
/// all lie inside a mesh or all outside it, `Inside` or `Outside` by `touches`: the first
/// and the last voxel of the region decide it when they agree, and each voxel decides its
/// own cell when they disagree, as a wrong inside test of one of them makes them.
fn decide_regions(grid: &Grid, cells: &mut [Cell], touches: impl Fn(Key) -> bool) {
    let side = |inside: bool| if inside { Cell::Inside } else { Cell::Outside };
    for start in 0..cells.len() {
        if cells[start] != Cell::Unknown {
            continue;
        }
        let region = join_region(grid, start, cells);
        let last = *region.last().expect("a region holds its first cell");
        let first_side = touches(grid.key_of(start));
        let last_side = if last == start {
            first_side
        } else {
            touches(grid.key_of(last))
        };
        for index in region {
            cells[index] = side(match index {
                _ if first_side == last_side || index == start => first_side,
                _ if index == last => last_side,
                _ => touches(grid.key_of(index)),
            });
        }
    }
}

/// One reading of a sensor: its points in its own frame, in single precision
/// as a point cloud carries them, the sensor's pose in `frame`, and how far
/// it reads.
pub struct Scan<'a> {
    pub frame: &'a FrameName,
    pub sensor: Transform,
    pub points: &'a [[f32; 3]],
    pub max_range_m: PositiveFinite,
}

/// Where a point of a scan lies in the map's frame, as the map inserts it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Reading {
    /// A point within the scan's range: what its ray hit.
    Return([f64; 3]),
    /// A point beyond the scan's range: its ray's point at the range, which
    /// met nothing before it.
    NoReturn([f64; 3]),
}

impl Scan<'_> {
    /// Each point's reading in the map's frame, in the order of the points: a
    /// point farther from the sensor than the range reads no return at the
    /// range along its ray.
    pub fn readings(&self) -> impl Iterator<Item = Reading> + '_ {
        let max_range = self.max_range_m.get();
        self.points.iter().map(move |point| {
            let local = point.map(f64::from);
            let distance = (local[0] * local[0] + local[1] * local[1] + local[2] * local[2]).sqrt();
            if distance > max_range {
                // tf2's normalize multiplies by the reciprocal of the length.
                let inverse = 1.0 / distance;
                return Reading::NoReturn(
                    self.sensor.apply(local.map(|c| c * inverse * max_range)),
                );
            }
            Reading::Return(self.sensor.apply(local))
        })
    }
}

impl Reading {
    /// Where the reading's ray ends and the update its voxel takes: a reading with no
    /// return clears to the range, a miss at its point, and a return takes `on_return`.
    fn update(self, on_return: Option<ScanUpdate>) -> ([f64; 3], Option<ScanUpdate>) {
        match self {
            Reading::NoReturn(at_range) => (at_range, Some(ScanUpdate::Miss)),
            Reading::Return(in_map) => (in_map, on_return),
        }
    }
}

/// A map's voxels seen from above: a grid of `size_x` by `size_y` square
/// columns of side `side_m`, the first with its corner at `origin`, in meters
/// in the map's frame. Column `[i, j]` holds every voxel of the map whose key
/// lies `i` above the map's lowest on x and `j` above it on y, from the map's
/// bottom to its top.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Columns {
    pub origin: [f64; 2],
    pub size_x: u32,
    pub size_y: u32,
    pub side_m: f64,
}

/// A column of the map that holds a voxel a ray has reached, as
/// [`VoxelMap::known_columns`] gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnownColumn {
    /// The column, `[i, j]` of [`Columns`]: `i` along x and `j` along y.
    pub column: [u32; 2],
    /// Whether the column holds an occupied voxel whose center's z the caller counts.
    pub occupied: bool,
}

/// What one voxel of the map holds.
#[derive(Debug, PartialEq)]
pub enum Voxel {
    /// No ray has reached it: nothing to collide with.
    Unknown,
    /// Its log-odds, below even odds.
    Free(f32),
    /// Its log-odds, at or above even odds.
    Occupied(f32),
}

/// A voxel map of what a sensor sees.
#[derive(Debug)]
pub struct VoxelMap {
    frame: FrameName,
    grid: Grid,
    /// Each voxel's log-odds, in the grid's order; NaN where no ray has
    /// reached it.
    log_odds: Vec<f32>,
    model: SensorModel,
    /// Where an insert gathers the update of each voxel, which the map keeps
    /// from one insert to the next.
    updates: ScanUpdates,
}

/// A clone holds the voxels of the map and none of the bytes of an insert, so it
/// copies the log-odds and no more, as a planner that clones the map for each plan
/// needs. The first scan that the clone takes makes its own bytes.
impl Clone for VoxelMap {
    fn clone(&self) -> Self {
        Self {
            frame: self.frame.clone(),
            grid: self.grid,
            log_odds: self.log_odds.clone(),
            model: self.model,
            updates: ScanUpdates::default(),
        }
    }
}

impl VoxelMap {
    /// An empty map in `frame` of voxels of `size` over `bounds`.
    pub fn new(frame: FrameName, size: PositiveFinite, bounds: Bounds) -> Result<Self, MapError> {
        Self::empty(frame, VoxelSize::new(size), bounds)
    }

    /// An empty map in `frame` of voxels of `size` over `bounds`.
    fn empty(frame: FrameName, size: VoxelSize, bounds: Bounds) -> Result<Self, MapError> {
        let in_tree = |corner: [f64; 3]| {
            size.key(corner).ok_or(MapError::OutsideTree {
                corner,
                voxel_m: size.get(),
                reach_m: size.tree_reach_m(),
            })
        };
        let (lo, hi) = (in_tree(bounds.min)?, in_tree(bounds.max)?);
        if (0..3).any(|i| hi.0[i] < lo.0[i]) {
            return Err(MapError::Inverted {
                min: bounds.min,
                max: bounds.max,
            });
        }
        let dims: [usize; 3] = std::array::from_fn(|i| (hi.0[i] - lo.0[i]) as usize + 1);
        let voxels = dims.iter().map(|&d| d as u128).product::<u128>();
        if voxels > MAX_VOXELS as u128 {
            return Err(MapError::TooLarge { voxels });
        }
        Ok(Self {
            frame,
            grid: Grid { size, lo, dims },
            log_odds: vec![f32::NAN; voxels as usize],
            model: SensorModel::octomap(),
            updates: ScanUpdates::default(),
        })
    }

    /// The frame the map holds its voxels in.
    pub fn frame(&self) -> &FrameName {
        &self.frame
    }

    /// The voxel holding `point`, when the map holds it.
    pub fn key(&self, point: [f64; 3]) -> Option<Key> {
        self.grid.key(point)
    }

    /// The edge of a voxel, in meters.
    pub fn voxel_size(&self) -> f64 {
        self.grid.size.get()
    }

    /// The center of voxel `key`.
    pub fn center(&self, key: Key) -> [f64; 3] {
        self.grid.center(key)
    }

    /// The box of voxel `key`.
    pub fn voxel_box(&self, key: Key) -> VoxelBox {
        VoxelBox {
            center: self.center(key).into(),
            half: self.voxel_size() / 2.0,
        }
    }

    /// The grid the map holds.
    pub(crate) fn grid(&self) -> Grid {
        self.grid
    }

    /// What voxel `key` holds; unknown outside the map.
    pub fn voxel(&self, key: Key) -> Voxel {
        match self.grid.index(key).map(|index| self.log_odds[index]) {
            Some(value) if value.is_nan() => Voxel::Unknown,
            None => Voxel::Unknown,
            Some(value) if occupied(value) => Voxel::Occupied(value),
            Some(value) => Voxel::Free(value),
        }
    }

    /// Whether voxel `key` is occupied.
    pub fn is_occupied(&self, key: Key) -> bool {
        matches!(self.voxel(key), Voxel::Occupied(_))
    }

    /// Every voxel of the map that a ray has reached.
    pub fn known(&self) -> impl Iterator<Item = Key> + '_ {
        self.log_odds
            .iter()
            .enumerate()
            .filter(|(_, value)| !value.is_nan())
            .map(|(index, _)| self.grid.key_of(index))
    }

    /// Every occupied voxel of the map.
    pub fn occupied(&self) -> impl Iterator<Item = Key> + '_ {
        self.log_odds
            .iter()
            .enumerate()
            .filter(|(_, value)| occupied(**value))
            .map(|(index, _)| self.grid.key_of(index))
    }

    /// The occupied voxels whose centers lie inside the box from `min` to
    /// `max`, in the map's frame, any part of which may lie outside the map.
    pub fn occupied_in(&self, min: [f64; 3], max: [f64; 3]) -> Vec<Key> {
        let inside = |key: &Key| {
            let center = self.center(*key);
            (0..3).all(|i| center[i] >= min[i] && center[i] <= max[i])
        };
        self.grid
            .keys_between(min, max)
            .filter(|key| inside(key) && self.is_occupied(*key))
            .collect()
    }

    /// Empty the map: every voxel unknown.
    pub fn clear(&mut self) {
        self.log_odds.fill(f32::NAN);
    }

    /// The map over `bounds`, in this map's frame and of its voxel size: each
    /// voxel that both maps hold keeps what this map holds of it, and a voxel
    /// that this map does not hold is unknown.
    pub fn recentered(&self, bounds: Bounds) -> Result<Self, MapError> {
        let mut map = Self::empty(self.frame.clone(), self.grid.size, bounds)?;
        for (index, &value) in self.log_odds.iter().enumerate() {
            if value.is_nan() {
                continue;
            }
            if let Some(kept) = map.grid.index(self.grid.key_of(index)) {
                map.log_odds[kept] = value;
            }
        }
        Ok(map)
    }

    /// The map's voxels seen from above, as columns.
    pub fn columns(&self) -> Columns {
        let side_m = self.voxel_size();
        let count = |axis: usize| {
            u32::try_from(self.grid.dims[axis]).expect("a map holds fewer voxels an axis than u32")
        };
        Columns {
            origin: [
                f64::from(self.grid.lo.0[0]) * side_m,
                f64::from(self.grid.lo.0[1]) * side_m,
            ],
            size_x: count(0),
            size_y: count(1),
            side_m,
        }
    }

    /// Each column of [`VoxelMap::columns`] that holds a voxel a ray has reached, x slowest
    /// and y fastest, with whether it holds an occupied voxel whose center's z `counts`
    /// takes: the columns that [`VoxelMap::known`] gives the voxels of, each one time, read
    /// column by column, as the map keeps a column's voxels together.
    pub fn known_columns(
        &self,
        counts: impl Fn(f64) -> bool,
    ) -> impl Iterator<Item = KnownColumn> + '_ {
        let [_, size_y, size_z] = self.grid.dims;
        let lo = self.grid.lo.0;
        let counted: Vec<bool> = (lo[2]..)
            .take(size_z)
            .map(|z| counts(self.grid.size.axis_center(z)))
            .collect();
        self.log_odds
            .chunks_exact(size_z)
            .enumerate()
            .filter(|(_, voxels)| voxels.iter().any(|value| !value.is_nan()))
            .map(move |(index, voxels)| KnownColumn {
                column: [index / size_y, index % size_y]
                    .map(|i| u32::try_from(i).expect("a map holds fewer voxels an axis than u32")),
                occupied: voxels
                    .iter()
                    .zip(&counted)
                    .any(|(&value, &counts)| counts && occupied(value)),
            })
    }

    /// Clears every voxel of each of `columns`, from the map's bottom to its top: each
    /// takes one miss's log-odds, so it reads free and the next hit marks it occupied
    /// again, as Nav2's obstacle layer marks a cell its footprint cleared on the next
    /// frame that sees it.
    ///
    /// # Panics
    ///
    /// On a column outside [`VoxelMap::columns`].
    pub fn clear_columns(&mut self, columns: impl IntoIterator<Item = [u32; 2]>) {
        let [size_x, size_y, size_z] = self.grid.dims;
        let miss = self.model.miss;
        for [x, y] in columns {
            let (x, y) = (x as usize, y as usize);
            assert!(
                x < size_x && y < size_y,
                "column [{x}, {y}] lies outside the map's {size_x} by {size_y} columns"
            );
            let bottom = (x * size_y + y) * size_z;
            self.log_odds[bottom..bottom + size_z].fill(miss);
        }
    }

    /// Clears every voxel of the map that `shape` touches, as `touches` finds them: each
    /// takes the lowest log-odds, as a cut-out point's voxel does, so the map holds nothing
    /// where a collision object stands. A primitive is measured against each voxel of its
    /// bounds; a mesh as `mesh_intersecting` finds them, with the same verdicts wherever
    /// `touches` answers alike across a region of voxels that no triangle touches.
    pub fn clear_intersecting(&mut self, shape: &PlacedShape) {
        self.update_intersecting(shape, self.model.cut_out);
    }

    /// Marks occupied every voxel of the map that `shape` touches, the voxels
    /// `clear_intersecting` clears: each takes the highest log-odds, so a distance field of
    /// the map holds the collision object where it stands, as MoveIt's CHOMP holds each
    /// object of its world in its field.
    pub fn occupy_intersecting(&mut self, shape: &PlacedShape) {
        self.update_intersecting(shape, self.model.filled);
    }

    /// Forgets every voxel of the map that `shape` touches, the voxels `clear_intersecting`
    /// clears: each becomes unknown, as no ray had reached it, so a collision object taken
    /// away leaves behind none of the free space its cut-out made.
    pub fn forget_intersecting(&mut self, shape: &PlacedShape) {
        for key in self.intersecting(shape) {
            let index = self
                .grid
                .index(key)
                .expect("a key between two of the grid's voxels");
            self.log_odds[index] = f32::NAN;
        }
    }

    /// Marks occupied each voxel no ray has reached that `occupies` takes, given its key, x
    /// slowest and z fastest: each takes the highest log-odds, as `occupy_intersecting`
    /// marks a voxel, so a distance field of the map holds it. Every voxel a ray has
    /// reached keeps what it holds. Returns how many voxels it marked.
    pub fn occupy_unknown(&mut self, mut occupies: impl FnMut(Key) -> bool) -> usize {
        let filled = self.model.updated(None, self.model.filled);
        let grid = self.grid;
        let mut marked = 0;
        for (index, value) in self.log_odds.iter_mut().enumerate() {
            if value.is_nan() && occupies(grid.key_of(index)) {
                *value = filled;
                marked += 1;
            }
        }
        marked
    }

    /// Updates by `update` every voxel of the map that `shape` touches, as `touches` finds
    /// them.
    fn update_intersecting(&mut self, shape: &PlacedShape, update: f32) {
        for key in self.intersecting(shape) {
            let index = self
                .grid
                .index(key)
                .expect("a key between two of the grid's voxels");
            self.update(index, update);
        }
    }

    /// The voxels `shape` touches, as `touches` finds them, or `mesh_intersecting` for a mesh.
    fn intersecting(&self, shape: &PlacedShape) -> Vec<Key> {
        let (min, max) = reach(shape.bounds());
        match shape.mesh() {
            Some(mesh) => self.mesh_intersecting(shape, &mesh, min, max),
            None => self
                .grid
                .keys_between(min, max)
                .filter(|key| self.touches(shape, *key))
                .collect(),
        }
    }

    /// Whether `shape` intersects the box of voxel `key` or comes within [`TOUCH_M`] of it.
    pub fn touches(&self, shape: &PlacedShape, key: Key) -> bool {
        let voxel = self.voxel_box(key);
        shape.distance_to(&voxel, voxel.bounding_sphere()) <= TOUCH_M
    }

    /// The voxels between `min` and `max`, the reach of the closed mesh `shape`, that it
    /// touches, each as `touches` finds it. A voxel within `TOUCH_M` of a triangle is one,
    /// and lies within the triangle's reach. Every other voxel lies farther than `TOUCH_M`
    /// from every triangle, so its box lies wholly inside the mesh or wholly outside it; so
    /// do the boxes of a region of such voxels joined by their faces, whose union is
    /// connected and meets no triangle: the surface, which bounds the inside, passes between
    /// no two of them. `decide_regions` decides each region.
    fn mesh_intersecting(
        &self,
        shape: &PlacedShape,
        mesh: &PlacedMesh,
        min: [f64; 3],
        max: [f64; 3],
    ) -> Vec<Key> {
        let within = self.grid.within(min, max);
        let mut cells = vec![Cell::Unknown; within.len()];
        for t in mesh.triangles() {
            let (triangle_min, triangle_max) = reach(mesh.triangle_bounds(t));
            for key in self.grid.keys_between(triangle_min, triangle_max) {
                let index = within
                    .index(key)
                    .expect("a triangle's voxels lie among its mesh's");
                if cells[index] == Cell::Unknown
                    && mesh.triangle_distance(t, &self.voxel_box(key)) <= TOUCH_M
                {
                    cells[index] = Cell::Surface;
                }
            }
        }
        decide_regions(&within, &mut cells, |key| self.touches(shape, key));
        cells
            .iter()
            .enumerate()
            .filter(|(_, cell)| matches!(cell, Cell::Surface | Cell::Inside))
            .map(|(index, _)| within.key_of(index))
            .collect()
    }

    /// Applies `update` to the log-odds of the voxel at `index`, one never reached
    /// starting from none.
    fn update(&mut self, index: usize, update: f32) {
        let current = Some(self.log_odds[index]).filter(|v| !v.is_nan());
        self.log_odds[index] = self.model.updated(current, update);
    }

    /// Insert one scan, each point by the label that `filter` gives it, as MoveIt's
    /// updaters insert the points and the pixels that their filters label:
    /// - a point with a coordinate that is not a finite number changes
    ///   nothing: it has no voxel;
    /// - a point labeled [`PointLabel::Ignored`] changes nothing;
    /// - any other point farther from the sensor than its range clears the
    ///   voxels its ray crosses up to the range, the voxel at the range
    ///   included, and marks nothing;
    /// - a point labeled [`PointLabel::CutOut`] is the robot seeing itself:
    ///   its voxel takes the lowest log-odds, and its ray clears;
    /// - any other point is a hit, and the voxels its ray crosses up to the
    ///   center of its voxel are misses. With no filter, each point is a hit.
    ///
    /// Each voxel takes one update per scan: a voxel the robot cuts out is
    /// set to the lowest log-odds, else a hit is a hit, else a crossed voxel
    /// is a miss. Rays run from the sensor's origin in single precision and
    /// end at voxel centers, as OctoMap walks them. The scan's sensor and the
    /// filter stand in the map's frame, or the scan changes nothing and the
    /// frame that differs is refused.
    ///
    /// A scan with nothing cut out still clears its far points to the range:
    /// MoveIt's point cloud updater marks them beyond range only while its
    /// shape mask holds a body.
    ///
    /// Returns whether any voxel received an update. A clearing ray counts,
    /// even when every voxel it crosses is already at the lowest log-odds.
    pub fn insert(
        &mut self,
        scan: &Scan,
        filter: Option<&dyn ScanFilter>,
    ) -> Result<bool, InsertError> {
        self.check_frame(scan.frame)?;
        if let Some(filter) = filter.filter(|filter| *filter.frame() != self.frame) {
            return Err(InsertError::FilterFrame {
                filter: filter.frame().clone(),
                map: self.frame.clone(),
            });
        }
        let labels = filter.map(|filter| filter.labels(&scan.sensor, scan.points));
        if let Some(labels) = &labels {
            assert_eq!(
                labels.len(),
                scan.points.len(),
                "a filter labels each point of a scan"
            );
        }
        let label = |index: usize| {
            labels
                .as_ref()
                .map_or(PointLabel::Hit, |labels| labels[index])
        };
        let updates =
            scan.readings()
                .enumerate()
                .filter_map(|(index, reading)| match label(index) {
                    PointLabel::Ignored => None,
                    PointLabel::CutOut => Some(reading.update(Some(ScanUpdate::CutOut))),
                    PointLabel::Hit => Some(reading.update(Some(ScanUpdate::Hit))),
                });
        Ok(self.insert_updates(scan.sensor.position(), updates))
    }

    /// Insert one scan as [`VoxelMap::insert`] inserts it with no filter,
    /// from the readings of its points, as [`Scan::readings`] gives them, of
    /// a sensor whose origin stands at `origin` in `frame`, together with
    /// `clearing`, more readings of the same sensor, that clear and mark
    /// nothing: the voxels the ray of a return of `clearing` crosses up to the
    /// center of its voxel are misses, as a hit's are, and its voxel takes
    /// nothing from it; a reading with no return clears to the range as any
    /// does. Each voxel takes one update: a hit is a hit, else a crossed
    /// voxel is a miss. A navigator inserts the returns of a robot's own body
    /// so (`navigation_core`), from the readings that it reads one time for
    /// each frame.
    pub fn insert_clearing(
        &mut self,
        frame: &FrameName,
        origin: [f64; 3],
        readings: &[Reading],
        clearing: &[Reading],
    ) -> Result<(), InsertError> {
        self.check_frame(frame)?;
        let marking = readings
            .iter()
            .map(|reading| reading.update(Some(ScanUpdate::Hit)));
        let clearing = clearing.iter().map(|reading| reading.update(None));
        self.insert_updates(origin, marking.chain(clearing));
        Ok(())
    }

    /// Refuses a scan whose sensor stands in `frame`, another frame than the map's.
    fn check_frame(&self, frame: &FrameName) -> Result<(), InsertError> {
        if *frame != self.frame {
            return Err(InsertError::ScanFrame {
                scan: frame.clone(),
                map: self.frame.clone(),
            });
        }
        Ok(())
    }

    /// The insert of `rays`, each the point that a ray of a sensor whose origin stands at
    /// `origin` ends at and the update that its voxel takes, as [`VoxelMap::insert`] and
    /// [`VoxelMap::insert_clearing`] give them. It walks each ray voxel by voxel, gathers
    /// the strongest update of each voxel at the voxel's index (`ScanUpdates`), and then
    /// gives each voxel that holds an update that one update: its work follows the voxels
    /// that its rays cross, not the voxels of the map.
    fn insert_updates(
        &mut self,
        origin: [f64; 3],
        rays: impl Iterator<Item = ([f64; 3], Option<ScanUpdate>)>,
    ) -> bool {
        let grid = self.grid;
        let size = grid.size;
        let origin = origin.map(|c| c as f32);
        let mut updates = std::mem::take(&mut self.updates);
        updates.ready_for(grid.len());
        // A voxel outside the map takes nothing, and a ray that ends outside
        // the map still gives each voxel of the map that it crosses.
        let give = |updates: &mut ScanUpdates, key: Key, update: ScanUpdate| {
            if let Some(index) = grid.index(key) {
                updates.give(index, update);
            }
        };
        // The voxel of each reading, one time: the ray of each reading of a
        // voxel ends at the voxel's center, so the rays of the readings of one
        // voxel cross the same voxels, and the insert walks one ray for each
        // voxel. The set hashes with FxHash, not with SipHash, the hasher of
        // std: SipHash resists keys that an attacker selects to collide, but
        // it is slow for small keys. These keys are the voxels of a sensor's
        // readings, in the bounded range of the tree: neighbor readings give
        // neighbor voxels, not keys selected to collide.
        let mut ends = FxHashSet::default();
        let mut last = None;
        for (at, update) in rays {
            let Some(key) = size.key(at) else {
                continue;
            };
            // A sensor gives its points in the order of its pixels or of its
            // rays, and neighbor points often lie in one voxel: a reading that
            // gives the voxel of the reading before it the same update adds
            // nothing.
            if last == Some((key, update)) {
                continue;
            }
            last = Some((key, update));
            if let Some(update) = update {
                give(&mut updates, key, update);
            }
            ends.insert(key);
        }
        for end in ends {
            walk_ray(size, origin, size.center_f32(end), |crossed| {
                give(&mut updates, crossed, ScanUpdate::Miss);
            });
        }
        let model = self.model;
        let mut observed = false;
        updates.drain(|index, update| {
            observed = true;
            self.update(index, update.log_odds(&model));
        });
        self.updates = updates;
        observed
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;
    use frame_tree::UnitQuaternion;
    use hegel::TestCase;
    use hegel::generators as gs;

    fn map() -> VoxelMap {
        VoxelMap::new(
            FrameName::parse("world").expect("a frame"),
            PositiveFinite::parse(0.05).expect("positive"),
            Bounds {
                min: [-1.0; 3],
                max: [1.0; 3],
            },
        )
        .expect("a valid map")
    }

    #[test]
    fn a_map_refuses_bounds_it_cannot_hold() {
        let world = || FrameName::parse("world").expect("a frame");
        let size = PositiveFinite::parse(0.05).expect("positive");
        let inverted = Bounds {
            min: [1.0; 3],
            max: [-1.0; 3],
        };
        assert!(matches!(
            VoxelMap::new(world(), size, inverted),
            Err(MapError::Inverted { .. })
        ));
        let huge = Bounds {
            min: [-1000.0; 3],
            max: [1000.0; 3],
        };
        assert!(matches!(
            VoxelMap::new(world(), size, huge),
            Err(MapError::TooLarge { .. })
        ));
        let beyond = Bounds {
            min: [-1.0; 3],
            max: [5000.0; 3],
        };
        assert!(matches!(
            VoxelMap::new(world(), size, beyond),
            Err(MapError::OutsideTree { .. })
        ));
        assert_eq!(
            VoxelMap::new(world(), size, beyond)
                .unwrap_err()
                .to_string(),
            "the bounds' corner [5000.0, 5000.0, 5000.0] lies outside the voxel tree, which \
             holds 32768 voxels from the origin on each side of each axis, 1638.4 m at 0.05 m \
             voxels: give bounds within 1638.4 m of the origin or use larger voxels"
        );
    }

    /// A filter of planes square to the x axis of the map's frame `frame`: a point at or
    /// past `ignored` is ignored, a point at or past `cut` is cut out, and any other is a
    /// hit, so a plane cuts the points of a voxel apart.
    struct PastX<'a> {
        frame: &'a FrameName,
        cut: f64,
        ignored: f64,
    }

    impl PastX<'_> {
        fn label(&self, sensor: &Transform, point: &[f32; 3]) -> PointLabel {
            match sensor.apply(point.map(f64::from))[0] {
                x if x >= self.ignored => PointLabel::Ignored,
                x if x >= self.cut => PointLabel::CutOut,
                _ => PointLabel::Hit,
            }
        }
    }

    impl ScanFilter for PastX<'_> {
        fn frame(&self) -> &FrameName {
            self.frame
        }

        fn labels(&self, sensor: &Transform, points: &[[f32; 3]]) -> Vec<PointLabel> {
            points
                .iter()
                .map(|point| self.label(sensor, point))
                .collect()
        }
    }

    /// Inserts `readings` of a sensor whose origin stands at `origin`, each with its label,
    /// and the readings `clearing`, by four ordered sets of voxels, as MoveIt's point
    /// cloud updater keeps its key sets: the voxels of the hits, of the returns cut out,
    /// of the readings beyond the range and of the returns of `clearing`; a reading
    /// ignored joins none. A ray is walked to the center of each voxel of each set, each
    /// voxel that it crosses a miss; each voxel beyond the range is a miss, each hit a hit
    /// and each voxel cut out cut out; and each voxel takes the strongest of the updates
    /// that it is given.
    fn insert_by_key_sets(
        map: &mut VoxelMap,
        origin: [f64; 3],
        readings: &[(Reading, PointLabel)],
        clearing: &[Reading],
    ) {
        let size = map.grid.size;
        let (mut hits, mut cut_out, mut beyond_range, mut cleared) = (
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::new(),
        );
        for &(reading, label) in readings {
            match (reading, label) {
                (_, PointLabel::Ignored) => {}
                (Reading::NoReturn(at_range), _) => beyond_range.extend(size.key(at_range)),
                (Reading::Return(in_map), PointLabel::CutOut) => cut_out.extend(size.key(in_map)),
                (Reading::Return(in_map), PointLabel::Hit) => hits.extend(size.key(in_map)),
            }
        }
        for &reading in clearing {
            match reading {
                Reading::NoReturn(at_range) => beyond_range.extend(size.key(at_range)),
                Reading::Return(in_map) => cleared.extend(size.key(in_map)),
            }
        }
        let grid = map.grid;
        let mut strongest = BTreeMap::new();
        let mut give = |key: Key, update: ScanUpdate| {
            if let Some(index) = grid.index(key) {
                let held = strongest.entry(index).or_insert(update);
                *held = (*held).max(update);
            }
        };
        let origin = origin.map(|c| c as f32);
        for &end in hits
            .iter()
            .chain(&cut_out)
            .chain(&beyond_range)
            .chain(&cleared)
        {
            walk_ray(size, origin, size.center_f32(end), |crossed| {
                give(crossed, ScanUpdate::Miss);
            });
        }
        for &key in &beyond_range {
            give(key, ScanUpdate::Miss);
        }
        for &key in &hits {
            give(key, ScanUpdate::Hit);
        }
        for &key in &cut_out {
            give(key, ScanUpdate::CutOut);
        }
        let model = map.model;
        for (index, update) in strongest {
            map.update(index, update.log_odds(&model));
        }
    }

    /// Drawn points of a sensor, in its frame: each at a drawn distance from it, from a
    /// centimeter to 2.5 m, past the range of the scans that read them and past the bounds
    /// of [`map`], any way, or not a number; and each repeated a drawn number of times,
    /// moved by up to a millimeter, as the neighbor pixels of a depth frame read one
    /// surface.
    fn drawn_points(tc: &TestCase) -> Vec<[f32; 3]> {
        let mut points = Vec::new();
        for _ in 0..tc.draw(gs::integers::<usize>().max_value(30)) {
            let point = if tc.draw(gs::integers::<u8>().max_value(9)) == 0 {
                [f32::NAN; 3]
            } else {
                let direction: [f64; 3] =
                    tc.draw(gs::arrays(gs::floats().min_value(-1.0).max_value(1.0)));
                let norm = direction.iter().map(|c| c * c).sum::<f64>().sqrt();
                let direction = if norm > 0.1 {
                    direction.map(|c| c / norm)
                } else {
                    [0.0, 0.0, 1.0]
                };
                let distance: f64 = tc.draw(gs::floats().min_value(0.01).max_value(2.5));
                direction.map(|c| (c * distance) as f32)
            };
            for _ in 0..tc.draw(gs::integers::<usize>().min_value(1).max_value(4)) {
                let nudge: [f32; 3] = tc.draw(gs::arrays(
                    gs::floats::<f32>().min_value(-0.001).max_value(0.001),
                ));
                points.push(std::array::from_fn(|i| point[i] + nudge[i]));
            }
        }
        points
    }

    // Drawn frames of a sensor in the map, each inserted with a filter or with readings
    // that clear: their points lie within the range and beyond it, inside the map and
    // outside it, or are not numbers, and come in runs in one voxel, which the filter's
    // planes can label apart. After each frame, each voxel of the map holds the log-odds
    // that the four key sets give it, bit for bit.
    #[hegel::test]
    fn a_scan_gives_each_voxel_the_log_odds_of_the_key_sets(tc: TestCase) {
        let frame = FrameName::parse("world").expect("a frame");
        let max_range_m = PositiveFinite::parse(1.2).expect("positive");
        let (mut map, mut by_key_sets) = (map(), map());
        // The voxels whose log-odds differ by a bit, with what each map holds of them.
        let differing = |map: &VoxelMap, by_key_sets: &VoxelMap| -> Vec<(Key, Voxel, Voxel)> {
            let differs = |index: &usize| {
                map.log_odds[*index].to_bits() != by_key_sets.log_odds[*index].to_bits()
            };
            (0..map.grid.len())
                .filter(differs)
                .map(|index| map.grid.key_of(index))
                .map(|key| (key, map.voxel(key), by_key_sets.voxel(key)))
                .collect()
        };
        for _ in 0..tc.draw(gs::integers::<usize>().min_value(1).max_value(3)) {
            let origin: [f64; 3] = tc.draw(gs::arrays(gs::floats().min_value(-0.5).max_value(0.5)));
            let sensor = Transform::new(origin, UnitQuaternion::IDENTITY).expect("a pose");
            let points = drawn_points(&tc);
            let scan = Scan {
                frame: &frame,
                sensor,
                points: &points,
                max_range_m,
            };
            let readings: Vec<Reading> = scan.readings().collect();
            if tc.draw(gs::booleans()) {
                // The planes through drawn points, so each can cut a run of points.
                let through = || {
                    let point = tc.draw(gs::integers::<usize>().max_value(points.len()));
                    points
                        .get(point)
                        .map_or(0.0, |point| origin[0] + f64::from(point[0]))
                };
                let (one, other) = (through(), through());
                let past_x = PastX {
                    frame: &frame,
                    cut: one.min(other),
                    ignored: one.max(other),
                };
                map.insert(&scan, Some(&past_x)).expect("the map's frame");
                let labeled: Vec<(Reading, PointLabel)> = readings
                    .iter()
                    .zip(&points)
                    .map(|(&reading, point)| (reading, past_x.label(&sensor, point)))
                    .collect();
                insert_by_key_sets(&mut by_key_sets, origin, &labeled, &[]);
            } else {
                let clearing_points = drawn_points(&tc);
                let clearing: Vec<Reading> = Scan {
                    frame: &frame,
                    sensor,
                    points: &clearing_points,
                    max_range_m,
                }
                .readings()
                .collect();
                map.insert_clearing(&frame, origin, &readings, &clearing)
                    .expect("the map's frame");
                let hits: Vec<(Reading, PointLabel)> = readings
                    .iter()
                    .map(|&reading| (reading, PointLabel::Hit))
                    .collect();
                insert_by_key_sets(&mut by_key_sets, origin, &hits, &clearing);
            }
            assert_eq!(differing(&map, &by_key_sets), []);
        }
    }

    // A clone holds none of the bytes of an insert, and takes a scan as the map takes
    // it: after the same scan, the two hold the same voxels at the same log-odds.
    #[test]
    fn a_clone_holds_no_bytes_of_an_insert_and_takes_a_scan_alike() {
        let frame = FrameName::parse("world").expect("a frame");
        let sensor = Transform::new([0.01, 0.02, 0.03], UnitQuaternion::IDENTITY).expect("a pose");
        let scan = |points| Scan {
            frame: &frame,
            sensor,
            points,
            max_range_m: PositiveFinite::parse(0.8).expect("positive"),
        };
        let mut original = map();
        original
            .insert(&scan(&[[0.3, 0.1, 0.5], [0.0, -0.2, 0.9]]), None)
            .expect("the map's frame");
        assert_ne!(original.updates, ScanUpdates::default());
        let mut clone = original.clone();
        assert_eq!(clone.updates, ScanUpdates::default());
        let next = [[0.4, 0.0, 0.4], [-0.1, -0.2, 0.9], [0.3, 0.1, 0.5]];
        original
            .insert(&scan(&next), None)
            .expect("the map's frame");
        clone.insert(&scan(&next), None).expect("the map's frame");
        let voxels = |map: &VoxelMap| -> Vec<(Key, Voxel)> {
            map.known().map(|key| (key, map.voxel(key))).collect()
        };
        assert!(!voxels(&original).is_empty());
        assert_eq!(voxels(&clone), voxels(&original));
    }

    // The voxels no ray has reached that the caller takes turn occupied at the highest
    // log-odds, in the order of the grid; a voxel a ray has reached keeps what it holds,
    // and the caller is asked of none of them.
    #[test]
    fn unknown_voxels_the_caller_takes_turn_occupied() {
        let frame = FrameName::parse("world").expect("a frame");
        let mut map = map();
        let sensor = Transform::new([0.0; 3], UnitQuaternion::IDENTITY).expect("a pose");
        map.insert(
            &Scan {
                frame: &frame,
                sensor,
                points: &[[0.42, 0.0, 0.0]],
                max_range_m: PositiveFinite::parse(1.0).expect("positive"),
            },
            None,
        )
        .expect("the map's frame");
        let seen: BTreeMap<Key, Voxel> = map.known().map(|key| (key, map.voxel(key))).collect();
        let mut asked = Vec::new();
        let marked = map.occupy_unknown(|key| {
            asked.push(key);
            key.0[2] < 0
        });
        assert_eq!(asked.len(), map.grid.len() - seen.len());
        assert!(asked.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(asked.iter().all(|key| !seen.contains_key(key)));
        let below = asked.iter().filter(|key| key.0[2] < 0).count();
        assert_eq!(marked, below);
        assert_eq!(map.occupied().count(), below + 1);
        for key in &asked {
            let expected = if key.0[2] < 0 {
                Voxel::Occupied(map.model.updated(None, map.model.filled))
            } else {
                Voxel::Unknown
            };
            assert_eq!(map.voxel(*key), expected);
        }
        for (key, voxel) in seen {
            assert_eq!(map.voxel(key), voxel);
        }
    }

    // A shape forgets the voxels it clears, those seen free on a ray through it among them:
    // each becomes unknown, and every other voxel keeps what it holds.
    #[test]
    fn a_shape_forgets_the_voxels_it_clears() {
        use collision_geometry::shapes::Shape;
        use nalgebra::Isometry3;
        let frame = FrameName::parse("world").expect("a frame");
        let mut map = map();
        let sensor = Transform::new([0.0; 3], UnitQuaternion::IDENTITY).expect("a pose");
        map.insert(
            &Scan {
                frame: &frame,
                sensor,
                points: &[[0.62, 0.0, 0.0]],
                max_range_m: PositiveFinite::parse(1.0).expect("positive"),
            },
            None,
        )
        .expect("the map's frame");
        let cube = Shape::cuboid([0.1; 3]).expect("a box");
        let placed = PlacedShape::new(&cube, Isometry3::translation(0.3, 0.0, 0.0));
        let touched: BTreeSet<Key> = map
            .grid
            .keys_between([-1.0; 3], [1.0; 3])
            .filter(|key| map.touches(&placed, *key))
            .collect();
        assert!(touched.iter().any(|key| map.voxel(*key) != Voxel::Unknown));
        let mut forgotten = map.clone();
        forgotten.clear_intersecting(&placed);
        assert!(
            touched
                .iter()
                .all(|key| forgotten.voxel(*key) != Voxel::Unknown)
        );
        forgotten.forget_intersecting(&placed);
        for key in map.grid.keys_between([-1.0; 3], [1.0; 3]) {
            if touched.contains(&key) {
                assert_eq!(forgotten.voxel(key), Voxel::Unknown, "{key:?}");
            } else {
                assert_eq!(forgotten.voxel(key), map.voxel(key), "{key:?}");
            }
        }
    }

    // The grid index and the key of a voxel run both ways.
    #[test]
    fn indices_and_keys_run_both_ways() {
        let grid = map().grid;
        for index in [0, 1, 7, 1000, grid.len() - 1] {
            assert_eq!(grid.index(grid.key_of(index)), Some(index));
        }
        assert_eq!(grid.index(Key([1000, 0, 0])), None);
    }

    // A box whose upper corner is not a number reaches below its lower one: the grid holds
    // no voxel of it.
    #[test]
    fn a_box_with_a_corner_that_is_not_a_number_holds_no_voxel() {
        let grid = map().grid;
        assert_eq!(grid.within([0.0; 3], [f64::NAN; 3]).len(), 0);
        assert_eq!(grid.keys_between([0.0; 3], [f64::NAN; 3]).count(), 0);
    }

    // Two voxels of a region decide it where they agree, a voxel between them that a
    // touch test answers otherwise among it; where they disagree each voxel decides its
    // own cell.
    #[test]
    fn the_first_and_the_last_voxel_decide_a_region_where_they_agree() {
        let grid = map().grid.within([0.01, 0.01, 0.01], [0.19, 0.01, 0.01]);
        let cells_of = |touches: fn(Key) -> bool| {
            let mut cells = vec![Cell::Unknown; grid.len()];
            decide_regions(&grid, &mut cells, touches);
            (0..grid.len())
                .map(|index| (grid.key_of(index).0[0], cells[index]))
                .collect::<Vec<_>>()
        };
        assert_eq!(grid.len(), 4, "a row of four voxels, x from 0 to 3");
        assert!(
            cells_of(|key| key.0[0] != 1)
                .iter()
                .all(|(_, cell)| *cell == Cell::Inside)
        );
        assert_eq!(
            cells_of(|key| key.0[0] <= 1),
            vec![
                (0, Cell::Inside),
                (1, Cell::Inside),
                (2, Cell::Outside),
                (3, Cell::Outside),
            ]
        );
    }

    // A voxel joins the voxels that share a face with it, those of the grid alone.
    #[test]
    fn a_voxel_joins_its_face_neighbors_in_the_grid() {
        let grid = map().grid;
        let neighbors = |key: Key| -> BTreeSet<Key> {
            let index = grid.index(key).expect("a voxel of the grid");
            grid.face_neighbors(index).map(|n| grid.key_of(n)).collect()
        };
        let inner = Key([0, 0, 0]);
        let steps = [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ];
        let around: BTreeSet<Key> = steps
            .iter()
            .map(|step| Key(std::array::from_fn(|i| inner.0[i] + step[i])))
            .collect();
        assert_eq!(neighbors(inner), around);
        let corner = grid.lo;
        let inward: BTreeSet<Key> = steps
            .iter()
            .filter(|step| step.iter().all(|&s| s >= 0))
            .map(|step| Key(std::array::from_fn(|i| corner.0[i] + step[i])))
            .collect();
        assert_eq!(neighbors(corner), inward);
    }
}
