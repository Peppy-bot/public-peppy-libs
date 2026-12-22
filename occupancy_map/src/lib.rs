//! A voxel map of what a depth sensor sees: log-odds occupancy over a bounded
//! grid of voxels in a frame the caller names, each scan's points clearing
//! the voxels their rays cross and marking the voxels they hit, with the
//! robot and the collision objects cut out, the voxels a collision object
//! intersects cleared, and the distance from any point to the nearest
//! occupied voxel, with its gradient.
//!
//! - [`VoxelMap`]: the map in its frame, a
//!   [`FrameName`](frame_tree::FrameName), over its [`Bounds`], its voxels
//!   ([`Voxel`], each at a [`Key`]) and their boxes ([`VoxelBox`]), a
//!   [`Scan`] inserted each point by the [`PointLabel`] that a
//!   [`ScanFilter`] gives it, each point of a scan read in the map's frame
//!   as the map inserts it
//!   ([`Reading`]), the readings of a scan inserted with readings that clear
//!   and mark nothing (`insert_clearing`),
//!   the occupied voxels inside a box, `clear`, `clear_intersecting`,
//!   which clears the voxels a collision object's shape intersects or
//!   comes within [`TOUCH_M`] of, `occupy_intersecting`, which marks the
//!   same voxels occupied, `forget_intersecting`, which makes them unknown,
//!   `occupy_unknown`, which marks occupied the
//!   voxels no ray has reached that a caller takes, the map seen from
//!   above as [`Columns`], with
//!   `known_columns`, each column a ray has reached a voxel of
//!   ([`KnownColumn`]), and `clear_columns`, which clears every voxel of a
//!   column, and the map `recentered` over other bounds, keeping the voxels
//!   both hold.
//! - [`MeshFilter`] draws the robot and collision objects with and without
//!   padding. It labels each point using the nearest occluder and the
//!   interval covered by close padding at its pixel
//!   ([`MeshFilterSettings`], [`DrawnMesh`]).
//! - [`depth_points`]: the points a z16 depth frame reads, from the rays of
//!   its stream's pixels, which the caller makes one time from the stream's
//!   pinhole model.
//! - [`DistanceField`]: the distances of a map as it stands, and their
//!   gradient capped as a propagation field caps it ([`DistanceGradient`]).
//!
//! A voxel is keyed, a ray walked and a log-odds updated by OctoMap 1.10's
//! arithmetic, and a scan's labeled points inserted by the rules of MoveIt
//! 2.15.2's point cloud updater. A scan with nothing cut out still clears its
//! far points to the range: MoveIt's updater marks them beyond range only
//! while its shape mask holds a body. After the clouds of the ROS reference
//! harness, each point inside a sphere labeled cut out as MoveIt's shape mask
//! labels it, with no padding, the map holds the voxels that MoveIt's amd64
//! build holds, at its log-odds, bit for bit, on every architecture
//! (`tests/ros_reference_occupancy.rs`).
#![forbid(unsafe_code)]

mod depth;
mod distance;
mod grid;
mod key;
mod map;
mod mesh_filter;
mod ray;
mod scan_updates;
mod sensor_model;

pub use depth::{DepthError, depth_points};
pub use distance::{DistanceField, DistanceGradient, NotANumber};
pub use key::Key;
pub use map::{
    Bounds, Columns, InsertError, KnownColumn, MapError, PointLabel, Reading, Scan, ScanFilter,
    TOUCH_M, Voxel, VoxelBox, VoxelMap,
};
pub use mesh_filter::{
    ClippingPlanesError, DepthRangeError, DrawnMesh, MeshFilter, MeshFilterSettings,
};
