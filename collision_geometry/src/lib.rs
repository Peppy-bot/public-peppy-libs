//! Collision geometry for any robot, read from its URDF and its collision meshes.
//!
//! - [`fit`] fits the convex pieces of one body from its collision surfaces, one
//!   circumscribing hull per `<collision>` element, which holds its surface by
//!   construction, and checks that pieces together hold every vertex and face of a
//!   surface they stand in for.
//! - [`clip`] cuts a concave mesh into the slices of axis-aligned regions, which a URDF
//!   names as collision elements of their own.
//! - [`gjk`] measures the distance between two convex shapes, signed through contact.
//! - [`chain::ChainGeometry`] holds the pieces of every link that a serial chain moves
//!   and places them at a joint configuration, each piece with a bounding sphere.
//!   [`chain::BodyGeometry`] holds the links of the body fixed to the root around the
//!   chains.
//! - [`shapes`] holds the shapes of collision objects, boxes, spheres, cylinders and
//!   closed triangle meshes, and measures a convex body against them.
//! - [`spheres`] places the collision spheres of a `<collision>` element as MoveIt's
//!   CHOMP places them, along the bounding cylinder of the element grown by a padding.
//! - [`filter_mesh`] meshes a `<collision>` element or a shape as MoveIt's mesh filter
//!   draws it into a depth image, meshed by geometric_shapes and, for a robot link's
//!   mesh, its vertices merged within 0.1 mm, each vertex with its normal. Each piece of
//!   a chain and of a part it carries holds the mesh of its element, each link of the
//!   body the meshes of its elements, and each shape its own, built the first time it is
//!   asked for.
//! - [`urdf_collision`], [`stl`] and [`hull`] read the collision elements of a URDF
//!   (meshes, boxes, cylinders and spheres) and build the exact convex hull of a point
//!   cloud.
//!
//! Evidence for the chain geometry: at every configuration of the chain collision
//! scenarios of the ROS reference harness (`ros_reference`), the OpenArm v2 arms dressed
//! in their meshes and an arm dressed in primitives and a turned wedge, the chain carries
//! the links that MoveIt's chain carries, each at MoveIt's frame within 1e-12
//! (`tests/ros_reference_chain_collision.rs`).
//!
//! Rust, with the C library Qhull built from source for the exact convex hulls; no
//! hardware or messaging deps. The one unsafe code, a module of [`hull`], points Qhull's
//! messages at a stream in memory.
#![deny(unsafe_code)]

pub mod chain;
pub mod clip;
mod error;
pub mod filter_mesh;
pub mod fit;
pub mod gjk;
pub mod hull;
pub mod shapes;
mod simplify;
pub mod spheres;
pub mod stl;
#[cfg(test)]
mod test_support;
pub mod urdf_collision;

pub use error::{ContainmentFailure, GeometryError};

/// The linear-algebra crate of every type in this API, so a caller uses the same
/// `nalgebra` version.
pub use nalgebra;
