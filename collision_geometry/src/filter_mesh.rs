// Copyright 2008 Willow Garage, Inc.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the Willow Garage, Inc. nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Copyright 2011 Willow Garage, Inc.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the Willow Garage, Inc. nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// This file translates into Rust geometric_shapes 2.3.4's meshes of a resource, a box, a
// sphere, a cylinder and a set of vertices and triangles (mesh_operations.cpp, under the
// first notice) and its normals of a mesh's triangles and vertices (shapes.cpp, under the
// second).

//! The triangle meshes that MoveIt's mesh filter draws into a depth image: a robot link's
//! collision element or a collision object's shape as MoveIt hands it to the filter, each
//! vertex with its normal.
//!
//! MoveIt 2.15.2's planning scene monitor hands its octomap updater each collision shape
//! of each robot link, a mesh cloned and its vertices merged within 0.1 mm
//! (`planning_scene_monitor.cpp:900-913`), and each shape of an attached or a world object
//! as the object holds it (`planning_scene_monitor.cpp:1010, 1050`). The depth image
//! updater gives its mesh filter a mesh as it receives it, and a box, a sphere or a
//! cylinder meshed by geometric_shapes' `createMeshFromShape`
//! (`depth_image_octomap_updater.cpp:202-223`). The robot model reads a URDF `<mesh>` by
//! `createMeshFromResource` with the element's scale (`robot_model.cpp:1274-1283`). A
//! [`FilterMesh`] is that mesh, built by the rules of geometric_shapes 2.3.4 (the same
//! sources as its ros2 branch at `0c165d89`), each cited by file and line:
//!
//! - A `<mesh>` element: Assimp reads the file with `aiProcess_Triangulate |
//!   aiProcess_JoinIdenticalVertices`, with the normals and the colors of the vertices
//!   removed (`mesh_operations.cpp:243-253`), and each vertex is scaled componentwise
//!   (`mesh_operations.cpp:319-345`). Assimp 6.0.4, the version the ROS reference harness
//!   installs, reads a binary STL as three vertices per facet in the file's order, each
//!   facet a triangle of its three (`STLLoader.cpp:151-161, 448-494`), and removes the
//!   normals and the colors before it joins vertices (`PostStepRegistry.cpp:163-165,
//!   240-242`). It joins a vertex to an earlier one when the two hash alike and lie within
//!   1e-5 of each other (`JoinVerticesProcess.cpp:103-160, 270-301`). The hash is of the
//!   exact coordinates, 0.0 and -0.0 alike (libstdc++ 15 `functional_hash.h:248-249`), and
//!   the map compares the hashes first (`hashtable.h:54-58`, `hashtable_policy.h:1430-1438`),
//!   so the vertices at one exact position join, and each joined vertex takes the index of
//!   its first appearance. Each triangle keeps its place in the file, and its winding
//!   unless the scale mirrors the mesh (below). Then, as a robot link's mesh, its
//!   vertices merge within 0.1 mm as `Mesh::mergeVertices` merges them
//!   (`shapes.cpp:562-622`): each vertex in turn that no kept vertex has claimed is kept
//!   and claims every later vertex within 0.1 mm of it, a later claim replacing an
//!   earlier one, and each triangle names the kept vertex of each of its corners. A mesh
//!   whose vertices all stay keeps its normals; another has them computed anew.
//! - A box: its 8 corners and 12 triangles (`mesh_operations.cpp:393-439`).
//! - A sphere: rings of vertices about the z axis between its poles, and the two poles
//!   (`mesh_operations.cpp:441-508`). Each ring has a segment per centimeter of the
//!   equator, rounded, and the sphere a ring per centimeter of its diameter, rounded down,
//!   each at least 6 (`SphereDivisions`).
//! - A cylinder: rims of vertices about the z axis from its top to its bottom, and the
//!   center of each cap (`mesh_operations.cpp:510-579`). Each rim has 100 sides per meter
//!   of radius, rounded up and at least 6, and the rims stand apart by at most the length
//!   of a side's arc (`CylinderDivisions`).
//! - A collision object's closed mesh: its vertices and its triangles as the shape holds
//!   them (`createMeshFromVertices`, `mesh_operations.cpp:112-128`).
//!
//! The normal of a triangle is `(a - b) × (b - c)` of its corners `a`, `b`, `c`, made a
//! unit vector unless it is zero (`shapes.cpp:488-509`). The normal of a vertex is the sum
//! of the normals of the triangles about it, each weighted by the triangle's angle at the
//! vertex, made a unit vector unless it is zero (`shapes.cpp:511-560`), so a vertex whose
//! weighted normals sum to zero, such as one that no triangle names, has a zero normal.
//! Each rule takes a vector to a unit vector by dividing it by its norm when its squared
//! norm is more than 0, as Eigen 3.4.0 does (`Dot.h:124-151`).
//!
//! Two rules depart from geometric_shapes. The mesh of a sphere or a cylinder has at most
//! 2^20 vertices, and a sphere or a cylinder whose mesh has more is refused
//! ([`TooManyVertices`]); geometric_shapes meshes any size by the centimeter, a sphere of
//! radius 10 m into 12.6 million vertices. And a `<mesh>` element whose scale mirrors it,
//! the product of the scale's components negative (OpenArm v2's left arm's
//! `scale="1 -1 1"`), has the corners of each triangle reversed after the scale, so the
//! mirrored mesh winds outward as its file does. geometric_shapes scales the vertices and
//! copies each triangle's indices in the file's order (`mesh_operations.cpp:319-345`), so
//! its mirrored mesh winds inward and its vertex normals point in. MoveIt's mesh filter
//! moves each vertex along its normal by the padding (`stereo_camera_model.cpp:112-125`)
//! and culls the triangles whose winding its flip of the image's y axis makes front
//! facing, the triangles facing away from the camera (`mesh_filter_base.cpp:320-321`), so
//! it pads such a mesh inward and draws its far faces.
//!
//! A collision element's mesh stands in its link's frame, its vertices and its normals
//! moved by the element's origin; a shape's mesh stands in the shape's own frame. Each mesh
//! holds the sphere about the mean of its vertices that reaches the farthest one, reckoned
//! once, when the mesh is built ([`FilterMesh::bounding_sphere`]).

use std::collections::HashMap;
use std::f64::consts::PI;

use nalgebra::{Isometry3, Point3, Vector3};

use crate::gjk::enclosing_sphere;
use crate::shapes::position_bits;
use crate::urdf_collision::{Collision, CollisionGeometry, read_mesh, scaled};

/// The step, in meters, that divides a sphere: a segment per step of its equator, and a
/// ring per step of its diameter (`mesh_operations.cpp:449-452`).
const SPHERE_STEP_M: f64 = 0.01;

/// The fewest segments and rings of a sphere, and the fewest sides of a cylinder
/// (`mesh_operations.cpp:449, 452, 523`).
const MIN_DIVISIONS: u32 = 6;

/// The sides of a cylinder per meter of its radius (`tot_for_unit_cylinder`,
/// `mesh_operations.cpp:517`).
const CYLINDER_SIDES_PER_M: f64 = 100.0;

/// The most vertices of the mesh of a sphere or a cylinder, 2^20. With their normals and
/// the triangles, about twice as many, they take about 75 MB. A sphere's mesh has a vertex
/// per square centimeter of its surface, so every sphere of a radius up to
/// `SPHERE_FITS_UP_TO_RADIUS_M`, 2.88 m, fits: wider than an object within a robot's
/// reach. A cylinder's mesh has a vertex per side of each rim, the rims at most a side's
/// arc apart, so every cylinder of a radius from 1 cm to 1 m and up to 600 m long fits
/// (`CYLINDER_FITS_RADII_M`, `CYLINDER_FITS_UP_TO_LENGTH_M`). A box's mesh has 8 vertices
/// at any size. Each vertex's index fits a `u32`.
const MAX_PRIMITIVE_VERTICES: u32 = 1 << 20;

/// The radius, in meters, up to which every sphere's mesh fits `MAX_PRIMITIVE_VERTICES`.
const SPHERE_FITS_UP_TO_RADIUS_M: f64 = 2.88;

/// The least and the greatest radius, in meters, of the cylinders up to
/// `CYLINDER_FITS_UP_TO_LENGTH_M` long whose meshes all fit `MAX_PRIMITIVE_VERTICES`.
const CYLINDER_FITS_RADII_M: [f64; 2] = [0.01, 1.0];

/// The length, in meters, up to which every cylinder of a radius within
/// `CYLINDER_FITS_RADII_M` has a mesh that fits `MAX_PRIMITIVE_VERTICES`.
const CYLINDER_FITS_UP_TO_LENGTH_M: f64 = 600.0;

/// The 12 triangles of a box, each three indices into its corners (`mesh_operations.cpp:433-434`).
const BOX_TRIANGLES: [[u32; 3]; 12] = [
    [0, 1, 2],
    [2, 3, 0],
    [4, 3, 2],
    [2, 6, 4],
    [7, 6, 2],
    [2, 1, 7],
    [3, 4, 5],
    [5, 0, 3],
    [0, 5, 7],
    [7, 1, 0],
    [7, 5, 4],
    [4, 6, 7],
];

/// The distance, in meters, within which the vertices of a robot link's mesh merge
/// (`planning_scene_monitor.cpp:904-910`).
const MERGE_DISTANCE_M: f64 = 1e-4;

/// Eigen 3.4.0's `dummy_precision` of a double (`NumTraits.h:245`): two unit vectors
/// whose dot product lies below -1 plus it are opposite to Eigen (`Quaternion.h:653`).
const EIGEN_DUMMY_PRECISION: f64 = 1e-12;

/// A triangle mesh as MoveIt's mesh filter draws it: its vertices, the normal of each
/// vertex, and its triangles, each three indices into the vertices, with the sphere that
/// holds its vertices.
#[derive(Debug, Clone, PartialEq)]
pub struct FilterMesh {
    vertices: Vec<Point3<f64>>,
    normals: Vec<Vector3<f64>>,
    triangles: Vec<[u32; 3]>,
    center: Point3<f64>,
    bound_radius: f64,
}

impl FilterMesh {
    pub fn vertices(&self) -> &[Point3<f64>] {
        &self.vertices
    }

    /// The center and the radius of a sphere that holds every vertex, and so every
    /// triangle: the mean of the vertices, and its distance to the farthest one
    /// ([`enclosing_sphere`]), reckoned once, when the mesh is built.
    pub fn bounding_sphere(&self) -> (Point3<f64>, f64) {
        (self.center, self.bound_radius)
    }

    /// The normal of each vertex, in the order of the vertices: a unit vector, or zero.
    pub fn normals(&self) -> &[Vector3<f64>] {
        &self.normals
    }

    /// Each triangle, three indices into the vertices.
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    /// The mesh of a robot link's URDF `<collision>` element in its link's frame, its mesh
    /// file read from `meshes_dir` as [`Collision::surface`] reads it. Refused for a sphere
    /// or a cylinder whose mesh has more than 2^20 vertices ([`TooManyVertices`]).
    pub fn of_collision(element: &Collision, meshes_dir: &str) -> Result<Self, String> {
        let local = match &element.geometry {
            CollisionGeometry::Mesh { basename, scale } => {
                Self::of_mesh_file(&read_mesh(meshes_dir, basename)?, scale)
            }
            CollisionGeometry::Box { size } => Self::cuboid(*size),
            CollisionGeometry::Cylinder { radius, length } => {
                let divisions =
                    CylinderDivisions::of(*radius, *length).map_err(|e| e.to_string())?;
                Self::cylinder(*radius, *length, divisions)
            }
            CollisionGeometry::Sphere { radius } => {
                let divisions = SphereDivisions::of(*radius).map_err(|e| e.to_string())?;
                Self::sphere(*radius, divisions)
            }
        };
        Ok(local.placed(&element.origin))
    }

    /// The surface of a robot link's `<collision>` element in its own frame, as
    /// [`Collision::surface`] gives it before its origin places it, and the element's mesh
    /// as [`FilterMesh::of_collision`] gives it, a mesh element's file read once.
    pub(crate) fn with_local_surface(
        element: &Collision,
        meshes_dir: &str,
    ) -> Result<(Vec<Point3<f64>>, Self), String> {
        let CollisionGeometry::Mesh { basename, scale } = &element.geometry else {
            return Ok((
                element.local_surface(meshes_dir)?,
                Self::of_collision(element, meshes_dir)?,
            ));
        };
        let corners = read_mesh(meshes_dir, basename)?;
        let mesh = Self::of_mesh_file(&corners, scale).placed(&element.origin);
        Ok((scaled(&corners, scale), mesh))
    }

    /// The mesh of a box about the origin, its sides along the axes, of the lengths
    /// `size`.
    pub(crate) fn cuboid(size: Vector3<f64>) -> Self {
        let (x, y, z) = (size.x / 2.0, size.y / 2.0, size.z / 2.0);
        let corners = [
            [-x, -y, -z],
            [x, -y, -z],
            [x, -y, z],
            [-x, -y, z],
            [-x, y, z],
            [-x, y, -z],
            [x, y, z],
            [x, y, -z],
        ];
        Self::mesh(corners.map(Point3::from).to_vec(), BOX_TRIANGLES.to_vec())
    }

    /// The mesh of a sphere of a positive `radius` about the origin, divided by `divisions`,
    /// a sphere's of that radius.
    pub(crate) fn sphere(radius: f64, divisions: SphereDivisions) -> Self {
        let SphereDivisions { segments, rings } = divisions;
        let segment_angle = PI * 2.0 / segments as f64;
        let ring_angle = PI / (rings + 1) as f64;
        let on_rings = (0..rings).flat_map(|ring| {
            let polar = ring_angle * (ring + 1) as f64;
            (0..segments).map(move |segment| {
                let azimuth = segment as f64 * segment_angle;
                Point3::new(
                    radius * polar.sin() * azimuth.cos(),
                    radius * polar.sin() * azimuth.sin(),
                    radius * polar.cos(),
                )
            })
        });
        let vertices = on_rings
            .chain([
                Point3::new(0.0, 0.0, radius),
                Point3::new(0.0, 0.0, -radius),
            ])
            .collect();
        let next = move |segment: u32| {
            if segment == segments - 1 {
                0
            } else {
                segment + 1
            }
        };
        let bands = (0..rings - 1).flat_map(|ring| {
            (0..segments).flat_map(move |segment| {
                let (upper, lower) = (ring * segments, (ring + 1) * segments);
                let (a, b) = (upper + segment, upper + next(segment));
                let (c, d) = (lower + segment, lower + next(segment));
                [[a, c, b], [b, c, d]]
            })
        });
        let (north, south) = (rings * segments, rings * segments + 1);
        let last = (rings - 1) * segments;
        let caps = (0..segments).flat_map(|segment| {
            [
                [north, segment, next(segment)],
                [last + segment, south, last + next(segment)],
            ]
        });
        Self::mesh(vertices, bands.chain(caps).collect())
    }

    /// The mesh of a cylinder of a positive `radius` and `length` about the z axis,
    /// centered on the origin, divided by `divisions`, a cylinder's of that radius and
    /// length.
    pub(crate) fn cylinder(radius: f64, length: f64, divisions: CylinderDivisions) -> Self {
        let CylinderDivisions { sides, bands } = divisions;
        let side_angle = PI * 2.0 / sides as f64;
        let band_length = length / bands as f64;
        let rim = move |z: f64| {
            (0..sides).map(move |side| {
                let azimuth = side_angle * side as f64;
                Point3::new(radius * azimuth.cos(), radius * azimuth.sin(), z)
            })
        };
        let rim_heights = std::iter::once(length / 2.0)
            .chain((0..bands - 1).map(|band| length / 2.0 - (band + 1) as f64 * band_length))
            .chain([-length / 2.0]);
        let vertices = rim_heights
            .flat_map(rim)
            .chain([
                Point3::new(0.0, 0.0, length / 2.0),
                Point3::new(0.0, 0.0, -length / 2.0),
            ])
            .collect();
        let next = move |side: u32| if side == sides - 1 { 0 } else { side + 1 };
        let (top, bottom) = ((bands + 1) * sides, (bands + 1) * sides + 1);
        let bottom_rim = bands * sides;
        let top_cap = (0..sides).map(|side| [top, side, next(side)]);
        let bottom_cap =
            (0..sides).map(|side| [bottom, bottom_rim + next(side), bottom_rim + side]);
        let walls = (0..bands).flat_map(|band| {
            (0..sides).flat_map(move |side| {
                let (upper, lower) = (band * sides, (band + 1) * sides);
                let (a, b) = (upper + side, upper + next(side));
                let (c, d) = (lower + side, lower + next(side));
                [[b, a, c], [b, c, d]]
            })
        });
        Self::mesh(vertices, top_cap.chain(bottom_cap).chain(walls).collect())
    }

    /// The mesh of `triangles`, each three indices into `vertices`, each vertex as given.
    ///
    /// # Panics
    ///
    /// On a triangle that names a vertex past the end of `vertices`.
    pub(crate) fn mesh(vertices: Vec<Point3<f64>>, triangles: Vec<[u32; 3]>) -> Self {
        let normals = vertex_normals(&vertices, &triangles);
        Self::bounded(vertices, normals, triangles)
    }

    /// The mesh of `vertices`, the normal of each, and `triangles`, with the sphere that
    /// holds the vertices.
    fn bounded(
        vertices: Vec<Point3<f64>>,
        normals: Vec<Vector3<f64>>,
        triangles: Vec<[u32; 3]>,
    ) -> Self {
        let (center, bound_radius) = enclosing_sphere(std::iter::once((vertices.as_slice(), 0.0)));
        Self {
            vertices,
            normals,
            triangles,
            center,
            bound_radius,
        }
    }

    /// The mesh of a robot link's mesh file, `corners` three per triangle in the file's
    /// order, scaled componentwise by `scale`: its corners joined, then its vertices merged.
    fn of_mesh_file(corners: &[Point3<f64>], scale: &Vector3<f64>) -> Self {
        Self::joined(corners, scale).merged(MERGE_DISTANCE_M)
    }

    /// The mesh of the triangles of a mesh file, `corners` three per triangle in the
    /// file's order, the corners at one position joined into the vertex of their first
    /// appearance, and each vertex scaled componentwise by `scale`. A scale that mirrors
    /// the mesh, the product of its components negative, reverses the corners of each
    /// triangle, so the mesh winds as the file does.
    fn joined(corners: &[Point3<f64>], scale: &Vector3<f64>) -> Self {
        let mut index_of: HashMap<[u64; 3], u32> = HashMap::new();
        let mut vertices = Vec::new();
        let indices: Vec<u32> = corners
            .iter()
            .map(|corner| {
                *index_of
                    .entry(corner.coords.map(position_bits).into())
                    .or_insert_with(|| {
                        vertices.push(Point3::from(corner.coords.component_mul(scale)));
                        u32::try_from(vertices.len() - 1)
                            .expect("a mesh file names fewer than 2^32 vertices")
                    })
            })
            .collect();
        let mirrored = scale.x * scale.y * scale.z < 0.0;
        let triangles = indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&[a, b, c]| if mirrored { [c, b, a] } else { [a, b, c] })
            .collect();
        Self::mesh(vertices, triangles)
    }

    /// The mesh with its vertices merged within `threshold`: each vertex in turn that no
    /// kept vertex has claimed is kept and claims every later vertex within `threshold` of
    /// it, a later claim replacing an earlier one, and each triangle names the kept vertex
    /// of each of its corners, the normals computed anew. A mesh whose vertices all stay
    /// is returned as it is.
    fn merged(self, threshold: f64) -> Self {
        let threshold_squared = threshold * threshold;
        let count = u32::try_from(self.vertices.len()).expect("a mesh names its vertices by u32");
        // Each vertex names itself until a kept vertex claims it, then the index of the
        // kept vertex that claimed it last.
        let mut kept_index_of: Vec<u32> = (0..count).collect();
        let mut kept = Vec::new();
        for first in 0..count {
            if kept_index_of[first as usize] != first {
                continue;
            }
            let position = self.vertices[first as usize];
            let index = u32::try_from(kept.len()).expect("fewer kept vertices than vertices");
            kept_index_of[first as usize] = index;
            kept.push(position);
            for later in first + 1..count {
                if (position - self.vertices[later as usize]).norm_squared() <= threshold_squared {
                    kept_index_of[later as usize] = index;
                }
            }
        }
        if kept.len() == self.vertices.len() {
            return self;
        }
        let triangles = self
            .triangles
            .iter()
            .map(|corners| corners.map(|v| kept_index_of[v as usize]))
            .collect();
        Self::mesh(kept, triangles)
    }

    /// The mesh moved by `pose`: its vertices placed and its normals turned, its sphere
    /// reckoned about the placed vertices.
    fn placed(self, pose: &Isometry3<f64>) -> Self {
        Self::bounded(
            self.vertices.iter().map(|v| pose * v).collect(),
            self.normals.iter().map(|n| pose.rotation * n).collect(),
            self.triangles,
        )
    }
}

/// A sphere or a cylinder whose mesh has more than `MAX_PRIMITIVE_VERTICES` vertices, 2^20.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum TooManyVertices {
    #[error(
        "a sphere of radius {radius} meshes into more than {max} vertices for the mesh \
         filter, the most a shape meshes into; a sphere of a radius up to {fits} fits",
        max = MAX_PRIMITIVE_VERTICES,
        fits = SPHERE_FITS_UP_TO_RADIUS_M
    )]
    Sphere { radius: f64 },
    #[error(
        "a cylinder of radius {radius}, {length} long, meshes into more than {max} vertices \
         for the mesh filter, the most a shape meshes into; a cylinder of a radius from \
         {least} to {most}, up to {longest} long, fits",
        max = MAX_PRIMITIVE_VERTICES,
        least = CYLINDER_FITS_RADII_M[0],
        most = CYLINDER_FITS_RADII_M[1],
        longest = CYLINDER_FITS_UP_TO_LENGTH_M
    )]
    Cylinder { radius: f64, length: f64 },
}

/// How geometric_shapes divides a sphere, its mesh within `MAX_PRIMITIVE_VERTICES`:
/// `segments` vertices about the z axis on each of its `rings`, a segment per centimeter of
/// its equator, rounded, and a ring per centimeter of its diameter, rounded down, each at
/// least 6 (`mesh_operations.cpp:449-452`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SphereDivisions {
    segments: u32,
    rings: u32,
}

impl SphereDivisions {
    /// The divisions of a sphere of a positive `radius`; refused when its mesh has more
    /// than `MAX_PRIMITIVE_VERTICES` vertices.
    pub(crate) fn of(radius: f64) -> Result<Self, TooManyVertices> {
        let refused = TooManyVertices::Sphere { radius };
        let segments = whole(0.5 + 2.0 * PI * radius / SPHERE_STEP_M).ok_or(refused)?;
        let rings = whole(2.0 * radius / SPHERE_STEP_M).ok_or(refused)?;
        let divisions = Self {
            segments: segments.max(MIN_DIVISIONS),
            rings: rings.max(MIN_DIVISIONS),
        };
        within_limit(divisions.vertices())
            .then_some(divisions)
            .ok_or(refused)
    }

    /// The vertices of the sphere's mesh, each ring's and the two poles; `None` past
    /// `u32::MAX`.
    fn vertices(&self) -> Option<u32> {
        self.rings.checked_mul(self.segments)?.checked_add(2)
    }
}

/// How geometric_shapes divides a cylinder, its mesh within `MAX_PRIMITIVE_VERTICES`:
/// `sides` vertices about the z axis on each rim, 100 per meter of radius, rounded up and at
/// least 6, and `bands` between its rims, each at most a side's arc long, at least one
/// (`mesh_operations.cpp:517-526`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CylinderDivisions {
    sides: u32,
    bands: u32,
}

impl CylinderDivisions {
    /// The divisions of a cylinder of a positive `radius` and `length`; refused when its
    /// mesh has more than `MAX_PRIMITIVE_VERTICES` vertices.
    pub(crate) fn of(radius: f64, length: f64) -> Result<Self, TooManyVertices> {
        let refused = TooManyVertices::Cylinder { radius, length };
        let sides = whole((CYLINDER_SIDES_PER_M * radius).ceil())
            .ok_or(refused)?
            .max(MIN_DIVISIONS);
        let side_arc = PI * 2.0 / sides as f64 * radius;
        let bands = whole((length.abs() / side_arc).ceil())
            .ok_or(refused)?
            .max(1);
        let divisions = Self { sides, bands };
        within_limit(divisions.vertices())
            .then_some(divisions)
            .ok_or(refused)
    }

    /// The vertices of the cylinder's mesh, a rim atop each band and below the last, and
    /// the two cap centers; `None` past `u32::MAX`.
    fn vertices(&self) -> Option<u32> {
        self.bands
            .checked_add(1)?
            .checked_mul(self.sides)?
            .checked_add(2)
    }
}

/// A whole number of divisions as a `u32`, its fraction cut off; `None` past `u32::MAX`,
/// and for NaN.
fn whole(divisions: f64) -> Option<u32> {
    (divisions <= f64::from(u32::MAX)).then_some(divisions as u32)
}

/// Whether a mesh of `vertices`, `None` past `u32::MAX`, has at most
/// `MAX_PRIMITIVE_VERTICES`.
fn within_limit(vertices: Option<u32>) -> bool {
    vertices.is_some_and(|vertices| vertices <= MAX_PRIMITIVE_VERTICES)
}

/// The normal of each of `vertices`: the sum of the normals of `triangles` about it, each
/// weighted by the triangle's angle at the vertex, made a unit vector unless it is zero.
fn vertex_normals(vertices: &[Point3<f64>], triangles: &[[u32; 3]]) -> Vec<Vector3<f64>> {
    let mut sums = vec![Vector3::zeros(); vertices.len()];
    for corners in triangles {
        let [a, b, c] = corners.map(|v| vertices[v as usize]);
        let normal = unit_unless_zero((a - b).cross(&(b - c)));
        let angles = [
            angle_between(b - a, c - a),
            angle_between(a - b, c - b),
            angle_between(a - c, b - c),
        ];
        for (&vertex, angle) in corners.iter().zip(angles) {
            sums[vertex as usize] += normal * angle;
        }
    }
    sums.into_iter().map(unit_unless_zero).collect()
}

/// `v` divided by its norm when its squared norm is more than 0, else `v` itself.
fn unit_unless_zero(v: Vector3<f64>) -> Vector3<f64> {
    let squared = v.norm_squared();
    if squared > 0.0 { v / squared.sqrt() } else { v }
}

/// The angle between `from` and `to`, from 0 to pi, as geometric_shapes measures a
/// triangle's angle at a vertex (`shapes.cpp:536-539`): the angle of Eigen 3.4.0's
/// quaternion between the two (`Quaternion.h:638-672`, `AngleAxis.h:170-191`). Of their
/// unit vectors `u` and `v`, it is `2 atan2(|u × v| / s, s / 2)` with
/// `s = sqrt(2 (1 + u · v))`, and for two that are opposite to Eigen, `2 atan2(sqrt(1 -
/// w²), w)` with `w² = (1 + u · v) / 2`. A zero vector stands at 0 to every vector.
fn angle_between(from: Vector3<f64>, to: Vector3<f64>) -> f64 {
    let (u, v) = (unit_unless_zero(from), unit_unless_zero(to));
    let cosine = v.dot(&u);
    let (sine_of_half, cosine_of_half) = if cosine < -1.0 + EIGEN_DUMMY_PRECISION {
        let w_squared = (1.0 + cosine.max(-1.0)) * 0.5;
        ((1.0 - w_squared).sqrt(), w_squared.sqrt())
    } else {
        let s = ((1.0 + cosine) * 2.0).sqrt();
        ((u.cross(&v) * (1.0 / s)).norm(), s * 0.5)
    };
    2.0 * sine_of_half.atan2(cosine_of_half)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hegel::TestCase;
    use hegel::generators as gs;
    use std::f64::consts::FRAC_PI_2;

    /// The corners of the triangles `triangles`, each three indices into `vertices`.
    fn corners_of(vertices: &[[f64; 3]], triangles: &[[usize; 3]]) -> Vec<Point3<f64>> {
        triangles
            .iter()
            .flatten()
            .map(|&v| Point3::from(vertices[v]))
            .collect()
    }

    /// Corners at one position join into the vertex of their first appearance, -0.0
    /// joining 0.0, each triangle keeps its corners in the file's order, and each vertex
    /// is scaled after the join.
    #[test]
    fn corners_at_one_position_join_into_their_first_vertex() {
        let corners = corners_of(
            &[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [-0.0, 0.0, -0.0],
                [0.0, -0.0, 0.0],
            ],
            &[[3, 0, 1], [4, 2, 0], [1, 2, 3]],
        );
        let mesh = FilterMesh::joined(&corners, &Vector3::new(2.0, -1.0, -0.5));
        let expected = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -0.5],
        ];
        assert_eq!(mesh.vertices(), expected.map(Point3::from));
        assert_eq!(mesh.triangles(), [[0, 1, 2], [0, 3, 1], [2, 3, 0]]);
    }

    /// Each vertex in turn that no kept vertex has claimed is kept and claims every later
    /// vertex within 0.1 mm, a later claim replacing an earlier one: along x, the vertex at
    /// 0.09 mm, claimed by the one at 0 and then by the one at 0.15 mm, names the second,
    /// and the one at 0.12 mm, beyond the reach of the first, names the second too.
    #[test]
    fn merging_keeps_each_unclaimed_vertex_and_names_its_last_claim() {
        let vertices = [
            [0.0, 0.0, 0.0],
            [1.5e-4, 0.0, 0.0],
            [0.9e-4, 0.0, 0.0],
            [1.2e-4, 0.0, 0.0],
            [0.0, 0.5, 0.0],
        ]
        .map(Point3::from)
        .to_vec();
        let mesh = FilterMesh::mesh(vertices.clone(), vec![[0, 2, 4], [1, 3, 4], [2, 4, 3]])
            .merged(MERGE_DISTANCE_M);
        assert_eq!(mesh.vertices(), [vertices[0], vertices[1], vertices[4]]);
        assert_eq!(mesh.triangles(), [[0, 1, 2], [1, 1, 2], [1, 2, 1]]);
        assert_eq!(
            mesh.normals(),
            FilterMesh::mesh(mesh.vertices().to_vec(), mesh.triangles().to_vec()).normals()
        );
    }

    /// A robot link's mesh has as many vertices as MoveIt draws of it: the distinct positions
    /// of its file's corners, then fewer once merged within 0.1 mm, for one mesh of each
    /// bundled arm and for every distinct collision mesh of OpenArm v2, each count measured
    /// by a literal port of `mergeVertices` over the same files.
    #[test]
    fn a_links_mesh_merges_its_vertices_as_moveit_merges_them() {
        let mesh_of = |model: &str, basename: &str, scale: Vector3<f64>| {
            let corners = read_mesh(&crate::test_support::bundled_meshes(model), basename)
                .expect("the mesh reads");
            let joined = FilterMesh::joined(&corners, &scale);
            let count = joined.vertices().len();
            (count, joined.merged(MERGE_DISTANCE_M).vertices().len())
        };
        let millimeters = Vector3::repeat(0.001);
        for (model, basename, scale, joined, merged) in [
            ("openarm_v2", "body_link0_plate.stl", millimeters, 376, 204),
            (
                "openarm_v2",
                "link6.stl",
                Vector3::new(1.0, -1.0, 1.0),
                508,
                498,
            ),
            (
                "openarm_v1",
                "link6_symp.stl",
                Vector3::new(0.001, -0.001, 0.001),
                302,
                286,
            ),
            (
                "so101",
                "wrist_roll_pitch_so101_v2.stl",
                Vector3::repeat(1.0),
                3650,
                1811,
            ),
        ] {
            assert_eq!(
                mesh_of(model, basename, scale),
                (joined, merged),
                "{model} {basename}"
            );
        }
        let model =
            robot_description::model("openarm_v2").expect("robot_description bundles OpenArm v2");
        let collisions =
            crate::urdf_collision::UrdfCollisions::from_urdf(model.description().urdf())
                .expect("parse");
        let mut distinct: Vec<(String, Vector3<f64>)> = Vec::new();
        for link in collisions.collision_link_names() {
            for element in collisions.collisions_of(&link) {
                if let CollisionGeometry::Mesh { basename, scale } = &element.geometry
                    && !distinct.contains(&(basename.clone(), *scale))
                {
                    distinct.push((basename.clone(), *scale));
                }
            }
        }
        let total = distinct
            .iter()
            .map(|(basename, scale)| mesh_of("openarm_v2", basename, *scale))
            .fold((0, 0), |(joined, merged), (j, m)| (joined + j, merged + m));
        assert_eq!(total, (14_805, 13_779));
    }

    /// The angle between two vectors: 0 along one direction, a right angle across, pi
    /// between opposite vectors, pi less 1e-6 between two that Eigen takes as opposite,
    /// and 0 from a zero vector.
    #[test]
    fn the_angle_between_two_vectors_runs_from_0_to_pi() {
        let x = Vector3::x();
        assert_eq!(angle_between(x, x * 3.0), 0.0);
        assert!((angle_between(x, Vector3::y() * 2.0) - FRAC_PI_2).abs() < 1e-15);
        assert_eq!(angle_between(x, -x), PI);
        let nearly_opposite = Vector3::new(-1.0, 1e-6, 0.0);
        assert!(x.dot(&nearly_opposite.normalize()) < -1.0 + EIGEN_DUMMY_PRECISION);
        assert!((angle_between(x, nearly_opposite) - (PI - 1e-6)).abs() < 1e-9);
        assert_eq!(angle_between(Vector3::zeros(), x), 0.0);
    }

    /// The divisions of a drawn sphere and of a drawn cylinder count as many vertices as
    /// their meshes have.
    #[hegel::test]
    fn the_divisions_count_the_vertices_of_their_mesh(tc: TestCase) {
        let radius = tc.draw(gs::floats().min_value(0.001).max_value(0.3));
        let length = tc.draw(gs::floats().min_value(0.001).max_value(1.0));
        let sphere = SphereDivisions::of(radius).expect("a small sphere");
        let cylinder = CylinderDivisions::of(radius, length).expect("a small cylinder");
        let sphere_mesh = FilterMesh::sphere(radius, sphere);
        let cylinder_mesh = FilterMesh::cylinder(radius, length, cylinder);
        let count = |mesh: &FilterMesh| u32::try_from(mesh.vertices().len()).ok();
        assert_eq!(sphere.vertices(), count(&sphere_mesh));
        assert_eq!(cylinder.vertices(), count(&cylinder_mesh));
    }

    /// Every sphere up to the radius a sphere's refusal names, and every cylinder of the
    /// radii and up to the length a cylinder's refusal names, meshes within the limit: a
    /// drawn sphere and a drawn cylinder.
    #[hegel::test]
    fn the_sizes_a_refusal_names_mesh_within_the_limit(tc: TestCase) {
        let [least, most] = CYLINDER_FITS_RADII_M;
        let sphere = tc.draw(
            gs::floats()
                .min_value(1e-6)
                .max_value(SPHERE_FITS_UP_TO_RADIUS_M),
        );
        let radius = tc.draw(gs::floats().min_value(least).max_value(most));
        let length = tc.draw(
            gs::floats()
                .min_value(1e-6)
                .max_value(CYLINDER_FITS_UP_TO_LENGTH_M),
        );
        assert!(SphereDivisions::of(sphere).is_ok(), "a sphere of {sphere}");
        assert!(
            CylinderDivisions::of(radius, length).is_ok(),
            "a cylinder of {radius}, {length} long"
        );
    }

    /// The corners of the sizes the refusals name mesh within the limit, the cylinder of
    /// the most vertices among them, 1 m in radius and 600 m long. A sphere or a cylinder
    /// whose mesh passes the limit is refused, however far past: a sphere a centimeter past
    /// the radius its refusal names; one of 10 m, of 12.6 million vertices; one of
    /// 261.452 m, whose count is 2^33 plus 5,160, within the limit modulo 2^32; and one of
    /// 1e300 m, whose divisions pass `u32::MAX`. A cylinder of 1 m and 700 m long; one of
    /// 10 m and 269,863 m long, whose count is 2^32 plus 37,706; one of 1e-300 m and 1 m
    /// long, whose bands pass `u32::MAX`; and one of 1e300 m, whose sides do.
    #[test]
    fn a_mesh_past_the_limit_is_refused_however_far_past() {
        let [least, most] = CYLINDER_FITS_RADII_M;
        assert!(SphereDivisions::of(SPHERE_FITS_UP_TO_RADIUS_M).is_ok());
        for radius in [least, most] {
            assert!(CylinderDivisions::of(radius, CYLINDER_FITS_UP_TO_LENGTH_M).is_ok());
        }
        for radius in [2.89, 10.0, 261.452, 1e300] {
            assert_eq!(
                SphereDivisions::of(radius),
                Err(TooManyVertices::Sphere { radius })
            );
        }
        for (radius, length) in [(1.0, 700.0), (10.0, 269_863.0), (1e-300, 1.0), (1e300, 1.0)] {
            assert_eq!(
                CylinderDivisions::of(radius, length),
                Err(TooManyVertices::Cylinder { radius, length })
            );
        }
    }

    /// A refusal names the shape, its size, the limit and the sizes that fit.
    #[test]
    fn a_refusal_names_the_shape_the_limit_and_what_fits() {
        assert_eq!(
            TooManyVertices::Sphere { radius: 200.0 }.to_string(),
            "a sphere of radius 200 meshes into more than 1048576 vertices for the mesh \
             filter, the most a shape meshes into; a sphere of a radius up to 2.88 fits"
        );
        assert_eq!(
            TooManyVertices::Cylinder {
                radius: 1e-9,
                length: 1.0
            }
            .to_string(),
            "a cylinder of radius 0.000000001, 1 long, meshes into more than 1048576 \
             vertices for the mesh filter, the most a shape meshes into; a cylinder of a \
             radius from 0.01 to 1, up to 600 long, fits"
        );
    }

    /// The most vertices and triangles of a drawn mesh.
    const MAX_DRAWN: usize = 12;

    /// A point of the grid of a decimeter's spacing within two of the origin on each axis.
    #[hegel::composite]
    fn grid_points(tc: &TestCase) -> Vector3<f64> {
        let [x, y, z] = tc.draw(gs::arrays(gs::integers::<i32>().min_value(-2).max_value(2)));
        Vector3::new(x as f64, y as f64, z as f64) * 0.1
    }

    /// Each vertex normal of a drawn mesh is a unit vector or zero: vertices on a small
    /// grid, each drawn on one drawn line or anywhere on the grid, so that triangles often
    /// repeat a corner or lie on the line with a corner between the other two, and
    /// vertices that no triangle names.
    #[hegel::test]
    fn each_vertex_normal_is_a_unit_vector_or_zero(tc: TestCase) {
        let (line_start, line_step) = (tc.draw(grid_points()), tc.draw(grid_points()));
        let count = tc.draw(gs::integers::<usize>().min_value(1).max_value(MAX_DRAWN));
        let vertices: Vec<Point3<f64>> = (0..count)
            .map(|_| {
                if tc.draw(gs::booleans()) {
                    let steps = tc.draw(gs::integers::<i32>().min_value(-2).max_value(2));
                    Point3::from(line_start + line_step * steps as f64)
                } else {
                    Point3::from(tc.draw(grid_points()))
                }
            })
            .collect();
        let last = u32::try_from(vertices.len() - 1).expect("a few vertices");
        let triangles = tc.draw(
            gs::vecs(gs::arrays(
                gs::integers::<u32>().min_value(0).max_value(last),
            ))
            .max_size(MAX_DRAWN),
        );
        let mesh = FilterMesh::mesh(vertices, triangles);
        for normal in mesh.normals() {
            let norm = normal.norm();
            assert!(
                *normal == Vector3::zeros() || (norm - 1.0).abs() < 1e-12,
                "the normal {normal} is {norm} long"
            );
        }
    }
}
