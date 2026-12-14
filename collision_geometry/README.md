# collision_geometry

Collision geometry for any robot, read from its URDF and its collision meshes: the
convex pieces of each body, the distance between convex shapes, the pieces of a serial
chain placed at a joint configuration, and the shapes of collision objects. No hardware
or messaging dependencies.

- `fit::fit_pieces` fits the convex pieces of one body to its collision elements: one
  circumscribing polytope per `<collision>` element, which holds its element by
  construction. `fit::verify_contains` checks that pieces together hold every vertex and
  every face of a mesh they stand in for.
- `clip::ClipRegion::slice` cuts a concave mesh into the slice of an axis-aligned
  region, which a URDF names as a collision element of its own.
- `gjk` measures the distance between two convex shapes, signed through contact.
- `chain::ChainGeometry` holds the pieces of every link that a serial chain's joints
  move, and places them at a configuration, each with a bounding sphere.
- `chain::Rider` is a body that a link of a chain carries rigidly: a part of the robot,
  such as a gripper finger at the gripper's opening, or a shape of a collision object
  attached to the link. It holds its name, the part's link name or the object's id, the
  segment of the link that carries it, its offset in that link's frame, and its body in
  its own frame (`RiderBody`): a part, with its pieces and the bodies of their collision
  spheres, or the object's shape.
  `ChainGeometry::carried` gives the parts below the chain's links across movable
  joints off its path, each a `CarriedPart` placed with those joints at 0, as riders.
- `chain::BodyGeometry` holds the links that fixed joints alone join to the URDF root,
  the robot's body around its chains, each with the meshes MoveIt's mesh filter draws
  of its elements.
- `shapes` holds the shapes of collision objects: a box, a sphere, a cylinder, and a
  closed triangle mesh in a bounding volume hierarchy, as FCL holds one. It measures a
  convex body against a shape, a mesh by its triangles, so a body passes through the
  open corner of an L-shaped mesh, and a body wholly inside a mesh lies at a negative
  distance; it gives the box along the frame's axes that holds a placed shape.
- `spheres` places the collision spheres of a `<collision>` element as MoveIt's CHOMP
  places them (see Collision spheres); each piece of a chain, and of a part it carries,
  holds the body they are placed on.
- `filter_mesh::FilterMesh` is the triangle mesh that MoveIt's mesh filter draws of a
  `<collision>` element or a shape, each vertex with its normal, as geometric_shapes
  meshes it, with a sphere that bounds it (see Filter meshes); each piece of a chain and of
  a part it carries holds the
  mesh of its element, each link of the body the meshes of its elements, and each shape
  its own.
- `urdf_collision`, `stl` and `hull` read the collision elements of a URDF (meshes,
  boxes, cylinders and spheres) and build the exact convex hull of a point cloud.

[`self_collision_model`](../self_collision_model) builds the self-collision model of a
robot of serial chains on this crate, OpenArm's and SO-101's among them.

## Quick start

```rust
use chain_kinematics::{ChainSpec, JointSelection};
use collision_geometry::chain::{BodyGeometry, ChainGeometry};

let left = ChainGeometry::<7>::from_urdf(&urdf, &meshes_dir, &ChainSpec {
    base_link: Some("openarm_left_link0"),
    tip_link: "openarm_left_tcp",
    joints: JointSelection::PathOrder,
})?;

// Every piece of every link, placed in the frame of the URDF root.
for (link, piece) in left.place(&q).pieces() {
    let (center, radius) = piece.bounding_sphere();
}

// The body fixed around the arms: the mesh MoveIt's mesh filter draws of each of its
// elements, with its link's frame in the frame of the URDF root.
let body = BodyGeometry::from_urdf(&urdf, &meshes_dir)?;
for (mesh, frame) in body.filter_meshes() {
    let triangles = mesh.triangles();
}
```

## The links of a chain

A chain carries the links whose pose its driven joints decide: the child link of each
joint it drives, every link fixed below one, down to the tip and past it, and links
below a movable joint of the path that the chain does not drive, which it holds at 0.
It leaves out a link below a movable joint off the path, such as a gripper finger, and
a link fixed to the root. A link has one piece per `<collision>` element, fitted to
that element in the link's frame.

A `<mesh>` element gives its triangles, scaled by its `scale`. A `<box>` gives its own
faces, a `<cylinder>` the faces of a 64-sided prism whose faces touch it, and a
`<sphere>` the faces of a polytope of 1024 points whose nearest face touches it, so
each piece holds its primitive. Each element is moved by its `<origin>`. A
`<capsule>`, and a primitive whose size is not positive and finite, is refused with an
error naming its link.

## The body

A body holds the links that fixed joints alone join to the URDF root, the root among
them, each with collision elements: the parts of the robot that stand where they are
whatever its joints do, such as a torso and the mounts of its arms. A link holds the
mesh that MoveIt's mesh filter draws of each of its `<collision>` elements, in the link's
frame (see Filter meshes). `fit::fit_fixed_link` fits the pieces of such a link in the
frame of the URDF root, as a self model's fixed bodies are fitted.

## The fit

Every collision element is wrapped in a convex polytope. A body fits one polytope per
element. A concave mesh, whose one polytope bulges far past it, is cut into the slices
of clip regions (`ClipRegion::slice`), which its URDF names as elements of their own, so
each slice gets its own fit; `fit::verify_contains` checks that the pieces jointly
contain the mesh. The example `openarm_torso_pieces` cuts the OpenArm torso so, into the
eight pieces robot_description's OpenArm URDFs name:

```sh
cargo run --example openarm_torso_pieces
```

The fit is conservative, so a distance to it is a lower bound on the distance to the
mesh:

- Every plane of a fit is a supporting plane of the mesh cloud: its offset is the
  cloud's own support value along its normal, so its halfspace holds the whole mesh,
  and so does the intersection of any number of them.
- The fit (`simplify`) refines outward from the cloud's axis-aligned bounding box by
  Kamenev's estimate refinement: it takes the polytope vertex farthest outside the
  mesh's convex hull and cuts it off with the supporting plane that touches the hull
  at that vertex's nearest point, until every vertex lies within 1 mm of the hull.
  Faces land where the surface curves: a flat needs one plane however large it is.
- The polytope's vertices come from the convex hull of the planes' dual points.
- For a mesh cut into slices, `fit::verify_contains` checks that every mesh vertex lies
  inside a piece and that every face, subdivided down to 1 mm, lies inside a single
  piece, so no face escapes between the pieces.

The exact convex hulls, of a mesh and of the dual points, are Qhull's (`hull`), the
library MoveIt builds its convex meshes with, with triangulated output (`Qt`). Qhull
checks that every point lies inside its hull. A cloud that fails this on rounding is
hulled again from joggled points (`QJ`, a fixed seed), whose planes then move out to
hold every point; a cloud that fails the joggled pass too has no hull, and the fit
returns Qhull's error, which names the kind of failure and carries Qhull's first error
message. Qhull writes its messages, the check of the points and the report of a failed
pass, to a stream in memory, so a fit prints nothing to stdout or stderr, with one
exception: the `qhull` crate creates a temporary file when a pass fails, and panics
when it cannot create one (no writable temporary directory, or no free file
descriptor), and the process's panic hook, by default, prints that panic to stderr
before the hull catches it. A caught panic counts as the error that Qhull's report
names: singular input, for an initial simplex that is flat or not convex, and a
precision error otherwise, so the cloud is hulled again joggled. GJK and EPA are pure
nalgebra.

## Distance

GJK answers distance from a support function alone (`gjk::Support`), an exact scan
over a piece's vertices. On overlap, EPA grows the simplex GJK ends on to a
tetrahedron of support points, then expands it toward the nearest face of the
Minkowski difference to recover the penetration depth and direction. The signed
distance is therefore continuous through contact: it falls smoothly through zero, so a
caller can tell separating motion from approaching motion even inside an overlap.
`gjk::Vertex` is a single point as a body, for the distance from a point to a piece.

## Collision spheres

`spheres::SphereSource::spheres` places the collision spheres of an element as MoveIt
2.15.2's distance-field collision checker places them for CHOMP
(`determineCollisionSpheres`). A sphere is one sphere of its own radius, unpadded, as the
checker reads a sphere's dimensions. Every other element gets spheres of the radius of its
bounding cylinder on the cylinder's axis, `ceil(length / (radius / 2))` points evenly
spaced from end to end, the two at the ends left out, so a cylinder of fewer than three
points gets none. The bounding cylinder is geometric_shapes 2.3.4's, of the element grown
by the padding: a box's runs along its longest side, its radius the half diagonal of the
other two; a cylinder's is the cylinder; a mesh's runs along the longest side of the box
of its vertices in its own frame, through the box's center, as long as that side, its
radius the farthest vertex's distance from the axis, and the padding adds to the radius
and twice to the length. For each sphere padding of the chain collision scenarios of the
ROS reference harness, each link's spheres are those CHOMP's checker places, within
1e-12 (`tests/ros_reference_chain_collision.rs`).

## Filter meshes

MoveIt 2.15.2 cuts the robot and the collision objects out of a depth image by drawing
each into the camera's image with its mesh filter. `FilterMesh` is the mesh it draws, as
geometric_shapes 2.3.4 builds it and MoveIt's planning scene monitor hands it to the
filter; `src/filter_mesh.rs` cites the source line of each rule.

- A `<mesh>` element is the file's triangles, in the file's order and winding, with the
  corners at one position joined into one vertex, as Assimp 6.0.4's
  `aiProcess_JoinIdenticalVertices` joins the corners of an STL, each vertex scaled by
  the element's `scale`. A scale that mirrors the mesh, the product of its components
  negative (OpenArm v2's left arm's `scale="1 -1 1"`), reverses the corners of each
  triangle, so the mirrored mesh winds outward as its file does. This rule departs from
  geometric_shapes: it keeps the file's order, and MoveIt's mesh filter pads its mirrored
  mesh inward and draws its far faces.
- A robot link's `<mesh>` then has its vertices merged within 0.1 mm, as the planning
  scene monitor merges them with `Mesh::mergeVertices(1e-4)`: each vertex in turn that
  no kept vertex has claimed is kept and claims every later vertex within 0.1 mm of it,
  a later claim replacing an earlier one, and each triangle names the kept vertex of
  each of its corners. OpenArm v2's distinct collision meshes keep 13,779 of their
  14,805 vertices. A collision object's shape is drawn unmerged.
- A `<box>` is its 8 corners and 12 triangles; a `<sphere>` has a ring per centimeter of
  its diameter and a segment per centimeter of its equator, at least 6 of each; a
  `<cylinder>` has 100 sides per meter of radius, at least 6, in bands each at most a
  side's arc long.
- A sphere's or a cylinder's mesh has at most 2^20 vertices, about 75 MB with their
  normals and triangles. A sphere or a cylinder whose mesh has more is refused
  (`TooManyVertices`), its message naming the sizes that fit: a sphere of a radius up to
  2.88 m, and a cylinder of a radius from 1 cm to 1 m, up to 600 m long. This rule
  departs from geometric_shapes, which meshes any size by the centimeter, a sphere of
  radius 10 m into 12.6 million vertices.
- A collision object's closed mesh is its vertices and triangles as the shape holds
  them.

The normal of a vertex is the sum of the normals of the triangles about it, each
weighted by the triangle's angle at the vertex, a unit vector or zero. Each mesh holds the
sphere about the mean of its vertices that reaches the farthest one
(`FilterMesh::bounding_sphere`), reckoned once, when the mesh is built: the mesh filter
reads it to pass over a mesh out of the camera's view. A piece's mesh
(`Piece::filter_mesh`) stands in its link's frame, moved by the element's origin, and so
does each of a carried part's (`CarriedPart::filter_meshes`), in the part's frame.
`PlacedChain::filter_meshes` gives each piece's mesh with its link's pose in the frame
of the URDF root, `BodyGeometry::filter_meshes` each mesh of the body with its link's
frame in that frame, and `Shape::filter_mesh` a shape's mesh in its own frame. A piece's,
a part's and a body link's meshes are built once, when their holder is, a piece's mesh
file read once for its surface and its mesh. A shape's mesh is built the first time
`Shape::filter_mesh` asks for it, and the shape's clones share it.

## Building

Qhull is C: the `qhull-sys` crate vendors Qhull 2020.2 (`qhull_r 8.1-alpha3`, 2020.2.r
of 2023/01/02) and builds it from source, and bindgen generates its bindings at build
time. A build therefore needs libclang (`libclang-dev` on Debian and Ubuntu); a node
that depends on this crate installs it in its `apptainer.def`.

The C compiler may fuse a multiply and an add of Qhull's into one instruction on
aarch64, which rounds once where x86_64 rounds twice, so an arm64 build fits pieces that
differ from an x86_64 build's in the last bits.

Qhull is free software under its own license, `COPYING.txt` in the `qhull/`
directory of the `qhull-sys` crate (also at [qhull.org](http://www.qhull.org/COPYING.txt)).
A binary distributed with this crate in it includes Qhull, so, as that license asks, it
ships Qhull's `COPYING.txt` with it and states that Qhull's source can be obtained from
[qhull.org](http://www.qhull.org).

`src/spheres.rs` translates MoveIt's placement of collision spheres and geometric_shapes'
bounding cylinder, and `src/filter_mesh.rs` geometric_shapes' meshes and their normals;
each keeps their BSD license notice. A binary distributed with this crate in it ships
those notices with it too, as each notice's second clause asks.

## Layout

```text
src/
  chain.rs           ChainGeometry, PlacedChain: a serial chain's pieces;
                     Rider, RiderBody, CarriedPart: a body a link of a chain
                     carries;
                     BodyGeometry: the body fixed to the root
  fit.rs             fit_pieces, verify_contains: one body's pieces, and the
                     containment check
  simplify.rs        the supporting-plane fit to a deviation budget
  clip.rs            ClipRegion and the slice of a mesh it cuts
  hull.rs            the exact convex hull, by Qhull
  hull/report.rs     the stream in memory that Qhull writes its messages to
  gjk.rs             GJK distance, EPA penetration, Hull, Placed and Vertex
  shapes.rs          Shape, PlacedShape, PlacedMesh, the closed triangle mesh's hierarchy
                     and inside test
  spheres.rs         CollisionSphere, SphereSource: CHOMP's collision spheres of an
                     element
  filter_mesh.rs     FilterMesh: the mesh MoveIt's mesh filter draws of an element or
                     a shape
  stl.rs             binary STL reader
  urdf_collision.rs  URDF collision elements and their surfaces, fixed poses, joint
                     transforms
  error.rs           GeometryError, ContainmentFailure
tests/
  chain_geometry.rs                  properties of the pieces of drawn chains and of
                                     the body
  shapes.rs                          box meshes against their boxes, the L's open corner,
                                     bounds, a mirrored mesh
  filter_mesh.rs                     the filter meshes of a box, a sphere, a cylinder,
                                     an STL and a mesh element, and their holders
  common/properties.rs               the dressed robots the properties draw
  fixtures/thin_plate.rs             a cloud whose first hull fails on rounding
  fixtures/openarm_torso.rs          the OpenArm torso's pieces: their clip regions,
                                     their STLs, their files and the stand's mesh
                                     they slice
  assets/body_link0_symp.stl         the OpenArm stand's mesh, Enactic's
  fit_prints_nothing.rs              a fit prints nothing to stdout or stderr
  hull_without_a_free_descriptor.rs  a hull with no file descriptor free
  openarm_torso_pieces.rs            each OpenArm model's torso elements are the
                                     pieces, each committed piece is the one the
                                     example writes, and they hold the stand's
                                     whole mesh
  ros_reference_chain_collision.rs   link frames and CHOMP's spheres against MoveIt
examples/
  openarm_torso_pieces.rs            writes the OpenArm torso's pieces into the
                                     meshes of robot_description's OpenArm models
```

## Testing

`cargo test` covers the hull, the fit and GJK analytically (containment of every input
point, containment after the fit, box and sphere distances, EPA depth and direction,
signed continuity through contact, isometry invariance), the clipping, the surfaces of
the primitives, the near-degenerate box clouds the property tests shrank to, and
properties of chains of one to seven joints that
`kinematics_properties::on_a_drawn_robot` draws, each mounted on a continuous joint the
chain does not drive, with a second such joint between two drawn links, and dressed in
meshes (a cube, and a wedge turned about its origin on one link), boxes, cylinders and
spheres: the chain carries exactly the links its joints move, the link on the skipped
joint among them, with one piece per collision element, each piece holds its element,
and each bounding sphere holds its piece.

The body's properties draw the dressed robots with the mount hung from a new root by a
fixed joint at a drawn placement. The body holds the mount alone, and the mesh of each
element of the mount stands where the chain that a revolute joint at that placement
carries the mount on places it at 0. With the mount's surfaces cut into the slices of
two clip regions across a drawn axis, overlapping by 5 mm, the pieces fitted to the
slices hold every vertex and face of the surfaces. A body that takes the links a movable
joint carries, or that stands its links at the root's frame, fails these.
`tests/fit_prints_nothing.rs` runs a hull, a cloud with no hull and the fit of
an OpenArm arm in a child process of its own and reads that it prints nothing, and
`tests/hull_without_a_free_descriptor.rs` builds a hull with no file descriptor free.
For the shapes of collision objects, at drawn poses: a box mesh measures a drawn
sphere as its box does and holds the points its box holds, two box meshes measure each
other as their boxes do, and a shape's bounds hold it and reach it on each side; a box
mesh inside another lies at a negative distance from either; an L-shaped mesh leaves its
open corner free and holds what lies inside its bars; a mesh whose mirrored half meets
the other with -0.0 is closed; and a shape refuses what it cannot be, an open mesh and a
sphere whose filter mesh has more than 2^20 vertices among them. `HEGEL_TEST_CASES` sets
the cases each property runs, 100 by default.

For the filter meshes: a box has geometric_shapes' 8 corners and 12 triangles, each
vertex normal along the box's diagonal through it; a sphere and a cylinder have the
vertices and triangles geometric_shapes gives them at the fewest divisions and more,
a sphere of 7 cm its equator's segments rounded, each triangle wound and each normal
pointing out, and lay them out in geometric_shapes' order; OpenArm v1's `link6_symp.stl`
at its URDF's scale keeps the 286 vertices MoveIt keeps, each two more than 0.1 mm
apart, and each triangle the corners of its facet in the file's order within 0.1 mm; a
mesh element, scaled with two components negative and moved by a turned origin, is the
same element's mesh at the identity moved and turned; OpenArm v2's left `link1`, its
right one mirrored, bounds a positive volume equal to the right one's, most of the
normals of each point away from its centroid, and each of the left one's triangles has
its surface's corners reversed; each piece, carried part, body link and shape holds the
mesh of its element, in its frame, the placed chain each piece's with its link's pose,
and a shape's mesh keeps two vertices 0.05 mm apart; a shape builds no mesh until the
filter first asks for it, a sphere of 2.5 m among them, then builds it once, a clone made
before then holding the same mesh, and two shapes of one form are equal and read alike,
one meshed and the other not; the divisions of a drawn sphere and cylinder count the
vertices of their meshes; every sphere and cylinder within the sizes a refusal names
fits the limit, and one past it is refused however far past, counts past `u32::MAX`
among them; corners at one position join into
the vertex of their first appearance, -0.0 joining 0.0; merged vertices keep MoveIt's
counts on OpenArm v1, v2 and SO-101 meshes, and a vertex claimed twice names its last
claimer; a drawn mesh on a small grid, whose triangles often repeat a corner or lie
on a line, has each vertex normal a unit vector or zero; and the bounding sphere of a
shape's mesh, of a mesh element moved by a turned origin, of a box element and of each of
OpenArm v2's elements is about the mean of its vertices and reaches the farthest one.

`tests/ros_reference_chain_collision.rs` is the evidence for the chain geometry against
MoveIt: at every configuration of the chain collision scenarios of the
[ROS reference harness](../ros_reference), the OpenArm v2 arms dressed in their meshes and
an arm dressed in boxes, cylinders and spheres and a turned wedge, the chain carries the
links that MoveIt's chain carries, each at MoveIt's frame within 1e-12, and each link
holds the collision spheres that CHOMP's collision checker places on it (see Collision
spheres). The test reads the harness's committed reference outputs, so it runs with no
ROS on the machine.
