# occupancy_map

A voxel map of what a depth sensor sees, in a frame the caller names: log-odds occupancy
over a bounded grid of voxels, each scan's points clearing the voxels their rays cross
and marking the voxels they hit, with the robot and the collision objects cut out, the
voxels a collision object intersects cleared, and the distance from any point to the
nearest occupied voxel, with its gradient. No hardware or messaging dependencies.

- `VoxelMap` holds the voxels in its frame, a `frame_tree::FrameName`, inserts a `Scan`
  each point by the `PointLabel` a `ScanFilter` gives it, answers each voxel's state, its
  box and the occupied
  voxels inside a box, `clear`s, clears the voxels a collision object's shape intersects
  or touches, gives its voxels seen from above as `Columns`, gives the columns that hold
  a known voxel (`known_columns`) and clears every voxel of a column (`clear_columns`),
  and gives the map `recentered` over other bounds, each voxel both bounds hold keeping
  what it held. `Scan::readings` gives each point of a scan in
  the map's frame as the map inserts it (`Reading`), and `insert_clearing` inserts the
  readings of a scan with more readings that clear and mark nothing.
- `MeshFilter` is MoveIt's mesh filter: it draws the robot's meshes and the collision
  objects' (`collision_geometry::filter_mesh`) into a depth frame's image, each vertex
  moved out by a padding, and each mesh as it stands. Both drawings clamp depths at
  the near plane and the filter labels each point against the depths at its pixel
  (`MeshFilterSettings`, `DrawnMesh`). It passes over a mesh whose bounding sphere
  keeps it out of the image. `MeshFilterSettings::new` takes the
  near and the far clipping plane, as MoveIt's depth image updater does;
  `MeshFilterSettings::for_depth_range` takes them from the least and the most depth a
  depth stream reports: the far plane at the most, and the near plane the padding's
  offset short of the least, 1 cm from the lens at the nearest (`DepthRangeError`).
- `depth_points` reads a z16 depth frame as the points of its valid samples, through
  the rays of its stream's pixels (`camera_core::pinhole::PixelRays`), which the caller
  makes one time from the stream's pinhole model and keeps.
- `DistanceField` holds, for a map as it stands, the distance from each voxel's center
  to the center of the nearest occupied voxel, and gives its gradient capped as a
  propagation field caps it.

## Quick start

```rust
use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use frame_tree::{FrameName, Transform, UnitQuaternion};
use occupancy_map::{
    Bounds, DistanceField, DrawnMesh, MeshFilter, MeshFilterSettings, Scan, VoxelMap,
    depth_points,
};

let world = FrameName::parse("world")?;
let mut map = VoxelMap::new(
    world.clone(),
    PositiveFinite::parse(0.02)?,
    Bounds { min: [-1.5, -1.5, -0.5], max: [1.5, 1.5, 2.5] },
)?;

// The depth stream's model, from its get_depth_intrinsics answer, reads the frame.
let depth = Pinhole::parse(&Intrinsics {
    width: intrinsics.width,
    height: intrinsics.height,
    fx: intrinsics.fx,
    fy: intrinsics.fy,
    cx: intrinsics.cx,
    cy: intrinsics.cy,
    distortion_model: &intrinsics.distortion_model,
    distortion: &intrinsics.distortion,
})?;
let depth_model = DepthModel::parse(&intrinsics.depth_model)?;
// The rays of the stream's pixels, made one time and kept for each frame.
let rays = PixelRays::of(&depth);
let points = depth_points(&frame, &rays, depth_unit, depth_model)?;

// The depth stream stands where the color camera's pose in the map's frame, composed
// with depth_to_color of get_depth_to_color_extrinsics, the depth optical frame's pose in
// the color optical frame, puts it.
let depth_to_color = Transform::new(
    extrinsics.depth_to_color.position,
    UnitQuaternion::parse(extrinsics.depth_to_color.orientation)?,
)?;
let sensor = color_in_world.compose(&depth_to_color);

// The meshes of both arms' links at the frame's joint positions and of the body fixed
// around them, in the map's frame, drawn by MoveIt's mesh filter at the depth image
// updater's defaults: near and far planes at 0.3 and 5 m, a shadow threshold of 4 cm, and
// each vertex moved 2 cm along its normal.
let arms = [left.place(&left_q), right.place(&right_q)];
let links = arms
    .iter()
    .flat_map(|arm| arm.filter_meshes())
    .map(|(mesh, pose)| DrawnMesh { mesh, pose: root_in_world * pose });
let fixed = body
    .filter_meshes()
    .map(|(mesh, frame)| DrawnMesh { mesh, pose: root_in_world * frame });
let meshes: Vec<DrawnMesh> = links.chain(fixed).collect();
let settings = MeshFilterSettings::new(
    PositiveFinite::parse(0.3)?,
    PositiveFinite::parse(5.0)?,
    NonNegativeFinite::parse(0.04)?,
    NonNegativeFinite::parse(0.02)?,
    NonNegativeFinite::parse(0.0)?,
)?;
let robot = MeshFilter::new(&world, &depth, &meshes, settings);
let max_range_m = PositiveFinite::parse(3.0)?;
map.insert(&Scan { frame: &world, sensor, points: &points, max_range_m }, Some(&robot))?;

let field = DistanceField::of(&map);
let clearance = field.distance([0.4, 0.1, 0.9])?;
let obstacles = map.occupied_in([0.2, -0.2, 0.6], [0.6, 0.2, 1.0]);
```

## Frames

A map keeps its voxels in the frame it is made in. A scan's points are in its sensor's
own frame, and its `sensor` pose places that frame in the scan's `frame`; a filter names
the frame it stands in. `insert` takes a scan whose frame and filter's frame are the
map's, and refuses any other, naming the frame to give instead and changing nothing. A
frame is a `frame_tree::FrameName`, the name the transform tree knows it by: not empty,
and matched byte for byte.

## The voxels

A voxel's edge is the map's voxel size, and voxels lie at its multiples: voxel `k` along
an axis spans `[k * size, (k + 1) * size)`, keyed as OctoMap keys a coordinate. Each
voxel holds a log-odds of occupancy in single precision, updated as OctoMap updates it:
a hit adds `logit(0.7)`, a miss adds `logit(0.4)`, and the sum is clamped between
`logit(0.1192)` and `logit(0.971)`. A voxel at or above even odds is occupied, a voxel
below them free. A voxel that no ray has reached is unknown and holds nothing to collide
with. `occupy_unknown` takes to the highest log-odds each unknown voxel that a caller's
test of its key takes, x slowest and z fastest, and answers how many it marked, so a
distance field of the map holds space no ray has reached; every voxel a ray has reached
keeps what it holds.

## A scan

A scan is a sensor's points in its own frame, where the sensor stands, and how far it
reads. A filter (`ScanFilter`) labels each of its points (`PointLabel`), as MoveIt's
updaters label a point or a pixel, and it goes in by the rules of MoveIt's point cloud
updater (`PointCloudOctomapUpdater::cloudMsgCallback`, moveit2 2.15.2):

- A point with a coordinate that is not a finite number changes nothing.
- A point labeled `Ignored` changes nothing.
- A point beyond `max_range_m` is a miss along its ray up to `max_range_m`, and no hit.
- A point labeled `CutOut` is the robot or an object seeing itself: its voxel takes the
  lowest log-odds, and its ray still clears.
- Any other point is a hit, and each voxel its ray crosses up to the center of the hit
  voxel is a miss, walked as OctoMap's `computeRayKeys` walks it. With no filter, every
  point is a hit.
- In one scan each voxel takes one update: a cut-out voxel is free, else a hit voxel is
  a hit, else a crossed voxel is a miss.

`VoxelMap::insert` returns whether any voxel received an update. A ray that only
clears space counts, including when the voxels already hold the lowest log-odds.
An empty scan, a scan of ignored readings and a scan whose rays miss the map
each return `false`.

An insert walks one ray for each voxel where a reading lies: the rays of the readings of
one voxel end at its center, so they cross the same voxels. It finds these voxels in a
set that hashes with FxHash, not with SipHash, the hasher of std: SipHash resists keys
that an attacker selects to collide, but it is slow for small keys, and the voxels of a
sensor's readings are not keys selected to collide. A reading that gives the voxel of the
reading before it the same update, as neighbor pixels often do, adds nothing to the set.
An insert walks each ray voxel by voxel and keeps no list of its voxels. It gathers the
strongest update of each voxel in one byte at the place of the voxel in the grid, with
the list of the voxels that hold one, and then gives each of them its update. So its
work follows the voxels that its rays cross, not the voxels of the map. The map keeps
the bytes from one insert to the next: one byte for each voxel, beside the four of its
log-odds. A clone of the map holds the log-odds alone, and makes its own bytes at its
first insert.

`Scan::readings` gives each point as the map reads it, in the map's frame: a
`Reading::Return` where a point within `max_range_m` lies, and a `Reading::NoReturn` at
`max_range_m` along the ray of a point beyond it. A navigator reads a frame's rays from
it as the map does (`navigation_core`).

`insert_clearing` inserts a scan with no filter, from the readings of its points
(`Scan::readings`) and the origin of its sensor in the map's frame, together with more
readings of the same sensor that clear and mark nothing: each voxel the ray of such a
return crosses up to the center of its voxel is a miss, as a hit's ray is, and its own
voxel takes nothing from it; a `Reading::NoReturn` clears to the range as any does. Each
voxel still takes one update: a hit voxel is a hit, else a crossed voxel is a miss. A
navigator reads the points of a frame one time, and inserts the returns of a robot's own
body so (`navigation_core`).

## The mesh filter

`MeshFilter` cuts the robot and the collision objects out of a depth frame as MoveIt's
mesh filter does, which `DepthImageOctomapUpdater` runs (moveit2 2.15.2,
`moveit_ros/perception/`). It takes meshes placed in its frame (`DrawnMesh`), as
geometric_shapes builds them (`collision_geometry::filter_mesh`), and the depth stream's
lens, and for each scan:

| MoveIt | `MeshFilter` |
|---|---|
| Each vertex moves along its normal by `padding_offset` plus `padding_scale` times the disparity resolution over the focal length times the baseline of its registered camera model (0.125 / (525 * 0.075)) times the vertex's depth squared (`mesh_filter/src/stereo_camera_model.cpp:51`, `:111`, `:122-124`; `mesh_filter_base.cpp:326-328`) | The same |
| The triangles that face the camera are drawn with a depth test, nearest kept, between the near and the far clipping plane, the projection from fx, fy, cx, cy, a pixel sampled at its center (`mesh_filter_base.cpp:314-337`, `gl_renderer.cpp:112-127`) | On a rectified image each covered pixel samples the triangle half a pixel past its index. The rules below keep close padding separate from surfaces that cast shadows. |
| A pixel whose center lies on an edge two triangles share is drawn by exactly one of them (OpenGL 2.1 specification, 3.5.1, p. 109) | The same: the image's edge functions are reckoned from each edge's endpoints in one order, so two triangles read opposite values on their shared edge, and one of them owns the centers on it; a clipping plane cuts a shared edge at the same point in both |
| Each pixel of the depth image is labeled where it stands (`depth_image_octomap_updater.cpp:546-569`) | Each rectified point at its rounded pixel. Each distorted image uses the deprojected ray of each reading. |
| Each pixel is labeled by the sensor's depth, clamped at the far plane by the depth texture (`mesh_filter_base.cpp:362-380`), against the drawn depth, a pixel with no mesh at the far plane: no deeper than near, near clip; in front of the drawn depth and before far, background; more than `shadow_threshold` behind it, shadow; at far, far clip; else, on a mesh, the mesh's label (`stereo_camera_model.cpp:144-182`) | Each point: near clip and shadow `Ignored`, background `Hit`, far clip and a mesh `CutOut` |
| Background pixels are occupied cells; far-clip and model pixels model cells, set to the lowest log-odds with their rays clearing; the rest are dropped (`depth_image_octomap_updater.cpp:551-569`, `:613-615`; `lazy_free_space_updater.cpp:186-188`) | The map's insert of the labels (A scan) |

A convex mesh that holds the camera shows it no face, each facing away, so it is not
drawn. A mesh whose bounding sphere (`FilterMesh::bounding_sphere`), grown by the padding
at the sphere's farthest depth from the lens's plane, lies wholly nearer than the clip of
both drawings or wholly past the far plane reaches no pixel. On a rectified image the
filter can also skip a sphere wholly beyond any side of the frustum.

`MeshFilter` departs from MoveIt in six rules.

- For a distorted image, the filter samples the mesh at the deprojected rays of
  the depth readings. Each ray and each triangle are projected into the same
  ideal plane. Rays beyond the edges of the rectified image still count.
  MoveIt's depth updater uses a rectified pinhole model
  (`depth_image_octomap_updater.cpp:447-450`, `gl_renderer.cpp:112-127`).
- A mirrored mesh, one whose URDF scale has a negative determinant, is drawn wound
  outward (`collision_geometry::filter_mesh`). geometric_shapes keeps the file's
  triangle order, so MoveIt draws such a mesh inside out, padded inward.
- A vertex whose normal is zero, where the faces around it have no area, is drawn where
  it stands. MoveIt's shader normalizes that zero normal, which GLSL leaves undefined.
- `MeshFilterSettings` takes a padding offset and scale of 0 or more, and refuses a near
  plane at or past the far one. MoveIt takes any number for each.
- The filter draws both the padded and unpadded mesh, projecting faces down to 1% of
  the near depth and clamping depths to the near plane. MoveIt clips at
  the near plane (`gl_renderer.cpp:121`). A padded upper arm can cross that plane
  even while the camera sees its edge.
- A padded mount close to the lens can cover a visible table beyond the mount's
  outline. At each pixel the filter keeps padded faces whose projected depth
  is below `near + min(padding_offset, shadow_threshold)` separate from the
  surfaces that cast shadows. Each such face cuts out readings from its depth,
  clamped at the near plane, through one shadow threshold behind it. These
  intervals overlap, so their outer limits suffice even for several mounts.
  The nearest remaining face, including every unpadded surface, determines
  shadows. A reading in a true shadow stays ignored.

`tests/openarm_depth.rs` inserts chest camera samples from OpenArm v2 in Waldo.
The desk corner marks its voxel with the arms down and the upper arm clears its
voxel after a drop.

`tests/mesh_filter.rs` checks each rule on a box, whose geometric_shapes mesh moves each
corner along its diagonal, so each face moves out by the padding over the square root of
3, and on a slab seen at a slant, for any box on the camera's axis and any slant.
`src/mesh_filter.rs` checks that a box behind the lens, or beside the image or past the
far plane by 1 cm more than its grown bounding sphere, is passed over, and one by 1 cm less
is not; and that passing over the meshes out of view changes no pixel and no label, for any
boxes, spheres and cylinders placed anywhere around the camera, at any padding and
clipping planes.

The map inserts the labels by the point cloud updater's rules (A scan), where MoveIt's
depth image updater skips a border of the image, counts the misses of a free cell over
the rays that cross it, keeps no range, and reads each pixel's point through the lens's
focal lengths and center alone (`depth_image_octomap_updater.cpp:447-450`).

## Columns

`columns` gives the map seen from above: a grid of square columns of the voxel's side, one
column for each pair of x and y keys the map holds, the first with its corner at the
lowest x and y the map holds, each from the map's bottom, the lowest z the map holds, to
its top. `known_columns` gives each column that holds a voxel a ray has reached, and
whether it holds an occupied voxel whose center's z a test of the caller takes: the map
keeps the voxels of a column together, so it reads the map one time, column by column. A
navigator projects its obstacles onto a grid with it (`navigation_core`). `clear_columns`
clears every voxel of each column it is given, from the map's bottom to its top: each
takes one miss's log-odds, so it reads free and the next hit marks it occupied again. A
navigator clears the columns under a mobile base's footprint with it (`navigation_core`).

## Collision objects

`clear_intersecting` clears every voxel a collision object's shape touches: whose box it
intersects or comes within `TOUCH_M` of, ten times the gap at which GJK counts two bodies
as touching, since GJK measures a face that touches a voxel's face as a gap of rounding. Each
takes the lowest log-odds, as a clip point's voxel does, so the map holds nothing where
the object stands. `occupy_intersecting` takes the same voxels to the highest log-odds,
so a distance field of the map holds the object, as MoveIt's CHOMP holds each object of
its world in its field. `forget_intersecting` makes the same voxels unknown, as no ray
had reached them, so the free space an object's cut-out made does not outlast the object.
A primitive is measured against each voxel whose box meets its
bounds, faces included, by GJK. A mesh is measured by its surface: a voxel near one of its
triangles' bounds is touched when the triangle touches it, and every other voxel lies
wholly inside the mesh or wholly outside it, as does each region of them joined by their
faces: the first and the last voxel of a region decide it where the test answers them
alike, and each voxel decides its own where it answers them otherwise, as a wrong inside
test of one of them makes it. `tests/map.rs` checks a mesh's voxels against each voxel
measured on its own, on drawn meshes standing anywhere in the map and across its bounds.

## The distance field

`DistanceField::of` takes the exact Euclidean distance transform of the grid
(Felzenszwalb and Huttenlocher) between voxel centers. Inside the map a point reads the
distance from its voxel's center to the center of the nearest occupied voxel, within
half a voxel's diagonal of its own distance. Outside the map it reads a lower bound of
its own distance: its distance to `p`, the nearest point of the box of the map's voxel
centers, joined at a right angle to a lower bound of `p`'s distance. Straight out from a
voxel center on the map's face, with every occupied voxel on that face, the bound is the
distance itself. A map with nothing occupied reads infinity everywhere, and a point that
is not a number is refused.

`DistanceField::gradient` gives what MoveIt 2.15.2's `DistanceField::getDistanceGradient`
gives CHOMP from its propagation field, whose distances stop at its propagation distance:
every distance capped at the caller's cap rounded up to whole voxels, as MoveIt's field
holds distances up to `ceil(cap / resolution)` voxels, the capped distance at the center
of a point's voxel, and the gradient there by central differences, along each axis the
capped distance at the voxel's neighbor ahead less that at its neighbor behind, over twice
the voxel size.
Outside the map, and on its outermost voxels, which lack a neighbor on one side, it gives
none, where MoveIt reports the point out of bounds.

## Agreement with MoveIt

A voxel's key, a ray's walk and a log-odds update follow OctoMap 1.10's arithmetic, its
mix of single and double precision included, and a scan goes in by the rules of MoveIt's
point cloud updater. `tests/ros_reference_occupancy.rs` is the evidence against MoveIt:
after the clouds of every occupancy scenario of the
[ROS reference harness](../ros_reference), read from a turned sensor and a level one with
a sphere cut out and no padding, the map holds exactly the voxels of MoveIt's occupancy
map, each at MoveIt's log-odds bit for bit. It reads the harness's committed reference
outputs, so it runs with no ROS on the machine. They hold the bits of MoveIt's amd64
build, and the map gives them on every architecture. Against the outputs that
`ROS_REFERENCE_OUTPUTS` names, those of another image, the test counts the voxels that
differ, held by one map alone or at other log-odds, and fails when more than 1% of the
reference's voxels do: MoveIt's arm64 build fuses multiply-adds in its point cloud
callback (31 of them in `cloudMsgCallback`). Its map of `occupancy_room` equals ours in
all 398 voxels, and that of a drawn set of 60 points of each drawn case differs from
ours in 6 of 7187 voxels (0.08%).

The scenario cuts out a sphere and no chain, and the test cuts it out as a ball of its
own (`tests/common/ball.rs`): a point nearer its center than its radius lies inside, the
strict test MoveIt's robot filter makes of a body's bounding sphere, which for a sphere
is the sphere: the ball labels those points `CutOut`. So the test runs no mesh filter.
Every point of a scenario lies more than 1 µm from the sphere's surface, which the test
checks, so the rounding of the frame a point is judged in, the sensor's for MoveIt and
the map's for the map, decides no point.

A scan with no filter still clears its far points to `max_range_m`: MoveIt's updater
marks them beyond range only while its shape mask holds a body.

## Timing

`cargo test --release --test insert_time -- --ignored --nocapture` prints, on the
machine that runs it, the time one 640x360 depth frame of a table scene in front of
OpenArm v2 takes to deproject, and to insert at 2 cm voxels with both arms cut out by
the mesh filter and with nothing cut out, and the time the map's distance field takes
after it. The chest camera sees both forearms, and the test prints how many of the
frame's points the filter cuts out or ignores.

`cargo test --release --test depth_points_time -- --ignored --nocapture` prints the time
`depth_points` takes for one frame of 640x360 and of 1280x720, for each lens model and
each depth model.
