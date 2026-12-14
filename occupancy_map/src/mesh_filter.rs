//! The robot, and the objects a depth frame cuts out, drawn into the frame's image, and
//! each point of the frame judged against them, as MoveIt's mesh filter does (moveit2
//! 2.15.2, `moveit_ros/perception/mesh_filter`, which `DepthImageOctomapUpdater` runs):
//!
//! - Each vertex of each mesh moves along its normal by the padding: `padding_offset`,
//!   plus `padding_scale` times 0.125 / (525 * 0.075) times the square of the vertex's
//!   depth (`stereo_camera_model.cpp:51` and `:122-124`, `mesh_filter_base.cpp:326-328`).
//! - The triangles that face the camera are drawn at each pixel they cover, between the
//!   near and the far clipping plane, the nearest kept (`mesh_filter_base.cpp:314-337`):
//!   a convex mesh that holds the camera shows it no face.
//! - Each mesh is also drawn as it stands, unpadded, its part nearer than the near plane
//!   on the plane, and each pixel keeps the nearer depth of the two drawings: a reading
//!   behind a part of the robot nearer than the plane is the robot, whatever depth the
//!   camera gives it. MoveIt clips that part away (`gl_renderer.cpp:121`).
//! - Each point is labeled by its depth along the camera's axis against the depth drawn
//!   at its pixel, a pixel with no mesh standing at the far plane, as the filter shader
//!   labels a pixel (`stereo_camera_model.cpp:144-182`), a depth past the far plane read
//!   at it as the depth texture clamps it (`mesh_filter_base.cpp:362-380`): no deeper
//!   than the near plane, ignored; in front of the drawn depth and of the far plane, a
//!   hit; deeper than the drawn depth by more than `shadow_threshold`, in its shadow and
//!   ignored; else at the far plane or on a mesh, cut out. The map inserts a hit as an
//!   occupied cell, a point cut out as a model cell, and ignores the rest, as the depth
//!   image updater does (`depth_image_octomap_updater.cpp:551-569`,
//!   `lazy_free_space_updater.cpp:186-188`).
//!
//! The image is the depth stream's, drawn as MoveIt's renderer draws it
//! (`gl_renderer.cpp:112-127`): through the lens's focal lengths and center alone, each
//! pixel sampled at its center half a pixel past its index along each axis, where the
//! frustum's edges put it, and a center on an edge two triangles share drawn by exactly one
//! of them, as GL rasterizes polygons (OpenGL 2.1 specification, 3.5.1). A point's pixel is
//! the one the lens takes it to ([`Pinhole::project`]), the depth image's pixel that the
//! point was read from.

use camera_core::pinhole::Pinhole;
use collision_geometry::filter_mesh::FilterMesh;
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use frame_tree::{FrameName, Transform};
use nalgebra::{Isometry3, Point2, Point3, Vector2, Vector3};

use crate::map::{PointLabel, ScanFilter};

/// The padding per square meter of a vertex's depth that one unit of `padding_scale`
/// adds: the disparity resolution over the focal length times the baseline of MoveIt's
/// registered PrimeSense camera model, 0.125 / (525 * 0.075), which the depth image
/// updater builds its filter with (`stereo_camera_model.cpp:51` and `:111`,
/// `depth_image_octomap_updater.cpp:143-144`).
const STEREO_PADDING_PER_M2: f64 = 0.125 / (525.0 * 0.075);

/// How far past its index along each axis the renderer samples a pixel, at its center
/// (`gl_renderer.cpp:112-127`).
const PIXEL_CENTER: f64 = 0.5;

/// The depth, as a fraction of the near plane's, at which the drawing of a mesh as it
/// stands clips it: the projection of a corner grows without bound as the corner nears the
/// lens's plane. The part of the mesh from that depth to the near plane is drawn on the
/// near plane.
const STANDING_CLIP_OF_NEAR: f64 = 0.01;

/// The nearest depth (m) that the near clipping plane of a depth stream's range lies at
/// ([`MeshFilterSettings::for_depth_range`]): a stream that reports depths from within its
/// padding offset plus 1 cm of its lens draws from 1 cm, and its points no deeper than
/// that are ignored.
const NEAREST_NEAR_PLANE_M: f64 = 0.01;

/// The settings of the mesh filter, as `DepthImageOctomapUpdater` takes them: the near
/// and the far clipping plane, the shadow threshold, and the padding's offset and scale,
/// in meters, the scale in units of 0.125 / (525 * 0.075) per square meter of depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshFilterSettings {
    near: f64,
    far: f64,
    shadow_threshold: f64,
    padding_offset: f64,
    padding_scale: f64,
}

/// Why the mesh filter's settings are refused.
#[derive(Debug, thiserror::Error, PartialEq)]
#[error(
    "the near clipping plane, {near} m, lies at or past the far one, {far} m: give a near \
     plane nearer than the far one"
)]
pub struct ClippingPlanesError {
    pub near: f64,
    pub far: f64,
}

/// Why the mesh filter's settings for a depth stream's range are refused.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum DepthRangeError {
    /// The least depth lies at or past the most.
    #[error(
        "the least depth, {least} m, lies at or past the most, {most} m: give a least depth \
         below the most"
    )]
    Empty { least: f64, most: f64 },
    /// The near plane drawn from the least depth lies at or past the far one.
    #[error(transparent)]
    Planes(#[from] ClippingPlanesError),
}

impl MeshFilterSettings {
    /// The settings of a near plane `near` nearer than the far plane `far`.
    pub fn new(
        near: PositiveFinite,
        far: PositiveFinite,
        shadow_threshold: NonNegativeFinite,
        padding_offset: NonNegativeFinite,
        padding_scale: NonNegativeFinite,
    ) -> Result<Self, ClippingPlanesError> {
        let (near, far) = (near.get(), far.get());
        if near >= far {
            return Err(ClippingPlanesError { near, far });
        }
        Ok(Self {
            near,
            far,
            shadow_threshold: shadow_threshold.get(),
            padding_offset: padding_offset.get(),
            padding_scale: padding_scale.get(),
        })
    }

    /// The settings of a depth stream that reports the depths from `least_depth` to
    /// `most_depth`, the minimum and the maximum distance before lack of visibility, as
    /// MoveIt's perception tutorial defines the clipping planes. The far plane is
    /// `most_depth`. The near plane lies `padding_offset` short of `least_depth`, so the
    /// robot padded where the camera first reads it is drawn whole, as MoveIt's practice
    /// sets the near clipping plane shorter than the camera's minimum range, and lies
    /// 1 cm from the lens at the nearest. Refused for a `least_depth`
    /// at or past `most_depth`, and for a near plane at or past the far one.
    pub fn for_depth_range(
        least_depth: NonNegativeFinite,
        most_depth: PositiveFinite,
        shadow_threshold: NonNegativeFinite,
        padding_offset: NonNegativeFinite,
        padding_scale: NonNegativeFinite,
    ) -> Result<Self, DepthRangeError> {
        let (least, most) = (least_depth.get(), most_depth.get());
        if least >= most {
            return Err(DepthRangeError::Empty { least, most });
        }
        let near = PositiveFinite::parse((least - padding_offset.get()).max(NEAREST_NEAR_PLANE_M))
            .expect("a near plane at NEAREST_NEAR_PLANE_M or past it");
        Ok(Self::new(
            near,
            most_depth,
            shadow_threshold,
            padding_offset,
            padding_scale,
        )?)
    }

    /// How far a vertex at `depth` along the camera's axis moves along its normal.
    fn padding(&self, depth: f64) -> f64 {
        self.padding_scale * STEREO_PADDING_PER_M2 * depth * depth + self.padding_offset
    }
}

/// A mesh the filter draws, placed in the filter's frame.
#[derive(Debug, Clone, Copy)]
pub struct DrawnMesh<'a> {
    pub mesh: &'a FilterMesh,
    pub pose: Isometry3<f64>,
}

/// The robot and the objects a depth frame cuts out, drawn into the frame's image by the
/// rules of MoveIt's mesh filter (the module's).
pub struct MeshFilter<'a> {
    frame: &'a FrameName,
    lens: &'a Pinhole,
    meshes: &'a [DrawnMesh<'a>],
    settings: MeshFilterSettings,
}

impl<'a> MeshFilter<'a> {
    /// The filter of `meshes`, placed in `frame`, drawn into the image of the depth
    /// stream of lens `lens`.
    pub fn new(
        frame: &'a FrameName,
        lens: &'a Pinhole,
        meshes: &'a [DrawnMesh<'a>],
        settings: MeshFilterSettings,
    ) -> Self {
        Self {
            frame,
            lens,
            meshes,
            settings,
        }
    }

    /// The depth along the camera's axis of the nearest mesh drawn at each pixel, row by
    /// row from the top left, infinite where none is: each mesh padded, between the
    /// clipping planes, and as it stands, its part nearer than the near plane on the plane.
    /// The camera stands at `sensor`, its optical frame in the filter's frame.
    fn draw(&self, sensor: &Transform) -> Vec<f64> {
        let mut depths =
            vec![f64::INFINITY; self.lens.width() as usize * self.lens.height() as usize];
        let to_camera = Isometry3::from(sensor).inverse();
        let standing_clip = self.settings.near * STANDING_CLIP_OF_NEAR;
        for drawn in self.meshes {
            let into_camera = to_camera * drawn.pose;
            let mesh = drawn.mesh;
            let standing: Vec<Point3<f64>> = mesh
                .vertices()
                .iter()
                .map(|vertex| into_camera * vertex)
                .collect();
            let padded: Vec<Point3<f64>> = standing
                .iter()
                .zip(mesh.normals())
                .map(|(at, normal)| {
                    let out = (into_camera.rotation * normal)
                        .try_normalize(0.0)
                        .unwrap_or_else(Vector3::zeros);
                    at + out * self.settings.padding(at.z)
                })
                .collect();
            for triangle in mesh.triangles() {
                let corners_of = |at: &[Point3<f64>]| triangle.map(|vertex| at[vertex as usize]);
                self.draw_triangle(&corners_of(&padded), self.settings.near, &mut depths);
                self.draw_triangle(&corners_of(&standing), standing_clip, &mut depths);
            }
        }
        depths
    }

    /// Keeps at each pixel of `depths` that the triangle `corners` covers, where it faces
    /// the camera, the nearer of its depth there and the one held: the triangle clipped at
    /// depth `clip_at` and at the far plane, the part nearer than the near plane on it.
    fn draw_triangle(&self, corners: &[Point3<f64>; 3], clip_at: f64, depths: &mut [f64]) {
        let [a, b, c] = corners;
        let normal = (b - a).cross(&(c - a));
        if normal.dot(&a.coords) >= 0.0 {
            return;
        }
        let clipped = clip(corners, clip_at, self.settings.far);
        let clipped = clipped.corners();
        for k in 1..clipped.len().saturating_sub(1) {
            let fan = [clipped[0], clipped[k], clipped[k + 1]];
            self.fill(&fan, &normal, depths);
        }
    }

    /// Keeps at each pixel of `depths` whose center the triangle `corners`, of plane
    /// normal `normal` facing the camera, covers the nearer of its depth there, on the near
    /// plane at the nearest, and the one held.
    fn fill(&self, corners: &[Point3<f64>; 3], normal: &Vector3<f64>, depths: &mut [f64]) {
        let lens = self.lens.intrinsics();
        let (width, height) = (i64::from(lens.width), i64::from(lens.height));
        let pixels = corners.map(|corner| {
            Point2::new(
                lens.fx * corner.x / corner.z + lens.cx,
                lens.fy * corner.y / corner.z + lens.cy,
            )
        });
        let Some(projected) = Projected::new(pixels) else {
            return;
        };
        // The pixels whose centers the triangle's bounds hold.
        let span = |axis: usize, size: i64| {
            let low = pixels.iter().map(|p| p[axis]).fold(f64::INFINITY, f64::min);
            let high = pixels
                .iter()
                .map(|p| p[axis])
                .fold(f64::NEG_INFINITY, f64::max);
            let first = ((low - PIXEL_CENTER).ceil() as i64).max(0);
            let last = ((high - PIXEL_CENTER).floor() as i64).min(size - 1);
            first..=last
        };
        let toward = normal.dot(&corners[0].coords);
        for v in span(1, height) {
            let center_v = v as f64 + PIXEL_CENTER;
            for u in span(0, width) {
                let center = Point2::new(u as f64 + PIXEL_CENTER, center_v);
                if !projected.covers(center) {
                    continue;
                }
                let ray = Vector3::new(
                    (center.x - lens.cx) / lens.fx,
                    (center.y - lens.cy) / lens.fy,
                    1.0,
                );
                let along = normal.dot(&ray);
                if along >= 0.0 {
                    continue;
                }
                let depth = (toward / along).max(self.settings.near);
                let index = (v * width + u) as usize;
                depths[index] = depths[index].min(depth);
            }
        }
    }

    /// The label of `point`, of the camera's optical frame, against `depths`, as the
    /// filter shader labels its pixel: its depth past the far plane read at it, as the
    /// depth texture clamps a sensor's depth, and a pixel with no mesh at the far plane, as
    /// the depth buffer clears. The shader's far clip and model labels are both cut out.
    fn label(&self, depths: &[f64], point: [f64; 3]) -> PointLabel {
        let MeshFilterSettings {
            near,
            far,
            shadow_threshold,
            ..
        } = self.settings;
        if point[2].is_nan() || point[2] <= near {
            return PointLabel::Ignored;
        }
        let depth = point[2].min(far);
        let drawn = self
            .lens
            .project(point)
            .and_then(|(u, v)| self.index_of(u.round(), v.round()))
            .map_or(f64::INFINITY, |index| depths[index]);
        let behind = depth - drawn.min(far);
        if behind < 0.0 && depth < far {
            PointLabel::Hit
        } else if behind > shadow_threshold {
            PointLabel::Ignored
        } else {
            PointLabel::CutOut
        }
    }

    /// The index among the image's pixels of pixel (`u`, `v`); none outside the image.
    fn index_of(&self, u: f64, v: f64) -> Option<usize> {
        let (width, height) = (f64::from(self.lens.width()), f64::from(self.lens.height()));
        ((0.0..width).contains(&u) && (0.0..height).contains(&v))
            .then_some((v * width + u) as usize)
    }
}

impl ScanFilter for MeshFilter<'_> {
    fn frame(&self) -> &FrameName {
        self.frame
    }

    /// Each point's label, against the meshes drawn once for the scan's sensor.
    fn labels(&self, sensor: &Transform, points: &[[f32; 3]]) -> Vec<PointLabel> {
        let depths = self.draw(sensor);
        points
            .iter()
            .map(|point| self.label(&depths, point.map(f64::from)))
            .collect()
    }
}

/// A triangle projected into the image, by the edge functions of its edges, in the order
/// of its corners that gives it a positive area.
struct Projected {
    edges: [EdgeFunction; 3],
}

impl Projected {
    /// The triangle of corners `pixels`; none where they lie on one line.
    fn new(pixels: [Point2<f64>; 3]) -> Option<Self> {
        let [a, b, c] = pixels;
        let area = (b - a).perp(&(c - a));
        let [a, b, c] = if area > 0.0 {
            [a, b, c]
        } else if area < 0.0 {
            [a, c, b]
        } else {
            return None;
        };
        Some(Self {
            edges: [
                EdgeFunction::new(a, b),
                EdgeFunction::new(b, c),
                EdgeFunction::new(c, a),
            ],
        })
    }

    /// Whether the triangle covers `center`, a pixel's center, as GL rasterizes a polygon:
    /// a center strictly inside it, or on an edge that owns the centers on it. Of two
    /// triangles that share an edge, exactly one covers a center on it.
    fn covers(&self, center: Point2<f64>) -> bool {
        self.edges.iter().all(|edge| edge.covers(center))
    }
}

/// The edge function of the edge from one corner of a triangle to the next: twice the
/// signed area of the triangle of the edge and a point, positive where the point lies to
/// the edge's inner side in a triangle of positive area. It is reckoned from the edge's
/// endpoints in one order whichever way the edge runs, so the two triangles that share an
/// edge, running it opposite ways, read opposite values bit for bit.
struct EdgeFunction {
    origin: Point2<f64>,
    run: Vector2<f64>,
    sign: f64,
    /// Whether the edge covers the pixel centers on it: an edge running down the image, or
    /// along a row toward its left. Of an edge and its reverse, exactly one does.
    owns_its_centers: bool,
}

impl EdgeFunction {
    fn new(from: Point2<f64>, to: Point2<f64>) -> Self {
        let run = to - from;
        let owns_its_centers = run.y > 0.0 || (run.y == 0.0 && run.x < 0.0);
        let (origin, run, sign) = if (from.y, from.x) <= (to.y, to.x) {
            (from, run, 1.0)
        } else {
            (to, from - to, -1.0)
        };
        Self {
            origin,
            run,
            sign,
            owns_its_centers,
        }
    }

    /// Whether `point` lies to the edge's inner side, or on it where the edge owns it.
    fn covers(&self, point: Point2<f64>) -> bool {
        let side = self.sign * self.run.perp(&(point - self.origin));
        side > 0.0 || (side == 0.0 && self.owns_its_centers)
    }
}

/// The most corners a triangle keeps when two planes clip it: a clip keeps each corner
/// inside and adds a corner on each edge that crosses the plane, so a triangle becomes at
/// most four corners, and four corners at most six, two inside and four crossings.
const MOST_CLIPPED_CORNERS: usize = 6;

/// The corners of a triangle clipped by the clipping planes, in order around it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Clipped {
    corners: [Point3<f64>; MOST_CLIPPED_CORNERS],
    count: usize,
}

impl Clipped {
    fn corners(&self) -> &[Point3<f64>] {
        &self.corners[..self.count]
    }
}

impl FromIterator<Point3<f64>> for Clipped {
    /// Writes each corner in place, the polygon held in one array as it fills.
    fn from_iter<I: IntoIterator<Item = Point3<f64>>>(corners: I) -> Self {
        let mut clipped = Self {
            corners: [Point3::origin(); MOST_CLIPPED_CORNERS],
            count: 0,
        };
        for corner in corners {
            clipped.corners[clipped.count] = corner;
            clipped.count += 1;
        }
        clipped
    }
}

/// The part of the triangle `corners`, in the camera's optical frame, between depths
/// `near` and `far` along the camera's axis, as the clipping planes cut a drawn triangle:
/// each edge that crosses a plane cut where it crosses it.
fn clip(corners: &[Point3<f64>; 3], near: f64, far: f64) -> Clipped {
    let past_near = clip_by(corners, |point| point.z - near);
    clip_by(past_near.corners(), |point| far - point.z)
}

/// The part of `polygon` where `inside` is 0 or more (Sutherland and Hodgman): each corner
/// inside kept, and each edge crossing 0 cut where it crosses it, the cut reckoned from
/// the edge's inner corner, so the two triangles that share the edge cut it at the same
/// point bit for bit.
fn clip_by(polygon: &[Point3<f64>], inside: impl Fn(&Point3<f64>) -> f64) -> Clipped {
    polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .flat_map(|(from, to)| {
            let (here, next) = (inside(from), inside(to));
            let kept = (here >= 0.0).then_some(*from);
            let crossing = ((here >= 0.0) != (next >= 0.0)).then(|| {
                let ((inner, depth_in), (outer, depth_out)) = if here >= 0.0 {
                    ((from, here), (to, next))
                } else {
                    ((to, next), (from, here))
                };
                inner + (outer - inner) * (depth_in / (depth_in - depth_out))
            });
            kept.into_iter().chain(crossing)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use hegel::TestCase;
    use hegel::generators as gs;

    use super::*;

    // Of two triangles that share an edge, exactly one covers a pixel's center on the
    // edge: the edge's corners, reckoned from the center in floating point, put the center
    // on the edge or within rounding of it, and the triangles' third corners lie on either
    // side of it.
    #[hegel::test]
    fn of_two_triangles_that_share_an_edge_exactly_one_covers_a_center_on_it(tc: TestCase) {
        let column: u32 = tc.draw(gs::integers().max_value(63));
        let row: u32 = tc.draw(gs::integers().max_value(47));
        let center = Point2::new(
            f64::from(column) + PIXEL_CENTER,
            f64::from(row) + PIXEL_CENTER,
        );
        let angle: f64 = tc.draw(gs::floats().min_value(0.0).max_value(std::f64::consts::TAU));
        let run = Vector2::new(angle.cos(), angle.sin());
        let reach = || tc.draw(gs::floats().min_value(0.5).max_value(20.0));
        let (from, to) = (center - run * reach(), center + run * reach());
        let aside = Vector2::new(-run.y, run.x) * reach();
        let triangles = [[from, to, center + aside], [to, from, center - aside]];
        assert_eq!(covering(triangles, center), 1, "{from} to {to}");
    }

    // A case of the property above where an edge function reckoned from each triangle's
    // own first corner of the shared edge reads the center as just outside both.
    #[test]
    fn a_center_within_rounding_of_a_shared_edge_is_covered_once() {
        let center = Point2::new(7.5, 32.5);
        let from = Point2::new(7.0213003749280825, 30.377337353795575);
        let to = Point2::new(9.403902818385708, 40.94233666149941);
        let triangles = [
            [from, to, Point2::new(2.434291372365453, 33.64241084192457)],
            [to, from, Point2::new(12.565708627634546, 31.35758915807543)],
        ];
        assert_eq!(covering(triangles, center), 1);
    }

    /// How many of `triangles`, in pixels, cover `center`.
    fn covering(triangles: [[Point2<f64>; 3]; 2], center: Point2<f64>) -> usize {
        triangles
            .into_iter()
            .map(|corners| Projected::new(corners).expect("a triangle"))
            .filter(|triangle| triangle.covers(center))
            .count()
    }

    fn point(x: f64, y: f64, z: f64) -> Point3<f64> {
        Point3::new(x, y, z)
    }

    // A triangle wholly between the planes keeps its corners; one wholly nearer than the
    // near plane, or past the far one, leaves nothing.
    #[test]
    fn a_triangle_between_the_planes_is_kept_whole() {
        let between = [
            point(0.0, 0.0, 1.0),
            point(1.0, 0.0, 1.0),
            point(0.0, 1.0, 2.0),
        ];
        assert_eq!(clip(&between, 0.3, 5.0).corners(), between);
        let near = [
            point(0.0, 0.0, 0.1),
            point(1.0, 0.0, 0.2),
            point(0.0, 1.0, 0.25),
        ];
        assert!(clip(&near, 0.3, 5.0).corners().is_empty());
        let far = [
            point(0.0, 0.0, 6.0),
            point(1.0, 0.0, 7.0),
            point(0.0, 1.0, 5.5),
        ];
        assert!(clip(&far, 0.3, 5.0).corners().is_empty());
    }

    // An edge that crosses the near plane is cut at the same point, bit for bit, whichever
    // way it runs: the polygon of its two corners, which runs it both ways, keeps the
    // inner corner and the cut twice.
    #[hegel::test]
    fn an_edge_is_cut_at_the_same_point_whichever_way_it_runs(tc: TestCase) {
        let near = 0.3;
        let corner = |low: f64, high: f64| {
            let [x, y]: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-2.0).max_value(2.0)));
            Point3::new(x, y, tc.draw(gs::floats().min_value(low).max_value(high)))
        };
        let inner = corner(near + 1e-3, 5.0);
        let outer = corner(-1.0, near - 1e-3);
        let both_ways = clip_by(&[inner, outer], |point| point.z - near);
        let [kept, cut, cut_back] = both_ways.corners() else {
            panic!("three corners: {:?}", both_ways.corners());
        };
        assert_eq!(*kept, inner);
        assert_eq!(cut, cut_back);
    }

    // A triangle with one corner nearer than the near plane becomes the quadrilateral of
    // its other two corners and the two points where its edges cross the plane, all at or
    // past it.
    #[test]
    fn the_near_plane_cuts_a_corner_off() {
        let corners = [
            point(0.0, 0.0, 0.1),
            point(1.0, 0.0, 1.1),
            point(0.0, 1.0, 1.1),
        ];
        let clipped = clip(&corners, 0.6, 5.0);
        let clipped = clipped.corners();
        assert_eq!(clipped.len(), 4, "{clipped:?}");
        assert!(clipped.iter().all(|p| p.z >= 0.6 - 1e-12), "{clipped:?}");
        let on_plane: Vec<_> = clipped
            .iter()
            .filter(|p| (p.z - 0.6).abs() < 1e-12)
            .collect();
        assert_eq!(on_plane.len(), 2, "{clipped:?}");
        for p in on_plane {
            assert!(
                (p.x + p.y - 0.5).abs() < 1e-12,
                "{p} lies on an edge from the corner"
            );
        }
    }
}
