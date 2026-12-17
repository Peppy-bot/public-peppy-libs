//! The robot, and the objects a depth frame cuts out, drawn into the frame's image, and
//! each point of the frame judged against them, as MoveIt's mesh filter does (moveit2
//! 2.15.2, `moveit_ros/perception/mesh_filter`, which `DepthImageOctomapUpdater` runs):
//!
//! - Each vertex of each mesh moves along its normal by the padding: `padding_offset`,
//!   plus `padding_scale` times 0.125 / (525 * 0.075) times the square of the vertex's
//!   depth (`stereo_camera_model.cpp:51` and `:122-124`, `mesh_filter_base.cpp:326-328`).
//! - Each mesh is drawn with and without padding. Only faces toward the camera are
//!   visible (`mesh_filter_base.cpp:314-337`). Both drawings keep the portion closer
//!   than the near plane at that plane. MoveIt clips it away (`gl_renderer.cpp:121`).
//! - A padded face below `near + min(padding_offset, shadow_threshold)` before
//!   clamping covers a cutout interval from its clamped depth through one shadow
//!   threshold behind it. Each pixel keeps the union of these intervals. Its nearest
//!   other face, padded or unpadded, is the occluder, defaulting to the far plane.
//! - The filter caps each point's depth along the camera axis at the far plane
//!   (`mesh_filter_base.cpp:362-380`). As in MoveIt's shader
//!   (`stereo_camera_model.cpp:144-182`), it ignores readings at or before the near
//!   plane and those more than `shadow_threshold` behind the occluder. Of the rest,
//!   it cuts out readings on or behind the occluder or in the close padding's
//!   interval. All other readings are hits.
//! - Within range, the map applies hit updates to voxels unless a cutout clears them
//!   (`depth_image_octomap_updater.cpp:551-569`, `lazy_free_space_updater.cpp:186-188`).
//!   Ignored readings leave the map unchanged.
//!
//! On a rectified image the renderer samples half a pixel past each index along
//! each axis, as MoveIt's frustum places the centers (`gl_renderer.cpp:112-127`).
//! With lens distortion, the deprojected points give the actual rays. The filter
//! intersects those rays with the faces in the same pinhole plane, where the
//! edges remain straight. Each shared edge belongs to one triangle (OpenGL 2.1
//! specification, 3.5.1).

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

/// Both drawings clip at this fraction of the near depth. A vertex at the lens plane
/// has unbounded projection. Faces between the clip and the near plane stand on it.
const CLIP_OF_NEAR: f64 = 0.01;

/// The share of a mesh's extent, its bounding sphere's grown radius plus the distances of
/// its center from the camera and from the origin of the mesh's own frame, by which
/// [`MeshFilter::out_of_view`] grows the sphere more. Rounding moves a vertex placed in the
/// camera's frame, padded and clipped, by some 1e-14 of that extent from where exact
/// arithmetic puts it; the slack is 100,000 times that.
const ROUNDING_SLACK: f64 = 1e-9;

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
    /// `most_depth`. The near plane lies `padding_offset` short of `least_depth`, at least
    /// 1 cm from the lens. Refused for a `least_depth` at or past `most_depth`, and for a
    /// near plane at or past the far one.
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

    /// How far a vertex at `depth` along the camera's axis moves along its normal: more
    /// the farther the depth lies from 0 either way.
    fn padding(&self, depth: f64) -> f64 {
        self.padding_scale * STEREO_PADDING_PER_M2 * depth * depth + self.padding_offset
    }

    /// The closest depth projected onto the image.
    fn clip_depth(&self) -> f64 {
        self.near * CLIP_OF_NEAR
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Pixel {
    occluder: f64,
    first_padding: f64,
    last_padding: f64,
}

impl Pixel {
    const EMPTY: Self = Self {
        occluder: f64::INFINITY,
        first_padding: f64::INFINITY,
        last_padding: f64::NEG_INFINITY,
    };

    fn record(&mut self, depth: f64, drawing: Drawing, settings: MeshFilterSettings) {
        // Within one shadow threshold of the near plane the cutout intervals
        // overlap, so their two extremes represent the exact union at this pixel.
        let band = settings.padding_offset.min(settings.shadow_threshold);
        let drawn = depth.max(settings.near);
        if matches!(drawing, Drawing::Padded) && depth < settings.near + band {
            self.first_padding = self.first_padding.min(drawn);
            self.last_padding = self.last_padding.max(drawn);
        } else {
            self.occluder = self.occluder.min(drawn);
        }
    }
}

/// A measured ray in the ideal image plane and its position in the scan.
#[derive(Clone, Copy)]
struct Sample {
    center: Point2<f64>,
    index: usize,
}

struct Raster {
    pixels: Vec<Pixel>,
    /// Rectified images use a regular grid. A distorted image uses one pixel
    /// per reading, grouped by ideal row and ordered by column for each row.
    rows: Option<Vec<Vec<Sample>>>,
}

impl Raster {
    fn new(lens: &Pinhole, points: &[[f32; 3]]) -> Self {
        let lens = lens.intrinsics();
        let height = lens.height as usize;
        if lens.distortion.iter().all(|&k| k == 0.0) {
            return Self {
                pixels: vec![Pixel::EMPTY; lens.width as usize * height],
                rows: None,
            };
        }
        let mut rows = vec![Vec::new(); height];
        for (index, point) in points.iter().enumerate() {
            let [x, y, z] = point.map(f64::from);
            if z <= 0.0 || !z.is_finite() || !x.is_finite() || !y.is_finite() {
                continue;
            }
            let center = Point2::new(lens.fx * x / z + lens.cx, lens.fy * y / z + lens.cy);
            // A peripheral ray can lie outside the rectified image. Only
            // its row index is bounded. Its position stays exact.
            rows[(center.y as usize).min(height - 1)].push(Sample { center, index });
        }
        for row in &mut rows {
            row.sort_unstable_by(|a, b| a.center.x.total_cmp(&b.center.x));
        }
        Self {
            pixels: vec![Pixel::EMPTY; points.len()],
            rows: Some(rows),
        }
    }
}

#[derive(Clone, Copy)]
enum Drawing {
    Unpadded,
    Padded,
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

    /// The nearest occluder and span of close padding for each sample.
    fn draw(&self, sensor: &Transform, points: &[[f32; 3]]) -> Raster {
        let to_camera = Isometry3::from(sensor).inverse();
        let mut raster = Raster::new(self.lens, points);
        let rectified = raster.rows.is_none();
        let in_view = self
            .meshes
            .iter()
            .map(|drawn| (drawn.mesh, to_camera * drawn.pose))
            .filter(|(mesh, into_camera)| !self.out_of_view(mesh, into_camera, rectified));
        self.draw_meshes(in_view, &mut raster);
        raster
    }

    /// Whether the bounding sphere of `mesh`, placed in the camera's optical frame by
    /// `into_camera`, keeps both drawings of the mesh off every pixel: the sphere, grown by
    /// the most padding a vertex in it takes and by [`ROUNDING_SLACK`], lies wholly nearer
    /// than the clip of both drawings, wholly past the far plane, or for a rectified
    /// image, wholly outside one of its side planes.
    ///
    /// The bound: of a sphere of center `c` and radius `r`, a vertex lies within `r` of `c`,
    /// at a depth within `|c.z| + r` of 0. It moves along a normal of length 1 or 0 by the
    /// padding at its depth, which grows with the depth's distance from 0, so the padded
    /// vertex lies within `r + padding(|c.z| + r)` of `c`. Each drawn part of a triangle,
    /// clipped or whole, lies within the triangle of its corners, and so within that sphere.
    fn out_of_view(
        &self,
        mesh: &FilterMesh,
        into_camera: &Isometry3<f64>,
        rectified: bool,
    ) -> bool {
        let (center, radius) = mesh.bounding_sphere();
        let placed = into_camera * center;
        let grown = radius + self.settings.padding(placed.z.abs() + radius);
        let extent = grown + placed.coords.norm() + center.coords.norm();
        let reach = grown + ROUNDING_SLACK * extent;
        if placed.z + reach < self.settings.clip_depth() || placed.z - reach > self.settings.far {
            return true;
        }
        if !rectified {
            return false;
        }
        let lens = self.lens.intrinsics();
        let (width, height) = (f64::from(lens.width), f64::from(lens.height));
        // The normal of each plane through the lens and an edge of the image, toward the
        // image: a point past depth 0 on the plane's other side projects past the edge.
        let toward_the_image = [
            Vector3::new(lens.fx, 0.0, lens.cx),
            Vector3::new(-lens.fx, 0.0, width - lens.cx),
            Vector3::new(0.0, lens.fy, lens.cy),
            Vector3::new(0.0, -lens.fy, height - lens.cy),
        ];
        toward_the_image
            .iter()
            .any(|normal| normal.dot(&placed.coords) < -reach * normal.norm())
    }

    /// Draws the meshes placed in the camera's optical frame.
    fn draw_meshes<'m>(
        &self,
        meshes: impl Iterator<Item = (&'m FilterMesh, Isometry3<f64>)>,
        raster: &mut Raster,
    ) {
        for (mesh, into_camera) in meshes {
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
                self.draw_triangle(&corners_of(&padded), Drawing::Padded, raster);
                self.draw_triangle(&corners_of(&standing), Drawing::Unpadded, raster);
            }
        }
    }

    /// Clips a camera-facing triangle and draws its surviving polygon as a fan.
    fn draw_triangle(&self, corners: &[Point3<f64>; 3], drawing: Drawing, raster: &mut Raster) {
        let [a, b, c] = corners;
        let normal = (b - a).cross(&(c - a));
        if normal.dot(&a.coords) >= 0.0 {
            return;
        }
        let clipped = clip(corners, self.settings.clip_depth(), self.settings.far);
        let clipped = clipped.corners();
        for k in 1..clipped.len().saturating_sub(1) {
            let fan = [clipped[0], clipped[k], clipped[k + 1]];
            self.fill(&fan, &normal, drawing, raster);
        }
    }

    /// Records the depth along each covered pixel's center ray, clamped at the near plane.
    fn fill(
        &self,
        corners: &[Point3<f64>; 3],
        normal: &Vector3<f64>,
        drawing: Drawing,
        raster: &mut Raster,
    ) {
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
        let toward = normal.dot(&corners[0].coords);
        let mut record = |Sample { center, index }: Sample| {
            if !projected.covers(center) {
                return;
            }
            let ray = Vector3::new(
                (center.x - lens.cx) / lens.fx,
                (center.y - lens.cy) / lens.fy,
                1.0,
            );
            let along = normal.dot(&ray);
            if along < 0.0 {
                raster.pixels[index].record(toward / along, drawing, self.settings);
            }
        };
        let bounds = |axis: usize| {
            let [a, b, c] = pixels.map(|p| p[axis]);
            (a.min(b).min(c), a.max(b).max(c))
        };
        let (left, right) = bounds(0);
        let (top, bottom) = bounds(1);
        if let Some(rows) = &raster.rows {
            let row = |y: f64| (y as usize).min(rows.len() - 1);
            for samples in &rows[row(top)..=row(bottom)] {
                let first = samples.partition_point(|p| p.center.x < left);
                for &sample in samples[first..].iter().take_while(|p| p.center.x <= right) {
                    record(sample);
                }
            }
            return;
        }
        let span = |low: f64, high: f64, size: i64| {
            let first = ((low - PIXEL_CENTER).ceil() as i64).max(0);
            let last = ((high - PIXEL_CENTER).floor() as i64).min(size - 1);
            first..=last
        };
        for v in span(top, bottom, height) {
            for u in span(left, right, width) {
                record(Sample {
                    center: Point2::new(u as f64 + PIXEL_CENTER, v as f64 + PIXEL_CENTER),
                    index: (v * width + u) as usize,
                });
            }
        }
    }

    /// Labels a point in the camera's optical frame. The pixel's occluder determines
    /// whether the point lies in shadow. Close padding can cut out a point in front
    /// of that occluder. A pixel with neither an occluder nor close padding gives a
    /// hit between the clipping planes and a cutout at or beyond the far plane.
    fn label(&self, raster: &Raster, index: usize, point: [f64; 3]) -> PointLabel {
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
        let pixel = if raster.rows.is_some() {
            raster.pixels[index]
        } else {
            self.lens
                .project(point)
                .and_then(|(u, v)| self.index_of(u.round(), v.round()))
                .map_or(Pixel::EMPTY, |at| raster.pixels[at])
        };
        let behind = depth - pixel.occluder.min(far);
        if behind > shadow_threshold {
            PointLabel::Ignored
        } else if behind >= 0.0
            || (depth >= pixel.first_padding && depth - pixel.last_padding <= shadow_threshold)
        {
            PointLabel::CutOut
        } else {
            PointLabel::Hit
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
        let raster = self.draw(sensor, points);
        points
            .iter()
            .enumerate()
            .map(|(index, point)| self.label(&raster, index, point.map(f64::from)))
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
    use std::f64::consts::PI;

    use camera_core::pinhole::Intrinsics;
    use collision_geometry::shapes::Shape;
    use hegel::TestCase;
    use hegel::generators as gs;
    use nalgebra::{Translation3, UnitQuaternion};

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

    /// The image's pixels across and down, its focal length in pixels, and the image point
    /// that the optical axis meets.
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 48;
    const FOCAL_PX: f64 = 50.0;
    const AXIS_PX: [f64; 2] = [32.0, 24.0];

    /// The points each case of a drawn scene labels.
    const LABELED_POINTS: usize = 16;

    fn lens() -> Pinhole {
        Pinhole::parse(&Intrinsics {
            width: WIDTH,
            height: HEIGHT,
            fx: FOCAL_PX,
            fy: FOCAL_PX,
            cx: AXIS_PX[0],
            cy: AXIS_PX[1],
            distortion_model: "none",
            distortion: &[],
        })
        .expect("a pinhole model")
    }

    /// The settings of the near and the far plane `planes`, the shadow threshold `shadow`,
    /// and the padding's offset and scale `padding`.
    fn settings_of(planes: [f64; 2], shadow: f64, padding: [f64; 2]) -> MeshFilterSettings {
        let at_least_0 = |value: f64| NonNegativeFinite::parse(value).expect("0 or more");
        MeshFilterSettings::new(
            PositiveFinite::parse(planes[0]).expect("positive"),
            PositiveFinite::parse(planes[1]).expect("positive"),
            at_least_0(shadow),
            at_least_0(padding[0]),
            at_least_0(padding[1]),
        )
        .expect("the near plane nearer than the far one")
    }

    /// The point at `depth` along the camera's axis that the lens takes to image point
    /// (`u`, `v`), mirrored through the lens at a depth below 0.
    fn at_image_point(u: f64, v: f64, depth: f64) -> Point3<f64> {
        Point3::new(
            (u - AXIS_PX[0]) / FOCAL_PX * depth,
            (v - AXIS_PX[1]) / FOCAL_PX * depth,
            depth,
        )
    }

    /// A turn about any axis, by up to a half turn.
    fn drawn_turn(tc: &TestCase) -> UnitQuaternion<f64> {
        let turn: [f64; 3] = tc.draw(gs::arrays(gs::floats().min_value(-PI).max_value(PI)));
        UnitQuaternion::from_scaled_axis(Vector3::from(turn))
    }

    /// A box, a sphere or a cylinder, each of its sizes from 2 mm to 60 cm, placed in the
    /// camera's optical frame where the lens takes its origin to an image point up to an
    /// image's width or height beyond each edge, at a depth from 1 m behind the lens to 1 m
    /// past `far`, turned any way.
    fn drawn_shape(tc: &TestCase, far: f64) -> (Shape, Isometry3<f64>) {
        let size = || tc.draw(gs::floats().min_value(0.002).max_value(0.6));
        let shape = match tc.draw(gs::integers::<u8>().max_value(2)) {
            0 => Shape::cuboid([size(), size(), size()]),
            1 => Shape::sphere(size() / 2.0),
            _ => Shape::cylinder(size() / 2.0, size()),
        }
        .expect("a shape of positive sizes");
        let (width, height) = (f64::from(WIDTH), f64::from(HEIGHT));
        let u = tc.draw(gs::floats().min_value(-width).max_value(2.0 * width));
        let v = tc.draw(gs::floats().min_value(-height).max_value(2.0 * height));
        let depth = tc.draw(gs::floats().min_value(-1.0).max_value(far + 1.0));
        let at = at_image_point(u, v, depth);
        let pose = Isometry3::from_parts(Translation3::from(at.coords), drawn_turn(tc));
        (shape, pose)
    }

    // For any boxes, spheres and cylinders placed anywhere around the camera, in front of
    // it, behind it, beside the image and across each plane, at any padding and clipping
    // planes, the camera standing anywhere within 2 m of the filter's origin, the drawing
    // that passes over the meshes out of view is the drawing of every mesh, pixel for pixel,
    // and each point's label is the same against either.
    #[hegel::test]
    fn passing_over_the_meshes_out_of_view_changes_no_pixel(tc: TestCase) {
        let near: f64 = tc.draw(gs::floats().min_value(0.02).max_value(0.5));
        let far: f64 = tc.draw(gs::floats().min_value(near + 0.1).max_value(6.0));
        let shadow: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.2));
        let offset: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.1));
        let scale: f64 = tc.draw(gs::floats().min_value(0.0).max_value(10.0));
        let settings = settings_of([near, far], shadow, [offset, scale]);
        // The camera stands within 2 m of the filter's origin on each axis.
        let camera_at: [f64; 3] = tc.draw(gs::arrays(gs::floats().min_value(-2.0).max_value(2.0)));
        let camera = Isometry3::from_parts(
            Translation3::from(Vector3::from(camera_at)),
            drawn_turn(&tc),
        );
        let sensor = Transform::try_from(&camera).expect("a finite pose");
        let count = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
        let shapes: Vec<(Shape, Isometry3<f64>)> =
            (0..count).map(|_| drawn_shape(&tc, far)).collect();
        let meshes: Vec<DrawnMesh> = shapes
            .iter()
            .map(|(shape, pose)| DrawnMesh {
                mesh: shape.filter_mesh(),
                pose: camera * pose,
            })
            .collect();
        let (lens, frame) = (lens(), FrameName::parse("filter").expect("a frame"));
        let filter = MeshFilter::new(&frame, &lens, &meshes, settings);
        let to_camera = Isometry3::from(&sensor).inverse();
        let mut every = Raster::new(&lens, &[]);
        filter.draw_meshes(
            meshes
                .iter()
                .map(|drawn| (drawn.mesh, to_camera * drawn.pose)),
            &mut every,
        );
        let passed_over = filter.draw(&sensor, &[]);
        let changed: Vec<usize> = (0..every.pixels.len())
            .filter(|&pixel| every.pixels[pixel] != passed_over.pixels[pixel])
            .collect();
        assert!(
            changed.is_empty(),
            "passing over the meshes out of view changes the pixels {changed:?}"
        );
        let points: Vec<[f32; 3]> = (0..LABELED_POINTS)
            .map(|_| {
                let u = tc.draw(gs::floats().min_value(0.0).max_value(f64::from(WIDTH)));
                let v = tc.draw(gs::floats().min_value(0.0).max_value(f64::from(HEIGHT)));
                let depth = tc.draw(gs::floats().min_value(0.0).max_value(far + 1.0));
                let point = at_image_point(u, v, depth);
                [point.x, point.y, point.z].map(|c| c as f32)
            })
            .collect();
        let against_every: Vec<PointLabel> = points
            .iter()
            .enumerate()
            .map(|(index, point)| filter.label(&every, index, point.map(f64::from)))
            .collect();
        assert_eq!(filter.labels(&sensor, &points), against_every);
    }

    /// Whether the filter of `settings` takes `shape`, its origin at `at` in the camera's
    /// optical frame, to be out of view.
    fn is_out_of_view(shape: &Shape, at: Point3<f64>, settings: MeshFilterSettings) -> bool {
        let (lens, frame) = (lens(), FrameName::parse("camera").expect("a frame"));
        let filter = MeshFilter::new(&frame, &lens, &[], settings);
        filter.out_of_view(
            shape.filter_mesh(),
            &Isometry3::translation(at.x, at.y, at.z),
            true,
        )
    }

    /// The point at depth 1 m that the lens takes to image point `on_edge`, on an edge of the
    /// image that runs along `along`, moved `by` meters straight out from the plane through
    /// the lens and that edge, away from the image: away from the optical axis, which meets
    /// the image.
    fn beside(on_edge: [f64; 2], along: Vector3<f64>, by: f64) -> Point3<f64> {
        let on_plane = at_image_point(on_edge[0], on_edge[1], 1.0);
        let normal = on_plane.coords.cross(&along).normalize();
        let away = if normal.dot(&Vector3::z()) < 0.0 {
            normal
        } else {
            -normal
        };
        on_plane + away * by
    }

    // A box of 20 cm a meter behind the lens is out of view, and so is one beside the image
    // or past the far plane by 1 cm more than its bounding sphere's radius grown by the
    // padding at the sphere's farthest depth: the drawing passes it over before it places or
    // pads a vertex of it. By 1 cm less, it is in view. Past the far plane, at a padding
    // scale of 10, the padding at the sphere's center's depth falls 2.3 cm short of that
    // bound. Without padding a 1 mm box 1 mm from the lens falls outside the clip.
    // At 10 cm both drawings put it on the near plane.
    #[test]
    fn a_mesh_behind_the_lens_beside_the_image_or_past_the_far_plane_is_out_of_view() {
        let (near, far, shadow, offset, scale) = (0.3, 5.0, 0.04, 0.02, 10.0);
        let on_axis = |depth: f64| Point3::new(0.0, 0.0, depth);
        let side = 0.2;
        let cube = Shape::cuboid([side; 3]).expect("a box");
        let radius = side / 2.0 * 3.0_f64.sqrt();
        let padding_at = |depth: f64| offset + scale * STEREO_PADDING_PER_M2 * depth * depth;
        let scaled = settings_of([near, far], shadow, [offset, scale]);
        assert!(is_out_of_view(&cube, on_axis(-1.0), scaled));
        let center_depth = 2.0;
        let grown = radius + padding_at(center_depth + radius);
        assert!(grown - (radius + padding_at(center_depth)) > 0.02);
        for (by, out) in [(grown + 0.01, true), (grown - 0.01, false)] {
            let far = center_depth - by;
            let past_far = settings_of([near, far], shadow, [offset, scale]);
            assert_eq!(
                is_out_of_view(&cube, on_axis(center_depth), past_far),
                out,
                "past the far plane by {by} m"
            );
        }
        let unscaled = settings_of([near, far], shadow, [offset, 0.0]);
        let grown = radius + offset;
        let (width, height) = (f64::from(WIDTH), f64::from(HEIGHT));
        let edges = [
            ([0.0, AXIS_PX[1]], Vector3::y()),
            ([width, AXIS_PX[1]], Vector3::y()),
            ([AXIS_PX[0], 0.0], Vector3::x()),
            ([AXIS_PX[0], height], Vector3::x()),
        ];
        for (by, out) in [(grown + 0.01, true), (grown - 0.01, false)] {
            for (on_edge, along) in edges {
                assert_eq!(
                    is_out_of_view(&cube, beside(on_edge, along, by), unscaled),
                    out,
                    "beside the edge through {on_edge:?} by {by} m"
                );
            }
        }
        let unpadded = settings_of([near, far], shadow, [0.0, 0.0]);
        let (speck_side, speck_depth) = (0.001, 0.001);
        let speck = Shape::cuboid([speck_side; 3]).expect("a box");
        assert!(
            speck_depth + speck_side / 2.0 * 3.0_f64.sqrt() < unpadded.clip_depth(),
            "the speck lies nearer than the clip"
        );
        assert!(is_out_of_view(&speck, on_axis(speck_depth), unpadded));
        assert!(!is_out_of_view(&speck, on_axis(0.1), unpadded));
    }
}
