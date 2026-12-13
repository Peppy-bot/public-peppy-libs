//! Gilbert-Johnson-Keerthi distance between convex bodies.
//!
//! GJK computes the distance between two convex shapes from nothing but their
//! support functions (the farthest point in a direction). It works on the
//! Minkowski difference `A - B`: the shapes are disjoint exactly when the
//! origin lies outside it, and their separation is the distance from the origin
//! to it. The algorithm walks a simplex (1 to 4 points of the difference)
//! toward the origin, each step adding the support point in the direction of
//! the origin and dropping the vertices that no longer carry the closest point,
//! until no support point lies closer (Gilbert, Johnson & Keerthi 1988; van den
//! Bergen, "Collision Detection in Interactive 3D Environments"; the simplex
//! sub-distance follows Ericson, "Real-Time Collision Detection", ch. 5).
//!
//! Distance is computed on the unrounded cores, then the rounding radii are
//! subtracted (the standard margin trick), so a hull's inflation radius stays
//! separable from the query. When the cores overlap, EPA (below) recovers the
//! penetration depth and direction, so the signed distance is continuous
//! through contact: separating motion is always distinguishable from
//! approaching, even from inside an overlap.

use std::collections::{HashMap, HashSet};

use nalgebra::{Isometry3, Point3, Unit, Vector3};

use crate::hull::ConvexHull;

/// Relative duality-gap tolerance: stop when the support point beyond the
/// current closest point `v` improves the origin distance by less than this
/// fraction of `v . v`. At 1e-10 the distance is tight to roughly float
/// precision without spinning on shapes whose surfaces are nearly flat.
const REL_TOL: f64 = 1e-10;

/// Squared length below which a vector is treated as the origin: cores touch
/// (1e-10 m)^2, the same surface round-off scale the geometry module uses.
const ORIGIN_EPS2: f64 = 1e-20;

/// Iteration cap. GJK on simple primitives converges in well under ten steps;
/// this only backstops a numerical stall, never a normal query.
const MAX_ITERS: u32 = 32;

/// EPA convergence: stop expanding once a new support point lies within this of
/// the current closest face of the Minkowski difference (meters).
pub const EPA_TOL: f64 = 1e-9;

/// EPA expansion cap. Penetration on convex pieces resolves in a few dozen
/// faces; this backstops a numerical stall.
const EPA_MAX_ITERS: u32 = 64;

/// Relative degeneracy floor for simplex features: a tetrahedron whose volume
/// is below this fraction of its edge-scale cubed (or a triangle whose area is
/// below this fraction of its edge-scale squared) is treated as flat. A flat
/// feature has no interior, so it can neither enclose the origin nor support
/// the interior-region arithmetic; the sub-distance falls back to its boundary
/// features instead.
const SIMPLEX_DEGEN_REL: f64 = 1e-9;

/// A convex body usable by [`distance`]: its core support function (the
/// farthest core point along a direction) and an optional rounding radius
/// swept around that core.
pub trait Support {
    /// Farthest point of the unrounded core in direction `dir` (need not be
    /// normalized).
    fn core_support(&self, dir: &Vector3<f64>) -> Point3<f64>;

    /// Radius swept around the core (zero for a polytope).
    fn radius(&self) -> f64 {
        0.0
    }
}

/// A convex polytope GJK primitive: hull vertices and an optional rounding
/// `radius`. Support is an exact scan over the vertices: fitted hulls carry
/// tens to a few hundred vertices, where a branch-predictable dot scan is
/// fast, its argmax is exact for any vertex set whatever its face graph, and it
/// is stateless, so a query's answer cannot depend on the queries before it.
#[derive(Debug, Clone)]
pub struct Hull {
    vertices: Vec<Point3<f64>>,
    faces: Vec<[usize; 3]>,
    planes: Vec<(Vector3<f64>, f64)>,
    radius: f64,
    /// Bounding sphere of the rounded piece in its own frame (the mean of the
    /// vertices; the farthest vertex plus the rounding radius). Placing just the
    /// center gives a cheap lower bound on any pairwise distance, so a multi-piece
    /// narrowphase can skip piece pairs that cannot beat the best distance found.
    center: Point3<f64>,
    bound_radius: f64,
}

/// Result of a GJK query: signed surface distance (negative is penetration of
/// the rounded shapes) and the closest point on each surface; at a core contact
/// with no `normal`, the point where the cores touch on each core.
#[derive(Debug, Clone)]
pub struct GjkDistance {
    pub distance: f64,
    pub on_a: Point3<f64>,
    pub on_b: Point3<f64>,
    /// Unit direction along which translating body `a` increases the signed
    /// distance (`b` decreases it). Carried explicitly: the witness difference
    /// `on_b - on_a` reverses sense with the sign of the distance, so it cannot
    /// serve as a gradient direction. `None` only for degenerate core contact
    /// (the surfaces then overlap by the summed radii), where no direction is
    /// defined.
    pub normal: Option<Unit<Vector3<f64>>>,
    /// The GJK or EPA iterations the query took, which the tests read.
    #[cfg(test)]
    iterations: u32,
}

/// A vertex of the Minkowski difference, carrying the two core support points
/// it came from so the witnesses can be recovered by the same barycentric
/// weights that locate the closest point.
#[derive(Debug, Clone, Copy)]
struct SupportPoint {
    v: Vector3<f64>,
    a: Point3<f64>,
    b: Point3<f64>,
}

/// The Minkowski-difference support point in direction `dir`: the farthest core
/// point of `a` minus the farthest of `b` in the opposite direction, carrying
/// both witnesses so they can be blended back later.
fn support(a: &impl Support, b: &impl Support, dir: &Vector3<f64>) -> SupportPoint {
    let pa = a.core_support(dir);
    let pb = b.core_support(&(-dir));
    SupportPoint {
        v: pa.coords - pb.coords,
        a: pa,
        b: pb,
    }
}

/// The one to four points of a GJK simplex, held in place: a step of GJK
/// allocates nothing.
#[derive(Debug, Clone, Copy)]
struct Simplex {
    /// The points, the first `len` of them in use.
    points: [SupportPoint; 4],
    len: usize,
}

impl Simplex {
    /// The simplex of `points`, one to four of them.
    fn of(points: &[SupportPoint]) -> Simplex {
        let mut simplex = Simplex {
            points: [points[0]; 4],
            len: points.len(),
        };
        simplex.points[..points.len()].copy_from_slice(points);
        simplex
    }

    /// The points in use.
    fn points(&self) -> &[SupportPoint] {
        &self.points[..self.len]
    }

    /// `point` added after the points in use, of which there are at most three.
    fn push(&mut self, point: SupportPoint) {
        self.points[self.len] = point;
        self.len += 1;
    }
}

/// The point of a (sub-)simplex closest to the origin, reduced to the vertices
/// that actually carry it: `closest` as a vector from the origin, the carrying
/// `simplex`, and the barycentric `weights` that locate it, one for each point
/// of the simplex in order. Each GJK step reduces the working simplex to one
/// of these; the weights later blend the two surface witnesses.
struct SubSimplex {
    closest: Vector3<f64>,
    simplex: Simplex,
    weights: [f64; 4],
}

impl SubSimplex {
    /// A lone carrying vertex (the closest feature is a corner), weight one.
    fn vertex(p: SupportPoint) -> SubSimplex {
        SubSimplex {
            closest: p.v,
            simplex: Simplex::of(&[p]),
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// A carrying edge `[a, b]` with the origin projecting at parameter `t`.
    fn edge(closest: Vector3<f64>, a: SupportPoint, b: SupportPoint, t: f64) -> SubSimplex {
        SubSimplex {
            closest,
            simplex: Simplex::of(&[a, b]),
            weights: [1.0 - t, t, 0.0, 0.0],
        }
    }
}

/// Centroid-anchored enclosing sphere of one or more rounded vertex clouds:
/// the center is the mean of all core vertices, the radius the farthest vertex
/// plus its cloud's rounding radius. Single-sourced so the whole-body pair
/// broadphase and the per-piece prefilter compute the same bound and cannot
/// drift apart.
pub fn enclosing_sphere<'a, I>(clouds: I) -> (Point3<f64>, f64)
where
    I: Iterator<Item = (&'a [Point3<f64>], f64)> + Clone,
{
    let (sum, count) = clouds
        .clone()
        .flat_map(|(points, _)| points)
        .fold((Vector3::zeros(), 0_usize), |(sum, count), p| {
            (sum + p.coords, count + 1)
        });
    let center = Point3::from(sum / count.max(1) as f64);
    let radius = clouds
        .flat_map(|(points, rounding)| points.iter().map(move |p| (p - center).norm() + rounding))
        .fold(0.0_f64, f64::max);
    (center, radius)
}

impl Hull {
    /// A GJK primitive from a computed [`ConvexHull`]. Errors on an empty hull,
    /// on a hull without one plane per face, and on an invalid rounding radius:
    /// the radius feeds both the query and the bounding-sphere prefilter, where a
    /// negative or non-finite value would make the pruning bound unsound and
    /// silently skip the true nearest piece.
    pub fn new(hull: &ConvexHull, radius: f64) -> Result<Hull, String> {
        if hull.vertices.is_empty() {
            return Err("cannot build a hull from zero vertices".into());
        }
        if !radius.is_finite() || radius < 0.0 {
            return Err(format!(
                "hull rounding radius must be finite and non-negative, got {radius}"
            ));
        }
        if hull.planes.len() != hull.faces.len() {
            return Err(format!(
                "a hull needs one plane per face, got {} planes for {} faces",
                hull.planes.len(),
                hull.faces.len()
            ));
        }
        let (center, bound_radius) =
            enclosing_sphere(std::iter::once((hull.vertices.as_slice(), radius)));
        Ok(Hull {
            vertices: hull.vertices.clone(),
            faces: hull.faces.clone(),
            planes: hull.planes.clone(),
            radius,
            center,
            bound_radius,
        })
    }

    /// The mean of the core's vertices, in the hull's own frame: the center of the
    /// piece's bounding sphere.
    pub fn center(&self) -> Point3<f64> {
        self.center
    }

    /// Radius of the piece's bounding sphere (rounding included).
    pub fn bound_radius(&self) -> f64 {
        self.bound_radius
    }

    /// The hull vertices, for placement and rendering.
    pub fn vertices(&self) -> &[Point3<f64>] {
        &self.vertices
    }

    /// The hull faces (triangles indexing into [`vertices`](Self::vertices)),
    /// for rendering.
    pub fn faces(&self) -> &[[usize; 3]] {
        &self.faces
    }

    /// The plane of each face of the core, in the order of [`faces`](Self::faces):
    /// its outward unit normal and its offset along it.
    pub fn planes(&self) -> &[(Vector3<f64>, f64)] {
        &self.planes
    }

    /// The rounding radius swept around the core (the simplification inflation).
    pub fn inflation(&self) -> f64 {
        self.radius
    }
}

impl Support for Hull {
    fn core_support(&self, dir: &Vector3<f64>) -> Point3<f64> {
        // Exact argmax over the vertices (see the struct doc). A plain
        // comparison loop keeps the scan branch-predictable and NaN-free (a
        // finite dir dotted with finite vertices), so it optimizes tightly.
        let mut best = 0;
        let mut best_dot = f64::NEG_INFINITY;
        for (i, v) in self.vertices.iter().enumerate() {
            let dot = v.coords.dot(dir);
            if dot > best_dot {
                (best, best_dot) = (i, dot);
            }
        }
        self.vertices[best]
    }

    fn radius(&self) -> f64 {
        self.radius
    }
}

/// A single point as a GJK body, for the distance from a point to a hull.
#[derive(Debug)]
pub struct Vertex(pub Point3<f64>);

impl Support for Vertex {
    fn core_support(&self, _dir: &Vector3<f64>) -> Point3<f64> {
        self.0
    }
}

/// A hull placed by an isometry. Support rotates the query direction into the
/// hull's own frame instead of transforming vertices, so it stays O(1).
#[derive(Debug)]
pub struct Placed<'a> {
    hull: &'a Hull,
    iso: Isometry3<f64>,
}

impl<'a> Placed<'a> {
    pub fn new(hull: &'a Hull, iso: Isometry3<f64>) -> Placed<'a> {
        Placed { hull, iso }
    }

    /// The hull, in its own frame: its faces and its rounding radius hold as placed.
    pub fn hull(&self) -> &'a Hull {
        self.hull
    }

    /// The pose that places the hull.
    pub fn pose(&self) -> &Isometry3<f64> {
        &self.iso
    }

    /// The hull's vertices, placed.
    pub fn vertices(&self) -> impl Iterator<Item = Point3<f64>> + '_ {
        self.hull.vertices.iter().map(|v| self.iso * v)
    }

    /// The center and the radius of the hull's bounding sphere, placed.
    pub fn bounding_sphere(&self) -> (Point3<f64>, f64) {
        (self.iso * self.hull.center, self.hull.bound_radius)
    }
}

impl Support for Placed<'_> {
    fn core_support(&self, dir: &Vector3<f64>) -> Point3<f64> {
        self.iso
            * self
                .hull
                .core_support(&self.iso.inverse_transform_vector(dir))
    }

    fn radius(&self) -> f64 {
        self.hull.radius()
    }
}

/// The distance from `point` to the triangle of `corners`, by the closest feature of the
/// triangle that GJK's sub-distance finds.
pub(crate) fn distance_to_triangle(point: &Point3<f64>, corners: [Point3<f64>; 3]) -> f64 {
    let [a, b, c] = corners.map(|corner| SupportPoint {
        v: corner - point,
        a: corner,
        b: *point,
    });
    closest_triangle(a, b, c).closest.norm()
}

/// How far apart the projections of two convex bodies on `toward_b`, a direction from
/// `a` toward `b`, lie, their rounding radii taken off: a lower bound on their
/// [`distance`] for every direction, from one support point of each body.
pub fn separation_along(a: &impl Support, b: &impl Support, toward_b: &Unit<Vector3<f64>>) -> f64 {
    (b.core_support(&-toward_b.into_inner()) - a.core_support(toward_b)).dot(toward_b)
        - a.radius()
        - b.radius()
}

/// Signed surface distance between two convex bodies and the closest points.
/// Runs GJK on the cores, then subtracts the radii and pushes the witnesses out
/// to the rounded surfaces along the separating direction.
pub fn distance(a: &impl Support, b: &impl Support) -> GjkDistance {
    let (ra, rb) = (a.radius(), b.radius());

    let mut simplex = Simplex::of(&[support(a, b, &Vector3::x())]);
    let mut weights = [1.0, 0.0, 0.0, 0.0];
    let mut v = simplex.points()[0].v;
    let mut iterations = 0;

    while v.norm_squared() > ORIGIN_EPS2 {
        let w = support(a, b, &(-v));
        let vv = v.norm_squared();
        // Duality gap: ||v|| - (v . w)/||v|| as a fraction of ||v||. Once the
        // farthest point toward the origin is no closer than v's plane, v is
        // the answer.
        if vv - v.dot(&w.v) <= REL_TOL * vv {
            break;
        }
        // A repeated support direction means no new vertex is reachable.
        if simplex
            .points()
            .iter()
            .any(|s| (s.v - w.v).norm_squared() <= ORIGIN_EPS2)
        {
            break;
        }
        simplex.push(w);
        let reduced = closest_to_origin(simplex.points());
        // Origin reached: the cores overlap (or just touch). Hand the carrying
        // simplex to EPA for the penetration depth and direction.
        if reduced.closest.norm_squared() <= ORIGIN_EPS2 {
            return epa(a, b, reduced.simplex.points(), ra, rb);
        }
        v = reduced.closest;
        simplex = reduced.simplex;
        weights = reduced.weights;
        iterations += 1;
        if iterations >= MAX_ITERS {
            break;
        }
    }

    let core_a = weighted_point(simplex.points(), &weights, |s| s.a);
    let core_b = weighted_point(simplex.points(), &weights, |s| s.b);
    let core_dist = v.norm();
    // `v` points from b's core witness toward a's: the separating direction,
    // whether the rounded surfaces are clear or in shallow overlap.
    let (on_a, on_b, normal) = if core_dist > ORIGIN_EPS2.sqrt() {
        let n = Unit::new_unchecked(v / core_dist);
        let (on_a, on_b) = rounded_witnesses(core_a, core_b, n, ra, rb);
        (on_a, on_b, Some(n))
    } else {
        (core_a, core_b, None)
    };
    GjkDistance {
        distance: core_dist - ra - rb,
        on_a,
        on_b,
        normal,
        #[cfg(test)]
        iterations,
    }
}

/// A face of the EPA polytope: vertex indices into the growing point list, its
/// outward unit normal, and the origin's distance to its plane, negative when
/// the origin stands outside it.
#[derive(Clone, Copy)]
struct EpaFace {
    v: [usize; 3],
    normal: Vector3<f64>,
    dist: f64,
}

/// Expanding Polytope Algorithm: the GJK simplex `kept` carries the origin
/// (cores overlap), so grow a polytope around it toward the nearest face of the
/// Minkowski difference, which gives the penetration depth and direction.
/// Returns the signed (negative) surface distance and the contact witnesses;
/// the same margin trick as the separated case carries the radii. This reuses
/// the horizon-stitching of the convex hull: a new support point deletes the
/// faces it can see and is joined to the horizon they leave behind.
fn epa(a: &impl Support, b: &impl Support, kept: &[SupportPoint], ra: f64, rb: f64) -> GjkDistance {
    let Some(start) = start_tetrahedron(a, b, kept) else {
        return touch(kept, ra, rb);
    };
    // The origin can stand on the start's boundary, so each face points away
    // from a point inside the polytope, which every expansion keeps inside.
    let inside = start.iter().fold(Vector3::zeros(), |acc, p| acc + p.v) / 4.0;
    let mut points = start.to_vec();
    let mut faces: Vec<EpaFace> = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
        .into_iter()
        .filter_map(|v| epa_face(v, &points, &inside))
        .collect();

    // Expand toward the boundary, keeping the closest face seen as `best` so a
    // degenerate step (empty horizon, polytope opening up) returns a sound
    // answer instead of panicking.
    let mut iterations = 0;
    let mut best: Option<EpaFace> = None;
    while let Some(closest) =
        (0..faces.len()).min_by(|&x, &y| faces[x].dist.total_cmp(&faces[y].dist))
    {
        let face = faces[closest];
        best = Some(face);
        let w = support(a, b, &face.normal);
        iterations += 1;
        // Converged (support no farther than the face), capped, or the support
        // is already a vertex (no progress).
        if w.v.dot(&face.normal) - face.dist < EPA_TOL
            || iterations >= EPA_MAX_ITERS
            || points
                .iter()
                .any(|p| (p.v - w.v).norm_squared() <= ORIGIN_EPS2)
        {
            break;
        }
        // Delete every face the new point can see, stitch it to the horizon.
        let visible: Vec<usize> = faces
            .iter()
            .enumerate()
            .filter(|(_, f)| w.v.dot(&f.normal) > f.dist)
            .map(|(i, _)| i)
            .collect();
        let horizon = epa_horizon(&faces, &visible);
        if horizon.is_empty() {
            break;
        }
        let dropped: HashSet<usize> = visible.into_iter().collect();
        faces = faces
            .into_iter()
            .enumerate()
            .filter(|(i, _)| !dropped.contains(i))
            .map(|(_, f)| f)
            .collect();
        let wi = points.len();
        points.push(w);
        for (i, j) in horizon {
            if let Some(f) = epa_face([i, j, wi], &points, &inside) {
                faces.push(f);
            }
        }
    }
    match best {
        Some(face) => {
            let (distance, on_a, on_b, normal) = epa_result(&points, &faces, &face, ra, rb);
            GjkDistance {
                distance,
                on_a,
                on_b,
                normal: Some(normal),
                #[cfg(test)]
                iterations,
            }
        }
        None => touch(kept, ra, rb),
    }
}

/// Zero-depth contact: the cores touch, witnesses taken at the carrier point.
/// `kept` is the GJK carrier simplex, which always has at least one point.
fn touch(kept: &[SupportPoint], ra: f64, rb: f64) -> GjkDistance {
    debug_assert!(!kept.is_empty(), "the GJK carrier simplex is never empty");
    GjkDistance {
        distance: -ra - rb,
        on_a: kept[0].a,
        on_b: kept[0].b,
        normal: None,
        #[cfg(test)]
        iterations: 0,
    }
}

/// The tetrahedron EPA grows from: the GJK carrier `kept`, which holds the
/// origin, with a support point added along a direction square to the
/// carrier's span for each dimension it lacks. `None` when the carrier is one
/// support point, which stands at the origin, or when an added support stands
/// within `EPA_TOL` of the origin along its direction: either way the origin
/// lies within `EPA_TOL` of the boundary, a touch.
fn start_tetrahedron(
    a: &impl Support,
    b: &impl Support,
    kept: &[SupportPoint],
) -> Option<[SupportPoint; 4]> {
    match *kept {
        [p, q, r, s] => Some([p, q, r, s]),
        [p, q, r] => {
            let w = support_beyond(a, b, &(q.v - p.v).cross(&(r.v - p.v)))?;
            Some([p, q, r, w])
        }
        [p, q] => {
            let w = support_beyond(a, b, &square_to(&(q.v - p.v)))?;
            start_tetrahedron(a, b, &[p, q, w])
        }
        _ => None,
    }
}

/// The support point along `dir` when it stands more than `EPA_TOL` from the
/// origin along it.
fn support_beyond(a: &impl Support, b: &impl Support, dir: &Vector3<f64>) -> Option<SupportPoint> {
    let dir = dir.try_normalize(0.0);
    debug_assert!(
        dir.is_some(),
        "a carrier GJK keeps has a direction square to it"
    );
    let dir = dir?;
    let w = support(a, b, &dir);
    (w.v.dot(&dir) > EPA_TOL).then_some(w)
}

/// A direction square to `u`: its cross product with the axis it leans on
/// least.
fn square_to(u: &Vector3<f64>) -> Vector3<f64> {
    u.cross(&Vector3::ith(u.iamin(), 1.0))
}

/// A polytope face from three difference vertices, its normal pointing away
/// from `inside`, a point inside the polytope. `None` if the three points are
/// collinear.
fn epa_face(v: [usize; 3], points: &[SupportPoint], inside: &Vector3<f64>) -> Option<EpaFace> {
    let (pa, pb, pc) = (points[v[0]].v, points[v[1]].v, points[v[2]].v);
    let n = (pb - pa).cross(&(pc - pa));
    if n.norm_squared() <= ORIGIN_EPS2 {
        return None;
    }
    let n = n.normalize();
    let normal = if n.dot(&(pa - inside)) < 0.0 { -n } else { n };
    Some(EpaFace {
        v,
        normal,
        dist: normal.dot(&pa),
    })
}

/// Undirected edges bordering exactly one visible face: the horizon the new
/// faces attach to, in edge order. The order the faces attach in decides which
/// face EPA picks as closest among near ties and the face it stops on, at its
/// tolerance or at its cap, so a sorted walk gives one depth on every run.
fn epa_horizon(faces: &[EpaFace], visible: &[usize]) -> Vec<(usize, usize)> {
    let mut count: HashMap<(usize, usize), u32> = HashMap::new();
    for &fi in visible {
        let v = faces[fi].v;
        for (a, b) in [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])] {
            *count
                .entry(if a < b { (a, b) } else { (b, a) })
                .or_insert(0) += 1;
        }
    }
    let mut horizon: Vec<(usize, usize)> = count
        .into_iter()
        .filter(|&(_, c)| c == 1)
        .map(|(e, _)| e)
        .collect();
    horizon.sort_unstable();
    horizon
}

/// Signed distance, witnesses and the separating normal from the closest face: depth
/// `face.dist` along `face.normal`. `nearest`, the origin's projection on that face's
/// plane, is the point of the polytope's surface nearest the origin, so it lies in `face`
/// or in a face of `faces` coplanar with it. The witnesses blend the support points of
/// the face that lies nearest `nearest`, by the weights of that face's point nearest it:
/// weights of 0 or more, which clamp to the face's edge a projection that rounding puts
/// just outside every face. The face's corners lie on the plane at depth `face.dist`, so
/// each support point blended lies on its core's supporting plane square to the normal,
/// and each witness, a convex blend of them, lies on its core's surface.
fn epa_result(
    points: &[SupportPoint],
    faces: &[EpaFace],
    face: &EpaFace,
    ra: f64,
    rb: f64,
) -> (f64, Point3<f64>, Point3<f64>, Unit<Vector3<f64>>) {
    let nearest = face.normal * face.dist;
    // The polytope's last growth can drop `face` from `faces`, so it joins the candidates.
    let carrier = faces
        .iter()
        .chain(std::iter::once(face))
        .map(|f| {
            let [p, q, r] = f.v.map(|i| SupportPoint {
                v: points[i].v - nearest,
                ..points[i]
            });
            closest_triangle(p, q, r)
        })
        .min_by(|x, y| {
            x.closest
                .norm_squared()
                .total_cmp(&y.closest.norm_squared())
        })
        .expect("the closest face");
    let on_a = weighted_point(carrier.simplex.points(), &carrier.weights, |s| s.a);
    let on_b = weighted_point(carrier.simplex.points(), &carrier.weights, |s| s.b);
    // The face normal deepens the overlap for a; a separates along its negation.
    let n = Unit::new_unchecked(-face.normal);
    let (on_a, on_b) = rounded_witnesses(on_a, on_b, n, ra, rb);
    (-face.dist - ra - rb, on_a, on_b, n)
}

/// The witnesses on the rounded surfaces of a pair whose core witnesses are `core_a` and
/// `core_b` and which separates along `n`, from b toward a: each core witness pushed by
/// its radius toward the other body.
fn rounded_witnesses(
    core_a: Point3<f64>,
    core_b: Point3<f64>,
    n: Unit<Vector3<f64>>,
    ra: f64,
    rb: f64,
) -> (Point3<f64>, Point3<f64>) {
    (core_a - n.into_inner() * ra, core_b + n.into_inner() * rb)
}

/// Barycentric blend of a chosen core point over the simplex, by the weight
/// of each of its points in order.
fn weighted_point(
    simplex: &[SupportPoint],
    weights: &[f64],
    pick: impl Fn(&SupportPoint) -> Point3<f64>,
) -> Point3<f64> {
    let blended = simplex
        .iter()
        .zip(weights)
        .fold(Vector3::zeros(), |acc, (s, &w)| acc + pick(s).coords * w);
    Point3::from(blended)
}

/// Closest point of the simplex's convex hull to the origin, reduced to the
/// sub-simplex that carries it with its barycentric weights.
fn closest_to_origin(simplex: &[SupportPoint]) -> SubSimplex {
    match simplex {
        [a] => SubSimplex::vertex(*a),
        [a, b] => closest_segment(*a, *b),
        [a, b, c] => closest_triangle(*a, *b, *c),
        [a, b, c, d] => closest_tetrahedron(*a, *b, *c, *d),
        _ => unreachable!("GJK simplex holds one to four points"),
    }
}

fn closest_segment(a: SupportPoint, b: SupportPoint) -> SubSimplex {
    let ab = b.v - a.v;
    let len2 = ab.norm_squared();
    if len2 <= ORIGIN_EPS2 {
        return SubSimplex::vertex(a);
    }
    let t = (-a.v.dot(&ab) / len2).clamp(0.0, 1.0);
    if t <= 0.0 {
        SubSimplex::vertex(a)
    } else if t >= 1.0 {
        SubSimplex::vertex(b)
    } else {
        SubSimplex::edge(a.v + ab * t, a, b, t)
    }
}

/// Closest point on triangle `abc` to the origin (Ericson 5.1.5, query point at
/// the origin), returned as the carrying sub-simplex and weights. In the face
/// interior the point is the origin's projection along the face normal.
fn closest_triangle(a: SupportPoint, b: SupportPoint, c: SupportPoint) -> SubSimplex {
    let (pa, pb, pc) = (a.v, b.v, c.v);
    let ab = pb - pa;
    let ac = pc - pa;

    // A degenerate (collinear or duplicate-point) triangle has no interior and
    // its region tests below divide by a vanishing area: its closest feature is
    // the best of its edges, which are robust to collapsed points. Plateau ties
    // in the support scan feed such triangles in.
    let n = ab.cross(&ac);
    let area2 = n.norm_squared();
    let scale2 = ab
        .norm_squared()
        .max(ac.norm_squared())
        .max((pc - pb).norm_squared());
    if area2 <= SIMPLEX_DEGEN_REL * SIMPLEX_DEGEN_REL * scale2 * scale2 {
        return [
            closest_segment(a, b),
            closest_segment(a, c),
            closest_segment(b, c),
        ]
        .into_iter()
        .min_by(|x, y| {
            x.closest
                .norm_squared()
                .total_cmp(&y.closest.norm_squared())
        })
        .expect("three edges");
    }

    // Vertex regions. `ap = origin - pa = -pa`, and so on.
    let d1 = ab.dot(&-pa);
    let d2 = ac.dot(&-pa);
    if d1 <= 0.0 && d2 <= 0.0 {
        return SubSimplex::vertex(a);
    }
    let d3 = ab.dot(&-pb);
    let d4 = ac.dot(&-pb);
    if d3 >= 0.0 && d4 <= d3 {
        return SubSimplex::vertex(b);
    }
    let d5 = ab.dot(&-pc);
    let d6 = ac.dot(&-pc);
    if d6 >= 0.0 && d5 <= d6 {
        return SubSimplex::vertex(c);
    }

    // Edge regions.
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let t = d1 / (d1 - d3);
        return SubSimplex::edge(pa + ab * t, a, b, t);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let t = d2 / (d2 - d6);
        return SubSimplex::edge(pa + ac * t, a, c, t);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return SubSimplex::edge(pb + (pc - pb) * t, b, c, t);
    }

    // Face interior: the projection along the normal, square to the face to
    // rounding on a thin triangle too. The weights locate the witnesses.
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    SubSimplex {
        closest: n * (n.dot(&pa) / area2),
        simplex: Simplex::of(&[a, b, c]),
        weights: [1.0 - v - w, v, w, 0.0],
    }
}

/// Closest point on tetrahedron `abcd` to the origin (Ericson 5.1.6): the
/// closest point over whichever faces the origin lies outside of, or the origin
/// itself (zero, overlap) when it lies inside all four.
fn closest_tetrahedron(
    a: SupportPoint,
    b: SupportPoint,
    c: SupportPoint,
    d: SupportPoint,
) -> SubSimplex {
    let faces = [(a, b, c, d), (a, c, d, b), (a, d, b, c), (b, d, c, a)];
    // A flat tetrahedron (near-coplanar support points, fed in by plateau ties
    // in the support scan) has no interior, so it cannot enclose the origin,
    // and its face-plane tests below compare noise against noise: "inside all
    // faces" would misread as enclosure and hand EPA a simplex that fabricates
    // a penetration for shapes that are far apart. Its closest feature is the
    // best of its faces.
    let (ab, ac, ad) = (b.v - a.v, c.v - a.v, d.v - a.v);
    let volume = ab.dot(&ac.cross(&ad));
    let scale = ab
        .norm_squared()
        .max(ac.norm_squared())
        .max(ad.norm_squared())
        .max((c.v - b.v).norm_squared())
        .max((d.v - b.v).norm_squared())
        .max((d.v - c.v).norm_squared())
        .sqrt();
    if volume.abs() <= SIMPLEX_DEGEN_REL * scale * scale * scale {
        return faces
            .into_iter()
            .map(|(p, q, r, _)| closest_triangle(p, q, r))
            .min_by(|x, y| {
                x.closest
                    .norm_squared()
                    .total_cmp(&y.closest.norm_squared())
            })
            .expect("four faces");
    }

    let mut best: Option<SubSimplex> = None;
    // Each face listed with the opposite vertex, which fixes the inward side.
    for (p, q, r, opp) in faces {
        if !origin_outside_plane(p.v, q.v, r.v, opp.v) {
            continue;
        }
        let face = closest_triangle(p, q, r);
        if best
            .as_ref()
            .is_none_or(|b| face.closest.norm_squared() < b.closest.norm_squared())
        {
            best = Some(face);
        }
    }
    // Inside all faces: the origin is enclosed, the cores overlap.
    best.unwrap_or(SubSimplex {
        closest: Vector3::zeros(),
        simplex: Simplex::of(&[a, b, c, d]),
        weights: [0.25; 4],
    })
}

/// Whether the origin lies on the far side of plane `pqr` from `opp` (so the
/// face can carry the closest point). A degenerate face is never outside.
fn origin_outside_plane(
    p: Vector3<f64>,
    q: Vector3<f64>,
    r: Vector3<f64>,
    opp: Vector3<f64>,
) -> bool {
    let n = (q - p).cross(&(r - p));
    let origin_side = -p.dot(&n);
    let opp_side = (opp - p).dot(&n);
    origin_side * opp_side < 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes::{PlacedShape, Shape};
    use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion};
    use rand::{RngExt, SeedableRng};

    fn pt(x: f64, y: f64, z: f64) -> Point3<f64> {
        Point3::new(x, y, z)
    }

    #[test]
    fn the_distance_to_a_triangle_is_to_its_nearest_feature() {
        let corners = [pt(0.0, 0.0, 0.0), pt(1.0, 0.0, 0.0), pt(0.0, 1.0, 0.0)];
        for (point, expected) in [
            (pt(0.25, 0.25, 0.5), 0.5),
            (pt(0.5, -0.5, 0.0), 0.5),
            (pt(-0.3, -0.4, 0.0), 0.5),
            (pt(1.0, 1.0, 0.0), std::f64::consts::FRAC_1_SQRT_2),
            (pt(2.0, 0.0, 2.0), 5.0_f64.sqrt()),
        ] {
            let distance = distance_to_triangle(&point, corners);
            assert!((distance - expected).abs() < 1e-12, "{point}: {distance}");
        }
    }

    fn sp(x: f64, y: f64, z: f64) -> SupportPoint {
        SupportPoint {
            v: Vector3::new(x, y, z),
            a: pt(x, y, z),
            b: pt(0.0, 0.0, 0.0),
        }
    }

    #[test]
    fn rejects_an_invalid_rounding_radius() {
        // The radius feeds the prefilter's pruning bound; a negative or
        // non-finite value would make that bound unsound rather than erroring.
        let tri = ConvexHull {
            vertices: vec![
                pt(0.0, 0.0, 0.0),
                pt(1.0, 0.0, 0.0),
                pt(0.0, 1.0, 0.0),
                pt(0.0, 0.0, 1.0),
            ],
            faces: Vec::new(),
            planes: Vec::new(),
        };
        assert!(Hull::new(&tri, -0.001).is_err());
        assert!(Hull::new(&tri, f64::NAN).is_err());
        assert!(Hull::new(&tri, f64::INFINITY).is_err());
        assert!(Hull::new(&tri, 0.0).is_ok());
    }

    #[test]
    fn rejects_a_hull_without_one_plane_per_face() {
        let corners = [
            pt(0.0, 0.0, 0.0),
            pt(1.0, 0.0, 0.0),
            pt(0.0, 1.0, 0.0),
            pt(0.0, 0.0, 1.0),
        ];
        let mut hull = crate::hull::exact_hull(&corners).expect("hull");
        hull.planes.pop();
        assert!(Hull::new(&hull, 0.0).is_err());
    }

    #[test]
    fn a_flat_tetrahedron_does_not_enclose_the_origin() {
        // Four near-coplanar support points a meter from the origin: with no
        // interior, "inside all four face planes" is vacuously true and the
        // enclosure fallback would hand EPA a garbage simplex claiming deep
        // penetration. The degeneracy guard must return the true face-feature
        // distance instead.
        let flat = closest_tetrahedron(
            sp(-0.1, -0.1, 1.0),
            sp(0.2, -0.1, 1.0),
            sp(0.0, 0.15, 1.0),
            sp(0.01, 0.02, 1.0 + 1e-13),
        );
        assert!(
            (flat.closest.norm() - 1.0).abs() < 1e-9,
            "flat tetra must yield the plane distance, got {}",
            flat.closest.norm()
        );
    }

    #[test]
    fn a_degenerate_triangle_falls_back_to_its_edges() {
        // Collinear points (a repeated support direction under plateau ties):
        // the interior-region arithmetic divides by a vanishing area, so the
        // guard must reduce to the best edge, here the segment through x=0.4.
        let tri = closest_triangle(sp(0.4, -1.0, 0.0), sp(0.4, 1.0, 0.0), sp(0.4, 0.0, 0.0));
        assert!(
            (tri.closest - Vector3::new(0.4, 0.0, 0.0)).norm() < 1e-12,
            "collinear triangle must project onto its segment, got {:?}",
            tri.closest
        );
    }

    /// A point on the surface of a piece whose vertices lie micrometers apart, as
    /// chain_geometry's a_body_decomposed_into_regions_holds_its_link_alone drew
    /// it, lies at no distance from it: GJK carries the point through a thin
    /// triangle 0.13 m long and 4.5e-6 m wide.
    #[test]
    fn a_point_on_a_hull_with_close_vertices_lies_at_no_distance() {
        let piece = hull_of(&[
            pt(
                -0.19313923348336007,
                -0.07288127031685154,
                0.01882304243373482,
            ),
            pt(
                -0.18836179933689512,
                -0.0055126651475915795,
                -0.0863608306672523,
            ),
            pt(
                -0.18569882063962548,
                0.03203911577298016,
                0.08636083066725231,
            ),
            pt(
                -0.18092138649316053,
                0.09940772094224012,
                -0.01882304243373481,
            ),
            pt(
                -0.06099447136970123,
                0.02318586138114867,
                0.08637615582065189,
            ),
            pt(
                -0.05988087015281115,
                -0.08234180795897361,
                0.018839418806104968,
            ),
            pt(
                -0.05985217463499671,
                0.09082211663347362,
                -0.018823042433734845,
            ),
            pt(
                -0.0598521746349967,
                -0.0823418079589736,
                0.018840727107177498,
            ),
            pt(
                -0.0598521746349967,
                -0.014625905174718961,
                -0.0863608306672523,
            ),
            pt(
                -0.0598521746349967,
                0.02310454604279622,
                0.08637615582065189,
            ),
            pt(
                -0.059852174634996695,
                -0.08234180795897361,
                0.018836257516627056,
            ),
            pt(
                -0.059852174634996695,
                0.02310485558605967,
                0.0863761558206519,
            ),
        ]);
        let on_surface = pt(
            -0.06843488421336655,
            -0.08173452470868792,
            0.01883836758713442,
        );
        let r = distance(&Vertex(on_surface), &piece);
        assert!(r.distance.abs() <= ORIGIN_EPS2.sqrt(), "{}", r.distance);
    }

    /// Axis-aligned box of half-extent `h` centered at `c`, as eight vertices.
    fn box_hull(c: Point3<f64>, h: f64, radius: f64) -> Hull {
        cuboid_hull(c, [h; 3], radius)
    }

    /// The box about `c` of half sides `half`, rounded by `radius`, its corners listed
    /// with x slowest and z fastest.
    fn cuboid_hull(c: Point3<f64>, half: [f64; 3], radius: f64) -> Hull {
        let signs = [-1.0, 1.0];
        let corners: Vec<Point3<f64>> = signs
            .into_iter()
            .flat_map(|sx| {
                signs.into_iter().flat_map(move |sy| {
                    signs
                        .into_iter()
                        .map(move |sz| c + Vector3::new(sx * half[0], sy * half[1], sz * half[2]))
                })
            })
            .collect();
        let hull = crate::hull::exact_hull(&corners).expect("box hull");
        Hull::new(&hull, radius).expect("box")
    }

    #[test]
    fn separated_boxes_report_the_gap() {
        let a = box_hull(pt(0.0, 0.0, 0.0), 0.5, 0.0);
        let b = box_hull(pt(2.0, 0.0, 0.0), 0.5, 0.0);
        // Faces one apart at x = 0.5 and x = 1.5.
        assert!((distance(&a, &b).distance - 1.0).abs() < 1e-9);
        // Diagonal offset: nearest features are edges/corners.
        let c = box_hull(pt(2.0, 2.0, 0.0), 0.5, 0.0);
        let expected = ((2.0f64 - 1.0).powi(2) * 2.0).sqrt();
        assert!((distance(&a, &c).distance - expected).abs() < 1e-9);
    }

    #[test]
    fn rounded_boxes_subtract_radius() {
        let a = box_hull(pt(0.0, 0.0, 0.0), 0.5, 0.1);
        let b = box_hull(pt(2.0, 0.0, 0.0), 0.5, 0.15);
        assert!((distance(&a, &b).distance - (1.0 - 0.25)).abs() < 1e-9);
    }

    #[test]
    fn the_separation_along_a_direction_bounds_the_distance_from_below() {
        // Rounded faces 0.75 apart along x: the separation along x is the distance, and
        // along a direction turned from x toward y it is the gap between the corner of
        // one box and the corner of the other, the radii taken off.
        let a = box_hull(pt(0.0, 0.0, 0.0), 0.5, 0.1);
        let b = box_hull(pt(2.0, 0.0, 0.0), 0.5, 0.15);
        let exact = distance(&a, &b).distance;
        assert!((separation_along(&a, &b, &Vector3::x_axis()) - exact).abs() < 1e-12);
        let turned = Unit::new_normalize(Vector3::new(1.0, 0.5, 0.0));
        let bound = separation_along(&a, &b, &turned);
        assert!((bound - (0.2_f64.sqrt() - 0.25)).abs() < 1e-12, "{bound}");
        assert!(bound < exact);
        // Cores that overlap by 0.3 along x: the separation along x is the depth, under
        // 0, and along the turned direction it lies under the depth.
        let a = box_hull(pt(0.0, 0.0, 0.0), 0.5, 0.0);
        let b = box_hull(pt(0.7, 0.0, 0.0), 0.5, 0.0);
        let depth = distance(&a, &b).distance;
        assert!((separation_along(&a, &b, &Vector3::x_axis()) - depth).abs() < 1e-6);
        assert!(separation_along(&a, &b, &turned) < depth);
    }

    #[test]
    fn epa_recovers_depth_and_direction() {
        // Two unit cubes overlapping 0.3 on x (less than on y or z): the minimum
        // translation is 0.3 along x, and the witnesses separate along x by that.
        let a = box_hull(pt(0.0, 0.0, 0.0), 0.5, 0.0); // [-0.5, 0.5]^3
        let b = box_hull(pt(0.7, 0.0, 0.0), 0.5, 0.0); // [0.2, 1.2] on x
        let r = distance(&a, &b);
        assert!(
            (r.distance + 0.3).abs() < 1e-6,
            "penetration depth ~0.3, got {}",
            -r.distance
        );
        let sep = r.on_a - r.on_b;
        assert!(
            sep.x.abs() > 0.29 && sep.y.abs() < 1e-6 && sep.z.abs() < 1e-6,
            "escape is along x, got {sep:?}"
        );
    }

    /// The half edge of the rounded boxes of the witness tests.
    const HALF_EDGE: f64 = 0.5;
    /// The rounding radius of box a of the witness tests.
    const RADIUS_A: f64 = 0.1;
    /// The rounding radius of box b of the witness tests.
    const RADIUS_B: f64 = 0.2;

    /// Box a at the origin rounded by `RADIUS_A` against box b centered at `x` on the x
    /// axis rounded by `RADIUS_B`.
    fn rounded_boxes_with_b_at(x: f64) -> GjkDistance {
        distance(
            &box_hull(pt(0.0, 0.0, 0.0), HALF_EDGE, RADIUS_A),
            &box_hull(pt(x, 0.0, 0.0), HALF_EDGE, RADIUS_B),
        )
    }

    /// Asserts that `r` measures `expected` with a separating normal along -x and each
    /// witness at the point of its rounded surface deepest toward the other box: a's face
    /// pushed out by `RADIUS_A`, b's by `RADIUS_B`.
    fn assert_deepest_witnesses(r: &GjkDistance, b_x: f64, expected: f64) {
        assert!(
            (r.distance - expected).abs() < 1e-6,
            "expected {expected}, got {}",
            r.distance
        );
        let normal = r.normal.expect("an overlap along x has a direction");
        assert!(
            (normal.into_inner() + Vector3::x()).norm() < 1e-6,
            "{normal:?}"
        );
        let (on_a_x, on_b_x) = (HALF_EDGE + RADIUS_A, b_x - HALF_EDGE - RADIUS_B);
        assert!(
            (r.on_a.x - on_a_x).abs() < 1e-6 && (r.on_b.x - on_b_x).abs() < 1e-6,
            "witness x expected a {on_a_x}, b {on_b_x}; got a {}, b {}",
            r.on_a.x,
            r.on_b.x
        );
    }

    #[test]
    fn cores_apart_with_overlapping_radii_put_the_witnesses_deepest() {
        // Core faces 0.05 apart; the radii overlap the rounded surfaces by 0.25.
        let b_x = 2.0 * HALF_EDGE + 0.05;
        let r = rounded_boxes_with_b_at(b_x);
        assert_deepest_witnesses(&r, b_x, 0.05 - RADIUS_A - RADIUS_B);
    }

    #[test]
    fn epa_penetration_runs_through_the_radii() {
        // Cores overlap 0.7 on x; radii 0.1 + 0.2 deepen it to 1.0.
        let b_x = 0.3;
        assert_deepest_witnesses(&rounded_boxes_with_b_at(b_x), b_x, -1.0);
    }

    #[test]
    fn epa_puts_the_witnesses_deepest_when_the_cores_overlap_less_than_the_radii() {
        let b_x = 2.0 * HALF_EDGE - 0.05;
        let r = rounded_boxes_with_b_at(b_x);
        assert_deepest_witnesses(&r, b_x, -0.05 - RADIUS_A - RADIUS_B);
    }

    #[test]
    fn the_witnesses_move_with_b_as_the_cores_come_into_contact() {
        // b moves 2 * NEAR across core contact, from GJK's case to EPA's.
        const NEAR: f64 = 1e-4;
        let apart = rounded_boxes_with_b_at(2.0 * HALF_EDGE + NEAR);
        let overlapping = rounded_boxes_with_b_at(2.0 * HALF_EDGE - NEAR);
        let most = 2.0 * NEAR + 1e-6;
        assert!(
            (apart.on_a.x - overlapping.on_a.x).abs() <= most,
            "{apart:?} {overlapping:?}"
        );
        assert!(
            (apart.on_b.x - overlapping.on_b.x).abs() <= most,
            "{apart:?} {overlapping:?}"
        );
    }

    #[test]
    fn epa_puts_the_witnesses_of_parallel_faces_on_both_boxes() {
        // Two boxes turned alike, a's +x face inside b: the difference's nearest facet is
        // split into coplanar triangles, and the origin projects past the one EPA stops on.
        let (half_a, half_b) = ([0.25, 0.125, 0.25], [0.0625, 0.296875, 0.25]);
        let origin = pt(0.0, 0.0, 0.0);
        let (a, b) = (
            cuboid_hull(origin, half_a, 0.0),
            cuboid_hull(origin, half_b, 0.0),
        );
        let turn = UnitQuaternion::new_unchecked(Quaternion::new(
            0.15720342648951008,
            -0.5246508245752914,
            0.8366771151241224,
            0.0,
        ));
        let pose_a = Isometry3::from_parts(Translation3::new(0.0, 0.0, 0.0), turn);
        let pose_b = Isometry3::from_parts(
            Translation3::new(0.11432638576153452, -0.10650605625364595, 0.0),
            turn,
        );
        let (a, b) = (Placed::new(&a, pose_a), Placed::new(&b, pose_b));
        let r = distance(&a, &b);
        let b_in_a = pose_a.inverse_transform_point(&Point3::from(pose_b.translation.vector));
        let depth = half_a[0] + half_b[0] - b_in_a.x;
        assert!((r.distance + depth).abs() < EPA_TOL, "{r:?}");
        let normal = r.normal.expect("a penetration has a direction");
        assert!(
            (normal.into_inner() + turn * Vector3::x()).norm() < 1e-9,
            "{normal:?}"
        );
        for (name, witness, core) in [("a", r.on_a, &a), ("b", r.on_b, &b)] {
            let from_core = distance(&Vertex(witness), core).distance;
            assert!(
                from_core.abs() < EPA_TOL,
                "the witness on {name} lies {from_core} from its box: {r:?}"
            );
        }
    }

    #[test]
    fn epa_measures_concentric_boxes() {
        // GJK reaches the origin of a difference symmetric about it on a
        // segment; the depth is the full overlap all the same.
        let origin = pt(0.0, 0.0, 0.0);
        for (outer, inner) in [(0.5, 0.3), (0.5, 0.5)] {
            let r = distance(&box_hull(origin, outer, 0.0), &box_hull(origin, inner, 0.0));
            assert!(
                (r.distance + outer + inner).abs() <= EPA_TOL,
                "boxes {outer} and {inner} overlap by {}, got {}",
                outer + inner,
                r.distance
            );
            assert!(r.normal.is_some(), "an overlap has a direction to leave by");
        }
    }

    #[test]
    fn epa_measures_from_every_carrier_gjk_hands_it() {
        // Two coincident unit cubes differ by [-1, 1]^3, whose depth is 1 from
        // a segment, a triangle or a tetrahedron through the origin alike.
        let origin = pt(0.0, 0.0, 0.0);
        let (a, b) = (box_hull(origin, 0.5, 0.0), box_hull(origin, 0.5, 0.0));
        let at = |x: f64, y: f64, z: f64| support(&a, &b, &Vector3::new(x, y, z));
        let carriers = [
            vec![at(1.0, 1.0, 1.0), at(-1.0, -1.0, -1.0)],
            vec![at(1.0, 1.0, 1.0), at(1.0, 1.0, -1.0), at(-1.0, -1.0, 1.0)],
            vec![
                at(1.0, 1.0, 1.0),
                at(1.0, -1.0, -1.0),
                at(-1.0, 1.0, -1.0),
                at(-1.0, -1.0, 1.0),
            ],
        ];
        for kept in carriers {
            let r = epa(&a, &b, &kept, 0.0, 0.0);
            assert!(
                (r.distance + 1.0).abs() <= EPA_TOL,
                "from {} points: {}",
                kept.len(),
                r.distance
            );
            assert!(
                r.normal.is_some(),
                "from {} points: no direction",
                kept.len()
            );
        }
    }

    #[test]
    fn epa_reads_a_face_contact_as_a_touch() {
        // Unit cubes face to face differ by [-2, 0] x [-1, 1]^2: a segment of
        // its x = 0 face carries the origin, which stands on the boundary.
        let (a, b) = (
            box_hull(pt(0.0, 0.0, 0.0), 0.5, 0.0),
            box_hull(pt(1.0, 0.0, 0.0), 0.5, 0.0),
        );
        let at = |x: f64, y: f64, z: f64| support(&a, &b, &Vector3::new(x, y, z));
        let r = epa(&a, &b, &[at(1.0, 1.0, 1.0), at(1.0, -1.0, -1.0)], 0.0, 0.0);
        assert!(r.distance.abs() <= EPA_TOL, "{}", r.distance);
    }

    /// A pose from its translation and its rotation's quaternion coordinates `[i, j, k, w]`,
    /// the bits as given.
    fn pose(translation: [f64; 3], rotation: [f64; 4]) -> Isometry3<f64> {
        let [i, j, k, w] = rotation;
        Isometry3::from_parts(
            Translation3::new(translation[0], translation[1], translation[2]),
            UnitQuaternion::new_unchecked(Quaternion::new(w, i, j, k)),
        )
    }

    /// The two drawn overlaps of motion_planning_core's clearance test whose depth the
    /// hash map's horizon order moved between measurements, each as that test measured
    /// it, with the depth it measured: a held cylinder 1.77 cm into a box of the arm, and
    /// a held cylinder 5.4 cm into a cylinder of the scene.
    fn drawn_overlaps() -> [(Box<dyn Fn() -> f64>, f64); 2] {
        let box_of_the_arm = hull_of(&[
            pt(0.21000000000000002, -0.02, -0.029999999999999995),
            pt(0.21000000000000002, -0.02, 0.029999999999999995),
            pt(0.21000000000000002, 0.02, -0.029999999999999992),
            pt(0.21000000000000002, 0.02, 0.029999999999999995),
            pt(0.33, -0.02, -0.029999999999999995),
            pt(0.33, -0.02, 0.029999999999999995),
            pt(0.33, 0.02, -0.029999999999999992),
            pt(0.33, 0.02, 0.029999999999999995),
        ]);
        let held_in_the_box =
            Shape::cylinder(0.03338356643628502, 0.03014184077798001).expect("a cylinder");
        let into_the_box = Box::new(move || {
            let piece = Placed::new(&box_of_the_arm, Isometry3::identity());
            PlacedShape::new(
                &held_in_the_box,
                pose(
                    [
                        0.3302484891602228,
                        -0.03563873670475025,
                        8.673617379884035e-19,
                    ],
                    [0.0, 0.0, 0.0, 1.0],
                ),
            )
            .distance_to(&piece, piece.bounding_sphere())
        });
        let held_in_the_cylinder =
            Shape::cylinder(0.01805849621202426, 0.07570234298885986).expect("a cylinder");
        let cylinder_of_the_scene =
            Shape::cylinder(0.03627662369005499, 0.039286549512989134).expect("a cylinder");
        let into_the_cylinder = Box::new(move || {
            PlacedShape::new(
                &held_in_the_cylinder,
                pose(
                    [0.34, 1.3634657116416653e-18, 2.7755575615628914e-17],
                    [
                        -5.551115123125783e-17,
                        -6.938893903907228e-18,
                        -0.9921086858517549,
                        0.12538084166850966,
                    ],
                ),
            )
            .distance_to_shape(&PlacedShape::new(
                &cylinder_of_the_scene,
                pose(
                    [0.3400505952980983, 0.0, 8.673617379884035e-19],
                    [0.0, 0.0, 0.0, 1.0],
                ),
            ))
        });
        [
            (into_the_box, -0.017742855456495506),
            (into_the_cylinder, -0.054029421761482496),
        ]
    }

    /// How many times the test measures each overlap: under the hash map's order the
    /// second overlap's depth differed from a given one in 6 of 20 replays, so 50 equal
    /// depths by chance lie below 0.7^49, some 3e-8.
    const MEASUREMENTS: usize = 50;

    /// How far the depth of a drawn overlap may lie from the one the clearance test
    /// measured: the two it measured under the hash map's order lie 4.95e-6 m apart.
    const SAME_OVERLAP_M: f64 = 1e-4;

    // The depth of an overlap is the same bits on every measurement, on the two drawn
    // overlaps whose depth the hash map's horizon order moved.
    #[test]
    fn an_overlaps_depth_is_the_same_on_every_measurement() {
        for (measure, measured) in drawn_overlaps() {
            let first = measure();
            assert!(
                (first - measured).abs() <= SAME_OVERLAP_M,
                "{first} against {measured}"
            );
            for _ in 1..MEASUREMENTS {
                assert_eq!(measure(), first);
            }
        }
    }

    /// `count` offsets drawn within half a unit on each axis.
    fn offsets(rng: &mut rand::rngs::StdRng, count: usize) -> Vec<Vector3<f64>> {
        (0..count)
            .map(|_| {
                Vector3::new(
                    rng.random_range(-0.5..0.5),
                    rng.random_range(-0.5..0.5),
                    rng.random_range(-0.5..0.5),
                )
            })
            .collect()
    }

    /// The unrounded hull of `points`.
    fn hull_of(points: &[Point3<f64>]) -> Hull {
        Hull::new(&crate::hull::exact_hull(points).expect("hull"), 0.0).expect("hull")
    }

    /// An irregular hull of `count` vertices drawn within half a unit of `c`
    /// on each axis.
    fn blob(rng: &mut rand::rngs::StdRng, c: Point3<f64>, count: usize) -> Hull {
        let points: Vec<_> = offsets(rng, count).into_iter().map(|o| c + o).collect();
        hull_of(&points)
    }

    /// The penetration depth of two polytopes, negative when they stand apart:
    /// the least support of their Minkowski difference over every direction a
    /// facet of it can face, the face normals of each hull and the cross
    /// products of an edge of each.
    fn least_support_depth(a: &Hull, b: &Hull) -> f64 {
        let normals = |h: &Hull| -> Vec<Vector3<f64>> {
            let v = h.vertices();
            h.faces()
                .iter()
                .map(|&[i, j, k]| (v[j] - v[i]).cross(&(v[k] - v[i])))
                .collect()
        };
        let edges = |h: &Hull| -> Vec<Vector3<f64>> {
            let v = h.vertices();
            h.faces()
                .iter()
                .flat_map(|&[i, j, k]| [v[j] - v[i], v[k] - v[j], v[i] - v[k]])
                .collect()
        };
        let (edges_a, edges_b) = (edges(a), edges(b));
        let crossed = edges_a
            .iter()
            .flat_map(|ea| edges_b.iter().map(move |eb| ea.cross(eb)));
        let reach = |h: &Hull, d: &Vector3<f64>| {
            h.vertices()
                .iter()
                .map(|p| p.coords.dot(d))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        normals(a)
            .into_iter()
            .chain(normals(b))
            .chain(crossed)
            .filter_map(|d| d.try_normalize(0.0))
            .flat_map(|d| [d, -d])
            .map(|d| reach(a, &d) + reach(b, &-d))
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn epa_depth_is_the_least_support_of_the_difference() {
        // Overlapping polytopes drawn three ways: two irregular blobs, one blob
        // twice over, and two blobs symmetric about one center, whose
        // differences stand symmetric about the origin. EPA converges on a
        // depth at most EPA_TOL short of the least support, in a direction.
        const ROUNDING_M: f64 = 1e-12;
        let mut rng = rand::rngs::StdRng::seed_from_u64(6);
        let mut measured = [0; 3];
        for draw in 0..3000 {
            let class = draw % 3;
            let center = pt(
                rng.random_range(-1.0..1.0),
                rng.random_range(-1.0..1.0),
                rng.random_range(-1.0..1.0),
            );
            let (a, b) = match class {
                0 => {
                    let shift = offsets(&mut rng, 1)[0] * 0.8;
                    (
                        blob(&mut rng, center, 12),
                        blob(&mut rng, center + shift, 12),
                    )
                }
                1 => {
                    let points: Vec<_> = offsets(&mut rng, 12)
                        .into_iter()
                        .map(|o| center + o)
                        .collect();
                    (hull_of(&points), hull_of(&points))
                }
                _ => {
                    let mut symmetric = || -> Hull {
                        let points: Vec<_> = offsets(&mut rng, 6)
                            .into_iter()
                            .flat_map(|o| [center + o, center - o])
                            .collect();
                        hull_of(&points)
                    };
                    (symmetric(), symmetric())
                }
            };
            let depth = least_support_depth(&a, &b);
            if depth <= 0.0 {
                continue;
            }
            measured[class] += 1;
            let r = distance(&a, &b);
            assert!(
                r.iterations < EPA_MAX_ITERS,
                "draw {draw}: EPA ran to its cap"
            );
            assert!(
                -r.distance <= depth + ROUNDING_M && -r.distance >= depth - EPA_TOL - ROUNDING_M,
                "draw {draw}: depth {depth}, EPA {}",
                -r.distance
            );
            assert!(
                depth <= EPA_TOL || r.normal.is_some(),
                "draw {draw}: depth {depth} without a direction"
            );
        }
        assert!(
            measured.iter().all(|&n| n > 500),
            "overlaps measured per draw class: {measured:?}"
        );
    }

    #[test]
    fn distance_is_continuous_through_contact() {
        // Mesh hulls are never perfectly symmetric; an irregular blob swept
        // apart has a signed distance that rises smoothly through zero (EPA
        // below, GJK above), with no jump at contact.
        let blob_at = |c: Point3<f64>| blob(&mut rand::rngs::StdRng::seed_from_u64(4), c, 40);
        let a = blob_at(pt(0.0, 0.0, 0.0));
        let (mut prev, mut crossed) = (None, false);
        for k in 0..=40 {
            let x = 0.2 + k as f64 * 0.03; // deep overlap through to separation
            let d = distance(&a, &blob_at(pt(x, 0.0, 0.0))).distance;
            if let Some(p) = prev {
                assert!(
                    d >= p - 1e-6,
                    "distance jumped backward: {p} then {d} at x={x}"
                );
                assert!(
                    d - p < 0.06,
                    "distance jumped forward: {p} then {d} at x={x}"
                );
                crossed |= p < 0.0 && d >= 0.0;
            }
            prev = Some(d);
        }
        assert!(crossed, "the sweep should pass through contact");
    }

    #[test]
    fn placed_distance_is_isometry_invariant() {
        // Placing both hulls by the same isometry leaves their distance fixed.
        let a = box_hull(pt(0.0, 0.0, 0.0), 0.4, 0.1);
        let b = box_hull(pt(1.5, 0.3, -0.2), 0.4, 0.15);
        let iso = Isometry3::from_parts(
            Translation3::new(0.3, -2.0, 1.7),
            UnitQuaternion::from_euler_angles(0.4, -0.9, 1.3),
        );
        let before = distance(&a, &b).distance;
        let after = distance(&Placed::new(&a, iso), &Placed::new(&b, iso)).distance;
        assert!((before - after).abs() < 1e-9, "{before} vs {after}");
    }

    #[test]
    fn is_symmetric() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        for _ in 0..500 {
            let a = box_hull(
                pt(
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                    0.0,
                ),
                0.4,
                0.05,
            );
            let b = box_hull(
                pt(
                    rng.random_range(-1.0..1.0),
                    rng.random_range(-1.0..1.0),
                    1.0,
                ),
                0.4,
                0.05,
            );
            let ab = distance(&a, &b).distance;
            let ba = distance(&b, &a).distance;
            assert!((ab - ba).abs() < 1e-9, "asymmetric: {ab} vs {ba}");
        }
    }

    #[test]
    fn converges_quickly_on_simple_primitives() {
        // A handful of iterations, never the cap, for well-separated convexes.
        let a = box_hull(pt(0.0, 0.0, 0.0), 0.5, 0.0);
        let b = box_hull(pt(3.0, 1.0, 0.5), 0.5, 0.0);
        assert!(distance(&a, &b).iterations < 10);
    }
}
