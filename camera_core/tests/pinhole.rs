//! Properties of a stream's pinhole model: it parses exactly the intrinsics the geometry
//! check and its lens accept and gives back to the bit the intrinsics it parsed; a
//! rendered camera's model spans the vertical field of view it is given, with square
//! pixels and its axis through the middle of the image; the point a depth reading of a
//! pixel deprojects to projects back to that pixel and reads that reading, under either
//! depth model and each lens; the rays of a camera deproject each pixel to the bit as
//! its model does; a plumb_bob lens undistorts each pixel it reaches to a point on the
//! stretch where it grows, which it distorts back to that pixel; every pixel of a
//! plumb_bob lens of any coefficients has a ray of numbers; a radial lens takes a pixel
//! past its reach to its fold; a lens that grows at every radius undistorts a pixel any
//! number of focal lengths off the axis to a point that distorts back to it; and a
//! plumb_bob lens undistorts the points of the table brain_core's suite reads to the
//! points it names.

use std::f64::consts::PI;

use camera_core::geometry::pinhole_is_valid;
use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PinholeError, PixelRays};
use common::{FOLDING_LENS, LENSES, STREAM_CENTER, STREAM_FOCAL, STREAM_SIZE, TIMED_LENSES};
use hegel::TestCase;
use hegel::generators::{self as gs, Generator, PrintableGenerator};

mod common;

/// The difference allowed between two routes through a model, as a fraction of the scale
/// of what they compute: a reading, a point's distance, a field of view, or for a pixel
/// the focal length, which scales the image plane at unit depth to pixels. It covers the
/// rounding of the Newton steps of the lens solver and of a few divisions, square roots
/// and tangents.
const TOLERANCE: f64 = 1e-12;

/// How far apart two routes may place the fold of a lens, as a fraction of its radius.
/// The radial part is flat at its fold: within about the square root of the rounding of
/// its value (1e-16) of the fold, a halved Newton step reads as nearer by that rounding
/// alone. A pixel within 1e-9 of the reach lands up to 6.6e-9 inside the fold, measured
/// over the lenses of the box.
const FOLD_TOLERANCE: f64 = 1e-7;

/// The longest side of a drawn image, in pixels.
const MAX_SIDE: u32 = 32;

/// The narrowest and the widest half field the cameras of this crate's own tests span from
/// the principal point to the far edge of the image, as tangents: down and across its
/// depth stream.
const HALF_FIELDS: [f64; 2] = [
    (STREAM_CENTER[1] + 0.5) / STREAM_FOCAL,
    (STREAM_CENTER[0] + 0.5) / STREAM_FOCAL,
];

/// The radius in the image plane at unit depth out to which the plumb_bob property draws
/// ideal points: past the 1.45 of its shrunk counterexample, whose pixel lies 1.5 focal
/// lengths off the axis.
const WIDEST_IDEAL_RADIUS: f64 = 1.5;

/// The samples of the radial slope [`grows_out_to`] takes across the squares of the radii
/// out to [`WIDEST_IDEAL_RADIUS`].
const SLOPE_SAMPLES: usize = 4096;

/// The most steps [`marched_fold_radius`] takes toward a fold.
const MARCH_STEPS: usize = 1_000_000;

/// The decades of the radius, at unit depth, out to which the far-pixel property draws
/// distorted points: 1e150, below where the square of an undistorted radius overflows.
const FARTHEST_DECADE: f64 = 150.0;

/// Points plumb_bob lenses undistort, which brain_core's suite reads too: on each line
/// k1, k2, p1, p2, k3, a distorted point and the undistorted one, tab-separated.
const UNDISTORTIONS: &str = include_str!("fixtures/plumb_bob_undistortions.tsv");

/// The distortion models camera_geometry:v1 names.
const DISTORTION_MODELS: [&str; 3] = ["none", "plumb_bob", "inverse_plumb_bob"];

/// What one z16 step reads, in meters: a D4xx depth stream's unit.
const DEPTH_UNIT_M: f64 = 0.001;

/// A fisheye distortion model camera_geometry:v1 does not name.
const FISHEYE_MODEL: &str = "kannala_brandt";

/// How often a drawn field of an answer takes a value its check refuses: one field in
/// six, so a drawn answer most often refuses one field or none.
const REFUSED_SHARE: f64 = 1.0 / 6.0;

/// Image sides from one pixel to [`MAX_SIDE`].
fn sides() -> impl PrintableGenerator<u32> {
    gs::integers::<u32>().min_value(1).max_value(MAX_SIDE)
}

/// Coordinates along an image side `side` pixels long, anywhere on its pixels.
fn along(side: u32) -> impl PrintableGenerator<f64> {
    gs::floats::<f64>()
        .min_value(-0.5)
        .max_value(f64::from(side) - 0.5)
}

/// Distortion model names: the ones the contract names, and [`FISHEYE_MODEL`].
fn distortion_model_names() -> impl PrintableGenerator<&'static str> {
    gs::sampled_from(
        DISTORTION_MODELS
            .into_iter()
            .chain([FISHEYE_MODEL])
            .collect::<Vec<_>>(),
    )
}

/// Whether a drawn field takes a value its check refuses.
fn refused() -> impl PrintableGenerator<bool> {
    gs::weighted_booleans(REFUSED_SHARE)
}

/// Focal lengths a consumer can divide by: positive numbers.
fn focal_lengths() -> impl PrintableGenerator<f64> {
    gs::floats::<f64>()
        .min_value_exclusive(0.0)
        .allow_infinity(false)
}

/// Numbers: principal point coordinates, on the image or off it, and lens coefficients.
fn numbers() -> impl PrintableGenerator<f64> {
    gs::floats::<f64>().allow_nan(false).allow_infinity(false)
}

/// The values that are not numbers.
fn not_numbers() -> impl PrintableGenerator<f64> {
    gs::sampled_from(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY][..])
}

/// Image sides as an answer carries them: any above 0, or 0.
#[hegel::composite]
fn any_sides(tc: &TestCase) -> u32 {
    if tc.draw(refused()) {
        return 0;
    }
    tc.draw(gs::integers::<u32>().min_value(1))
}

/// Focal lengths as an answer carries them: positive numbers, or 0, a negative value or
/// one that is not a number.
#[hegel::composite]
fn any_focal_lengths(tc: &TestCase) -> f64 {
    if tc.draw(refused()) {
        return tc.draw(gs::floats::<f64>().filter(|f| !(f.is_finite() && *f > 0.0)));
    }
    tc.draw(focal_lengths())
}

/// Principal point coordinates as an answer carries them: numbers, or values that are not.
#[hegel::composite]
fn any_coordinates(tc: &TestCase) -> f64 {
    if tc.draw(refused()) {
        return tc.draw(not_numbers());
    }
    tc.draw(numbers())
}

/// A lens as an answer carries it: a model name with the count of coefficients the model
/// takes, each a number, or with up to six coefficients of any value.
#[hegel::composite]
fn any_lenses(tc: &TestCase) -> (&'static str, Vec<f64>) {
    let model = tc.draw(distortion_model_names());
    if tc.draw(refused()) {
        return (model, tc.draw(gs::vecs(gs::floats::<f64>()).max_size(6)));
    }
    let count = match model {
        "none" => 0,
        FISHEYE_MODEL => 4,
        _ => 5,
    };
    let coefficients = gs::vecs(numbers()).min_size(count).max_size(count);
    (model, tc.draw(coefficients))
}

/// Whether a lens is one the contract describes: "none" with no coefficients, or a
/// Brown-Conrady model with five numbers.
fn lens_is_described(model: &str, coefficients: &[f64]) -> bool {
    match model {
        "none" => coefficients.is_empty(),
        "plumb_bob" | "inverse_plumb_bob" => {
            coefficients.len() == 5 && coefficients.iter().all(|c| c.is_finite())
        }
        _ => false,
    }
}

/// The bits of each of `numbers`, so a NaN compares with itself.
fn bits_of(numbers: &[f64]) -> Vec<u64> {
    numbers.iter().map(|c| c.to_bits()).collect()
}

/// `intrinsics` with each number as its bits, to compare to the bit.
fn bits(intrinsics: &Intrinsics) -> (u32, u32, Vec<u64>, String, Vec<u64>) {
    (
        intrinsics.width,
        intrinsics.height,
        bits_of(&[intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy]),
        intrinsics.distortion_model.to_owned(),
        bits_of(intrinsics.distortion),
    )
}

/// A camera of the crate's own kind: an image of up to [`MAX_SIDE`] pixels a side, its
/// principal point in the image, its focal lengths spanning [`HALF_FIELDS`] from the
/// principal point to the far edge, and one of [`LENSES`] from none to full
/// strength under a model the contract names.
#[hegel::composite]
fn cameras(tc: &TestCase) -> Pinhole {
    let (width, height) = (tc.draw(sides()), tc.draw(sides()));
    let (cx, cy) = (tc.draw(along(width)), tc.draw(along(height)));
    let [narrowest, widest] = HALF_FIELDS;
    let half_fields = || gs::floats::<f64>().min_value(narrowest).max_value(widest);
    let far_edge = |side: u32, center: f64| (center + 0.5).max(f64::from(side) - 0.5 - center);
    let fx = far_edge(width, cx) / tc.draw(half_fields());
    let fy = far_edge(height, cy) / tc.draw(half_fields());
    let distortion_model = tc.draw(gs::sampled_from(&DISTORTION_MODELS[..]));
    let lens = tc.draw(lenses());
    let distortion: &[f64] = if distortion_model == "none" {
        &[]
    } else {
        &lens
    };
    Pinhole::parse(&Intrinsics {
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        distortion_model,
        distortion,
    })
    .expect("a camera of the crate's own kind")
}

/// One of [`LENSES`] from none to full strength.
#[hegel::composite]
fn lenses(tc: &TestCase) -> [f64; 5] {
    let strength = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0));
    tc.draw(gs::sampled_from(&LENSES[..])).map(|c| c * strength)
}

/// The largest magnitude of each coefficient among [`LENSES`] and [`FOLDING_LENS`]: the
/// box the lens properties draw their lenses from.
fn largest_coefficients() -> [f64; 5] {
    std::array::from_fn(|i| {
        LENSES
            .iter()
            .chain([&FOLDING_LENS])
            .map(|lens| lens[i].abs())
            .fold(0.0, f64::max)
    })
}

/// Lenses whose each coefficient lies within the box of [`largest_coefficients`], either
/// sign.
#[hegel::composite]
fn lenses_within_the_crates_own(tc: &TestCase) -> [f64; 5] {
    largest_coefficients()
        .map(|bound| tc.draw(gs::floats::<f64>().min_value(-bound).max_value(bound)))
}

/// The stream of this crate's own tests under the plumb_bob lens `lens`.
fn plumb_bob_stream(lens: &[f64; 5]) -> Pinhole {
    Pinhole::parse(&Intrinsics {
        width: STREAM_SIZE[0],
        height: STREAM_SIZE[1],
        fx: STREAM_FOCAL,
        fy: STREAM_FOCAL,
        cx: STREAM_CENTER[0],
        cy: STREAM_CENTER[1],
        distortion_model: "plumb_bob",
        distortion: lens,
    })
    .expect("a plumb_bob stream")
}

/// The point the Brown-Conrady polynomial `k`, k1, k2, p1, p2, k3, takes the ideal point
/// (x, y) to, as OpenCV writes it.
fn distort(k: &[f64; 5], (x, y): (f64, f64)) -> (f64, f64) {
    let [k1, k2, p1, p2, k3] = *k;
    let r2 = x * x + y * y;
    let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
    (
        x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
        y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
    )
}

/// The slope s(t) = 1 + 3 k1 t + 5 k2 t^2 + 7 k3 t^3 of the radial part
/// r (1 + k1 r^2 + k2 r^4 + k3 r^6) of `k` at the radius whose square is `t`.
fn radial_slope(k: &[f64; 5], t: f64) -> f64 {
    let [k1, k2, _, _, k3] = *k;
    1.0 + t * (3.0 * k1 + t * (5.0 * k2 + t * (7.0 * k3)))
}

/// The spacing h of the samples of the radial slope the lens oracles take: [`SLOPE_SAMPLES`]
/// steps across the squares of the radii out to [`WIDEST_IDEAL_RADIUS`].
fn sample_spacing() -> f64 {
    WIDEST_IDEAL_RADIUS * WIDEST_IDEAL_RADIUS / SLOPE_SAMPLES as f64
}

/// L, a bound on |s'(t)| = |3 k1 + 10 k2 t + 21 k3 t^2| over [0, T] for every lens of
/// the box, T the widest radius squared: 3 K1 + 10 K2 T + 21 K3 T^2 at the largest
/// coefficients K of the box, 17.1 for [`LENSES`] and [`FOLDING_LENS`].
fn slope_change_bound() -> f64 {
    let [k1, k2, _, _, k3] = largest_coefficients();
    let widest = WIDEST_IDEAL_RADIUS * WIDEST_IDEAL_RADIUS;
    3.0 * k1 + 10.0 * k2 * widest + 21.0 * k3 * widest * widest
}

/// L h / 2, how far the radial slope of a lens of the box can fall from a sample to any
/// square of a radius within half a spacing of it.
fn slope_margin() -> f64 {
    slope_change_bound() * sample_spacing() / 2.0
}

/// Whether the radial slope of `k`, a lens of the box, is above [`slope_margin`] at each
/// sample from 0 through sample `last`, so above 0 at every square of a radius between.
fn grows_through_sample(k: &[f64; 5], last: usize) -> bool {
    let spacing = sample_spacing();
    (0..=last).all(|i| radial_slope(k, i as f64 * spacing) > slope_margin())
}

/// Whether the radial part of `k`, a lens of the box, grows at every radius out to
/// `radius`, at most [`WIDEST_IDEAL_RADIUS`]: its slope samples pass
/// [`grows_through_sample`] out to the first at or past `radius` squared.
fn grows_out_to(k: &[f64; 5], radius: f64) -> bool {
    grows_through_sample(k, (radius * radius / sample_spacing()).ceil() as usize)
}

/// The radius at which the radial part of `k`, a lens of the box, first stops growing,
/// within [`WIDEST_IDEAL_RADIUS`]. From t = 0 each step adds s(t) / L to t, with L the
/// [`slope_change_bound`], so no root of s lies within a step: the steps close
/// on the first root from below and stop at a step that leaves t where it was. None when t passes
/// the widest radius squared, or after [`MARCH_STEPS`] steps, which a double root of s, where
/// the steps shrink as the square of the gap, can reach.
fn marched_fold_radius(k: &[f64; 5]) -> Option<f64> {
    let widest = WIDEST_IDEAL_RADIUS * WIDEST_IDEAL_RADIUS;
    let bound = slope_change_bound();
    let mut t = 0.0;
    for _ in 0..MARCH_STEPS {
        let next = t + radial_slope(k, t) / bound;
        if next > widest {
            return None;
        }
        if next == t {
            return Some(t.sqrt());
        }
        t = next;
    }
    None
}

/// The pixel of the stream of this crate's own tests that shows the point (x, y) at unit
/// depth.
fn stream_pixel_of((x, y): (f64, f64)) -> (f64, f64) {
    (
        STREAM_FOCAL * x + STREAM_CENTER[0],
        STREAM_FOCAL * y + STREAM_CENTER[1],
    )
}

/// A point of an image of `width` by `height` pixels, anywhere on its pixels.
#[hegel::composite]
fn pixels(tc: &TestCase, width: u32, height: u32) -> (f64, f64) {
    (tc.draw(along(width)), tc.draw(along(height)))
}

/// The readings a z16 frame carries for a pixel it measures, in meters.
fn readings() -> impl PrintableGenerator<f64> {
    gs::integers::<u16>()
        .min_value(1)
        .map(|sample| f64::from(sample) * DEPTH_UNIT_M)
}

fn depth_models() -> impl PrintableGenerator<DepthModel> {
    gs::sampled_from(&[DepthModel::Z, DepthModel::Range][..])
}

fn length(point: [f64; 3]) -> f64 {
    point.iter().map(|c| c * c).sum::<f64>().sqrt()
}

/// Whether `a` lies within [`TOLERANCE`] of `b`, as a fraction of `scale`.
fn relatively_close(a: f64, b: f64, scale: f64) -> bool {
    (a - b).abs() <= TOLERANCE * scale.abs()
}

#[hegel::test]
fn parse_refuses_exactly_what_the_geometry_check_or_the_lens_refuses(tc: TestCase) {
    let (width, height) = (tc.draw(any_sides()), tc.draw(any_sides()));
    let (fx, fy) = (tc.draw(any_focal_lengths()), tc.draw(any_focal_lengths()));
    let (cx, cy) = (tc.draw(any_coordinates()), tc.draw(any_coordinates()));
    let (distortion_model, distortion) = tc.draw(any_lenses());
    let parsed = Pinhole::parse(&Intrinsics {
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        distortion_model,
        distortion: &distortion,
    });
    let geometry = pinhole_is_valid(width, height, fx, fy, cx, cy);
    let lens = lens_is_described(distortion_model, &distortion);
    match parsed {
        Ok(_) => assert!(geometry && lens, "parsed {distortion_model} {distortion:?}"),
        Err(PinholeError::Unusable { .. }) => assert!(!geometry, "refused a usable geometry"),
        Err(PinholeError::Lens {
            model,
            coefficients,
        }) => {
            assert!(
                geometry && !lens,
                "refused the lens {model} {coefficients:?}"
            );
            assert_eq!(
                (model.as_str(), bits_of(&coefficients)),
                (distortion_model, bits_of(&distortion))
            );
        }
        Err(error @ PinholeError::FieldOfView { .. }) => panic!("parse refused with {error}"),
    }
}

#[hegel::test]
fn a_parsed_model_gives_back_the_intrinsics_it_was_parsed_from(tc: TestCase) {
    let (width, height) = (tc.draw(sides()), tc.draw(sides()));
    let (fx, fy) = (tc.draw(focal_lengths()), tc.draw(focal_lengths()));
    let (cx, cy) = (tc.draw(numbers()), tc.draw(numbers()));
    let distortion_model = tc.draw(gs::sampled_from(&DISTORTION_MODELS[..]));
    let coefficients: [f64; 5] = tc.draw(gs::arrays(numbers()));
    let distortion: &[f64] = if distortion_model == "none" {
        &[]
    } else {
        &coefficients
    };
    let given = Intrinsics {
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        distortion_model,
        distortion,
    };
    let model = Pinhole::parse(&given).expect("valid intrinsics");
    assert_eq!(bits(&model.intrinsics()), bits(&given));
    assert_eq!(Pinhole::parse(&model.intrinsics()).ok(), Some(model));
}

#[hegel::test]
#[hegel::explicit_test_case(fovy = -4.0_f64, width = 1_u32, height = 1_u32)]
fn a_rendered_camera_spans_the_vertical_field_it_is_given(tc: TestCase) {
    let fovy: f64 = tc.draw(gs::floats());
    let width: u32 = tc.draw(gs::integers().max_value(MAX_SIDE));
    let height: u32 = tc.draw(gs::integers().max_value(MAX_SIDE));
    let middle = |side: u32| (f64::from(side) - 1.0) / 2.0;
    // The focal length at which an image `height` pixels tall spans `fovy`.
    let focal = f64::from(height) / 2.0 / (fovy / 2.0).tan();
    let spannable = fovy > 0.0 && fovy < PI;
    let usable = pinhole_is_valid(width, height, focal, focal, middle(width), middle(height));
    let model = match Pinhole::from_vertical_fov(fovy, width, height) {
        Ok(model) => model,
        Err(PinholeError::FieldOfView { fovy: refused }) => {
            assert!(!spannable, "refused the field of view {fovy}");
            assert_eq!(refused.to_bits(), fovy.to_bits());
            return;
        }
        Err(error) => {
            assert!(spannable && !usable, "{error}");
            return;
        }
    };
    assert!(spannable && usable, "accepted {fovy} over {width}x{height}");
    let intrinsics = model.intrinsics();
    assert_eq!(intrinsics.fx, intrinsics.fy, "square pixels");
    assert_eq!(
        (intrinsics.cx, intrinsics.cy),
        (middle(width), middle(height))
    );
    // The top and bottom edges lie half a pixel beyond the first and last rows.
    let (_, top) = model.ray(intrinsics.cx, -0.5);
    let (_, bottom) = model.ray(intrinsics.cx, f64::from(height) - 0.5);
    let spanned = bottom.atan() - top.atan();
    assert!(
        relatively_close(spanned, fovy, fovy),
        "spans {spanned}, given {fovy}"
    );
}

#[hegel::test]
fn a_deprojected_reading_projects_back_to_its_pixel_and_reads_the_same(tc: TestCase) {
    let camera = tc.draw(cameras());
    let (u, v) = tc.draw(pixels(camera.width(), camera.height()));
    let reading = tc.draw(readings());
    let model = tc.draw(depth_models());
    let point = camera.deproject(u, v, reading, model);
    assert!(
        relatively_close(model.reading(point), reading, reading),
        "{point:?} reads {}",
        model.reading(point)
    );
    let (pu, pv) = camera
        .project(point)
        .unwrap_or_else(|| panic!("{point:?} of ({u}, {v}) shows in no pixel"));
    let Intrinsics { fx, fy, .. } = camera.intrinsics();
    assert!(
        relatively_close(pu, u, fx) && relatively_close(pv, v, fy),
        "({u}, {v}) projects back to ({pu}, {pv})"
    );
    let back = camera.deproject(pu, pv, model.reading(point), model);
    assert!(
        (0..3).all(|i| relatively_close(back[i], point[i], length(point))),
        "{point:?} deprojects back to {back:?}"
    );
}

#[hegel::test]
fn the_rays_of_a_camera_deproject_each_pixel_as_its_model_does(tc: TestCase) {
    let camera = tc.draw(cameras());
    let reading = tc.draw(readings());
    let model = tc.draw(depth_models());
    let (width, height) = (camera.width(), camera.height());
    let rays = PixelRays::of(&camera);
    assert_eq!((rays.width(), rays.height()), (width, height));
    assert_eq!(rays.rays().len(), width as usize * height as usize);
    let row_by_row = (0..height).flat_map(|v| (0..width).map(move |u| (u, v)));
    for ((u, v), &kept) in row_by_row.zip(rays.rays()) {
        let ray = rays.ray(u, v).expect("a pixel of the image");
        assert_eq!(ray, kept, "({u}, {v})");
        let by_model = camera.deproject(f64::from(u), f64::from(v), reading, model);
        assert_eq!(
            ray.point(reading, model).map(f64::to_bits),
            by_model.map(f64::to_bits),
            "({u}, {v})"
        );
    }
    let beyond: u32 = tc.draw(gs::integers::<u32>().min_value(width));
    let below: u32 = tc.draw(gs::integers::<u32>().min_value(height));
    let anywhere: u32 = tc.draw(gs::integers());
    assert_eq!(rays.ray(beyond, anywhere), None);
    assert_eq!(rays.ray(anywhere, below), None);
}

#[hegel::test]
#[hegel::explicit_test_case(
    lens = [0.1, -0.25, 0.001, -0.0005, 0.1],
    radius = 1.451_177_552_750_571_3_f64,
    angle = 0.0_f64
)]
#[hegel::explicit_test_case(
    lens = [0.1875, 0.0, 0.0, 0.000_488_281_25, -0.066_406_25],
    radius = 1.25_f64,
    angle = 0.0_f64
)]
#[hegel::explicit_test_case(
    lens = [0.0, -0.125, 0.0, 0.0, 2.303_398_701_767_994e-309],
    radius = 1.0_f64,
    angle = 0.0_f64
)]
fn a_plumb_bob_lens_undistorts_each_pixel_it_reaches_to_a_point_it_distorts_back(tc: TestCase) {
    let lens = tc.draw(lenses_within_the_crates_own());
    let radius: f64 = tc.draw(gs::floats().min_value(0.0).max_value(WIDEST_IDEAL_RADIUS));
    let angle: f64 = tc.draw(gs::floats().min_value(-PI).max_value(PI));
    tc.assume(grows_out_to(&lens, radius));
    let (sin, cos) = angle.sin_cos();
    let (u, v) = stream_pixel_of(distort(&lens, (radius * cos, radius * sin)));
    let undistorted = plumb_bob_stream(&lens).ray(u, v);
    let fold = marched_fold_radius(&lens).unwrap_or(f64::INFINITY);
    assert!(
        undistorted.0.hypot(undistorted.1) < fold,
        "({u}, {v}) undistorts to {undistorted:?}, past the fold at {fold}"
    );
    let (bu, bv) = stream_pixel_of(distort(&lens, undistorted));
    assert!(
        relatively_close(bu, u, STREAM_FOCAL) && relatively_close(bv, v, STREAM_FOCAL),
        "({u}, {v}) undistorts to {undistorted:?}, which distorts to ({bu}, {bv})"
    );
}

#[hegel::test]
#[hegel::explicit_test_case(
    drawn = [-0.28, 0.02, 0.0, 0.0, 1e-20],
    excess = 0.5_f64,
    angle = 0.0_f64
)]
#[hegel::explicit_test_case(
    drawn = [-0.25, 0.0, 0.0, 0.0, 0.007_812_5],
    excess = 1.0_f64,
    angle = 0.0_f64
)]
#[hegel::explicit_test_case(
    drawn = [0.0, -0.25, 0.0, 0.0, 1.503_614_835_667_68e-309],
    excess = 1.0_f64,
    angle = 0.0_f64
)]
fn a_radial_lens_takes_a_pixel_past_its_reach_to_its_fold(tc: TestCase) {
    let drawn = tc.draw(lenses_within_the_crates_own());
    let lens = [drawn[0], drawn[1], 0.0, 0.0, drawn[4]];
    let fold = marched_fold_radius(&lens);
    tc.assume(fold.is_some());
    let fold = fold.expect("a lens that folds");
    let reach = distort(&lens, (fold, 0.0)).0;
    // A pixel within the rounding of the reach undistorts to where the radial part
    // reaches it, which lies the square root of that rounding inside the fold.
    let excess: f64 = tc.draw(gs::floats().min_value(TOLERANCE).max_value(1.0));
    let angle: f64 = tc.draw(gs::floats().min_value(-PI).max_value(PI));
    let (sin, cos) = angle.sin_cos();
    let distance = reach * (1.0 + excess);
    let (u, v) = stream_pixel_of((distance * cos, distance * sin));
    let (x, y) = plumb_bob_stream(&lens).ray(u, v);
    assert!(
        (x.hypot(y) - fold).abs() <= FOLD_TOLERANCE * fold,
        "({u}, {v}), past the reach {reach}, undistorts to ({x}, {y}), off the fold at {fold}"
    );
}

#[hegel::test]
#[hegel::explicit_test_case(
    shape = [0.1, -0.25, 0.001, -0.0005, 0.1],
    strength = 1.0_f64,
    decade = 10.0_f64,
    angle = 0.0_f64
)]
fn a_lens_that_grows_at_every_radius_undistorts_a_far_pixel_to_a_point_that_distorts_back(
    tc: TestCase,
) {
    // Both timed lenses grow at every radius: their slopes stay above 0.7 and 0.4.
    let shape: [f64; 5] = tc.draw(gs::sampled_from(&TIMED_LENSES[..]));
    let strength: f64 = tc.draw(gs::floats().min_value(0.0).max_value(1.0));
    let decade: f64 = tc.draw(gs::floats().min_value(0.0).max_value(FARTHEST_DECADE));
    let angle: f64 = tc.draw(gs::floats().min_value(-PI).max_value(PI));
    let lens = shape.map(|c| c * strength);
    let distance = 10f64.powf(decade);
    let (sin, cos) = angle.sin_cos();
    let (u, v) = stream_pixel_of((distance * cos, distance * sin));
    let undistorted = plumb_bob_stream(&lens).ray(u, v);
    let (bu, bv) = stream_pixel_of(distort(&lens, undistorted));
    let scale = STREAM_FOCAL * distance;
    assert!(
        relatively_close(bu, u, scale) && relatively_close(bv, v, scale),
        "({u}, {v}) undistorts to {undistorted:?}, which distorts to ({bu}, {bv})"
    );
}

#[hegel::test]
#[hegel::explicit_test_case(
    lens = [0.0, 3.595_386_269_724_632e307, 0.0, 0.0, -3.595_386_269_724_632_5e307],
    u = 140.0_f64,
    v = 137.0_f64
)]
fn every_pixel_of_a_plumb_bob_lens_has_a_ray_of_numbers(tc: TestCase) {
    let lens: [f64; 5] = tc.draw(gs::arrays(numbers()));
    let u: f64 = tc.draw(numbers());
    let v: f64 = tc.draw(numbers());
    let (x, y) = plumb_bob_stream(&lens).ray(u, v);
    assert!(
        x.is_finite() && y.is_finite(),
        "({u}, {v}) has the ray ({x}, {y})"
    );
}

#[test]
fn a_plumb_bob_lens_undistorts_the_points_of_the_shared_table_to_the_points_it_names() {
    let lines: Vec<&str> = UNDISTORTIONS
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect();
    assert!(!lines.is_empty(), "the table holds no points");
    for line in lines {
        let numbers: Vec<f64> = line
            .split('\t')
            .map(|field| field.parse().expect("a number"))
            .collect();
        let [k1, k2, p1, p2, k3, xd, yd, x, y] = numbers[..] else {
            panic!("the line {line:?} holds {} numbers, not 9", numbers.len());
        };
        // A unit focal length and the principal point at the origin make a pixel its point.
        let unit = Pinhole::parse(&Intrinsics {
            width: 1,
            height: 1,
            fx: 1.0,
            fy: 1.0,
            cx: 0.0,
            cy: 0.0,
            distortion_model: "plumb_bob",
            distortion: &[k1, k2, p1, p2, k3],
        })
        .expect("a plumb_bob camera");
        let (rx, ry) = unit.ray(xd, yd);
        assert!(
            relatively_close(rx, x, 1.0) && relatively_close(ry, y, 1.0),
            "({xd}, {yd}) undistorts to ({rx}, {ry}), where the table names ({x}, {y})"
        );
    }
}
