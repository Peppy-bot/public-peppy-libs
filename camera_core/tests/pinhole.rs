//! Properties of a stream's pinhole model: it parses exactly the intrinsics the geometry
//! check and its lens accept and gives back to the bit the intrinsics it parsed; a
//! rendered camera's model spans the vertical field of view it is given, with square
//! pixels and its axis through the middle of the image; the point a depth reading of a
//! pixel deprojects to projects back to that pixel and reads that reading, under either
//! depth model and each lens; and the rays of a camera deproject each pixel to the bit as
//! its model does.

use std::f64::consts::PI;

use camera_core::geometry::pinhole_is_valid;
use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PinholeError, PixelRays};
use hegel::TestCase;
use hegel::generators::{self as gs, Generator, PrintableGenerator};

/// The difference allowed between two routes through a model, as a fraction of the scale
/// of what they compute: a reading, a point's distance, a field of view, or for a pixel
/// the focal length, which scales the image plane at unit depth to pixels. It covers the
/// rounding of up to 100 iterations of the lens polynomial and of a few divisions, square
/// roots and tangents.
const TOLERANCE: f64 = 1e-12;

/// The longest side of a drawn image, in pixels.
const MAX_SIDE: u32 = 32;

/// The narrowest and the widest half field the cameras of this crate's own tests span from
/// the principal point to the far edge of the image, as tangents: down and across the 640
/// by 360 depth stream at fx and fy 369.0547 with its principal point at (319.5, 179.5).
const HALF_FIELDS: [f64; 2] = [180.0 / 369.0547, 320.0 / 369.0547];

/// The lenses of this crate's own tests at full strength, as k1, k2, p1, p2, k3: a D4xx
/// color stream's calibration, and the two Brown-Conrady lenses the rays are timed with.
const LENSES: [[f64; 5]; 3] = [
    [-0.055, 0.066, -0.0007, 0.0005, -0.021],
    [0.1, -0.25, 0.001, -0.0005, 0.1],
    [-0.28, 0.07, 0.0002, 0.00002, 0.0],
];

/// The distortion models camera_geometry:v1 names.
const DISTORTION_MODELS: [&str; 3] = ["none", "plumb_bob", "inverse_plumb_bob"];

/// What one z16 step reads, in meters: a D4xx depth stream's unit.
const DEPTH_UNIT_M: f64 = 0.001;

/// A fisheye distortion model camera_geometry:v1 does not name.
const FISHEYE_MODEL: &str = "kannala_brandt";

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

/// How often a drawn field of an answer takes a value its check refuses: one field in
/// six, so a drawn answer most often refuses one field or none.
const REFUSED_SHARE: f64 = 1.0 / 6.0;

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
    let strength = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0));
    let lens = tc.draw(gs::sampled_from(&LENSES[..])).map(|c| c * strength);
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
