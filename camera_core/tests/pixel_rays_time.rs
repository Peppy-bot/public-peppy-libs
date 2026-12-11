//! The time the rays of a camera's pixels take to make, on the machine that runs it, one
//! time for each camera, and the time one reading of each pixel takes to deproject through
//! them and through the camera's model: cameras of 640x360 and 1280x720, for each lens.
//! `cargo test --release --test pixel_rays_time -- --ignored --nocapture` prints the
//! median of the runs.

use std::hint::black_box;
use std::time::{Duration, Instant};

use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
use common::{STREAM_FOCAL, STREAM_SIZE, TIMED_LENSES};

mod common;

/// The runs the test times, for each camera.
const RUNS: usize = 9;

/// The sizes of the cameras, in pixels.
const SIZES: [(u32, u32); 2] = [(STREAM_SIZE[0], STREAM_SIZE[1]), (1280, 720)];

/// Each lens, by its name and its coefficients: no lens, and two Brown-Conrady lenses.
const LENSES: [(&str, &[f64]); 4] = [
    ("none", &[]),
    ("inverse_plumb_bob", &TIMED_LENSES[0]),
    ("plumb_bob", &TIMED_LENSES[0]),
    ("plumb_bob", &TIMED_LENSES[1]),
];

/// The reading of each pixel, in meters.
const READING_M: f64 = 1.5;

/// A camera of `width` by `height` pixels whose image spans as many degrees across as
/// the depth stream of this crate's tests, about 82, with `lens`.
fn camera(width: u32, height: u32, (model, coefficients): (&str, &[f64])) -> Pinhole {
    let focal = STREAM_FOCAL / f64::from(STREAM_SIZE[0]) * f64::from(width);
    Pinhole::parse(&Intrinsics {
        width,
        height,
        fx: focal,
        fy: focal,
        cx: (f64::from(width) - 1.0) / 2.0,
        cy: (f64::from(height) - 1.0) / 2.0,
        distortion_model: model,
        distortion: coefficients,
    })
    .expect("a valid model")
}

/// The median time of [`RUNS`] runs of `run`.
fn median(mut run: impl FnMut()) -> Duration {
    let mut times: Vec<Duration> = (0..RUNS)
        .map(|_| {
            let started = Instant::now();
            run();
            started.elapsed()
        })
        .collect();
    times.sort();
    times[times.len() / 2]
}

#[test]
#[ignore = "a measurement: it prints the times on the machine that runs it"]
fn time_the_rays_of_a_camera() {
    for (width, height) in SIZES {
        for lens in LENSES {
            let camera = camera(width, height, lens);
            let mut rays = PixelRays::of(&camera);
            let made = median(|| rays = PixelRays::of(&camera));
            let through_the_rays = median(|| {
                for ray in rays.rays() {
                    black_box(ray.point(READING_M, DepthModel::Z));
                }
            });
            let through_the_model = median(|| {
                for v in 0..height {
                    for u in 0..width {
                        black_box(camera.deproject(
                            f64::from(u),
                            f64::from(v),
                            READING_M,
                            DepthModel::Z,
                        ));
                    }
                }
            });
            println!(
                "{width}x{height}, lens {} {:?}: the rays made in {made:?}; each pixel \
                 deprojected through the rays in {through_the_rays:?}, through the model in \
                 {through_the_model:?}; median of {RUNS}",
                lens.0, lens.1,
            );
        }
    }
}
