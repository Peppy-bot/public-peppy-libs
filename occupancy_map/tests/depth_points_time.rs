//! The time `depth_points` takes, on the machine that runs it, to change one depth frame
//! into points, through the rays of the camera's pixels, which the caller makes one time
//! (`camera_core/tests/pixel_rays_time.rs` times them): frames of 640x360 and 1280x720,
//! for each lens and each depth model. Each frame sees a slope from 1 m to 3 m away, with
//! no reading at one pixel in seven.
//! `cargo test --release --test depth_points_time -- --ignored --nocapture` prints the
//! median of the runs.

use std::time::{Duration, Instant};

use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole, PixelRays};
use occupancy_map::depth_points;

/// The frames the test times, for each camera.
const RUNS: usize = 9;

/// Meters per count of the depth frame.
const DEPTH_UNIT: f32 = 0.001;

/// The sizes of the frames, in pixels.
const SIZES: [(u32, u32); 2] = [(640, 360), (1280, 720)];

/// Each lens, by its name and its coefficients: no lens, and two Brown-Conrady lenses
/// of the item that asked for this measurement.
const LENSES: [(&str, &[f64]); 4] = [
    ("none", &[]),
    ("inverse_plumb_bob", &[0.1, -0.25, 0.001, -0.0005, 0.1]),
    ("plumb_bob", &[0.1, -0.25, 0.001, -0.0005, 0.1]),
    ("plumb_bob", &[-0.28, 0.07, 0.0002, 0.00002, 0.0]),
];

/// A camera of `width` by `height` pixels whose image spans about 87 degrees across,
/// with `lens`.
fn camera(width: u32, height: u32, (model, coefficients): (&str, &[f64])) -> Pinhole {
    let focal = 0.576_6 * f64::from(width);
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

/// A z16 frame of `width` by `height` pixels: a slope from 1 m at the top row to 3 m at
/// the bottom one, with no reading at each seventh pixel.
fn frame(width: u32, height: u32) -> Vec<u8> {
    (0..height)
        .flat_map(|v| (0..width).map(move |u| (u, v)))
        .flat_map(|(u, v)| {
            let sample = if (u + v * width).is_multiple_of(7) {
                0
            } else {
                (1000.0 + 2000.0 * f64::from(v) / f64::from(height)) as u16
            };
            sample.to_le_bytes()
        })
        .collect()
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

#[test]
#[ignore = "a measurement: it prints the times on the machine that runs it"]
fn time_the_points_of_one_frame() {
    for (width, height) in SIZES {
        let frame = frame(width, height);
        for lens in LENSES {
            let rays = PixelRays::of(&camera(width, height, lens));
            for model in [DepthModel::Z, DepthModel::Range] {
                let mut points = Vec::new();
                let times = (0..RUNS)
                    .map(|_| {
                        let started = Instant::now();
                        points = depth_points(&frame, &rays, DEPTH_UNIT, model)
                            .expect("a frame of the camera's size");
                        started.elapsed()
                    })
                    .collect();
                println!(
                    "{width}x{height}, lens {} {:?}, depth model {model:?}: {} points in \
                     {:?}, median of {RUNS}",
                    lens.0,
                    lens.1,
                    points.len(),
                    median(times),
                );
            }
        }
    }
}
