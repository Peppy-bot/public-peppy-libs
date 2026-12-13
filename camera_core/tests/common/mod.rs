//! What the integration suites share: the depth stream of this crate's own tests and the
//! lenses they draw from, each as k1, k2, p1, p2, k3.

#![allow(dead_code)]

/// The size of the depth stream of this crate's own tests, in pixels.
pub const STREAM_SIZE: [u32; 2] = [640, 360];

/// The focal length of that stream, in pixels, across and down.
pub const STREAM_FOCAL: f64 = 369.0547;

/// The principal point of that stream.
pub const STREAM_CENTER: [f64; 2] = [319.5, 179.5];

/// A D4xx color stream's calibration.
pub const D4XX_COLOR_LENS: [f64; 5] = [-0.055, 0.066, -0.0007, 0.0005, -0.021];

/// The two Brown-Conrady lenses the rays are timed with.
pub const TIMED_LENSES: [[f64; 5]; 2] = [
    [0.1, -0.25, 0.001, -0.0005, 0.1],
    [-0.28, 0.07, 0.0002, 0.00002, 0.0],
];

/// The lenses of this crate's own tests at full strength.
pub const LENSES: [[f64; 5]; 3] = [D4XX_COLOR_LENS, TIMED_LENSES[0], TIMED_LENSES[1]];

/// The lens of this crate's tests whose image reaches past where it folds: k1 = -0.2,
/// which turns back at a radius of 1 / sqrt(0.6).
pub const FOLDING_LENS: [f64; 5] = [-0.2, 0.0, 0.0, 0.0, 0.0];
