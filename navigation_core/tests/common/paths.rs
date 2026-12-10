//! The paths the suites of a path's geometry, the kept path and the path's
//! progress run on, and the Hegel generators of their drawn poses and paths.

use std::f64::consts::PI;

use control_core::planar_pose::PlanarPose;
use hegel::TestCase;
use hegel::generators as gs;

use super::poses::planar;

/// The farthest a drawn pose lies from the origin along an axis, in meters.
pub const REACH: f64 = 10.0;

/// The step of the lattice that [`lattice_poses`] draws from, in meters: a
/// power of two, so the lattice's coordinates and the distances along its
/// axes are exact, and drawn poses often lie at equal distances.
pub const LATTICE_STEP: f64 = 0.25;

/// The poses along x at `xs`, each heading 0.
pub fn along_x(xs: &[f64]) -> Vec<PlanarPose> {
    xs.iter().map(|&x| planar(x, 0.0, 0.0)).collect()
}

/// A path from the origin along +x of `count` poses `spacing` apart.
pub fn line(count: usize, spacing: f64) -> Vec<PlanarPose> {
    (0..count)
        .map(|i| planar(i as f64 * spacing, 0.0, 0.0))
        .collect()
}

/// A path out along +x from the origin to `length` and back the same way to
/// the origin, its poses `spacing` apart, the pose where it turns held once:
/// each pose but that one has a twin on the other way at its position.
pub fn there_and_back(length: f64, spacing: f64) -> Vec<PlanarPose> {
    let out = (length / spacing).round() as usize;
    let there = line(out + 1, spacing);
    let back = there.iter().rev().skip(1).copied();
    there.iter().copied().chain(back).collect()
}

/// A pose within [`REACH`] of the origin along each axis.
#[hegel::composite]
pub fn poses(tc: &TestCase) -> PlanarPose {
    let [x, y]: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-REACH).max_value(REACH)));
    planar(x, y, tc.draw(gs::floats().min_value(-PI).max_value(PI)))
}

/// A pose at a point of the lattice of [`LATTICE_STEP`] within `cells` steps
/// of the origin along each axis, heading 0.
#[hegel::composite]
pub fn lattice_poses(tc: &TestCase, cells: i32) -> PlanarPose {
    let [x, y]: [i32; 2] = tc.draw(gs::arrays(
        gs::integers::<i32>().min_value(-cells).max_value(cells),
    ));
    planar(
        f64::from(x) * LATTICE_STEP,
        f64::from(y) * LATTICE_STEP,
        0.0,
    )
}

/// A path of 1 to `max_poses` poses of [`lattice_poses`] within `cells` steps
/// of the origin.
#[hegel::composite]
pub fn lattice_paths(tc: &TestCase, max_poses: usize, cells: i32) -> Vec<PlanarPose> {
    tc.draw(
        gs::vecs(lattice_poses(cells))
            .min_size(1)
            .max_size(max_poses),
    )
}
