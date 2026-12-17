//! The padded footprints the suites build, and where a point lies against one.

use control_core::footprint::Footprint;
use navigation_core::PaddedFootprint;

use super::finite::non_negative;

/// The footprint of `points`, about the base's center, padded by `padding_m`.
pub fn padded(points: &[[f64; 2]], padding_m: f64) -> PaddedFootprint {
    let footprint = Footprint::parse(points).expect("a footprint around the base's center");
    PaddedFootprint::new(&footprint, non_negative(padding_m)).expect("a padded footprint")
}

/// botshare's footprint: the outline of its collision elements on the floor, its chassis
/// box of 0.780 m by 0.580 m about base_link, over base_footprint (robot_description
/// models/botshare_base/botshare_base.urdf:106-110), padded by footprint_padding_m.
pub fn botshare() -> PaddedFootprint {
    padded(
        &[[-0.39, -0.29], [0.39, -0.29], [0.39, 0.29], [-0.39, 0.29]],
        0.01,
    )
}

/// Whether `point` lies inside the convex polygon `polygon`, counterclockwise, by more
/// than `margin` from each edge's line; a `margin` below 0 reaches that far past them.
pub fn inside_by(polygon: &[[f64; 2]], point: [f64; 2], margin: f64) -> bool {
    (0..polygon.len()).all(|i| {
        let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
        let cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]);
        cross / (b[0] - a[0]).hypot(b[1] - a[1]) > margin
    })
}
