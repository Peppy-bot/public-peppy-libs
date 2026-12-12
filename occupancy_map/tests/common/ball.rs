//! A ball for a scan to cut out, as MoveIt's robot filter holds a sphere body: a filter
//! that labels each point inside the ball cut out, as the shape mask of MoveIt's point
//! cloud updater labels it, and every other point a hit.

use frame_tree::{FrameName, Transform};
use occupancy_map::{PointLabel, ScanFilter};

/// A ball in `frame`: a point lies inside when it is nearer the center than
/// the radius, the strict test of the robot filter's bounding sphere.
pub struct Ball {
    pub frame: FrameName,
    pub center: [f64; 3],
    pub radius: f64,
}

impl Ball {
    fn contains(&self, point: [f64; 3]) -> bool {
        (0..3)
            .map(|i| (point[i] - self.center[i]).powi(2))
            .sum::<f64>()
            < self.radius * self.radius
    }
}

impl ScanFilter for Ball {
    fn frame(&self) -> &FrameName {
        &self.frame
    }

    fn labels(&self, sensor: &Transform, points: &[[f32; 3]]) -> Vec<PointLabel> {
        points
            .iter()
            .map(|point| {
                if self.contains(sensor.apply(point.map(f64::from))) {
                    PointLabel::CutOut
                } else {
                    PointLabel::Hit
                }
            })
            .collect()
    }
}
