//! A depth frame as the points of its valid samples, in the depth stream's
//! optical frame, from the rays of its pixels.

use camera_core::encoding::{DepthFrame, DepthFrameSizeError};
use camera_core::pinhole::{DepthModel, PixelRays};

/// Why a depth frame gives no points.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum DepthError {
    #[error(transparent)]
    Size(#[from] DepthFrameSizeError),
    #[error("depth_unit must be a positive number of meters, got {0}")]
    Unit(f32),
}

/// The points that the samples of `frame`, a z16 depth frame of the size of
/// the camera whose pixels have `rays`, read, in the depth stream's optical
/// frame and in single precision as a point cloud carries them: each sample
/// times `depth_unit` meters along its pixel's ray, read as `depth_model`
/// says, the point that [`Pinhole::deproject`] gives for the pixel. A sample
/// of 0 reads nothing and makes no point.
///
/// [`Pinhole::deproject`]: camera_core::pinhole::Pinhole::deproject
pub fn depth_points(
    frame: &[u8],
    rays: &PixelRays,
    depth_unit: f32,
    depth_model: DepthModel,
) -> Result<Vec<[f32; 3]>, DepthError> {
    let frame = DepthFrame::parse(frame, rays.width(), rays.height())?;
    if !camera_core::geometry::depth_unit_is_valid(depth_unit) {
        return Err(DepthError::Unit(depth_unit));
    }
    Ok(frame
        .samples()
        .zip(rays.rays())
        .filter(|&(sample, _)| sample != 0)
        .map(|(sample, ray)| {
            let reading = f64::from(sample) * f64::from(depth_unit);
            ray.point(reading, depth_model).map(|c| c as f32)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use camera_core::pinhole::{Intrinsics, Pinhole};
    use hegel::TestCase;
    use hegel::generators as gs;

    fn camera() -> PixelRays {
        PixelRays::of(
            &Pinhole::parse(&Intrinsics {
                width: 4,
                height: 3,
                fx: 2.0,
                fy: 2.0,
                cx: 1.5,
                cy: 1.0,
                distortion_model: "none",
                distortion: &[],
            })
            .expect("a valid model"),
        )
    }

    // A sample of 0 makes no point; the rest read their pixel's ray at their
    // depth.
    #[test]
    fn every_sample_but_the_empty_one_makes_a_point() {
        // Half a meter per count, exact in single precision: two counts read
        // one meter.
        let mut samples = [2_u16; 12];
        samples[5] = 0;
        let frame: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let points = depth_points(&frame, &camera(), 0.5, DepthModel::Z).expect("a valid frame");
        assert_eq!(points.len(), 11);
        assert_eq!(points[0], [-0.75, -0.5, 1.0]);
        assert!(depth_points(&frame[..4], &camera(), 0.001, DepthModel::Z).is_err());
        assert_eq!(
            depth_points(&frame, &camera(), 0.0, DepthModel::Z).unwrap_err(),
            DepthError::Unit(0.0)
        );
    }

    // For each lens model and each depth model, on a drawn camera and a drawn
    // frame, each point is the point that `Pinhole::deproject` gives for its
    // pixel, to the bit, in the order of the pixels, and an empty sample makes
    // none.
    #[hegel::test]
    fn each_point_is_the_deprojection_of_its_pixel_to_the_bit(tc: TestCase) {
        let width: u32 = tc.draw(gs::integers().min_value(1).max_value(24));
        let height: u32 = tc.draw(gs::integers().min_value(1).max_value(16));
        let focal: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(4.0).max_value(60.0)));
        let center: [f64; 2] = tc.draw(gs::arrays(gs::floats().min_value(-2.0).max_value(26.0)));
        let radial: [f64; 3] = tc.draw(gs::arrays(gs::floats().min_value(-0.3).max_value(0.3)));
        let tangential: [f64; 2] =
            tc.draw(gs::arrays(gs::floats().min_value(-0.01).max_value(0.01)));
        let coefficients = [
            radial[0],
            radial[1],
            tangential[0],
            tangential[1],
            radial[2],
        ];
        let depth_unit: f32 = tc.draw(gs::floats().min_value(1e-4).max_value(0.01));
        let samples: Vec<u16> = (0..width * height)
            .map(|_| {
                if tc.draw(gs::booleans()) {
                    0
                } else {
                    tc.draw(gs::integers().min_value(1))
                }
            })
            .collect();
        let frame: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        for (distortion_model, distortion) in [
            ("none", &[][..]),
            ("plumb_bob", &coefficients[..]),
            ("inverse_plumb_bob", &coefficients[..]),
        ] {
            let camera = Pinhole::parse(&Intrinsics {
                width,
                height,
                fx: focal[0],
                fy: focal[1],
                cx: center[0],
                cy: center[1],
                distortion_model,
                distortion,
            })
            .expect("a valid model");
            let rays = PixelRays::of(&camera);
            for depth_model in [DepthModel::Z, DepthModel::Range] {
                let points =
                    depth_points(&frame, &rays, depth_unit, depth_model).expect("a valid frame");
                let deprojected: Vec<[f32; 3]> = (0..height)
                    .flat_map(|v| (0..width).map(move |u| (u, v)))
                    .zip(&samples)
                    .filter(|&(_, &sample)| sample != 0)
                    .map(|((u, v), &sample)| {
                        let reading = f64::from(sample) * f64::from(depth_unit);
                        camera
                            .deproject(f64::from(u), f64::from(v), reading, depth_model)
                            .map(|c| c as f32)
                    })
                    .collect();
                let bits = |points: &[[f32; 3]]| -> Vec<[u32; 3]> {
                    points.iter().map(|point| point.map(f32::to_bits)).collect()
                };
                assert_eq!(
                    bits(&points),
                    bits(&deprojected),
                    "{distortion_model} {depth_model:?}"
                );
            }
        }
    }
}
