//! The geometry of a path of poses on the floor as Nav2 1.5.2's nav2_util
//! measures it (include/nav2_util/geometry_utils.hpp): the pose of a path that
//! minimizes a value, the end of the stretch of a path within a distance along
//! it, a path's length from one of its poses, and a point's distance to a
//! segment of a path. Each distance between two poses is
//! [`PlanarPose::distance_to`], nav2_util's `euclidean_distance`.

use control_core::planar_pose::PlanarPose;

use crate::pose::point_distance;

/// The squared length (m²) at or below which a segment counts as its start
/// alone (geometry_utils.hpp:263).
const SHORT_SEGMENT_SQUARED_M2: f64 = 1e-9;

/// `min_by` (geometry_utils.hpp:110-126): the index of the item of `items`
/// whose `value` is least, the last of equally low ones (:120); none for no
/// item (:113-115).
pub fn min_by<T>(items: &[T], value: impl Fn(&T) -> f64) -> Option<usize> {
    let (first, rest) = items.split_first()?;
    let (lowest_index, _) = rest.iter().zip(1..).fold(
        (0, value(first)),
        |(lowest_index, lowest), (item, index)| {
            let here = value(item);
            if here <= lowest {
                (index, here)
            } else {
                (lowest_index, lowest)
            }
        },
    );
    Some(lowest_index)
}

/// `first_after_integrated_distance` (geometry_utils.hpp:131-145) over
/// `poses` in their order: the place of the first pose whose distance along
/// them from the first exceeds `limit`, or their count when none does. The
/// distance adds each step's in order (:138-139).
pub fn first_after_integrated_distance<'a>(
    poses: impl IntoIterator<Item = &'a PlanarPose, IntoIter: Clone>,
    limit: f64,
) -> usize {
    let poses = poses.into_iter();
    poses
        .clone()
        .zip(poses.clone().skip(1))
        .scan(0.0, |integrated, (from, to)| {
            *integrated += from.distance_to(*to);
            Some(*integrated)
        })
        .position(|integrated| integrated > limit)
        .map_or_else(|| poses.count(), |step| step + 1)
}

/// `calculate_path_length` (geometry_utils.hpp:155-165): the length of the
/// polyline through `poses` from the pose at `start_index`, each step's
/// distance added in order; 0 from the last pose on (:157-159).
pub fn calculate_path_length(poses: &[PlanarPose], start_index: usize) -> f64 {
    poses.get(start_index..).map_or(0.0, |from| {
        from.windows(2)
            .map(|step| step[0].distance_to(step[1]))
            .fold(0.0, |length, step| length + step)
    })
}

/// `distance_to_path_segment` (geometry_utils.hpp:249-276): the distance
/// from `point` to the segment from `start` to `end`, its projection clamped
/// to the segment, or to `start` for a segment whose squared length is at
/// most 1e-9 m² (:263-265).
pub fn distance_to_path_segment(point: [f64; 2], start: PlanarPose, end: PlanarPose) -> f64 {
    let [px, py] = point;
    let dx_seg = end.x() - start.x();
    let dy_seg = end.y() - start.y();
    let seg_len_sq = (dx_seg * dx_seg) + (dy_seg * dy_seg);
    if seg_len_sq <= SHORT_SEGMENT_SQUARED_M2 {
        return point_distance(point, [start.x(), start.y()]);
    }
    let dot = ((px - start.x()) * dx_seg) + ((py - start.y()) * dy_seg);
    let t = (dot / seg_len_sq).clamp(0.0, 1.0);
    let proj_x = start.x() + t * dx_seg;
    let proj_y = start.y() + t * dy_seg;
    (px - proj_x).hypot(py - proj_y)
}
