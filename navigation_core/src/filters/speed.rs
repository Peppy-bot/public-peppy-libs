//! Nav2 1.5.2's speed filter (nav2_costmap_2d
//! plugins/costmap_filters/speed_filter.cpp) with absolute limits, in m/s.
//!
//! [`SpeedFilter::process`] is `SpeedFilter::process` (:407-471): the limit of
//! the speed mask's cell under the base (`getSpeedLimitAtPose`, :251-311), or,
//! with a path lookahead and a path of a pose or more, the least limit along
//! the path ahead of the base (`getSpeedLimitFromLookahead`, :313-405). A mask
//! cell of no limit releases the limit; an unknown cell, or a base off the
//! mask, changes nothing, and the filter keeps its limit (:263-286, :441-450).
//!
//! The lookahead reaches the distance the base stops in at its measured speed
//! and `max_decel_m_s2`, within `min_lookahead_m` and `max_lookahead_m`, and
//! no shorter than the distance held (:433-445). It starts at the path's
//! segment nearest the base, searched from the one found before
//! (`nav2_util::distance_from_path`, [`closest_segment`]), the search starting
//! at the first segment of each new path ([`SpeedFilter::take_path`],
//! `pathCallback`, :240-249). Each call releases the held distance, and a
//! limit ahead other than the one under the base holds the call's distance
//! (:320-321, :396-399).
//!
//! The base's position, the path and the mask lie in one frame, the mask's;
//! the caller carries them there, where Nav2's filter transforms the path into
//! the cost map's frame (:329-342) and each pose into the mask's (:258-261).
//! The measured speed is the caller's, which Nav2's filter reads from an
//! odometry smoother that averages 0.3 s of odometry (:143-144).

use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;

use crate::mask::{Mask, OccupancyValue, SpeedMaskValue};
use crate::path_geometry::closest_segment;

/// `NO_SPEED_LIMIT` (include/nav2_costmap_2d/costmap_filters/filter_values.hpp:60):
/// the limit that releases a limit.
const NO_SPEED_LIMIT: f64 = 0.0;

/// The speed mask value of an occupancy grid's value `data`, read as an
/// absolute limit, `data * multiplier + base` m/s (:271-309): -1 is unknown, 0
/// no limit, and a limit at or below 0, or one that is not finite, no limit.
pub fn speed_mask_value(data: OccupancyValue, multiplier: f64, base: f64) -> SpeedMaskValue {
    match data {
        OccupancyValue::UNKNOWN => SpeedMaskValue::Unknown,
        OccupancyValue::FREE => SpeedMaskValue::NoLimit,
        data => PositiveFinite::parse(f64::from(data.get()) * multiplier + base)
            .map_or(SpeedMaskValue::NoLimit, SpeedMaskValue::Limit),
    }
}

/// How far ahead along the path the filter looks (`enable_path_lookahead`
/// true): the stopping distance at `max_decel_m_s2`, a deceleration below 0,
/// within `min_lookahead_m` and `max_lookahead_m` (:75-82).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathLookahead {
    max_decel_m_s2: f64,
    min_lookahead_m: f64,
    max_lookahead_m: f64,
}

/// Why three numbers make no path lookahead.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum PathLookaheadError {
    #[error("max_decel {0} m/s² is no deceleration: give a finite number below 0")]
    Decel(f64),
    #[error("min_lookahead {0} m is no distance: give a finite number of at least 0")]
    MinLookahead(f64),
    #[error(
        "max_lookahead {max_m} m is below min_lookahead {min_m} m, or not finite: give a finite \
         distance of at least min_lookahead"
    )]
    MaxLookahead { min_m: f64, max_m: f64 },
}

impl PathLookahead {
    /// `max_decel`, `min_lookahead` and `max_lookahead`.
    pub fn parse(
        max_decel_m_s2: f64,
        min_lookahead_m: f64,
        max_lookahead_m: f64,
    ) -> Result<Self, PathLookaheadError> {
        if !(max_decel_m_s2.is_finite() && max_decel_m_s2 < 0.0) {
            return Err(PathLookaheadError::Decel(max_decel_m_s2));
        }
        if !(min_lookahead_m.is_finite() && min_lookahead_m >= 0.0) {
            return Err(PathLookaheadError::MinLookahead(min_lookahead_m));
        }
        if !(max_lookahead_m.is_finite() && max_lookahead_m >= min_lookahead_m) {
            return Err(PathLookaheadError::MaxLookahead {
                min_m: min_lookahead_m,
                max_m: max_lookahead_m,
            });
        }
        Ok(Self {
            max_decel_m_s2,
            min_lookahead_m,
            max_lookahead_m,
        })
    }

    /// The stopping distance at `speed_m_s` within the bounds, no shorter
    /// than `held_m` (:433-445).
    fn distance_m(&self, speed_m_s: f64, held_m: f64) -> f64 {
        let linear_vel = speed_m_s.abs();
        let stopping = (linear_vel * linear_vel) / (2.0 * self.max_decel_m_s2.abs());
        stopping
            .clamp(self.min_lookahead_m, self.max_lookahead_m)
            .max(held_m)
    }
}

/// The speed filter: its lookahead, the path it looks along, and its state
/// between calls.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeedFilter {
    lookahead: Option<PathLookahead>,
    /// The newest path (`current_path_`), empty before one.
    path: Vec<PlanarPose>,
    /// The lookahead distance held while a limit ahead differs from the one
    /// under the base (`held_lookahead_dist_`).
    held_lookahead_m: f64,
    /// The path's segment found nearest the base (`lookahead_start_idx_`).
    lookahead_start_index: usize,
    /// The limit (`speed_limit_`), [`NO_SPEED_LIMIT`] for none.
    speed_limit: f64,
}

impl SpeedFilter {
    /// The filter with no limit, no path, and `lookahead` when it looks along
    /// a path.
    pub fn new(lookahead: Option<PathLookahead>) -> Self {
        Self {
            lookahead,
            path: Vec::new(),
            held_lookahead_m: 0.0,
            lookahead_start_index: 0,
            speed_limit: NO_SPEED_LIMIT,
        }
    }

    /// `pathCallback` (:240-249): `path` is the path ahead from now on, its
    /// search starting at its first segment.
    pub fn take_path(&mut self, path: Vec<PlanarPose>) {
        self.path = path;
        self.lookahead_start_index = 0;
    }

    /// The limit, none for no limit.
    pub fn speed_limit(&self) -> Option<PositiveFinite> {
        PositiveFinite::parse(self.speed_limit).ok()
    }

    /// `process` (:407-471) for a base at `base` moving at `speed_m_s` along
    /// its heading, on `mask`: the limit, none for no limit.
    pub fn process(
        &mut self,
        mask: &Mask<SpeedMaskValue>,
        base: PlanarPose,
        speed_m_s: f64,
    ) -> Option<PositiveFinite> {
        let found = match self.lookahead.filter(|_| !self.path.is_empty()) {
            Some(lookahead) => {
                let distance_m = lookahead.distance_m(speed_m_s, self.held_lookahead_m);
                self.limit_from_lookahead(mask, base, distance_m)
            }
            None => limit_at(mask, base),
        };
        if let Some(limit) = found {
            self.speed_limit = limit;
        }
        self.speed_limit()
    }

    /// `getSpeedLimitFromLookahead` (:313-405): the least limit, other than
    /// none, of the base's cell and of the path's poses from the segment
    /// nearest the base while the distance along the path before them is
    /// within `lookahead_m`; none when the base's cell gives no limit.
    fn limit_from_lookahead(
        &mut self,
        mask: &Mask<SpeedMaskValue>,
        base: PlanarPose,
        lookahead_m: f64,
    ) -> Option<f64> {
        let mut min_speed_limit = f64::MAX;
        self.held_lookahead_m = 0.0;
        let poses = &self.path;
        let search_start = if self.lookahead_start_index < poses.len() {
            self.lookahead_start_index
        } else {
            0
        };
        self.lookahead_start_index =
            closest_segment(poses, [base.x(), base.y()], search_start, f64::MAX);
        let limit_at_robot_pose = limit_at(mask, base)?;
        if limit_at_robot_pose != NO_SPEED_LIMIT {
            min_speed_limit = limit_at_robot_pose;
        }
        let mut dist_along_path = 0.0;
        for i in self.lookahead_start_index..poses.len() {
            if dist_along_path > lookahead_m {
                break;
            }
            if let Some(sampled) = limit_at(mask, poses[i])
                && sampled != NO_SPEED_LIMIT
            {
                min_speed_limit = min_speed_limit.min(sampled);
            }
            if let Some(next) = poses.get(i + 1) {
                dist_along_path += poses[i].distance_to(*next);
            }
        }
        if min_speed_limit == f64::MAX {
            min_speed_limit = NO_SPEED_LIMIT;
        }
        if limit_at_robot_pose != min_speed_limit {
            self.held_lookahead_m = lookahead_m;
        }
        Some(min_speed_limit)
    }
}

/// `getSpeedLimitAtPose` (:251-311): the limit of the mask's cell under
/// `pose`, [`NO_SPEED_LIMIT`] for none; none for an unknown cell or a pose
/// off the mask.
fn limit_at(mask: &Mask<SpeedMaskValue>, pose: PlanarPose) -> Option<f64> {
    match mask.value_at([pose.x(), pose.y()])? {
        SpeedMaskValue::Unknown => None,
        SpeedMaskValue::NoLimit => Some(NO_SPEED_LIMIT),
        SpeedMaskValue::Limit(limit) => Some(limit.get()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(data: i8) -> OccupancyValue {
        OccupancyValue::parse(data).expect("an occupancy value")
    }

    #[test]
    fn a_mask_value_reads_as_an_absolute_limit() {
        let limit = |m_s: f64| SpeedMaskValue::Limit(PositiveFinite::parse(m_s).unwrap());
        assert_eq!(
            speed_mask_value(value(-1), 0.01, 0.0),
            SpeedMaskValue::Unknown
        );
        assert_eq!(
            speed_mask_value(value(0), 0.01, 0.5),
            SpeedMaskValue::NoLimit
        );
        assert_eq!(
            speed_mask_value(value(30), 0.01, 0.1),
            limit(30.0 * 0.01 + 0.1)
        );
        assert_eq!(
            speed_mask_value(value(30), 0.01, -0.3),
            SpeedMaskValue::NoLimit
        );
        assert_eq!(
            speed_mask_value(value(30), -0.01, 0.1),
            SpeedMaskValue::NoLimit
        );
        assert_eq!(
            speed_mask_value(value(30), f64::NAN, 0.1),
            SpeedMaskValue::NoLimit
        );
    }

    #[test]
    fn a_lookahead_wants_a_deceleration_and_ordered_finite_distances() {
        assert!(PathLookahead::parse(-0.5, 0.3, 5.0).is_ok());
        assert!(PathLookahead::parse(-0.5, 0.0, 0.0).is_ok());
        for decel in [0.0, 0.5, f64::NAN, f64::NEG_INFINITY] {
            assert!(matches!(
                PathLookahead::parse(decel, 0.3, 5.0),
                Err(PathLookaheadError::Decel(_))
            ));
        }
        for min in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                PathLookahead::parse(-0.5, min, 5.0),
                Err(PathLookaheadError::MinLookahead(_))
            ));
        }
        for max in [0.2, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                PathLookahead::parse(-0.5, 0.3, max),
                Err(PathLookaheadError::MaxLookahead { .. })
            ));
        }
    }

    // The stopping distance v² / (2 |a|) within the bounds, held from below.
    #[test]
    fn the_lookahead_is_the_stopping_distance_within_its_bounds() {
        let lookahead = PathLookahead::parse(-0.5, 0.3, 5.0).unwrap();
        assert_eq!(lookahead.distance_m(1.0, 0.0), 1.0);
        assert_eq!(lookahead.distance_m(-1.0, 0.0), 1.0);
        assert_eq!(lookahead.distance_m(0.1, 0.0), 0.3);
        assert_eq!(lookahead.distance_m(10.0, 0.0), 5.0);
        assert_eq!(lookahead.distance_m(1.0, 2.5), 2.5);
    }
}
