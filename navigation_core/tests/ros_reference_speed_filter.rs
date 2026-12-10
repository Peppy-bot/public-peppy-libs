//! The speed filter against Nav2's (nav2_costmap_2d 1.5.2) with absolute limits:
//! `SpeedFilter::process` ports `SpeedFilter::process` with its `getSpeedLimitAtPose` and
//! `getSpeedLimitFromLookahead`, and `take_path` its path callback. For each case of each
//! speed filter scenario of the ROS reference harness, whose committed outputs hold the
//! bits of Nav2's amd64 build, the test runs the case's updates in order on the scenario's
//! mask, read as the case's base and multiplier make each value a limit, and compares the
//! limit after each update with Nav2's, bit for bit, no limit for Nav2's 0.
#![cfg(target_arch = "x86_64")]

mod common;

use common::clouds::geometry_of;
use common::poses::{pose_of, poses_of};
use navigation_core::filters::speed::{PathLookahead, SpeedFilter, speed_mask_value};
use navigation_core::mask::{Mask, OccupancyValue, SpeedMaskValue};
use ros_reference::OccupancyMask;
use ros_reference::speed_filter::{Case, Cases};

/// The speed mask of `mask`, each value read as `case`'s absolute limit.
fn speed_mask(mask: &OccupancyMask, case: &Case) -> Mask<SpeedMaskValue> {
    let values = mask
        .values
        .iter()
        .flatten()
        .map(|&value| {
            let value = OccupancyValue::parse(value).expect("an occupancy grid's value");
            speed_mask_value(value, case.multiplier, case.base)
        })
        .collect();
    Mask::from_values(geometry_of(&mask.grid), values).expect("a value a cell")
}

fn filter_of(name: &str, case: &Case) -> SpeedFilter {
    let parameters = &case.filter;
    assert!(
        parameters.enabled,
        "{name}: the scenario runs the filter enabled, as the port does"
    );
    let lookahead = parameters.enable_path_lookahead.then(|| {
        PathLookahead::parse(
            parameters.max_decel,
            parameters.min_lookahead,
            parameters.max_lookahead,
        )
        .expect("lookahead values Nav2 keeps unclamped")
    });
    SpeedFilter::new(lookahead)
}

// The limit after each update is Nav2's.
#[test]
fn each_limit_is_nav2s() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a speed filter scenario"
    );
    for cases in &scenarios {
        for (index, case) in cases.cases.iter().enumerate() {
            let what = format!("{} case {index}", cases.name);
            let mask = speed_mask(&cases.mask, case);
            let mut filter = filter_of(&what, case);
            for (step, (update, expected)) in case.updates.iter().enumerate() {
                if let Some(path) = &update.path {
                    filter.take_path(poses_of(path));
                }
                let limit = filter
                    .process(&mask, pose_of(update.pose), update.speed)
                    .map_or(0.0, |limit| limit.get());
                assert_eq!(
                    limit.to_bits(),
                    expected.to_bits(),
                    "{what} update {step}: our limit {limit}, Nav2's {expected}"
                );
            }
        }
    }
}
