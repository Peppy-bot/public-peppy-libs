//! The keepout filter against Nav2's (nav2_costmap_2d 1.5.2): `KeepoutFilter::process` ports
//! `KeepoutFilter::process` and `is_pose_lethal` the pose test of its `updateBounds`. For
//! each case of each keepout filter scenario of the ROS reference harness, whose committed
//! outputs hold the bits of Nav2's amd64 build, the test filters the scenario's grid with
//! the case's mask, placement, window, base and parameters, and compares whether the base
//! stands on a lethal mask cell with Nav2's, and every cost after the filter with Nav2's.
#![cfg(target_arch = "x86_64")]

mod common;

use common::masks::occupancy_mask;
use common::planners::grid_of;
use frame_tree::{Transform, UnitQuaternion};
use navigation_core::filters::keepout::{
    CellWindow, KeepoutFilter, KeepoutParams, MaskFrame, NonObstacleCost,
};
use ros_reference::keepout_filter::Cases;

fn mask_frame(mask_from_grid: Option<[f64; 3]>) -> MaskFrame {
    match mask_from_grid {
        None => MaskFrame::Grid,
        Some([x, y, yaw]) => MaskFrame::Other {
            mask_from_grid: Transform::new(
                [x, y, 0.0],
                UnitQuaternion::from_yaw(yaw).expect("a finite yaw"),
            )
            .expect("a finite placement"),
        },
    }
}

// Each case's pose test and filtered costs are Nav2's.
#[test]
fn each_filtered_grid_is_nav2s() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a keepout filter scenario"
    );
    for cases in &scenarios {
        for (index, case) in cases.cases.iter().enumerate() {
            let what = format!("{} case {index}", cases.name);
            assert!(
                case.filter.enabled,
                "{what}: the scenario runs the filter enabled, as the port does"
            );
            let filter = KeepoutFilter::new(KeepoutParams {
                override_lethal_cost: case.filter.override_lethal_cost,
                lethal_override_cost: NonObstacleCost::parse(case.filter.lethal_override_cost)
                    .expect("an override cost Nav2 keeps unclamped"),
            });
            let mask = occupancy_mask(&case.mask.grid, &case.mask.values);
            let frame = mask_frame(case.mask_from_grid);
            let position = [case.base[0], case.base[1]];
            assert_eq!(
                filter.is_pose_lethal(&mask, &frame, position),
                case.pose_lethal,
                "{what}: whether the base stands on a lethal mask cell"
            );
            let mut grid = grid_of(cases.grid, &cases.costs);
            let [min_i, min_j, max_i, max_j] = case.window;
            let window = CellWindow::new(&grid.geometry(), [min_i, min_j], [max_i, max_j])
                .expect("the case's window");
            filter.process(&mut grid, window, &mask, &frame, position);
            let differing: Vec<(usize, u8, u8)> = grid
                .costs()
                .iter()
                .zip(&case.filtered)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (&a, &b))| (i, a, b))
                .collect();
            assert!(
                differing.is_empty(),
                "{what}: {} cells differ from Nav2's, the first (index, ours, Nav2's): {:?}",
                differing.len(),
                &differing[..differing.len().min(5)]
            );
        }
    }
}
