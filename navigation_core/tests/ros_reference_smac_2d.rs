//! The planner against Nav2's Smac 2D (nav2_smac_planner 1.5.2): `planner::search` ports
//! Smac 2D's A*, with its costs and cell coordinates in single precision and its open set
//! in the order of libstdc++'s `std::priority_queue`, so it expands the cells Smac expands
//! in Smac's order, and
//! `planner::plan` ports `SmacPlanner2D::createPlan` and Smac's smoother. On the same cost
//! grid, padded footprint, start, goal and parameters, a goal tolerance of 0, a start
//! Smac's checker passes, the A* path is Smac's with its smoother
//! off, cell for cell, its poses Smac's bit for bit, and the smoothed path at the same
//! iteration bound lies within `SMOOTHED_M` of Smac's. The scenario's footprint is the one
//! Smac reads, the padded footprint, so ours pads it by 0.
//!
//! Smac reports `StartOccupied` for any search that ends after one iteration
//! (include/nav2_smac_planner/smac_planner_2d_impl.hpp:300-303), a free start whose
//! neighbors are all blocked among them, where ours fails with `NoPath`, as the ticket's
//! failure rule says: `StartOccupied` for a start in collision only. The scenarios' one
//! start that Smac reports occupied is in collision, so both report `StartOccupied`
//! there; their other failures are `GoalOccupied` on both sides, and Smac's
//! `NoValidPathCouldBeFound` and `PlannerTimedOut`, ours `NoPath`. The evidence: every plan
//! of every Smac 2D scenario of the ROS reference harness, whose committed outputs hold the
//! bits of Nav2's amd64 build.
#![cfg(target_arch = "x86_64")]

mod common;

use common::footprints::padded;
use common::planners::{
    HEADING_RAD, SMOOTHED_M, cell_of, grid_of, heading_difference, not_cancelled, raw_params,
    smoothed_params,
};
use common::poses::pose_of;
use navigation_core::grid::CostGrid;
use navigation_core::planner::{PlanError, plan, search};
use ros_reference::smac_2d::{Cases, Outcome};

/// The cell whose corner Smac puts a pose of its unsmoothed path at: the pose less the
/// grid's origin in single precision, over the resolution, rounded.
fn corner_cell(grid: &CostGrid, pose: [f64; 3]) -> (u32, u32) {
    let geometry = grid.geometry();
    let [origin_x, origin_y] = geometry.origin();
    let resolution = geometry.resolution_m();
    let index = |coordinate: f64, origin: f64| {
        ((coordinate - f64::from(origin as f32)) / resolution).round() as u32
    };
    (index(pose[0], origin_x), index(pose[1], origin_y))
}

// The A* path is Smac's with the smoother off, cell for cell and pose for pose bit for bit,
// the smoothed path lies within SMOOTHED_M of Smac's, and a failure is Smac's failure.
#[test]
fn the_planner_gives_smac_2ds_paths() {
    let scenarios = Cases::load_all();
    assert!(
        !scenarios.is_empty(),
        "the harness holds a Smac 2D scenario"
    );
    for cases in &scenarios {
        assert_eq!(
            cases.planner.tolerance, 0.0,
            "{}: Smac plans with a goal tolerance of 0, as ours does",
            cases.name
        );
        let grid = grid_of(cases.grid, &cases.costs);
        let footprint = padded(&cases.footprint, 0.0);
        let raw = raw_params(&cases.planner);
        let smoothed = smoothed_params(&cases.planner, &cases.smoother);
        for (index, expected) in cases.plans.iter().enumerate() {
            let what = format!("{} plan {index}", cases.name);
            let (start, goal) = (pose_of(expected.start), pose_of(expected.goal));
            let ours_raw = plan(&grid, &footprint, start, goal, &raw, &not_cancelled);
            let ours_smoothed = plan(&grid, &footprint, start, goal, &smoothed, &not_cancelled);
            let failure = match expected.outcome {
                Outcome::Path => None,
                Outcome::StartOccupied => Some(PlanError::StartOccupied(cell_of(&grid, start))),
                Outcome::GoalOccupied => Some(PlanError::GoalOccupied(cell_of(&grid, goal))),
                Outcome::NoValidPath | Outcome::TimedOut => Some(PlanError::NoPath),
            };
            if let Some(failure) = failure {
                assert_eq!(
                    ours_raw,
                    Err(failure),
                    "{what}: Smac ended it {:?}",
                    expected.outcome
                );
                assert_eq!(ours_smoothed, Err(failure), "{what}: smoothed");
                continue;
            }
            let ours_raw = ours_raw.unwrap_or_else(|e| panic!("{what}: ours fails: {e}"));
            let ours_smoothed =
                ours_smoothed.unwrap_or_else(|e| panic!("{what}: smoothed fails: {e}"));
            assert_eq!(
                ours_raw.len(),
                expected.raw.len(),
                "{what}: the A* path's length"
            );
            assert_eq!(
                ours_smoothed.len(),
                expected.smoothed.len(),
                "{what}: the smoothed length"
            );

            let cells = search(
                &grid,
                [start.x(), start.y()],
                [goal.x(), goal.y()],
                &raw.search,
                &not_cancelled,
            )
            .unwrap_or_else(|e| panic!("{what}: the search fails: {e}"));
            let smac_cells: Vec<(u32, u32)> = expected
                .raw
                .iter()
                .enumerate()
                .map(|(i, pose)| {
                    let on_goal = i + 1 == expected.raw.len() && pose[..2] == expected.goal[..2];
                    if on_goal {
                        (cell_of(&grid, goal).x(), cell_of(&grid, goal).y())
                    } else {
                        corner_cell(&grid, *pose)
                    }
                })
                .collect();
            let our_cells: Vec<(u32, u32)> = cells
                .cells()
                .iter()
                .map(|cell| (cell.x(), cell.y()))
                .collect();
            if expected.raw.len() > 1 {
                assert_eq!(our_cells, smac_cells, "{what}: the A* cells");
            }

            for (i, (ours, smac)) in ours_raw.iter().zip(&expected.raw).enumerate() {
                assert!(
                    ours.x().to_bits() == smac[0].to_bits()
                        && ours.y().to_bits() == smac[1].to_bits(),
                    "{what} pose {i}: ours ({}, {}), Smac's ({}, {})",
                    ours.x(),
                    ours.y(),
                    smac[0],
                    smac[1]
                );
                assert!(
                    heading_difference(ours.yaw(), smac[2]) <= HEADING_RAD,
                    "{what} pose {i}: our heading {}, Smac's {}",
                    ours.yaw(),
                    smac[2]
                );
            }
            for (i, (ours, smac)) in ours_smoothed.iter().zip(&expected.smoothed).enumerate() {
                assert!(
                    (ours.x() - smac[0]).abs() <= SMOOTHED_M
                        && (ours.y() - smac[1]).abs() <= SMOOTHED_M,
                    "{what} smoothed pose {i}: ours ({}, {}), Smac's ({}, {})",
                    ours.x(),
                    ours.y(),
                    smac[0],
                    smac[1]
                );
                assert!(
                    heading_difference(ours.yaw(), smac[2]) <= HEADING_RAD,
                    "{what} smoothed pose {i}: our heading {}, Smac's {}",
                    ours.yaw(),
                    smac[2]
                );
            }
        }
    }
}
