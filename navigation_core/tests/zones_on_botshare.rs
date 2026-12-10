//! What Nav2's keepout and speed filters give a follow of botshare's base, measured on the
//! ports the ROS reference harness proves equal to Nav2 1.5.2 (the keepout filter, the speed
//! filter, Smac 2D and regulated pure pursuit with its speed limit). Each test drives a base that
//! moves exactly as commanded, at the controller's 20 Hz, through a free map-frame grid
//! filtered as the costmap filters run (after inflation), with botshare's footprint and the
//! values its navigator ships (launchers-hub botshare/fragments/base_navigator.json5 and
//! botshare_sim.json5), and pins what it measures:
//!
//! - a path past a keepout zone's edge: the closest path the base follows to its goal, and
//!   the clearance of its padded footprint from the zone there;
//! - Smac 2D's path around a keepout zone across the way to the goal, the zone filtered
//!   after inflation and inflated as an obstacle: its distance from the zone, and where the
//!   follow along it ends;
//! - a base standing in a zone with the override on, driving out, and a base whose footprint
//!   crosses a zone with its origin outside: where each follow ends;
//! - a base driving into a speed zone with the filtered grid rebuilt every 1, 2 and 4
//!   control cycles: the commands above the zone's speed after the base's origin enters it.

mod common;

use std::num::NonZeroU32;

use common::finite::{multiplier, non_negative, positive};
use common::footprints::padded;
use common::poses::{moved, planar};
use control_core::planar_pose::PlanarPose;
use control_core::twist::PlanarTwist;
use navigation_core::PaddedFootprint;
use navigation_core::controller::{Lookahead, PurePursuitParams, VelocityScaledLookahead};
use navigation_core::controller_server::{Follow, FollowError, FollowParams, Followed};
use navigation_core::filters::keepout::{
    CellWindow, KeepoutFilter, KeepoutParams, MaskFrame, NonObstacleCost,
};
use navigation_core::filters::speed::SpeedFilter;
use navigation_core::goal_checker::GoalCheckerParams;
use navigation_core::grid::{CostGrid, FREE, GridGeometry, LETHAL};
use navigation_core::inflation::{Inflation, InflationParams};
use navigation_core::mask::{OccupancyValue, keepout_mask, speed_mask};
use navigation_core::path_handler::PathHandlerParams;
use navigation_core::planner::{PlannerParams, SearchParams, SmootherParams, plan};
use navigation_core::progress_checker::ProgressCheckerParams;
use navigation_core::zones::{Zone, ZoneKind, ZonePolygon};

/// botshare's footprint: the outline of its collision elements on the floor, its chassis
/// box of 0.780 m by 0.580 m about base_link, over base_footprint (robot_description
/// models/botshare_base/botshare_base.urdf:106-110), padded by footprint_padding_m.
const FOOTPRINT: [[f64; 2]; 4] = [[-0.39, -0.29], [0.39, -0.29], [0.39, 0.29], [-0.39, 0.29]];
const FOOTPRINT_PADDING_M: f64 = 0.01;
/// botshare's forward speed (botshare_sim.json5 linear_limits max_velocity), the speed of a
/// navigation that gives none.
const MAX_SPEED_M_S: f64 = 0.2;
/// The controller's period at botshare's controller_rate_hz of 20 Hz.
const CYCLE_S: f64 = 0.05;
const CYCLE_NS: i64 = 50_000_000;
/// The cycles a measured drive runs at most: 60 s.
const MAX_CYCLES: usize = 1200;
/// The speed zone's speed: below botshare's, as criterion 3's kit row sets it.
const ZONE_SPEED_M_S: f64 = 0.1;
/// The cell side of the grids, the map's.
const CELL_M: f64 = 0.05;

/// Smac 2D's settings as the fragment ships them (`planner`), unknown cells passable as
/// base_navigator sets them.
fn planner_params() -> PlannerParams {
    PlannerParams {
        search: SearchParams {
            cost_travel_multiplier: multiplier(1.0),
            allow_unknown: true,
            max_iterations: NonZeroU32::new(1_000_000).expect("a bound"),
            terminal_checking_interval: NonZeroU32::new(5000).expect("an interval"),
        },
        use_final_approach_orientation: false,
        smoother: Some(SmootherParams {
            tolerance_m: non_negative(1e-10),
            max_iterations: NonZeroU32::new(1000).expect("a bound"),
            w_data: non_negative(0.2),
            w_smooth: non_negative(0.3),
            refinements: 2,
        }),
    }
}

fn footprint() -> PaddedFootprint {
    padded(&FOOTPRINT, FOOTPRINT_PADDING_M)
}

/// The navigator's inflation: Nav2's radius of 0.55 m and botshare's scaling factor of 10.
fn inflation() -> Inflation {
    Inflation::parse(
        InflationParams {
            inflation_radius_m: non_negative(0.55),
            cost_scaling_factor: non_negative(10.0),
        },
        &footprint(),
    )
    .expect("the radius covers the footprint's inscribed radius")
}

/// A follow's settings as base_navigator builds them from the fragment's values, a goal's
/// tolerances of 0.25 m and 0.25 rad, and a failure tolerance of 0.
fn follow_params() -> FollowParams {
    FollowParams {
        controller: PurePursuitParams {
            max_linear_vel_m_s: positive(MAX_SPEED_M_S),
            lookahead: Lookahead::VelocityScaled(
                VelocityScaledLookahead::parse(positive(1.5), non_negative(0.3), non_negative(0.9))
                    .expect("ordered bounds"),
            ),
            rotate_to_heading_angular_vel_rad_s: positive(1.8),
            rotate_to_heading_min_angle_rad: non_negative(0.785),
            max_angular_accel_rad_s2: positive(3.2),
            min_approach_linear_velocity_m_s: positive(0.05),
            approach_velocity_scaling_dist_m: non_negative(0.6),
            regulated_linear_scaling_min_radius_m: non_negative(0.9),
            regulated_linear_scaling_min_speed_m_s: non_negative(0.25),
            cost_scaling_dist_m: positive(0.6),
            cost_scaling_gain: non_negative(1.0),
            max_allowed_time_to_collision_up_to_carrot_s: non_negative(1.0),
            min_distance_to_obstacle_m: None,
            controller_frequency_hz: positive(1.0 / CYCLE_S),
        },
        path_handler: PathHandlerParams {
            max_robot_pose_search_dist_m: non_negative(5.0),
            prune_distance_m: non_negative(2.0),
        },
        goal_checker: GoalCheckerParams {
            xy_goal_tolerance_m: non_negative(0.25),
            xy_goal_tolerance_buffer_m: non_negative(0.0),
            yaw_goal_tolerance_rad: non_negative(0.25),
            path_length_tolerance_m: non_negative(1.0),
        },
        progress_checker: ProgressCheckerParams {
            required_movement_m: non_negative(0.5),
            movement_time_allowance_s: non_negative(10.0),
        },
        failure_tolerance_s: non_negative(0.0),
    }
}

/// A free map of 12 m by 6 m of 5 cm cells, from (-3, -3), inflated as the navigator
/// composes it: no lethal cell, so every cell stays free.
fn free_map() -> CostGrid {
    let geometry = GridGeometry::new(240, 120, positive(CELL_M), [-3.0, -3.0]).expect("a grid");
    let mut grid = CostGrid::filled(geometry, FREE);
    inflation().inflate(&mut grid).expect("a grid to inflate");
    grid
}

fn rectangle(name: &str, kind: ZoneKind, low: [f64; 2], high: [f64; 2]) -> Zone {
    Zone {
        name: name.to_owned(),
        kind,
        polygon: ZonePolygon::parse(&[low, [high[0], low[1]], high, [low[0], high[1]]])
            .expect("a rectangle"),
    }
}

/// A straight plan along +x at `y` from `x0` to `x1`, a pose every 5 cm.
fn straight(x0: f64, x1: f64, y: f64) -> Vec<PlanarPose> {
    let count = ((x1 - x0) / CELL_M).round() as u32;
    (0..=count)
        .map(|i| planar(x0 + f64::from(i) * CELL_M, y, 0.0))
        .collect()
}

/// How a measured drive ends: at the goal, at the error that ends the follow, or with its
/// cycles run out.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Ended {
    Reached,
    Failed(FollowError),
    Running,
}

/// A measured drive: each cycle's pose and command, and how it ended.
struct Drive {
    poses: Vec<PlanarPose>,
    commands: Vec<PlanarTwist>,
    ended: Ended,
}

/// The map a drive runs on, the zones it runs among and the filters' settings.
struct Filters {
    /// The composed map the filters run on.
    map: CostGrid,
    zones: Vec<Zone>,
    override_lethal_cost: bool,
    /// The filtered grid and the speed limit are rebuilt every this many cycles, from the
    /// first.
    rebuild_every: usize,
}

/// A base at `start` follows `plan` on the map of `filters` filtered by them, the keepout
/// filter in the map's own frame with bringup's override cost of 200 and the speed filter
/// without its lookahead (its default), each rebuilt from the base's position as the
/// filters say.
fn drive(plan: Vec<PlanarPose>, start: PlanarPose, filters: &Filters) -> Drive {
    let composed = filters.map.clone();
    let geometry = composed.geometry();
    let keepout = keepout_mask(geometry, &filters.zones).expect("zones on the map");
    let speeds = speed_mask(geometry, &filters.zones).expect("zones on the map");
    let keepout_filter = KeepoutFilter::new(KeepoutParams {
        override_lethal_cost: filters.override_lethal_cost,
        lethal_override_cost: NonObstacleCost::parse(200).expect("bringup's override cost"),
    });
    let mut speed_filter = SpeedFilter::new(None);
    let mut follow = Follow::new(plan, follow_params(), &inflation(), 0).expect("a plan");
    let (mut pose, mut velocity) = (start, PlanarTwist::new(0.0, 0.0, 0.0).expect("rest"));
    let mut grid = composed.clone();
    let mut drive = Drive {
        poses: Vec::new(),
        commands: Vec::new(),
        ended: Ended::Running,
    };
    for cycle in 0..MAX_CYCLES {
        if cycle % filters.rebuild_every == 0 {
            grid = composed.clone();
            keepout_filter.process(
                &mut grid,
                CellWindow::whole(&geometry),
                &keepout,
                &MaskFrame::Grid,
                [pose.x(), pose.y()],
            );
            let limit = speed_filter.process(&speeds, pose, velocity.linear_x());
            follow.set_speed_limit(limit);
        }
        drive.poses.push(pose);
        let now_ns = i64::try_from(cycle).expect("a cycle count") * CYCLE_NS;
        match follow.step(pose, velocity, &grid, now_ns, PlanarPose::IDENTITY) {
            Ok(Followed::Command(command)) => {
                drive.commands.push(command);
                velocity = command;
                pose = moved(pose, command.axes(), CYCLE_S);
            }
            Ok(Followed::Reached) => {
                drive.ended = Ended::Reached;
                return drive;
            }
            Ok(Followed::NoCommand) => unreachable!("a failure tolerance of 0 ends the follow"),
            Err(error) => {
                drive.ended = Ended::Failed(error);
                return drive;
            }
        }
    }
    drive
}

/// The distance from `pose` to the rectangle from `low` to `high`, 0 inside it.
fn distance_to_rectangle(low: [f64; 2], high: [f64; 2], pose: PlanarPose) -> f64 {
    let dx = (low[0] - pose.x()).max(pose.x() - high[0]).max(0.0);
    let dy = (low[1] - pose.y()).max(pose.y() - high[1]).max(0.0);
    dx.hypot(dy)
}

fn keepout(name: &str, low: [f64; 2], high: [f64; 2]) -> Zone {
    rectangle(name, ZoneKind::Keepout, low, high)
}

/// The least distance, over the drive, from the zone's top edge at y = 0 to the padded
/// footprint's lowest point, while the footprint lies over the zone's span along x.
fn clearance_m(drive: &Drive, footprint: &PaddedFootprint, span: [f64; 2]) -> f64 {
    drive
        .poses
        .iter()
        .map(|&pose| footprint.placed_at(pose))
        .filter(|outline| outline.iter().any(|p| (span[0]..=span[1]).contains(&p[0])))
        .map(|outline| outline.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min))
        .fold(f64::INFINITY, f64::min)
}

// M1: a keepout zone below y = 0, from x = 1 m to 3 m, and straight paths past it every
// centimeter from 0.25 m to 0.35 m from its edge. A path whose padded footprint keeps off the
// zone's cells takes the base to its goal; a closer one ends the follow with no valid
// command before the footprint reaches the zone, the arc check finding the zone's cells
// ahead.
#[test]
fn a_base_passes_a_keepout_zone_while_its_padded_footprint_keeps_off_it() {
    let zone = keepout("below", [1.0, -2.0], [3.0, 0.0]);
    let footprint = footprint();
    let half_width = footprint
        .points()
        .iter()
        .map(|p| p[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let front = footprint
        .points()
        .iter()
        .map(|p| p[0])
        .fold(f64::NEG_INFINITY, f64::max);
    for centimeters in 25..=35 {
        let offset_m = f64::from(centimeters) / 100.0;
        let filters = Filters {
            map: free_map(),
            zones: vec![zone.clone()],
            override_lethal_cost: true,
            rebuild_every: 1,
        };
        let drive = drive(
            straight(-1.0, 5.0, offset_m),
            planar(-1.0, offset_m, 0.0),
            &filters,
        );
        let clearance = clearance_m(&drive, &footprint, [1.0, 3.0]);
        let last = drive.poses.last().expect("a cycle ran");
        println!(
            "M1 path {offset_m} m from the edge: {:?} at x {:.4} m, padded footprint {:.4} m \
             from the zone",
            drive.ended,
            last.x(),
            clearance
        );
        if offset_m >= half_width {
            assert_eq!(drive.ended, Ended::Reached, "{offset_m} m: the base passes");
            assert!(
                (clearance - (offset_m - half_width)).abs() < 1e-9,
                "{offset_m} m: the base keeps to the path, its padded footprint {clearance} m \
                 from the zone"
            );
        } else {
            assert!(
                matches!(drive.ended, Ended::Failed(FollowError::NoValidControl(_))),
                "{offset_m} m: no valid command ends the follow"
            );
            assert!(
                last.x() + front < 1.0,
                "{offset_m} m: the follow ends with the footprint short of the zone"
            );
        }
    }
}

// M1b: Smac 2D at the navigator's shipped values plans on the map filtered after inflation,
// a keepout zone of 1 m by 2 m across the straight line from start to goal, free floor
// beside it; then the base follows that path through the filtered grid. The zone's cells
// take the lethal cost after inflation, so no inflated cost surrounds them, and Smac 2D
// tests a cell by the cost under the base's center alone (nav2_smac_planner
// src/collision_checker.cpp:172-183, from Node2D::isNodeValid, src/node_2d.cpp:51-63): the
// path's cells are the free cells beside the zone's, and Smac gives a cell's pose at its low
// corner (include/nav2_smac_planner/utils.hpp:43-50), on the zone's edge. The follow along
// it ends with no valid command: regulated pure pursuit's arc check finds the footprint over
// the zone's cells ahead (nav2_regulated_pure_pursuit_controller src/collision_checker.cpp:
// 139-142, regulated_pure_pursuit_controller.cpp:289-292). The measurement is the path's
// least distance from the zone, and where the follow ends.
#[test]
fn a_planned_path_around_a_keepout_zone_hugs_it_and_its_follow_stops() {
    let low = [1.0, -1.0];
    let high = [2.0, 1.0];
    let zone = keepout("across", low, high);
    let filters = Filters {
        map: free_map(),
        zones: vec![zone.clone()],
        override_lethal_cost: true,
        rebuild_every: 1,
    };
    let start = planar(-1.0, 0.0, 0.0);
    let goal = planar(4.0, 0.0, 0.0);
    let mut grid = free_map();
    let geometry = grid.geometry();
    KeepoutFilter::new(KeepoutParams {
        override_lethal_cost: true,
        lethal_override_cost: NonObstacleCost::parse(200).expect("bringup's override cost"),
    })
    .process(
        &mut grid,
        CellWindow::whole(&geometry),
        &keepout_mask(geometry, &filters.zones).expect("zones on the map"),
        &MaskFrame::Grid,
        [start.x(), start.y()],
    );
    let path = plan(&grid, &footprint(), start, goal, &planner_params(), &|| {
        false
    })
    .expect("a path around the zone");
    let distance_to_zone = |pose: &PlanarPose| distance_to_rectangle(low, high, *pose);
    let clearance = path
        .iter()
        .map(distance_to_zone)
        .fold(f64::INFINITY, f64::min);
    let zone_cells_under_path = path
        .iter()
        .filter_map(|pose| geometry.cell_of([pose.x(), pose.y()]))
        .filter(|&cell| grid.cost(cell) == LETHAL)
        .count();
    let drive = drive(path.clone(), start, &filters);
    let last = *drive.poses.last().expect("a cycle ran");
    println!(
        "M1b path of {} poses, least distance of its poses from the zone {clearance} m, \
         {zone_cells_under_path} poses on zone cells; follow {:?} after {} cycles at ({:.4}, \
         {:.4}), {:.4} m from the zone",
        path.len(),
        drive.ended,
        drive.poses.len(),
        last.x(),
        last.y(),
        distance_to_zone(&last)
    );
    assert_eq!(
        zone_cells_under_path, 0,
        "the path's center keeps off the zone's cells"
    );
    assert_eq!(
        clearance, 0.0,
        "the path's poses run along the zone's edge, its footprint over the zone"
    );
    assert!(
        matches!(drive.ended, Ended::Failed(FollowError::NoValidControl(_))),
        "no valid command ends the follow"
    );
    assert!(
        !footprint().collides_at(&grid, last),
        "the follow ends with the footprint clear of the zone: the arc check finds the zone \
         ahead"
    );
    assert!(
        distance_to_zone(&last) > 0.5,
        "the follow ends more than 0.5 m short of the zone"
    );
}

// M1c: M1b's scene with the zone's cells written into the map as lethal before inflation,
// so the zone inflates as an obstacle does (inflation_radius_m 0.55, cost_scaling_factor 10),
// and no keepout filter. Smac 2D's path keeps its center off the inscribed cells around the
// zone and pays the inflated costs beyond them: its poses come no nearer the zone than
// 0.49 m, past the padded footprint's half width of 0.30 m, and the base follows it on the
// same map to the goal in 605 cycles.
#[test]
fn a_planned_path_around_an_inflated_zone_keeps_clear_and_its_follow_reaches_the_goal() {
    let low = [1.0, -1.0];
    let high = [2.0, 1.0];
    let zone = keepout("across", low, high);
    let geometry = free_map().geometry();
    let zone_cells = keepout_mask(geometry, &[zone]).expect("a zone on the map");
    let costs = geometry
        .cells()
        .map(|cell| {
            if zone_cells.value(cell) == OccupancyValue::OCCUPIED {
                LETHAL
            } else {
                FREE
            }
        })
        .collect();
    let mut map = CostGrid::from_costs(geometry, costs).expect("a cost a cell");
    inflation().inflate(&mut map).expect("a grid to inflate");
    let start = planar(-1.0, 0.0, 0.0);
    let goal = planar(4.0, 0.0, 0.0);
    let path = plan(&map, &footprint(), start, goal, &planner_params(), &|| {
        false
    })
    .expect("a path around the zone");
    let clearance = path
        .iter()
        .map(|pose| distance_to_rectangle(low, high, *pose))
        .fold(f64::INFINITY, f64::min);
    let filters = Filters {
        map,
        zones: Vec::new(),
        override_lethal_cost: true,
        rebuild_every: 1,
    };
    let drive = drive(path.clone(), start, &filters);
    let last = *drive.poses.last().expect("a cycle ran");
    println!(
        "M1c path of {} poses, least distance of its poses from the zone {clearance:.4} m; \
         follow {:?} after {} cycles at ({:.4}, {:.4}), {:.4} m from the zone",
        path.len(),
        drive.ended,
        drive.poses.len(),
        last.x(),
        last.y(),
        distance_to_rectangle(low, high, last)
    );
    assert_eq!(drive.ended, Ended::Reached, "the base reaches the goal");
    let half_width = footprint()
        .points()
        .iter()
        .map(|p| p[1])
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        clearance > half_width && clearance < 0.55,
        "the path keeps the padded footprint off the zone, within the inflation radius: \
         {clearance} m"
    );
}

// M2: a base whose origin stands 0.3 m inside a keepout zone's edge, the override on, drives
// out along +x: it drives under the override cost until its origin leaves the zone's cells,
// where the override ends, the footprint's rear still lies over the zone, and the check of
// the footprint at the base's own pose ends the follow with no valid command. A base whose
// footprint crosses the zone with its origin 0.2 m outside ends at the first cycle the same
// way, the override off.
#[test]
fn a_base_in_a_keepout_zone_stops_once_its_origin_leaves_it() {
    let zone = keepout("block", [0.0, -1.0], [2.0, 1.0]);
    for (what, start_x, cycles) in [("origin inside", 1.7, 31), ("origin outside", 2.2, 1)] {
        let filters = Filters {
            map: free_map(),
            zones: vec![zone.clone()],
            override_lethal_cost: true,
            rebuild_every: 1,
        };
        let drive = drive(
            straight(start_x, 5.0, 0.0),
            planar(start_x, 0.0, 0.0),
            &filters,
        );
        let last = drive.poses.last().expect("a cycle ran");
        println!(
            "M2 {what}: start x {start_x} m, {} cycles, last x {:.4} m, ended {:?}",
            drive.poses.len(),
            last.x(),
            drive.ended
        );
        assert!(
            matches!(drive.ended, Ended::Failed(FollowError::NoValidControl(_))),
            "{what}: no valid command ends the follow"
        );
        assert_eq!(drive.poses.len(), cycles, "{what}: the cycles it runs");
        assert!(
            last.x() >= 2.0 && last.x() - 0.4 < 2.0,
            "{what}: it ends with its origin out of the zone and its rear over it"
        );
    }
}

// M3: a speed zone of 0.1 m/s from x = 2 m to 4 m across a straight path, the filtered grid
// and the limit rebuilt every 1, 2 and 4 cycles, the base's origin entering the zone at each
// cycle of the rebuild's period: the commands above the zone's speed once the origin lies in
// the zone's cells. The base enters at full speed, 0.2 m/s, 1 cm a cycle, from a start a
// cycle's travel further back for each phase.
#[test]
fn a_base_slows_in_a_speed_zone_at_the_next_rebuild() {
    let zone = rectangle(
        "slow",
        ZoneKind::Speed {
            max_speed_m_s: positive(ZONE_SPEED_M_S),
        },
        [2.0, -1.0],
        [4.0, 1.0],
    );
    for rebuild_every in [1, 2, 4] {
        let fast_by_phase: Vec<usize> = (0..rebuild_every)
            .map(|phase| {
                let start_x = -(phase as f64) * MAX_SPEED_M_S * CYCLE_S;
                let filters = Filters {
                    map: free_map(),
                    zones: vec![zone.clone()],
                    override_lethal_cost: true,
                    rebuild_every,
                };
                let drive = drive(
                    straight(start_x, 6.0, 0.0),
                    planar(start_x, 0.0, 0.0),
                    &filters,
                );
                assert_eq!(
                    drive.ended,
                    Ended::Reached,
                    "the base drives through the zone"
                );
                let inside: Vec<f64> = drive
                    .poses
                    .iter()
                    .zip(&drive.commands)
                    .filter(|(pose, _)| (2.0..=4.0).contains(&pose.x()))
                    .map(|(_, command)| command.linear_x())
                    .collect();
                let fast = inside
                    .iter()
                    .take_while(|&&speed| speed > ZONE_SPEED_M_S)
                    .count();
                assert!(
                    inside[fast..].iter().all(|&speed| speed <= ZONE_SPEED_M_S),
                    "once slowed, the base keeps to the zone's speed"
                );
                fast
            })
            .collect();
        println!(
            "M3 rebuilt every {rebuild_every} cycles: commands above {ZONE_SPEED_M_S} m/s after \
             the origin enters, by the entry's phase: {fast_by_phase:?}"
        );
        assert_eq!(
            fast_by_phase.iter().max(),
            Some(&(rebuild_every - 1)),
            "the base runs at full speed in the zone until the next rebuild, at most a period \
             less a cycle"
        );
        assert_eq!(
            fast_by_phase.iter().min(),
            Some(&0),
            "an entry at a rebuild slows at once"
        );
    }
}
