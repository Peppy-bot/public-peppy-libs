//! Parity with MoveIt's planning pipeline on the arm planning scenarios of the ROS
//! reference harness, of one arm and of both, at one attempt, the grippers' fingers
//! carried by the arms in both, each plan with the planner the scenario names,
//! and a plan of every chain of the robot, both of OpenArm v2's arms or SO-101's arm,
//! checking the pairs of the robot's own links that this crate's self model checks in
//! both. The committed scenarios plan at a clearance of 0: this crate
//! reproduces the recorded paths with KDL and checks the default sampler on the same
//! pose and position scenes, including each planned path's final constraints. MoveIt's collision check finds every probe
//! of each of them free; this crate refuses each start that MoveIt refuses outside a joint
//! limit or in collision; and each holds a scene of each outcome the README names. The
//! robot around a scenario's arm, either arm, holds the other arm at its zero
//! configuration. Over the scenes of a drawn set, at its clearance, which pads MoveIt's
//! links, the success rate lies within or above MoveIt's 95% interval, and the scenes both
//! plan do not show our paths worse: per scene, ours less MoveIt's, the 95% intervals of the
//! mean smallest clearances, to the scene and between the robot's own bodies, reach 0 or
//! above, and of the mean path length, on the scenes where MoveIt's path keeps the
//! clearances, 0 or below. Over a drawn set whose scenes hold path orientations,
//! MoveIt's own forward kinematics finds every probe of each rounded path of ours inside each
//! tolerance, and the tally states the share of the tolerance MoveIt's own paths reach. In every
//! scenario and every drawn set, MoveIt's kinematic constraints of each scene's goal hold at the
//! last waypoint of each path of ours, each constraint in its frame where that waypoint puts it,
//! a link of either arm among them in the hand frame scenario.

mod arm_scenes;
mod openarm_v2;

use std::collections::{BTreeMap, BTreeSet};

use chain_kinematics::{Limit, SEARCH_ITERATIONS};
#[cfg(target_arch = "x86_64")]
use control_core::path_timing::JOINT_PATH_CORNER_DEVIATION;
use hegel::TestCase;
use hegel::generators as gs;
use ros_reference::arm_planning::{Case, Held, Ours, Probed, SceneCase, SceneGoal, VoxelBox};
#[cfg(target_arch = "x86_64")]
use ros_reference::arm_planning::{MOVEIT_SUCCESS, Termination};
use statrs::distribution::{ContinuousCDF, StudentsT};

use arm_scenes::{
    MIN_SCENES, bodies_of, boxes_of, geometry, kdl_samplers, map_of, on_the_arms, plan_scene,
    probe_spacing, samplers, state,
};
#[cfg(target_arch = "x86_64")]
use arm_scenes::{Standing, joint_goal, least_self_clearance_along};
use chain_kinematics::{ChainSpec, JointSelection};
use collision_geometry::chain::ChainGeometry;
use nalgebra::{Point3, Vector3};
use robot_description::{OnShape, on_shape};
use self_collision_model::SelfCollisionModel;

use openarm_v2::{ARMS, JOINTS};

/// MoveIt's error codes of a refusal: a start outside a joint limit, a start in
/// collision, and a goal state that is not valid; and of a planned path that MoveIt's
/// own check finds invalid.
const MOVEIT_START_STATE_INVALID: i32 = -26;
const MOVEIT_START_STATE_IN_COLLISION: i32 = -10;
#[cfg(target_arch = "x86_64")]
const MOVEIT_GOAL_STATE_INVALID: i32 = -27;
#[cfg(target_arch = "x86_64")]
const MOVEIT_INVALID_MOTION_PLAN: i32 = -2;
/// The quantile of the standard normal distribution that bounds a two-sided 95%
/// interval.
const Z_95: f64 = 1.959_963_984_540_054;

/// The quantile that bounds a two-sided 95% interval from above.
const UPPER_95: f64 = 0.975;

/// The 95% interval of the mean of `values`, by Student's t at one less than their count.
fn mean_interval(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let t = StudentsT::new(0.0, 1.0, n - 1.0)
        .expect("two values or more give a t distribution")
        .inverse_cdf(UPPER_95);
    let half = t * (variance / n).sqrt();
    (mean - half, mean + half)
}

/// The fewest values `mean_interval` draws an interval from: it divides by one less than their
/// count.
const LEAST_TO_COMPARE: usize = 2;

/// The Wilson score interval of a success rate, at 95%.
fn rate_interval(successes: usize, trials: usize) -> (f64, f64) {
    let n = trials as f64;
    let p = successes as f64 / n;
    let z2 = Z_95 * Z_95;
    let center = (p + z2 / (2.0 * n)) / (1.0 + z2 / n);
    let half = Z_95 / (1.0 + z2 / n) * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    (center - half, center + half)
}

/// What the outcomes of a scene read: its case, the waypoints of our path (0 for a
/// failure), and whether its start lies below a joint's lower limit or above an upper.
#[cfg(target_arch = "x86_64")]
struct Shown<'a> {
    case: &'a SceneCase,
    waypoints: usize,
    below: bool,
    above: bool,
}

/// An outcome of a scene, by its name, and whether a scene shows it.
#[cfg(target_arch = "x86_64")]
type Outcome = (&'static str, fn(&Shown) -> bool);

/// The least distance between the robot's own bodies in a scene of a plan of every chain
/// of the robot, in this crate's self model of its plans: at its start, and, for a goal of
/// joints, at its goal and along the straight joint line between them.
#[cfg(target_arch = "x86_64")]
struct OwnDistances {
    start: f64,
    goal: Option<f64>,
    line: Option<f64>,
}

/// The [`OwnDistances`] of each scene of a scenario that plans every chain of its robot.
#[cfg(target_arch = "x86_64")]
struct OwnDistancesOf<'a>(&'a Case);

#[cfg(target_arch = "x86_64")]
impl OnShape for OwnDistancesOf<'_> {
    type Output = Vec<OwnDistances>;

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) -> Vec<OwnDistances> {
        let case = self.0;
        let standing = Standing::<N, K>::new(&case.robot, &case.arms);
        case.cases
            .iter()
            .map(|c| {
                let goal = joint_goal(&c.scene.goal);
                OwnDistances {
                    start: standing.self_clearance(&c.scene.start),
                    goal: goal.map(|goal| standing.self_clearance(goal)),
                    line: goal
                        .map(|goal| least_self_clearance_along(&standing, &c.scene.start, goal)),
                }
            })
            .collect()
    }
}

/// An outcome of a scene whose plans check the robot's own pairs, by its name, and whether
/// a scene shows it.
#[cfg(target_arch = "x86_64")]
type OwnBodyOutcome = (&'static str, fn(&SceneCase, &OwnDistances) -> bool);

/// The name of this crate's failure in `ours`, or none for a path.
fn failure(ours: &Ours) -> Option<&str> {
    match ours {
        Ours::Path { .. } => None,
        Ours::Failure { failure } => Some(failure),
    }
}

// The occupied voxels of a map, as boxes of runs along x, fill a scene's map with them
// and no other: the example scenes_from_episodes writes the map an episode's frames build
// as its scene's boxes. Each box is one whole run: no two boxes of a row touch or share a
// voxel.
#[hegel::test]
fn a_maps_voxels_as_boxes_fill_a_scenes_map_with_them(tc: TestCase) {
    // Keys -5 to 4 lie inside the map of 0.04 m voxels 0.2 m about the origin.
    let keys: Vec<[i32; 3]> = tc
        .draw(gs::vecs(gs::arrays(gs::integers::<i32>().min_value(-5).max_value(4))).max_size(60));
    let map_of_boxes = |boxes: &[VoxelBox]| map_of(0.04, 0.2, boxes);
    let voxels: Vec<VoxelBox> = keys
        .iter()
        .map(|&key| VoxelBox {
            first: key,
            last: key,
        })
        .collect();
    let map = map_of_boxes(&voxels);
    let boxes = boxes_of(&map);
    let occupied = |map: &occupancy_map::VoxelMap| -> BTreeSet<[i32; 3]> {
        map.occupied().map(|key| key.0).collect()
    };
    assert_eq!(occupied(&map), keys.iter().copied().collect());
    assert!(
        boxes
            .iter()
            .all(|b| b.first[1..] == b.last[1..] && b.first[0] <= b.last[0]),
        "each box a run along x: {boxes:?}"
    );
    let held: usize = boxes
        .iter()
        .map(|b| (b.last[0] - b.first[0] + 1) as usize)
        .sum();
    assert_eq!(held, occupied(&map).len(), "no two boxes share a voxel");
    let mut rows: Vec<&VoxelBox> = boxes.iter().collect();
    rows.sort_by_key(|b| (b.first[1], b.first[2], b.first[0]));
    assert!(
        rows.windows(2).all(|pair| {
            pair[0].first[1..] != pair[1].first[1..] || pair[0].last[0] + 1 < pair[1].first[0]
        }),
        "no two boxes of a row touch: {boxes:?}"
    );
    assert_eq!(occupied(&map_of_boxes(&boxes)), occupied(&map));
}

// The robot around a scenario's arm, the left or the right one, holds the other arm at its
// zero configuration: of the planned arm only its base link, which no joint moves, stands,
// some parts lie on the other arm's bodies, and each lies where the self model at zero
// places it, however far the planned arm stands from zero.
#[test]
fn the_robot_around_either_arm_holds_the_other_arm_at_zero() {
    let case = Case::load_all()
        .into_iter()
        .find(|case| case.name == "arm_planning_openarm_v2")
        .expect("the scenario among boxes");
    let meshes = case.robot.meshes.to_str().expect("a UTF-8 mesh directory");
    let description = &case.robot.description;
    let mut model = SelfCollisionModel::<JOINTS, ARMS>::from_description(description, meshes)
        .expect("the self model of OpenArm v2");
    let at_zero: BTreeMap<String, Vec<Point3<f64>>> = model
        .pieces_in_root(&[[0.0; JOINTS]; ARMS])
        .expect("finite joint positions")
        .into_iter()
        .map(|(link, pieces)| {
            let centers = pieces
                .iter()
                .map(|piece| piece.bounding_sphere().0)
                .collect();
            (link.to_string(), centers)
        })
        .collect();
    let start = [0.3, -0.4, 0.2, 0.9, -0.1, 0.5, 0.2];
    let [left, right] = description.arms() else {
        panic!("OpenArm v2 has two arms");
    };
    for (arm, other) in [(left, right), (right, left)] {
        let other_geometry = ChainGeometry::<JOINTS>::from_urdf(
            description.urdf(),
            meshes,
            &ChainSpec {
                base_link: Some(&other.base_link),
                tip_link: &other.grasp_link,
                joints: JointSelection::PathOrder,
            },
        )
        .expect("the other arm fits");
        let other_bodies: BTreeSet<&str> = bodies_of(&other_geometry).collect();
        let planned = std::slice::from_ref(arm);
        on_the_arms::<JOINTS, ARMS, _>(planned, &case.robot, |arms, standing| {
            let (parts, _) = standing.around(arms, &start);
            let (name, base) = (&arm.name, &arm.base_link);
            assert!(
                parts.iter().any(|part| part.link == base),
                "{name}: the planned arm's base link {base} does not stand"
            );
            let planned: BTreeSet<&str> = bodies_of(arms[0].geometry()).collect();
            for part in &parts {
                assert!(
                    !planned.contains(part.link),
                    "{name}: {} of the planned arm stands",
                    part.link
                );
            }
            assert!(
                parts.iter().any(|part| other_bodies.contains(part.link)),
                "{name}: no part of the other arm stands"
            );
            let mut given: BTreeMap<String, Vec<Point3<f64>>> = BTreeMap::new();
            for part in &parts {
                given
                    .entry(part.link.to_string())
                    .or_default()
                    .push(part.piece.bounding_sphere().0);
            }
            for (link, centers) in given {
                assert_eq!(centers, at_zero[&link], "{name}: {link}");
            }
        });
    }
}

// Each scenario's search budget, on which the reference's KDL ends each search for a goal
// state, is this crate's.
#[test]
fn each_scenario_carries_this_crates_search_budget() {
    for case in Case::load_all() {
        assert_eq!(
            case.ik_search_passes, SEARCH_ITERATIONS,
            "{}: the scenario's search budget is this crate's",
            case.name
        );
    }
}

// This crate plans, scene by scene, the answer each scenario carries for it: the paths
// the reference probed are this crate's, rounded as execute_joint_path rounds them,
// probed at the spacing this crate's arms give, against the pairs of the robot's own
// links this crate's plans check. Each scenario's plans end on its iterations, so they
// repeat. Each scenario plans in a test of its own, named as the scenario, so the
// scenarios plan in parallel.
#[cfg(target_arch = "x86_64")]
fn carries_the_paths_this_crate_plans(name: &str) {
    let case = Case::load(name);
    assert_eq!(
        case.scenes.termination,
        Termination::Iterations,
        "{name}: a committed scenario's plans end on its iterations; one ended by time runs \
         locally, as the harness README's rule 3 says"
    );
    assert_eq!(case.scenes.corner_tolerance, JOINT_PATH_CORNER_DEVIATION);
    on_shape(&case.robot.description, CarriesItsPaths(&case))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
}

/// A test of each scenario `$scenario` that it carries the paths this crate plans, and
/// [`SCENARIOS_PLANNED`], their names in order.
macro_rules! a_test_per_scenario {
    ($($scenario:ident),+ $(,)?) => {
        #[cfg(target_arch = "x86_64")]
        mod each_scenario_carries_the_paths_this_crate_plans {
            $(
                #[test]
                fn $scenario() {
                    super::carries_the_paths_this_crate_plans(stringify!($scenario));
                }
            )+
        }

        /// The scenarios that a test of each_scenario_carries_the_paths_this_crate_plans
        /// plans, in the order of their names.
        const SCENARIOS_PLANNED: &[&str] = &[$(stringify!($scenario)),+];
    };
}

a_test_per_scenario!(
    arm_planning_both_arms_hand_frame_openarm_v2,
    arm_planning_both_arms_objects_openarm_v2,
    arm_planning_both_arms_openarm_v2,
    arm_planning_both_arms_poses_openarm_v2,
    arm_planning_objects_openarm_v2,
    arm_planning_objects_so101,
    arm_planning_openarm_v2,
    arm_planning_poses_openarm_v2,
);

// Each committed arm planning scenario has a test of its own that plans it.
#[test]
fn each_scenario_has_a_test_that_plans_it() {
    assert_eq!(
        Case::names(),
        SCENARIOS_PLANNED,
        "name each arm planning scenario under ros_reference/scenarios in \
         a_test_per_scenario!, in the order of their names"
    );
}

/// That the scenario `case` carries the answers and the probe spacing this crate gives, and
/// that its plans check the pairs of the robot's own links that MoveIt's check of them
/// does.
struct CarriesItsPaths<'a>(&'a Case);

impl OnShape for CarriesItsPaths<'_> {
    type Output = ();

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) {
        let case = self.0;
        on_the_arms::<N, K, _>(&case.arms, &case.robot, |arms, standing| {
            let recorded = kdl_samplers(arms);
            let samplers = samplers(arms);
            assert_eq!(
                case.probe_spacing,
                probe_spacing::<N, D>(arms, &case.scenes),
                "{}: the scenario's probe spacing is its arms'",
                case.name
            );
            assert_eq!(
                case.checked_pairs,
                standing.checked_pairs(),
                "{}: the pairs MoveIt's collision matrix checks are those our plans check",
                case.name
            );
            for (k, c) in case.cases.iter().enumerate() {
                assert_eq!(
                    plan_scene::<N, D, K, _>(arms, standing, &recorded, &case.scenes, &c.scene)
                        .ours,
                    c.scene.ours,
                    "{} scene {k}",
                    case.name
                );
                if !matches!(c.scene.goal, SceneGoal::Joints(_)) {
                    let planned =
                        plan_scene::<N, D, K, _>(arms, standing, &samplers, &case.scenes, &c.scene);
                    assert_eq!(
                        failure(&planned.ours),
                        failure(&c.scene.ours),
                        "{} scene {k} with the default sampler",
                        case.name
                    );
                }
            }
        });
    }
}

/// Each joint's limits, of the arms of a scenario in their order.
struct LimitsOf<'a>(&'a Case);

impl OnShape for LimitsOf<'_> {
    type Output = Vec<Limit>;

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) -> Vec<Limit> {
        let case = self.0;
        case.arms
            .iter()
            .flat_map(|arm| geometry::<N>(arm, &case.robot).chain().limits())
            .collect()
    }
}

// Each scenario holds a scene of each outcome: a straight path and one with corners that
// MoveIt plans too, a path of ours where MoveIt's own fails its check, a start in a box
// and a goal in a box that both refuse, and a start below a joint's lower limit and one
// above an upper limit that both refuse. The scenarios of both arms to poses and among
// objects hold each but a path of ours where MoveIt's own fails its check: none of their
// first 200 drawn scenes, planned on the committed scenes' iterations, gives one. The
// committed outputs hold MoveIt's amd64 answers, whose outcomes the scenes were picked by,
// so the test runs on amd64.
#[cfg(target_arch = "x86_64")]
#[test]
fn each_scenario_holds_a_scene_of_each_outcome() {
    let outcomes: [Outcome; 7] = [
        ("a straight path", |s| {
            s.waypoints == 2 && s.case.moveit.status == MOVEIT_SUCCESS
        }),
        ("a path with corners", |s| {
            s.waypoints > 2 && s.case.moveit.status == MOVEIT_SUCCESS
        }),
        (MOVEIT_PATH_INVALID, |s| {
            s.waypoints >= 2 && s.case.moveit.status == MOVEIT_INVALID_MOTION_PLAN
        }),
        ("a start in a box", |s| {
            failure(&s.case.scene.ours) == Some("start_in_collision")
                && s.case.moveit.status == MOVEIT_START_STATE_IN_COLLISION
        }),
        ("a goal in a box", |s| {
            failure(&s.case.scene.ours) == Some("unreachable")
                && s.case.moveit.status == MOVEIT_GOAL_STATE_INVALID
        }),
        ("a start below a lower limit", |s| {
            s.below
                && failure(&s.case.scene.ours) == Some("start_outside_limits")
                && s.case.moveit.status == MOVEIT_START_STATE_INVALID
        }),
        ("a start above an upper limit", |s| {
            s.above
                && failure(&s.case.scene.ours) == Some("start_outside_limits")
                && s.case.moveit.status == MOVEIT_START_STATE_INVALID
        }),
    ];
    for case in Case::load_all() {
        let limits = on_shape(&case.robot.description, LimitsOf(&case))
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let shown: Vec<Shown> = case
            .cases
            .iter()
            .map(|c| Shown {
                case: c,
                waypoints: match &c.scene.ours {
                    Ours::Path { waypoints } => waypoints.len(),
                    Ours::Failure { .. } => 0,
                },
                below: c.scene.start.iter().zip(&limits).any(|(q, l)| *q < l.lo),
                above: c.scene.start.iter().zip(&limits).any(|(q, l)| *q > l.hi),
            })
            .collect();
        let moveit_path_never_invalid =
            case.arms.len() > 1 && (to_grasp_points(&case) || among_objects(&case));
        for (outcome, holds) in outcomes {
            if moveit_path_never_invalid && outcome == MOVEIT_PATH_INVALID {
                continue;
            }
            assert!(
                shown.iter().any(holds),
                "{} holds no scene of {outcome}",
                case.name
            );
        }
    }
}

// Each scenario whose plans check the robot's own pairs, both of OpenArm v2's arms or
// SO-101's arm, holds a scene of each outcome of such a plan: a start where the robot's own
// bodies meet and a goal where they meet, which both refuse, and a straight joint line from
// the start to the goal on which they meet, which both plan around; a scenario to grasp
// points holds the first two, its drawn goals holding no configuration and so no joint
// line. So the pairs of the robot's own links that this crate's self model checks, and
// MoveIt's collision matrix with them, hold both plans' bodies apart. The committed outputs
// hold MoveIt's amd64 answers, whose outcomes the scenes were picked by, so the test runs
// on amd64.
#[cfg(target_arch = "x86_64")]
#[test]
fn each_scenario_checking_the_robots_own_pairs_holds_a_scene_of_each_of_their_outcomes() {
    let outcomes: [OwnBodyOutcome; 3] = [
        ("a start where the robot's own bodies meet", |c, own| {
            own.start < 0.0
                && failure(&c.scene.ours) == Some("start_in_collision")
                && c.moveit.status == MOVEIT_START_STATE_IN_COLLISION
        }),
        ("a goal where the robot's own bodies meet", |c, own| {
            own.goal.is_some_and(|goal| goal < 0.0)
                && failure(&c.scene.ours) == Some("unreachable")
                && c.moveit.status == MOVEIT_GOAL_STATE_INVALID
        }),
        (
            "a straight joint line through the robot's own body, planned around",
            |c, own| {
                own.line.is_some_and(|line| line < 0.0)
                    && matches!(c.scene.ours, Ours::Path { .. })
                    && c.moveit.status == MOVEIT_SUCCESS
            },
        ),
    ];
    let checking: Vec<Case> = Case::load_all()
        .into_iter()
        .filter(|case| !case.checked_pairs.is_empty())
        .collect();
    for robot in ["openarm_v2", "so101"] {
        assert!(
            checking.iter().any(|case| case.name.ends_with(robot)),
            "scenarios/ holds a scenario of {robot} whose plans check the robot's own pairs"
        );
    }
    for case in checking {
        let shown = on_shape(&case.robot.description, OwnDistancesOf(&case))
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let held = if to_grasp_points(&case) {
            &outcomes[..2]
        } else {
            &outcomes[..]
        };
        for (outcome, holds) in held {
            assert!(
                case.cases.iter().zip(&shown).any(|(c, own)| holds(c, own)),
                "{} holds no scene of {outcome}",
                case.name
            );
        }
    }
}

// Each scenario plans at a clearance of 0. MoveIt's collision check finds every probe of
// every path of this crate free; this crate refuses each start that MoveIt refuses
// outside a joint limit or in collision, and MoveIt each start that this crate refuses
// outside a joint limit. The test prints how often MoveIt's check finds a probe of
// MoveIt's own paths in collision.
#[test]
fn moveit_finds_every_path_of_this_crate_free() {
    for case in Case::load_all() {
        assert_eq!(
            case.scenes.min_clearance, 0.0,
            "{}: the parity plans at a clearance of 0",
            case.name
        );
        let (mut theirs, mut colliding) = (0, 0);
        for (k, c) in case.cases.iter().enumerate() {
            let what = format!("{} scene {k}", case.name);
            if let Some(probed) = c.ours_probed {
                assert_eq!(
                    probed.collisions, 0,
                    "{what}: MoveIt finds our path in collision"
                );
            }
            let refused = match c.moveit.status {
                MOVEIT_START_STATE_INVALID => Some("start_outside_limits"),
                MOVEIT_START_STATE_IN_COLLISION => Some("start_in_collision"),
                _ => None,
            };
            if let Some(refused) = refused {
                assert_eq!(
                    failure(&c.scene.ours),
                    Some(refused),
                    "{what}: MoveIt refuses the start"
                );
            }
            if failure(&c.scene.ours) == Some("start_outside_limits") {
                assert_eq!(
                    c.moveit.status, MOVEIT_START_STATE_INVALID,
                    "{what}: MoveIt plans from outside the limits"
                );
            }
            if let Some(probed) = c.moveit.probed {
                theirs += 1;
                colliding += usize::from(probed.collisions > 0);
            }
        }
        println!(
            "{}: MoveIt's check finds {colliding} of MoveIt's {theirs} paths in collision at a \
             probe",
            case.name
        );
    }
}

/// How far past its tolerance a probe of a path of ours may read, in shares of the tolerance:
/// 1e-7 rad at a tolerance of 0.1 rad, a slack over the rounding of MoveIt's forward kinematics,
/// some 4e-15 per coordinate, and of the points of its rounded corners, 1e-12 in control_core's
/// path timing parity. The plan's own walks leave a hundredth of the tolerance for it.
const PROBE_SHARE_ROUNDING: f64 = 1e-6;

/// Holds `share`, the share of an orientation's tolerance that MoveIt's probe reads of a path of
/// ours, within the tolerance and the probe's rounding; `what` names the path.
fn assert_within_its_tolerance(what: &str, share: f64) {
    assert!(
        share <= 1.0 + PROBE_SHARE_ROUNDING,
        "{what}: our path reaches {share} of an orientation's tolerance"
    );
}

// Each path of this crate in each scenario meets its scene's goal and holds its orientations as
// MoveIt reads them, each in its frame where the probe's state puts it: MoveIt's kinematic
// constraints of the goal hold at the path's last waypoint, and MoveIt's forward kinematics finds
// every probe of the rounded path within each orientation's tolerance. The hand frame scenario
// holds the left hand's goal and orientation in the right hand's frame and the right hand's
// orientation in its wrist link's frame. The test prints how many of MoveIt's own paths meet the
// goal and the largest share of a tolerance they reach.
#[test]
fn moveit_finds_every_path_of_this_crate_at_its_goal_and_within_its_orientations() {
    for case in Case::load_all() {
        let (mut theirs, mut theirs_met, mut theirs_share) = (0, 0, 0.0_f64);
        for (k, c) in case.cases.iter().enumerate() {
            let what = format!("{} scene {k}", case.name);
            if let Some(probed) = c.ours_probed {
                assert_eq!(
                    probed.goal_met,
                    Some(true),
                    "{what}: MoveIt's goal constraints do not hold at our path's end"
                );
                if let Some(share) = probed.share_of_tolerance {
                    assert_within_its_tolerance(&what, share);
                }
            }
            if let Some(probed) = c.moveit.probed {
                theirs += 1;
                theirs_met += usize::from(probed.goal_met == Some(true));
                theirs_share = theirs_share.max(probed.share_of_tolerance.unwrap_or(0.0));
            }
        }
        println!(
            "{}: MoveIt's goal constraints hold at the end of {theirs_met} of MoveIt's {theirs} \
             paths, which reach at most {theirs_share} of an orientation's tolerance",
            case.name
        );
    }
}

/// The spare a plan keeps above its clearance from an object, 1 mm (the plan module's
/// `MIN_SPARE_M`, for a term of one moving body): a held object keeps the clearance and this
/// from an object at each checked state.
const OBJECT_SPARE_M: f64 = 1e-3;

/// The spare a plan keeps above its clearance between the robot's own bodies, 2 mm (the plan
/// module's `MIN_SPARE_M` over a pair of which both bodies move).
const OWN_BODY_SPARE_M: f64 = 2e-3;

/// Whether a scene of `case` reaches for poses or positions of the grasp points.
#[cfg(target_arch = "x86_64")]
fn to_grasp_points(case: &Case) -> bool {
    case.cases
        .iter()
        .any(|c| matches!(c.scene.goal, SceneGoal::Poses(_) | SceneGoal::Positions(_)))
}

/// Whether a scene of `case` stands among collision objects.
#[cfg(target_arch = "x86_64")]
fn among_objects(case: &Case) -> bool {
    case.cases.iter().any(|c| !c.scene.objects.is_empty())
}

/// The outcome of a path of ours where MoveIt's own fails its check.
#[cfg(target_arch = "x86_64")]
const MOVEIT_PATH_INVALID: &str = "a path where MoveIt's fails its check";

/// A group of scenes, by its name, and whether a scene belongs to it.
type Group<'a> = (&'static str, &'a dyn Fn(&SceneCase) -> bool);

/// The reach of the pose scenario's short moves: how far the drawing tool moves a short
/// move's grasp point (draw_arm_planning.py's SHORT_REACH_M).
const SHORT_REACH_M: f64 = 0.1;

/// Whether an arm of `case`'s group holds `held`.
fn held_by_an_arm_of_the_plan(held: &Held, case: &Case) -> bool {
    case.arms.iter().any(|arm| arm.grasp_link == held.link)
}

/// The mean of `values`.
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// The mean smallest distance between the robot's own bodies along `paths`, as a tally
/// writes it: none where no path holds one.
fn self_clearance(paths: &[Probed]) -> String {
    let values: Vec<f64> = paths.iter().filter_map(|p| p.self_clearance).collect();
    if values.is_empty() {
        return String::new();
    }
    format!(", self clearance {:.4}", mean(&values))
}

/// What `scenes` show: their number; this crate's paths and failures by name, and
/// MoveIt's paths and error codes; the mean smallest clearance, to the scene and between
/// the robot's own bodies where a scenario checks them, and path length of each one's
/// paths; how many of each one's paths MoveIt's check finds in collision at a probe; and
/// how many bring an object an arm holds nearer an object or a voxel than `held_within`.
fn tally(scenes: &[&SceneCase], held_within: f64) -> String {
    let mut failures: BTreeMap<&str, usize> = BTreeMap::new();
    let mut codes: BTreeMap<i32, usize> = BTreeMap::new();
    for c in scenes {
        if let Some(name) = failure(&c.scene.ours) {
            *failures.entry(name).or_default() += 1;
        }
        *codes.entry(c.moveit.status).or_default() += 1;
    }
    let ours: Vec<Probed> = scenes.iter().filter_map(|c| c.ours_probed).collect();
    let theirs: Vec<Probed> = scenes.iter().filter_map(|c| c.moveit.probed).collect();
    let mean_of = |paths: &[Probed], of: fn(&Probed) -> f64| {
        mean(&paths.iter().map(of).collect::<Vec<f64>>())
    };
    let colliding = |paths: &[Probed]| paths.iter().filter(|p| p.collisions > 0).count();
    let goal_met = |paths: &[Probed]| paths.iter().filter(|p| p.goal_met == Some(true)).count();
    let held_near = |paths: &[Probed]| {
        paths
            .iter()
            .filter(|p| p.held_clearance.is_some_and(|held| held < held_within))
            .count()
    };
    format!(
        "{} scenes; ours {} paths, failures {failures:?}, clearance {:.4}{}, length {:.3}, \
         {} in collision at a probe, {} holding an object nearer than {held_within} m, {} at \
         MoveIt's goal; MoveIt's {} paths, codes {codes:?}, clearance {:.4}{}, length {:.3}, {} \
         in collision at a probe, {} holding an object nearer than {held_within} m, {} at its \
         goal",
        scenes.len(),
        ours.len(),
        mean_of(&ours, |p| p.clearance),
        self_clearance(&ours),
        mean_of(&ours, |p| p.length),
        colliding(&ours),
        held_near(&ours),
        goal_met(&ours),
        theirs.len(),
        mean_of(&theirs, |p| p.clearance),
        self_clearance(&theirs),
        mean_of(&theirs, |p| p.length),
        colliding(&theirs),
        held_near(&theirs),
        goal_met(&theirs),
    )
}

/// Asserts that over the scenes of the drawn set in the scenario `name`, this crate's
/// success rate lies within or above MoveIt's 95% interval, and that the scenes both plan do
/// not show its paths worse than MoveIt's (`judge_per_scene`): in the smallest clearances,
/// to the scene and between the robot's own bodies where the scenario checks them, and in
/// path length. A plan holds the clearances where MoveIt's path may come nearer, which
/// lengthens ours on those scenes, so length is judged on the scenes where MoveIt's path
/// keeps the clearances (`keeps_the_clearances`). Each side's means over every path it
/// answers print beside them.
fn lies_on_its_side_of_moveits(name: &str) {
    let case = Case::load_all()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("scenarios/ holds no scenario {name}"));
    on_shape(&case.robot.description, OnItsSide(&case))
        .unwrap_or_else(|error| panic!("{}: {error}", case.name));
}

/// That the scenario `case`, a drawn set, lies on its side of MoveIt's intervals.
struct OnItsSide<'a>(&'a Case);

impl OnShape for OnItsSide<'_> {
    type Output = ();

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) {
        on_its_side::<N>(self.0);
    }
}

fn on_its_side<const N: usize>(case: &Case) {
    let scenes: &[SceneCase] = &case.cases;
    assert!(
        scenes.len() >= MIN_SCENES,
        "{}: {} scenes; the statistics need a drawn set of at least {MIN_SCENES}: \
         draw_arm_planning.py --drawn 200, run.sh, then this test",
        case.name,
        scenes.len()
    );
    println!(
        "{}: {} scenes, planner {:?}, refiner {:?}, ended by {:?}, time limit {} s, clearance {} m",
        case.name,
        scenes.len(),
        case.scenes.planner,
        case.scenes.refiner,
        case.scenes.termination,
        case.scenes.time_limit,
        case.scenes.min_clearance
    );
    let held_within = case.scenes.min_clearance + OBJECT_SPARE_M;
    let geometries: Vec<_> = case
        .arms
        .iter()
        .map(|arm| geometry::<N>(arm, &case.robot))
        .collect();
    // How far a goal's grasp point stands from the start's, the farthest of the arms', for a
    // goal of poses or of positions in the robot frame; none for a goal in a link's frame, which
    // stands where that link ends.
    let robot_frame = case.robot.description.root_link();
    let reach = |c: &SceneCase| {
        let positions: Vec<([f64; 3], &str)> = match &c.scene.goal {
            SceneGoal::Poses(poses) => poses.iter().map(|p| (p.position, &*p.frame)).collect(),
            SceneGoal::Positions(goals) => goals.iter().map(|g| (g.position, &*g.frame)).collect(),
            SceneGoal::Joints(_) => return None,
        };
        if positions.iter().any(|(_, frame)| *frame != robot_frame) {
            return None;
        }
        Some(
            positions
                .into_iter()
                .map(|(position, _)| position)
                .zip(&geometries)
                .zip(c.scene.start.as_chunks::<N>().0)
                .map(|((position, geometry), start)| {
                    (Vector3::from(position)
                        - geometry
                            .chain()
                            .root_ee_pose(&state(start))
                            .translation
                            .vector)
                        .norm()
                })
                .fold(0.0, f64::max),
        )
    };
    let held_by_the_plan = |c: &SceneCase| {
        c.scene
            .attached
            .iter()
            .any(|held| held_by_an_arm_of_the_plan(held, case))
    };
    let groups: [Group; 7] = [
        ("all", &|_| true),
        ("holding", &held_by_the_plan),
        ("not holding", &|c| !held_by_the_plan(c)),
        ("an arm off the plan holding", &|c| {
            c.scene
                .attached
                .iter()
                .any(|held| !held_by_an_arm_of_the_plan(held, case))
        }),
        ("with an allowed pair", &|c| !c.scene.allowed.is_empty()),
        ("a pose within the short reach of the start's", &|c| {
            reach(c).is_some_and(|r| r <= SHORT_REACH_M)
        }),
        ("a pose beyond it", &|c| {
            reach(c).is_some_and(|r| r > SHORT_REACH_M)
        }),
    ];
    for (group, holds) in groups {
        let kept: Vec<&SceneCase> = scenes.iter().filter(|c| holds(c)).collect();
        if !kept.is_empty() {
            println!("{}: {group}: {}", case.name, tally(&kept, held_within));
        }
    }
    let ours: Vec<Probed> = scenes.iter().filter_map(|c| c.ours_probed).collect();
    let theirs: Vec<Probed> = scenes.iter().filter_map(|c| c.moveit.probed).collect();
    assert!(
        ours.iter().all(|p| p.goal_met == Some(true)),
        "{}: MoveIt's goal constraints do not hold at the end of a path of ours",
        case.name
    );
    let (low, high) = rate_interval(theirs.len(), scenes.len());
    let rate = ours.len() as f64 / scenes.len() as f64;
    let moveit_rate = theirs.len() as f64 / scenes.len() as f64;
    println!(
        "{}: success rate ours {rate}, MoveIt's {moveit_rate} in {low}..{high}",
        case.name
    );
    assert!(
        rate >= low,
        "{}: a success rate of {rate}, below MoveIt's interval from {low}",
        case.name
    );
    let both: Vec<(Probed, Probed)> = scenes
        .iter()
        .filter_map(|c| Some((c.ours_probed?, c.moveit.probed?)))
        .collect();
    judge_per_scene(case, "clearance", Better::Higher, &both, |p| p.clearance);
    if !case.checked_pairs.is_empty() {
        judge_per_scene(case, "self clearance", Better::Higher, &both, |p| {
            p.self_clearance
                .expect("a self distance where the scenario checks pairs")
        });
    }
    let kept: Vec<(Probed, Probed)> = both
        .into_iter()
        .filter(|(_, theirs)| keeps_the_clearances(theirs, case.scenes.min_clearance))
        .collect();
    judge_per_scene(
        case,
        "length where MoveIt's path keeps the clearances",
        Better::Lower,
        &kept,
        |p| p.length,
    );
}

/// The side of a statistic of a path that is better.
#[derive(Clone, Copy)]
enum Better {
    Higher,
    Lower,
}

/// Asserts that over `pairs`, our path and MoveIt's of each scene both plan, the 95% interval
/// of the mean of ours less MoveIt's in `of` reaches 0 or its `better` side: the scenes do not
/// show ours worse. Fewer than `LEAST_TO_COMPARE` pairs give no interval, and the success rate
/// alone judges the set.
fn judge_per_scene(
    case: &Case,
    statistic: &str,
    better: Better,
    pairs: &[(Probed, Probed)],
    of: impl Fn(&Probed) -> f64,
) {
    if pairs.len() < LEAST_TO_COMPARE {
        println!(
            "{}: {statistic}: {} scenes both plan, too few to judge",
            case.name,
            pairs.len()
        );
        return;
    }
    let differences: Vec<f64> = pairs
        .iter()
        .map(|(ours, theirs)| of(ours) - of(theirs))
        .collect();
    let (low, high) = mean_interval(&differences);
    println!(
        "{}: {statistic}, ours less MoveIt's on the {} scenes both plan: {} in {low}..{high}",
        case.name,
        pairs.len(),
        mean(&differences)
    );
    let not_worse = match better {
        Better::Higher => high >= 0.0,
        Better::Lower => low <= 0.0,
    };
    assert!(
        not_worse,
        "{}: {statistic}, ours less MoveIt's in {low}..{high}: the scenes both plan show ours \
         worse",
        case.name
    );
}

/// Whether a path of MoveIt keeps the clearances a plan keeps at `min_clearance`:
/// from the scene, of the objects the arms hold from the scene, and between the robot's own
/// bodies, as `Probed` measures them unpadded. `Probed::self_clearance` also holds an object
/// against the arm that carries it, which a plan keeps 2 mm apart, so this leaves out more of
/// MoveIt's paths than the plan's clearances alone do.
fn keeps_the_clearances(path: &Probed, min_clearance: f64) -> bool {
    let from_the_scene = min_clearance + OBJECT_SPARE_M;
    path.clearance >= from_the_scene
        && path
            .held_clearance
            .is_none_or(|held| held >= from_the_scene)
        && path
            .self_clearance
            .is_none_or(|own| own >= min_clearance + OWN_BODY_SPARE_M)
}

// Over the scenes of a drawn set, of one arm or of both, among boxes of voxels, among
// collision objects or to a pose of each grasp point, this crate's success rate lies within
// or above MoveIt's 95% interval, and the scenes both plan do not show its smallest
// clearances, to the scene and between the robot's own bodies where the scenario checks them,
// or its path length worse than MoveIt's. Each statistic of a path is judged per scene on the
// scenes both plan: a scene only one side answers has no path of the other to compare with.
// A probe of MoveIt's in collision measures a clearance of -1. The committed scenes, one of
// each outcome, are too few for the intervals: each test runs on its scenario's drawn set,
// locally, as the harness README's rule 3 says, and the pull request states its tally at its
// head, for each planner, termination and clearance it ran.
#[test]
#[ignore = "statistics of a drawn set among boxes, run locally as the harness README's rule 3 says"]
fn among_boxes_the_success_rate_the_clearance_and_the_length_lie_on_their_side_of_moveits() {
    lies_on_its_side_of_moveits("arm_planning_openarm_v2");
}

#[test]
#[ignore = "statistics of a drawn set among objects, run locally as the harness README's rule 3 says"]
fn among_objects_the_success_rate_the_clearance_and_the_length_lie_on_their_side_of_moveits() {
    lies_on_its_side_of_moveits("arm_planning_objects_openarm_v2");
}

#[test]
#[ignore = "statistics of a drawn set of pose goals, run locally as the harness README's rule 3 says"]
fn among_poses_the_success_rate_the_clearance_and_the_length_lie_on_their_side_of_moveits() {
    lies_on_its_side_of_moveits("arm_planning_poses_openarm_v2");
}

#[test]
#[ignore = "statistics of a drawn set of SO-101 among objects, run locally as the harness README's rule 3 says"]
fn so101_among_objects_the_success_rate_the_clearance_and_the_length_lie_on_their_side_of_moveits()
{
    lies_on_its_side_of_moveits("arm_planning_objects_so101");
}

#[test]
#[ignore = "statistics of a drawn set of both arms among boxes, run locally as the harness README's rule 3 says"]
fn both_arms_with_boxes_the_success_rate_the_clearances_and_the_length_lie_on_their_side_of_moveits()
 {
    lies_on_its_side_of_moveits("arm_planning_both_arms_openarm_v2");
}

#[test]
#[ignore = "statistics of a drawn set of both arms among objects, run locally as the harness README's rule 3 says"]
fn both_arms_with_objects_the_success_rate_the_clearances_and_the_length_lie_on_their_side_of_moveits()
 {
    lies_on_its_side_of_moveits("arm_planning_both_arms_objects_openarm_v2");
}

#[test]
#[ignore = "statistics of a drawn set of both arms to poses, run locally as the harness README's rule 3 says"]
fn both_arms_to_poses_the_success_rate_the_clearances_and_the_length_lie_on_their_side_of_moveits()
{
    lies_on_its_side_of_moveits("arm_planning_both_arms_poses_openarm_v2");
}

/// Asserts that each path of ours in the scenario `name` keeps every orientation its scene holds,
/// as MoveIt's forward kinematics finds it along the rounded path, and prints what MoveIt's own
/// paths reach, over the scenes that hold orientations; then the tally of
/// `lies_on_its_side_of_moveits`.
fn holds_its_orientations_and_lies_on_its_side_of_moveits(name: &str) {
    let case = Case::load_all()
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("scenarios/ holds no scenario {name}"));
    let shares = |of: &dyn Fn(&SceneCase) -> Option<Probed>| -> Vec<f64> {
        case.cases
            .iter()
            .filter_map(of)
            .filter_map(|probed| probed.share_of_tolerance)
            .collect()
    };
    let held = case
        .cases
        .iter()
        .find_map(|c| c.scene.path_orientations.first())
        .unwrap_or_else(|| panic!("{name}: no scene holds an orientation"));
    println!(
        "{name}: tolerance_rad {}, MoveIt's box {:?}",
        held.tolerance_rad, held.moveit_tolerances
    );
    let ours = shares(&|c| c.ours_probed);
    let theirs = shares(&|c| c.moveit.probed);
    let largest = |values: &[f64]| values.iter().copied().fold(0.0, f64::max);
    let past = |values: &[f64]| values.iter().filter(|share| **share > 1.0).count();
    println!(
        "{name}: share of the tolerance: ours largest {} of {} paths, {} past it; MoveIt's largest {} \
         of {} paths, {} past it",
        largest(&ours),
        ours.len(),
        past(&ours),
        largest(&theirs),
        theirs.len(),
        past(&theirs)
    );
    assert_within_its_tolerance(name, largest(&ours));
    lies_on_its_side_of_moveits(name);
}

#[test]
#[ignore = "statistics of a drawn set holding a whole orientation, run locally as the harness README's rule 3 says"]
fn holding_a_whole_orientation_a_path_lies_on_its_side_of_moveits() {
    holds_its_orientations_and_lies_on_its_side_of_moveits("arm_planning_path_whole_openarm_v2");
}

#[test]
#[ignore = "statistics of a drawn set holding a free axis, run locally as the harness README's rule 3 says"]
fn holding_a_free_axis_a_path_lies_on_its_side_of_moveits() {
    holds_its_orientations_and_lies_on_its_side_of_moveits("arm_planning_path_free_openarm_v2");
}

#[test]
#[ignore = "statistics of a drawn set holding two links, run locally as the harness README's rule 3 says"]
fn holding_two_links_a_path_lies_on_its_side_of_moveits() {
    holds_its_orientations_and_lies_on_its_side_of_moveits(
        "arm_planning_path_two_links_openarm_v2",
    );
}

#[test]
#[ignore = "statistics of a drawn set of both arms each holding an orientation, run locally as the harness README's rule 3 says"]
fn both_arms_holding_whole_orientations_a_path_lies_on_its_side_of_moveits() {
    holds_its_orientations_and_lies_on_its_side_of_moveits(
        "arm_planning_both_arms_path_whole_openarm_v2",
    );
}

#[test]
#[ignore = "statistics of a drawn set of both arms each holding a free axis, run locally as the harness README's rule 3 says"]
fn both_arms_holding_free_axes_a_path_lies_on_its_side_of_moveits() {
    holds_its_orientations_and_lies_on_its_side_of_moveits(
        "arm_planning_both_arms_path_free_openarm_v2",
    );
}

#[test]
#[ignore = "statistics of a drawn set of both arms with constraints in the arms' links, run locally as the harness README's rule 3 says"]
fn both_arms_in_hand_frames_a_path_lies_on_its_side_of_moveits() {
    holds_its_orientations_and_lies_on_its_side_of_moveits(
        "arm_planning_both_arms_hand_frame_openarm_v2",
    );
}
