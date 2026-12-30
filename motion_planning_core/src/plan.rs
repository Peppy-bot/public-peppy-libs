//! Planning the path of one or more arms that a plan moves together (`Arms`): the start,
//! the goal configurations, OMPL's plan and its simplification, and the check of the path
//! the robot runs. A state of the plan holds the joints of every arm, one arm after
//! another.
//!
//! A motion is walked, and each arc of a rounded path, by conservative advancement. A
//! joint turning by an angle moves a point of a link, or of a body a link carries, a part
//! of the robot or an object, at most that angle times the joint's reach (`Arm::reach`);
//! a point rides one arm, so a motion moves it at most the largest of the arms' bounds
//! (`Arms::displacement`). Each term of the clearances, as `Surroundings` holds them, is
//! asked a clearance by `Clearances`: each link's world clearance from the map and
//! the objects, the self clearance within the robot's own body, and 0 between an
//! attached object and its carrying arm outside the object's touch links. A term has
//! `k` moving bodies: 1 for the map and the objects, which stand still, and 2 for the
//! robot's own body and for an attached object against the arm that carries it, both
//! bodies of whose pairs move. At each checked state the walk measures each term's
//! distance, and the term's spare is its distance above the clearance asked of it over
//! `k`: a step that moves no point of a link farther than the least spare of the terms
//! keeps every state up to the next checked one at the clearance asked of each term or
//! more. A step moves a point at most `MAX_STEP_M`. So:
//!
//! - A state keeps the plan's clearance of each term: the clearance asked of it plus `k`
//!   times `MIN_SPARE_M`, 1 mm from the map and the objects and 2 mm within the robot's
//!   own body and between an attached object and the arm that carries it, so that each
//!   step from it moves a point at least `MIN_SPARE_M`; a walk ends at a state that falls
//!   short of it. The voxel's size needs no inflation: a state is measured against each
//!   occupied voxel's whole box, which holds every point the voxel stands for.
//! - The robot runs a path from its measured joints, the start. A start nearer than
//!   the requested clearance to the map or to an object no arm holds is refused, as MoveIt's
//!   collision check, padded by the clearance, refuses a start in collision
//!   (START_STATE_IN_COLLISION), and so is one in contact; MoveIt pads no pair of the
//!   robot's own body. A term the start otherwise falls short of the plan's clearance of,
//!   the robot's own body, an attached object against the arm that carries it, or the map
//!   and the objects within the spare above the requested clearance, departs along the straight
//!   line from the start by the start rule until it keeps it. At each checked state the term lies no nearer than
//!   the farthest checked state before it, or than its plan clearance where that is
//!   nearer, to the rounding of the arithmetic, `ROUNDING_SLACK_M`. The start sets the
//!   term's floor: 0 from a start below the clearance asked of it, and from one at or
//!   above it that clearance, or the start's distance less `2k` times
//!   `MIN_DEPARTURE_STEP_M` and `ROUNDING_SLACK_M` where that is lower, never below 0.
//!   While the term falls short, a step moves no point farther than the term's room, the
//!   farthest checked distance above the floor, over `2k`, so between two checked states
//!   the term comes nearer by at most half its room: from a start below the clearance
//!   asked of it, it stays above half its farthest distance, so above 0; from one at
//!   least `2k` times `MIN_DEPARTURE_STEP_M` above it, above that clearance; and from one
//!   nearer above it, at most `k` times `MIN_DEPARTURE_STEP_M` below it, 0.1 mm for the
//!   map and the objects and 0.2 mm for the robot's own body. An attached object, asked
//!   to keep 0 from the arm that carries it, has a floor of 0 there and never comes
//!   nearer than 0. A motion ends where its step falls under `MIN_DEPARTURE_STEP_M`, so a
//!   start within `2k` times that above a floor of 0 takes no step. A term the start
//!   keeps the plan's clearance of, or that has risen to it, steps by its spare and keeps
//!   it, as on any run. A run whose path from the start lies on the straight line from
//!   the start to the run's end, past waypoints on it such as one a corner's repair adds
//!   to the first run, is walked by the rule from the start, and so is a walked motion
//!   whose first state lies on the straight line from the start to its end. Any other run
//!   is walked by its spare from its first state, so one that leaves a state short of the
//!   plan's clearance fails there.
//! - The planner's search checks a motion as OMPL's discrete motion check does, and
//!   MoveIt's planners with it: at the states that divide the motion into stretches of
//!   `VALID_SEGMENT_FRACTION` of the space's extent at most, by the sum of the joints'
//!   changes, each keeping the plan's clearances (`sampled`). A plan from a start short
//!   of them walks each motion as above, one from the start by the start rule (`walk`).
//!   OMPL's simplifier checks a motion in the states of the search first and walks as above
//!   only one that passes there (`simplifier_motion`), a motion that passed its walk once
//!   for all of its parts. Its first pass runs whatever the time: past the plan's deadline
//!   it begins no walk and takes a motion on those states alone, one that leaves a start
//!   short of the clearances excepted. The plan then walks the path the robot
//!   runs through the simplified path, every run and arc of it, and answers it when that
//!   passes its check, the planned path when only that one passes, and no path when
//!   neither does. MoveIt checks the simplified path at its checked states alone and
//!   answers INVALID_MOTION_PLAN when it fails.
//! - Run from the plan's start, the path keeps the clearance asked of each term as these
//!   say. Run from up to a tolerance from the start in each joint, as a robot's
//!   controller allows, it comes nearer anything near its start by at most the sum over
//!   the joints of the tolerance times the joint's reach, over the joints of both arms for
//!   a pair of two arms, as MoveIt's execution starts within its allowed start tolerance
//!   and checks nothing more.
//! - Each arc of a rounded path is walked from where it leaves a run to where it joins
//!   the next, along the path: a step of the path's length moves a point at most the step
//!   times the arc's lever, the sum over the joints of the largest share of the path's
//!   unit tangent the joint has on the arc times its reach, at most the joints' reach in
//!   their L2 norm, the largest of the arms' (`Arms::lever_along`). A state on a run is
//!   not checked: the plan walks every run of its answer, a run it joins past a waypoint
//!   it drops, one within `MIN_JOINT_CHANGE_RAD` of the one before, among them. Each
//!   planned waypoint after the start keeps the plan's clearances, so the start rule
//!   holds at no corner, and each arc keeps the plan's clearances. A corner's repair of its
//!   clearance adds waypoints at states its runs' walks check that keep the plan's
//!   clearances, the start rule's among them, so each run they split walks only states the
//!   plan walked: walked from a state it checks, a run steps as the walk stepped.
//! - A plan that holds path orientations (`crate::path_orientation`) corrects its states
//!   onto them with OMPL's projected state space, walks each motion along them, and checks
//!   each straight stretch of the walk as any motion, the walk's states inside the joints'
//!   limits. Each walk of a run or an arc walks each orientation too, so every state of the
//!   rounded path holds it. A corner whose arc breaks one gains waypoints at shares of its
//!   runs that keep the plan's clearances, and the answer's walk checks the runs they split
//!   from those states. A start or a goal that breaks one fails with no path.
//!
//! The request's deadline bounds the plan as MoveIt's allowed planning time bounds a
//! request: OMPL makes the request's attempts before it, each under all of it, each
//! sampling up to `goal_samples` goals as its planner asks for them (`Sampling`,
//! `ompl_bridge::Goals::Sampled`), ending before a sample once the deadline passes, as a
//! planner of MoveIt plans while its goal sampler samples, and its simplifier takes what
//! remains after the attempts, at most `SIMPLIFICATION_ITERATIONS` iterations, as MoveIt
//! simplifies in the allowed planning time less the plan's (moveit2 2.15.2
//! `ModelBasedPlanningContext::solve`), whatever is left of it. OMPL's simplifier runs
//! its first pass however little time it has (`PathSimplifier::simplify`, `atLeastOnce`),
//! so a planner that plans until its time ends, such as RRT*, has its path simplified
//! once, past the deadline. A corner's repair runs only before the deadline: when a
//! corner of the simplified path rounds short of the clearances once it has passed, the
//! plan answers its planned path if that passes its own check, and no path otherwise. The
//! check of the rounded path runs to its end past the deadline.
//!
//! `check_path` checks a caller's path with the same checks: each waypoint after the
//! start keeps the plan's clearances, each run keeps them as the plan's runs keep them,
//! the run from the start by the start rule, and each arc as the plan's arcs; its walks
//! end at the check's deadline.

use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use chain_kinematics::{Chain, Draws, Limit};
use control_core::path_timing::{MIN_JOINT_CHANGE_RAD, RoundedPath, distinct_joint_waypoints};
use occupancy_map::{DistanceField, VoxelMap};
use ompl_bridge::{
    CheckError, Checks, Ending, GoalSample, GoalSampling, Goals, Motion, Plan, PlanError, Planner,
    Request, SampledGoals, Space, plan,
};

use crate::arm::{ArmSet, Moving};
use crate::arms::Arms;
use crate::chomp;
use crate::clearance::{
    Clearances, Contact, HELD, LinkClearance, OWN, Overlap, Reading, Surroundings, TERMS, WORLD,
    distance_in_range,
};
use crate::goal::{Goal, GoalSampler, PlacedGoal, frame_pose_at};
use crate::path_orientation::{Holder, PathOrientation, PathOrientations, Turned};
use crate::scene::Objects;
use crate::stop::is_set;

/// The iterations the simplification of a planned path takes at most.
const SIMPLIFICATION_ITERATIONS: u32 = 1000;

/// The least spare a checked state keeps of each term, as the module says: a walk ends at
/// a state from which a step would move a point less than this. 1 mm: near a surface at
/// the clearance asked of a term the spare, and with it the step, shrinks toward 0, and
/// the floor bounds a motion's checks by its length over 1 mm.
const MIN_SPARE_M: f64 = 1e-3;

/// The farthest any point of a link moves between two checked states. 1.5 cm: a corner's
/// repair adds waypoints at states its runs' walks check, so each run of a path holds a
/// checked state within this of any point of it, and a state's distance from the map and
/// the objects is measured exactly up to the requested clearance plus this, past which a body's
/// bounding sphere bounds it.
pub const MAX_STEP_M: f64 = 0.015;

/// The share of the planning space's extent, the sum of its joints' ranges, that two
/// checked states of a motion lie apart at most while the planner searches: OMPL's default
/// `longestValidSegmentFraction` (StateSpace.cpp:93, :240), the resolution of its discrete
/// motion check, which MoveIt's planning context keeps where the planner configuration sets
/// no `longest_valid_segment_fraction` (model_based_planning_context.cpp:294-317), as the
/// reference's sets none.
const VALID_SEGMENT_FRACTION: f64 = 0.01;

/// The shortest step of a motion from a start that falls short of its clearances.
pub const MIN_DEPARTURE_STEP_M: f64 = 1e-4;

/// How many of a term's bodies a motion moves, for each of the terms `clearance` names:
/// the map and the objects stand still, and both bodies of a pair of the robot's own body,
/// or of an attached object and the arm that carries it, may move.
const MOVED: [f64; TERMS] = [1.0, 2.0, 2.0];

/// The share of each of its runs at which the first waypoints added at a corner that
/// fails its check lie from it; each failed try halves it.
const FIRST_CORNER_FRACTION: f64 = 0.25;

/// How far from a segment, in the joints' L2 norm, a point of a straight run of the
/// rounded path lies: the rounding of its interpolation.
const ON_SEGMENT_RAD: f64 = 1e-9;

/// How much nearer than the farthest checked state before it a checked state of the
/// start rule may lie: the rounding of the arithmetic, which moves a pair of links that
/// one rigid motion carries by some 1e-17 m.
const ROUNDING_SLACK_M: f64 = 1e-9;

/// What a plan keeps clear of: the map as it stood at `stamp`, and the objects of the
/// planning scene.
pub struct Scene<'a> {
    pub map: &'a VoxelMap,
    pub field: &'a DistanceField,
    /// The stamp of the last frame the map took in, in nanoseconds. It joins the
    /// request's seed for OMPL's path search and CHOMP. The goal draws use the
    /// request's seed alone, so another frame of the same map repeats the IK search.
    pub stamp: u64,
    pub objects: Objects<'a>,
}

impl<'a> Scene<'a> {
    /// The surroundings of a state in the scene at the clearance of each term of
    /// `clearances`.
    fn surroundings(&self, clearances: [f64; TERMS]) -> Surroundings<'a> {
        Surroundings::new(self.map, self.field, clearances).with_objects(self.objects)
    }
}

/// The goal of one arm of a plan: the constraints its last waypoint meets, and what finds
/// configurations of the arm meeting them.
pub struct ArmGoal<'a, const N: usize> {
    pub goal: &'a Goal,
    pub sampler: &'a dyn GoalSampler<N>,
}

/// What refines the path a plan's planner answers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Refiner {
    /// MoveIt's CHOMP, every iteration of it (`chomp::refine`), past the deadline too, each
    /// link's spheres grown by the plan's clearance: the plan answers the trajectory of least
    /// CHOMP cost that passes the plan's checks when it costs less than the planner's path,
    /// and the planner's path otherwise.
    Chomp,
}

/// The iteration bound of a plan by `planner` that its deadline ends, from the caller's
/// `bound`: none for RRT*, which shortens its path until the deadline, as MoveIt ends a
/// plan on its time alone, and `bound` for every other planner.
pub fn iteration_bound(planner: Planner, bound: NonZeroU64) -> NonZeroU64 {
    match planner {
        Planner::RrtStar => NonZeroU64::MAX,
        _ => bound,
    }
}

/// One plan of the path of the arms of a group, `N` joints each and `D` in all.
pub struct PlanRequest<'a, const N: usize, const D: usize> {
    /// Where the arms stand.
    pub start: [f64; D],
    /// How far, per joint, the start may lie outside a joint limit and still be moved
    /// onto it.
    pub start_tolerance: [f64; D],
    /// The goal of each arm, in the group's order.
    pub goals: Vec<ArmGoal<'a, N>>,
    /// The orientations every state of the path holds, fewer than `D`, in no order.
    pub path_orientations: &'a [PathOrientation<'a>],
    /// The most goals each attempt of the plan samples, as MoveIt's `max_goal_samples`
    /// bounds the goal states its goal sampler adds (`Sampling`).
    pub goal_samples: NonZeroUsize,
    pub planner: Planner,
    /// What refines the planner's path, if anything.
    pub refiner: Option<Refiner>,
    /// The instant the goal sampling, the planner's plan and its simplification end by,
    /// as the module says.
    pub deadline: Instant,
    pub max_iterations: NonZeroU64,
    /// The attempts OMPL makes, as MoveIt's `num_planning_attempts`: each from its own
    /// seed, under all the time before the deadline, their paths joined by OMPL's path
    /// hybridization.
    pub attempts: NonZeroU32,
    pub seed: u32,
    /// The world and self clearances for this request.
    pub clearances: Clearances<'a>,
    /// A flag the caller sets to end the plan, at any part of it.
    pub stop: Option<&'a AtomicBool>,
}

/// A path of the arms of a group to check, as limb_motion's execute_joint_path runs it.
pub struct CheckRequest<'a, const D: usize> {
    /// Where the arms stand.
    pub start: [f64; D],
    /// How far, per joint, the start may lie outside a joint limit and still be moved
    /// onto it, as a plan's.
    pub start_tolerance: [f64; D],
    /// The waypoints after the start, at least one, each holding every arm's joints.
    pub waypoints: &'a [[f64; D]],
    /// The world and self clearances for this request.
    pub clearances: Clearances<'a>,
    /// The instant the check ends by.
    pub deadline: Instant,
}

/// Why a check of a path gives no answer.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum CheckFailure {
    #[error("{0}")]
    Request(String),
    #[error("the check of the path ran past its deadline")]
    TimeEnded,
}

/// Why a path cannot start where it starts.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum StartFault {
    /// The joint, by its URDF name, that starts outside its limits.
    #[error(
        "{joint} starts at {position}, outside its limits {low} to {high} by more than its start tolerance {tolerance}"
    )]
    OutsideLimits {
        joint: String,
        position: f64,
        low: f64,
        high: f64,
        tolerance: f64,
    },
    /// The pair the start touches and how deep it overlaps.
    #[error("the start is in contact: {0}")]
    InCollision(Overlap),
    /// The limiting pair of a body and the map or an object, out of contact, nearer than
    /// the requested clearance at the start, and that clearance (m).
    #[error("the start keeps {reading}, inside the clearance {clearance:.4} m")]
    InsideClearance { reading: Reading, clearance: f64 },
}

/// What a check of a path finds.
#[derive(Debug, PartialEq)]
pub struct PathCheck {
    /// The most waypoints, from the first, whose path, run on its own, passes: all of
    /// them when the whole path passes, and 0 when the start or the path to the first
    /// waypoint fails.
    pub clear_waypoints: usize,
    /// The first fault along the path; `None` when the whole path passes.
    pub fault: Option<PathFault>,
}

/// A fault of a path.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum PathFault {
    #[error(transparent)]
    Start(StartFault),
    /// Waypoint `waypoint`, counted from 1 after the start, holds `joint`, by its URDF
    /// name, outside its limits.
    #[error("waypoint {waypoint} holds {joint} at {position}, outside its limits {low} to {high}")]
    OutsideLimits {
        waypoint: usize,
        joint: String,
        position: f64,
        low: f64,
        high: f64,
    },
    /// The limiting pair of each term and its physical distance and threshold.
    #[error("{place}, {details}")]
    Clearance {
        place: Place,
        details: String,
        distances: [f64; TERMS],
        clearances: [f64; TERMS],
    },
}

/// Where on a path a state falls short of its clearances, by its waypoints counted from 1
/// after the start, the start 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Place {
    /// At waypoint `k`.
    Waypoint(usize),
    /// On the run from waypoint `k` to the next.
    Run(usize),
    /// On the arc that rounds the corner at waypoint `k`.
    Corner(usize),
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Waypoint(k) => write!(f, "at waypoint {k}"),
            Self::Run(0) => write!(f, "on the run from the start"),
            Self::Run(k) => write!(f, "on the run from waypoint {k}"),
            Self::Corner(k) => write!(f, "on the corner rounded at waypoint {k}"),
        }
    }
}

/// Why a plan gives no path.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum PlanFailure {
    #[error("{0}")]
    Request(String),
    #[error(transparent)]
    Start(#[from] StartFault),
    #[error("{0}")]
    Unreachable(String),
    #[error("{0}")]
    NoPath(String),
    #[error("the plan was stopped")]
    Stopped,
    #[error(transparent)]
    Planner(#[from] PlanError),
}

/// Plans `request` for `arms` around `scene`: the waypoints of a path from the start to
/// a state at which each arm meets its goal, whose rounded path, as execute_joint_path
/// rounds it, keeps its clearance.
///
/// # Panics
///
/// When `request` holds a goal for other than each arm of `arms`, or a path orientation of
/// an arm outside them, or a target or a path orientation in a frame of an arm outside them.
pub fn plan_path<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    scene: &Scene,
    request: &PlanRequest<N, D>,
) -> Result<Vec<[f64; D]>, PlanFailure> {
    let count = arms.arms().len();
    assert_eq!(
        request.goals.len(),
        count,
        "a plan holds one goal for each arm"
    );
    let referenced = (request.goals.iter())
        .flat_map(|goal| goal.goal.referenced_arms())
        .chain((request.path_orientations.iter()).flat_map(|held| {
            let holder = match held.holder {
                Holder::Arm(arm) => Some(arm),
                Holder::Standing(_) => None,
            };
            holder.into_iter().chain(held.target.reference.arm())
        }));
    assert_frames_in_group(referenced, count);
    distances_in_range(arms, request.clearances, &request.start_tolerance)
        .map_err(PlanFailure::Request)?;
    let start = start_clear(
        arms,
        scene,
        &request.start,
        &request.start_tolerance,
        request.clearances,
    )?;
    let orientations = PathOrientations::new(arms, request.path_orientations, &start)?;
    if let Some(apart) = (request.goals.iter().enumerate())
        .find_map(|(k, goal)| orientations.goal_apart(k, goal.goal))
    {
        return Err(PlanFailure::NoPath(apart));
    }
    let deadline = request.deadline;
    let checks = PathChecks::new(arms, scene, start, request.clearances)
        .holding(orientations)
        .walking_until(deadline);
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(PlanFailure::NoPath(format!(
            "the deadline passed before {} planned",
            request.planner
        )));
    }
    let answer = plan_to_sampled_goals(arms, scene, &checks, request, &start, remaining)?;
    let (Some(planned), Some(simplification)) = (answer.path, answer.simplified) else {
        let ended = match answer.ended_by {
            Ending::IterationBound => format!(" within {} iterations", request.max_iterations),
            Ending::TimeLimit => " by its deadline".to_string(),
            Ending::Returned | Ending::Stopped => String::new(),
        };
        return Err(PlanFailure::NoPath(format!(
            "{} found no path{ended}, keeping {}{}",
            request.planner,
            checks.plan_clearance(),
            checks.orientations.kept()
        )));
    };
    let path = answer_of(
        &checks,
        &planned,
        &simplification.path,
        deadline,
        request.stop,
    )?;
    match request.refiner {
        None => Ok(path),
        Some(Refiner::Chomp) => refined(arms, scene, &checks, request, path),
    }
}

/// The answer of a plan whose planner found `planned` and simplified it to `simplified`,
/// as the module says: the simplified path's when the path the robot runs through it
/// passes its check, and the planned path's when only that one passes.
fn answer_of<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    planned: &[Vec<f64>],
    simplified: &[Vec<f64>],
    deadline: Instant,
    stop: Option<&AtomicBool>,
) -> Result<Vec<[f64; D]>, PlanFailure> {
    answered(checks, simplified, Some(deadline), stop).or_else(|failure| match failure {
        PlanFailure::NoPath(_) if planned != simplified => {
            answered(checks, planned, Some(deadline), stop)
        }
        other => Err(other),
    })
}

/// The answer of a plan that refines its planner's `path` with CHOMP, as [`Refiner::Chomp`]
/// says: CHOMP walks each trajectory as the plan answers a path, its corners repaired to
/// their end, so its answer passes the same checks whatever the time. CHOMP draws from the
/// plan's seed joined with the map's stamp, and runs its iterations to their end, past the
/// deadline when the planner leaves it none, as MoveIt's CHOMP plans by its own limit; a stop
/// ends the plan.
fn refined<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    scene: &Scene,
    checks: &PathChecks<N, D>,
    request: &PlanRequest<N, D>,
    path: Vec<[f64; D]>,
) -> Result<Vec<[f64; D]>, PlanFailure> {
    let with_obstacles = chomp::field_with_obstacles(scene);
    let field = with_obstacles.as_ref().unwrap_or(scene.field);
    let seed = u64::from(mixed_seed(request.seed, scene.stamp).get());
    let refinement = chomp::refine(
        arms,
        field,
        &path,
        request.clearances,
        seed,
        || is_set(request.stop),
        |waypoints| answered(checks, &vectors(waypoints), None, request.stop).ok(),
    );
    if is_set(request.stop) {
        return Err(PlanFailure::Stopped);
    }
    Ok(refinement.unwrap_or(path))
}

/// The answer of a plan whose planner found `path`: its waypoints, the waypoints added
/// near its corners among them, when the path the robot runs through them passes its
/// check, or why it does not. A corner's repair runs only before `deadline`, when there is
/// one. A set `stop` ends the check before its next run or corner.
fn answered<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    path: &[Vec<f64>],
    deadline: Option<Instant>,
    stop: Option<&AtomicBool>,
) -> Result<Vec<[f64; D]>, PlanFailure> {
    let waypoints: Vec<[f64; D]> = path
        .iter()
        .map(|state| {
            state
                .as_slice()
                .try_into()
                .expect("a state of the arms' space")
        })
        .collect();
    let distinct = distinct_joint_waypoints(&waypoints);
    let kept = if checks.orientations.is_empty() {
        distinct
    } else {
        without_straight_waypoints(&distinct)
    };
    let answer = rounded_clear(checks, &kept, deadline, stop)?;
    let turning = first_turning_run(checks, &answer, &|| is_set(stop))
        .map_err(|Ended| PlanFailure::Stopped)?;
    if let Some((k, turned)) = turning {
        return Err(PlanFailure::NoPath(format!(
            "the planned path falls short {}; send a wider tolerance_rad",
            checks.turned(Place::Run(k), &turned)
        )));
    }
    match first_failing_run(checks, &answer, &|| is_set(stop)) {
        Err(Ended) => Err(PlanFailure::Stopped),
        Ok(None) => Ok(answer),
        Ok(Some((k, broken))) => Err(PlanFailure::NoPath(format!(
            "the planned path falls short {}",
            checks.fault(Place::Run(k), broken.state)
        ))),
    }
}

/// `waypoints` without each that lies on the straight segment from the waypoint kept before
/// it to the one after it: a walk along a path orientation spaces waypoints along each
/// stretch the correction leaves straight, which the robot runs as one.
fn without_straight_waypoints<const D: usize>(waypoints: &[[f64; D]]) -> Vec<[f64; D]> {
    let Some((first, rest)) = waypoints.split_first() else {
        return Vec::new();
    };
    let mut kept = vec![*first];
    for (k, at) in rest.iter().enumerate() {
        let before = kept.last().expect("the first waypoint is kept");
        if !rest
            .get(k + 1)
            .is_some_and(|next| on_segment(at, before, next))
        {
            kept.push(*at);
        }
    }
    kept
}

/// Checks the path of `request` for `arms` around `scene` with the checks of a plan's
/// answer, as the module says: the start inside its limits by its tolerance and out of
/// contact, each waypoint inside the joint limits and, after the start, at the plan's
/// clearances, each run as the plan walks the runs of its answer, the first from the
/// start by the start rule, and each arc of the rounded path as the plan walks its arcs.
/// The walks follow the run into the first waypoint outside a limit up to where it leaves
/// the limits, and go no farther. The fault nearest the start along the path leaves the
/// waypoints before it passing:
/// one on the run from a waypoint, or on the corner rounded at it, the waypoints up to
/// that one, the start counted as waypoint 0; one at a waypoint, those before it. A walk
/// of a run or a corner that starts past the deadline ends the check.
pub fn check_path<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    scene: &Scene,
    request: &CheckRequest<D>,
) -> Result<PathCheck, CheckFailure> {
    check_path_until(arms, scene, request, &|| Instant::now() >= request.deadline)
}

/// `check_path`, its walks of a run or a corner ended once `ended` holds before them, in
/// place of `request`'s deadline.
pub(crate) fn check_path_until<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    scene: &Scene,
    request: &CheckRequest<D>,
    ended: &dyn Fn() -> bool,
) -> Result<PathCheck, CheckFailure> {
    distances_in_range(arms, request.clearances, &request.start_tolerance)
        .map_err(CheckFailure::Request)?;
    if request.waypoints.is_empty() {
        return Err(CheckFailure::Request(
            "the path holds no waypoint after its start: give one or more".to_string(),
        ));
    }
    let start = match start_clear(
        arms,
        scene,
        &request.start,
        &request.start_tolerance,
        request.clearances,
    ) {
        Ok(start) => start,
        Err(fault) => {
            return Ok(PathCheck {
                clear_waypoints: 0,
                fault: Some(PathFault::Start(fault)),
            });
        }
    };
    let checks = PathChecks::new(arms, scene, start, request.clearances);
    let limits = arms.limits();
    let path: Vec<[f64; D]> = std::iter::once(start)
        .chain(
            request
                .waypoints
                .iter()
                .map(|waypoint| as_targets(&limits, waypoint)),
        )
        .collect();
    // Each fault with the waypoints its path leaves passing, and its rank among the
    // faults that leave as many: a corner's arc comes before the rest of the run from its
    // waypoint, and that run before the waypoint it ends at. The walks follow the run
    // into the first waypoint outside a limit up to where it leaves the limits, so a
    // fault the arms meet on their way there comes first.
    let outside = first_outside_limits(arms, &path);
    let (inside, walked) = match &outside {
        None => (path.as_slice(), path.clone()),
        Some((k, _)) => {
            let leaving = where_it_leaves_the_limits(arms, &path[k - 1], &path[*k]);
            (&path[..*k], [&path[..*k], &[leaving]].concat())
        }
    };
    let walked = walked.as_slice();
    let outside = outside.map(|(k, fault)| (k - 1, 2, fault));
    let short = first_short_waypoint(&checks, inside)
        .map(|(k, state)| (k - 1, 2, checks.fault(Place::Waypoint(k), state)));
    let on_run = first_failing_run(&checks, walked, ended)
        .map_err(|Ended| CheckFailure::TimeEnded)?
        .map(|(k, broken)| (k, 1, checks.fault(Place::Run(k), broken.state)));
    let on_corner = first_failing_probe(&checks, &RoundedPath::joint_path(&vectors(walked)), ended)
        .map_err(|Ended| CheckFailure::TimeEnded)?
        .map(|(k, broken)| (k, 0, checks.fault(Place::Corner(k), broken.state)));
    let first = [outside, short, on_run, on_corner]
        .into_iter()
        .flatten()
        .min_by_key(|(passing, rank, _)| (*passing, *rank));
    Ok(match first {
        None => PathCheck {
            clear_waypoints: request.waypoints.len(),
            fault: None,
        },
        Some((passing, _, fault)) => PathCheck {
            clear_waypoints: passing,
            fault: Some(fault),
        },
    })
}

pub(crate) fn distances_in_range<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    clearances: Clearances<'_>,
    start_tolerance: &[f64; D],
) -> Result<(), String> {
    distance_in_range("world_clearance_m", clearances.world)?;
    distance_in_range("self_clearance_m", clearances.own)?;
    LinkClearance::validate(clearances.links)?;
    for link in clearances.links {
        let name = &link.link_name;
        let moves = arms.arms().iter().any(|arm| {
            let chain = arm.geometry().chain();
            let tree = chain.tree();
            tree.link_index(name).is_some_and(|index| {
                tree.path_to(index)
                    .iter()
                    .any(|&j| tree.joint(j).name == chain.joint_name(0))
            })
        });
        if !moves {
            return Err(format!(
                "link_clearances names {name:?}. Use a link of a requested arm from describe_arms"
            ));
        }
    }
    start_tolerance
        .iter()
        .try_for_each(|&t| distance_in_range("a start tolerance", t))
}

/// The start a plan or a check of `arms` takes from `start`: each arm's joints inside its
/// joint limits by `tolerance`, the arms in the group's order, out of contact with the map,
/// the objects and the robot's own body, and the requested clearance or farther from the map and
/// the objects, as MoveIt's collision check, padded by the clearance, refuses a start in
/// collision.
pub(crate) fn start_clear<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    scene: &Scene,
    start: &[f64; D],
    tolerance: &[f64; D],
    clearances: Clearances<'_>,
) -> Result<[f64; D], StartFault> {
    let inside = arms
        .arms()
        .iter()
        .enumerate()
        .map(|(k, arm)| {
            start_inside_limits(
                arm.geometry().chain(),
                &Arms::<N, D>::slice(start, k),
                &Arms::<N, D>::slice(tolerance, k),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let start = Arms::<N, D>::join(&inside);
    if let Some(overlap) = scene.surroundings([0.0; TERMS]).contact(arms, &start) {
        return Err(StartFault::InCollision(overlap));
    }
    let surroundings =
        Surroundings::for_request(scene.map, scene.field, clearances).with_objects(scene.objects);
    if let Some(reading) = surroundings.nearest_in_the_world(arms, &start) {
        let clearance = surroundings.threshold(&reading, WORLD);
        if reading.distance < clearance {
            return Err(StartFault::InsideClearance { reading, clearance });
        }
    }
    Ok(start)
}

/// `waypoint` as execute_joint_path runs it: each joint at most
/// [`TARGET_SLACK`](chain_kinematics::TARGET_SLACK) outside
/// its limit at the limit ([`Limit::take_target`]), and each other joint where it is.
fn as_targets<const D: usize>(limits: &[Limit; D], waypoint: &[f64; D]) -> [f64; D] {
    std::array::from_fn(|i| limits[i].take_target(waypoint[i]).unwrap_or(waypoint[i]))
}

/// The first waypoint of `path`, the start first, that holds a joint outside the limits of
/// `arms`' chains, by its index, and the fault.
fn first_outside_limits<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    path: &[[f64; D]],
) -> Option<(usize, PathFault)> {
    let limits = arms.limits();
    path.iter().enumerate().skip(1).find_map(|(k, q)| {
        let joint = (0..D).find(|&i| !(limits[i].lo..=limits[i].hi).contains(&q[i]))?;
        Some((
            k,
            PathFault::OutsideLimits {
                waypoint: k,
                joint: arms.joint_name(joint).to_string(),
                position: q[joint],
                low: limits[joint].lo,
                high: limits[joint].hi,
            },
        ))
    })
}

/// The state where the straight run from `from`, inside the joint limits of `arms`'
/// chains, to `to`, outside them, leaves them: the first limit it crosses, held on it. A
/// `to` with a value that is not finite leaves them at `from`.
fn where_it_leaves_the_limits<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    from: &[f64; D],
    to: &[f64; D],
) -> [f64; D] {
    let limits = arms.limits();
    let share = (0..D)
        .filter(|&i| !(limits[i].lo..=limits[i].hi).contains(&to[i]))
        .map(|i| {
            let bound = if to[i] > limits[i].hi {
                limits[i].hi
            } else {
                limits[i].lo
            };
            ((bound - from[i]) / (to[i] - from[i])).max(0.0)
        })
        .fold(1.0, f64::min);
    if share == 0.0 {
        return *from;
    }
    let leaving = toward(from, to, share);
    std::array::from_fn(|i| leaving[i].clamp(limits[i].lo, limits[i].hi))
}

/// The floor a start `distance` meters from the bodies of a term asked to keep `asked`,
/// with `moved` moving bodies, sets, as the module says.
fn floor_of(distance: f64, asked: f64, moved: f64) -> f64 {
    if distance < asked {
        return 0.0;
    }
    asked
        .min(distance - 2.0 * moved * (MIN_DEPARTURE_STEP_M + ROUNDING_SLACK_M))
        .max(0.0)
}

/// One seed from `seed` and `stamp`: the bits of both mixed, never zero.
fn mixed_seed(seed: u32, stamp: u64) -> NonZeroU32 {
    let mut draws = Draws::new(u64::from(seed) ^ stamp.rotate_left(32));
    let mixed = (draws.next_bits() >> 32) as u32;
    NonZeroU32::new(mixed).unwrap_or(NonZeroU32::MIN)
}

/// `start`, each joint outside the limits of `chain` by no more than its tolerance moved
/// onto the limit; a start farther out is refused. A plan and a check start where this
/// puts them, and a caller asks it before it takes a request.
pub fn start_inside_limits<const N: usize>(
    chain: &Chain<N>,
    start: &[f64; N],
    tolerance: &[f64; N],
) -> Result<[f64; N], StartFault> {
    let limits = chain.limits();
    (0..N)
        .map(|i| {
            let (low, high) = (limits[i].lo, limits[i].hi);
            let position = start[i];
            if !(low - tolerance[i]..=high + tolerance[i]).contains(&position) {
                return Err(StartFault::OutsideLimits {
                    joint: chain.joint_name(i).to_string(),
                    position,
                    low,
                    high,
                    tolerance: tolerance[i],
                });
            }
            Ok(position.clamp(low, high))
        })
        .collect::<Result<Vec<f64>, _>>()
        .map(|values| values.try_into().expect("one value per joint"))
}

/// OMPL's plan of `request` from `start` around `scene` under `checks`, `remaining` before the
/// request's deadline, whose attempts each sample the states at which each arm meets its goal and
/// that keep their clearance as their planners ask (`PlanGoals`), the plan's clearance check
/// deciding inside each sample; or why it has none: no sample found a goal, or the stop flag
/// was set. Each turn of a sample judges the whole state from a start that keeps its
/// clearances, as MoveIt's validity callback does, and from a start nearer than the plan's
/// clearance, which the start rule plans from, the pairs `Moving::Arm` names of the turn's
/// arm. Once a sample of any attempt has found a goal, an attempt that found none answers no
/// path, whichever attempt it is. An attempt of a plan that holds orientations samples each goal
/// alone after each sample that misses (`GoalsAlone`), so that a plan with no goal says which of
/// the two the caller may change: a state of the goals alone is no path, and none is
/// unreachable, as a plan that holds nothing answers.
fn plan_to_sampled_goals<const N: usize, const D: usize>(
    arms: &Arms<N, D>,
    scene: &Scene,
    checks: &PathChecks<N, D>,
    request: &PlanRequest<N, D>,
    start: &[f64; D],
    remaining: Duration,
) -> Result<Plan, PlanFailure> {
    let deadline = request.deadline;
    let ended = || Instant::now() >= deadline || is_set(request.stop);
    // The rejections of states that fall short of the clearances in the pairs a turn
    // judges: how many, and the state that falls short least, with those pairs.
    let short = Mutex::new((0_usize, None::<([f64; D], Moving, f64)>));
    // The rejections of states clear of collisions that lie past a path orientation's
    // allowed angle: how many, and the one nearest it.
    let turned = Mutex::new((0_usize, None::<Turned>));
    let start_keeps = !checks.start_short.contains(&true);
    let moving_of = |turn: Moving| if start_keeps { Moving::All } else { turn };
    let clear_of_bodies = |q: &[f64; D], turn: Moving| {
        let moving = moving_of(turn);
        if checks.surroundings.clear_moving(arms, q, moving) {
            return true;
        }
        let shortfall = checks.shortfall(q, moving);
        let mut short = short.lock().unwrap_or_else(PoisonError::into_inner);
        short.0 += 1;
        if short.1.is_none_or(|(_, _, least)| shortfall < least) {
            short.1 = Some((*q, moving, shortfall));
        }
        false
    };
    let clear = |q: &[f64; D], turn: Moving| {
        if !clear_of_bodies(q, turn) {
            return false;
        }
        let Some(past) = checks.orientations.past_allowed(q, turn) else {
            return true;
        };
        let mut turned = turned.lock().unwrap_or_else(PoisonError::into_inner);
        turned.0 += 1;
        if turned.1.is_none_or(|nearest| past.error < nearest.error) {
            turned.1 = Some(past);
        }
        false
    };
    let recording: Vec<Recording<N>> = request
        .goals
        .iter()
        .map(|goal| Recording {
            sampler: goal.sampler,
            found: AtomicBool::new(false),
        })
        .collect();
    let held_goals: Vec<Goal> = request
        .goals
        .iter()
        .enumerate()
        .map(|(k, goal)| goal.goal.holding(&checks.orientations.targets_of(k)))
        .collect();
    let goals: Vec<ArmGoal<N>> = held_goals
        .iter()
        .zip(&recording)
        .map(|(goal, sampler)| ArmGoal { goal, sampler })
        .collect();
    let goals_alone: Vec<ArmGoal<N>> = (request.goals.iter())
        .zip(&recording)
        .map(|(goal, sampler)| ArmGoal {
            goal: goal.goal,
            sampler,
        })
        .collect();
    let found_a_goal = AtomicBool::new(false);
    let goals_alone_found = AtomicBool::new(false);
    let sampled = PlanGoals {
        goals: &goals,
        arms,
        start: *start,
        goal_samples: request.goal_samples,
        seed: u64::from(request.seed),
        ended: &ended,
        valid: &clear,
        found_a_goal: &found_a_goal,
        goals_alone: (!checks.orientations.is_empty()).then_some(GoalsAlone {
            goals: &goals_alone,
            valid: &clear_of_bodies,
            found: &goals_alone_found,
        }),
    };
    let bounds: Vec<(f64, f64)> = arms.limits().iter().map(|l| (l.lo, l.hi)).collect();
    let space = Space::new(&bounds).map_err(|e| PlanFailure::NoPath(e.to_string()))?;
    let answer = match plan(
        &Request {
            planner: request.planner,
            space: &space,
            start,
            goals: Goals::Sampled(&sampled),
            time_limit: remaining,
            iterations: request.max_iterations,
            seed: mixed_seed(request.seed, scene.stamp),
            attempts: request.attempts,
            simplification: NonZeroU32::new(SIMPLIFICATION_ITERATIONS),
            simplification_time: Duration::ZERO,
            projection: checks.orientations.projection(),
            stop: request.stop,
        },
        checks,
    ) {
        Err(PlanError::InvalidGoal) => Plan {
            path: None,
            simplified: None,
            ended_by: Ending::Returned,
        },
        Err(failure) => return Err(failure.into()),
        Ok(answer) => answer,
    };
    if is_set(request.stop) {
        return Err(PlanFailure::Stopped);
    }
    if found_a_goal.load(Ordering::Relaxed) {
        return Ok(answer);
    }
    let several = arms.arms().len() > 1;
    let more_time = if Instant::now() >= deadline {
        "; the deadline ended the sampling, and more time may find a goal"
    } else {
        ""
    };
    let (past_allowed, nearest) = turned.into_inner().unwrap_or_else(PoisonError::into_inner);
    if let Some(nearest) = nearest {
        let (link, tolerance) = checks.orientations.named(nearest.orientation);
        return Err(PlanFailure::NoPath(format!(
            "the goal sampling found {past_allowed} configurations that meet the goal clear of \
             collisions, each breaking a path orientation; the nearest holds {link} {:.4} rad \
             from it, and a goal stands within {:.4} rad of its tolerance_rad {tolerance:.4}; \
             send a goal nearer it or a wider tolerance_rad{more_time}",
            nearest.error,
            checks.orientations.allowed(nearest.orientation)
        )));
    }
    if goals_alone_found.load(Ordering::Relaxed) {
        return Err(PlanFailure::NoPath(format!(
            "the goal can be met, and the goal sampling found no configuration of it that keeps \
             the path orientations of {}; send a goal nearer them or a wider tolerance_rad{more_time}",
            checks.orientations.links()
        )));
    }
    let (rejections, least_short) = short.into_inner().unwrap_or_else(PoisonError::into_inner);
    let Some((least_short, moving, _)) = least_short else {
        let of = sampling_order(&goals, &arms.names())
            .into_iter()
            .find(|k| !recording[*k].found.load(Ordering::Relaxed))
            .filter(|_| several)
            .map_or(String::new(), |k| format!(" of {}", arms.arms()[k].name()));
        // No attempt tried a candidate: each ended at its first bound.
        let samples = SampleLimit::new(&goals).attempts();
        return Err(PlanFailure::Unreachable(format!(
            "inverse kinematics found no configuration{of} that meets the goal in {samples} goal samples or by the deadline{more_time}"
        )));
    };
    let tried = if several {
        "states of the arms"
    } else {
        "configurations that meet the goal"
    };
    Err(PlanFailure::Unreachable(format!(
        "the goal sampling rejected {rejections} {tried}, each nearer than {}; the one that falls short least has {}{more_time}",
        checks.plan_clearance(),
        checks.short_of(&least_short, moving)
    )))
}

/// Each goal of a plan that holds orientations without them. An attempt samples them after each
/// sample of its own that misses, until a sample of either finds a state, so a plan whose goal
/// its first samples find samples nothing more.
struct GoalsAlone<'p, const N: usize, const D: usize> {
    goals: &'p [ArmGoal<'p, N>],
    valid: &'p (dyn Fn(&[f64; D], Moving) -> bool + Sync),
    /// Whether a sample of an attempt has found a state of them.
    found: &'p AtomicBool,
}

/// The goals of a plan's attempts, each attempt sampling its own (`Sampling`): attempt 0 from
/// `seed`, as `sample_goals` samples from it, and each other from the seeds after those of
/// the attempts before it, one for each arm.
struct PlanGoals<'p, const N: usize, const D: usize> {
    goals: &'p [ArmGoal<'p, N>],
    /// The arms of the group: their chains place the frames the goals' targets are in, and
    /// their names order their samples.
    arms: &'p Arms<'p, N, D>,
    start: [f64; D],
    goal_samples: NonZeroUsize,
    seed: u64,
    ended: &'p (dyn Fn() -> bool + Sync),
    valid: &'p (dyn Fn(&[f64; D], Moving) -> bool + Sync),
    /// Whether a sample of an attempt has found a goal.
    found_a_goal: &'p AtomicBool,
    goals_alone: Option<GoalsAlone<'p, N, D>>,
}

impl<const N: usize, const D: usize> SampledGoals for PlanGoals<'_, N, D> {
    fn sampling(&self, attempt: u32) -> Box<dyn GoalSampling + '_> {
        let seed = self.seed + u64::from(attempt) * self.goals.len() as u64;
        Box::new(AttemptSampling {
            // Each attempt keeps its own bound, so that its samples depend on
            // its own draws alone and the plan repeats.
            limit: SampleLimit::new(self.goals),
            sampling: Sampling::new(
                self.goals,
                self.arms,
                &self.start,
                self.goal_samples,
                seed,
                self.ended,
                self.valid,
            ),
            found_a_goal: self.found_a_goal,
            alone: self.goals_alone.as_ref().map(|alone| {
                let sampling = Sampling::new(
                    alone.goals,
                    self.arms,
                    &self.start,
                    NonZeroUsize::MIN,
                    seed,
                    self.ended,
                    alone.valid,
                );
                (sampling, alone.found)
            }),
        })
    }
}

/// The goal sampling of one attempt of a plan.
struct AttemptSampling<'p, const N: usize, const D: usize> {
    limit: SampleLimit,
    sampling: Sampling<'p, N, D>,
    found_a_goal: &'p AtomicBool,
    /// The sampling of the goals alone, and whether a sample of an attempt has found a state.
    alone: Option<(Sampling<'p, N, D>, &'p AtomicBool)>,
}

impl<const N: usize, const D: usize> AttemptSampling<'_, N, D> {
    /// One sample of the goals alone, while no sample of either has found a state.
    fn sample_goals_alone(&mut self) {
        let Some((alone, found)) = self.alone.as_mut() else {
            return;
        };
        if self.found_a_goal.load(Ordering::Relaxed) || found.load(Ordering::Relaxed) {
            return;
        }
        if matches!(alone.sample(&self.limit), Sampled::Goal(_)) {
            found.store(true, Ordering::Relaxed);
        }
    }
}

impl<const N: usize, const D: usize> GoalSampling for AttemptSampling<'_, N, D> {
    fn sample(&mut self, goal: &mut [f64]) -> Result<GoalSample, CheckError> {
        Ok(match self.sampling.sample(&self.limit) {
            Sampled::Goal(found) => {
                self.found_a_goal.store(true, Ordering::Relaxed);
                goal.copy_from_slice(&found);
                GoalSample::Found
            }
            Sampled::Missed => {
                self.sample_goals_alone();
                GoalSample::Missed
            }
            Sampled::Ended => GoalSample::Ended,
        })
    }
}

/// An arm's goal sampler that records whether it found a configuration.
struct Recording<'a, const N: usize> {
    sampler: &'a dyn GoalSampler<N>,
    found: AtomicBool,
}

impl<const N: usize> GoalSampler<N> for Recording<'_, N> {
    fn sample_from(
        &self,
        goal: &PlacedGoal,
        working: &[f64; N],
        attempts: usize,
        draws: &mut Draws,
        valid: &dyn Fn(&[f64; N]) -> bool,
    ) -> Option<[f64; N]> {
        let found = self
            .sampler
            .sample_from(goal, working, attempts, draws, valid);
        if found.is_some() {
            self.found.store(true, Ordering::Relaxed);
        }
        found
    }
}

/// The attempts of each goal sample: MoveIt's `max_state_sampling_attempts` default
/// (moveit2 2.15.2 planning_context_manager.cpp:259), the attempts its
/// `ConstrainedGoalSampler` gives its constraint sampler
/// (constrained_goal_sampler.cpp:137).
const MAX_STATE_SAMPLING_ATTEMPTS: usize = 4;

/// MoveIt's `max_goal_sampling_attempts` default (planning_context_manager.cpp:260), which
/// bounds the goal samples in a row that find no goal, as `Sampling` says.
const MAX_GOAL_SAMPLING_ATTEMPTS: usize = 1000;

/// The most samples of a pose goal before any configuration reaches the validity
/// check of the last arm or fails an earlier check. On 2177 reachable goals of a
/// seven-joint arm, each of three seeds found a configuration in one sample. Of
/// 175 harder goals known to have a solution, 93 succeeded on all three seeds in
/// one sample, 147 in 24 and 151 in 48. On 128 goals with no solution, 48 samples
/// took a median of 0.28 s. An empty search cannot prove infeasibility.
const MAX_EMPTY_IK_SAMPLES: usize = 48;

/// An attempt's evidence that IK found a candidate, including its sampling of the
/// goals alone when the plan holds orientations. Each attempt keeps its own, so its
/// samples depend on its own draws alone. A rejection can happen inside a sample
/// that returns no configuration at all.
struct SampleLimit(AtomicUsize);

impl SampleLimit {
    fn new<const N: usize>(goals: &[ArmGoal<'_, N>]) -> Self {
        let limit = if goals.iter().any(|arm| !arm.goal.names_joints()) {
            MAX_EMPTY_IK_SAMPLES
        } else {
            MAX_GOAL_SAMPLING_ATTEMPTS
        };
        Self(AtomicUsize::new(limit))
    }

    fn attempts(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }

    fn candidate(&self) {
        self.0.store(MAX_GOAL_SAMPLING_ATTEMPTS, Ordering::Relaxed);
    }
}

/// What one goal sample of a `Sampling` found.
enum Sampled<const D: usize> {
    /// A goal, farther than the double's epsilon from each goal before it.
    Goal([f64; D]),
    /// No new goal; a later sample may find one.
    Missed,
    /// No sample ran: the sampling has ended.
    Ended,
}

/// The goal sampling of each arm of `goals`, a group of `D` joints in all, one sample at a
/// time, from `start`, as MoveIt's `ConstrainedGoalSampler` finds the goals of a group
/// (moveit2 2.15.2 constrained_goal_sampler.cpp). A working state starts at `start` (:66).
/// Each goal sample runs from it (`sample_group`), each arm drawing from the draws of
/// `seed` plus its place in the group, `valid` deciding inside it as MoveIt's validity
/// callback does (:84-94, :126-137), asked of the pairs `sample_group` names. The state a
/// sample finds becomes the working state (:137), and joins the goals when it lies farther
/// than the double's epsilon from each of them in the sum of its joints' differences, as
/// OMPL adds a goal state (`GoalLazySamples::addStateIfDifferent` at its default `minDist`,
/// GoalLazySamples.cpp:205-215, :211, GoalLazySamples.h:101) in MoveIt's distance of a
/// group's states (`JointModelGroup::distance`, joint_model_group.cpp:466-476). Sampling
/// ends at `goal_samples` goals (:105-107), before a sample once `ended` holds, and once
/// the samples since the last goal found reach `MAX_GOAL_SAMPLING_ATTEMPTS` less the goals
/// found so far: OMPL counts each goal its sampling function returns
/// (GoalLazySamples.cpp:114-116), and MoveIt's function samples from that count up to
/// `MAX_GOAL_SAMPLING_ATTEMPTS` until a sample finds a goal, and ends the sampling when
/// none does (constrained_goal_sampler.cpp:98-114, :169). A pose search departs from
/// that bound while it has yet to find a candidate (`SampleLimit`).
struct Sampling<'s, const N: usize, const D: usize> {
    goals: &'s [ArmGoal<'s, N>],
    /// The places of the arms in the order a goal sample draws them (`sampling_order`).
    order: Vec<usize>,
    /// The arms of the group, whose chains place the frames the goals' targets are in.
    arms: &'s Arms<'s, N, D>,
    goal_samples: NonZeroUsize,
    ended: &'s (dyn Fn() -> bool + Sync),
    valid: &'s (dyn Fn(&[f64; D], Moving) -> bool + Sync),
    draws: Vec<Draws>,
    working: [f64; D],
    kept: Vec<[f64; D]>,
    /// The goals the samples have found, OMPL's `samplingAttempts_`.
    found_so_far: usize,
    /// The samples since the last goal found.
    failing: usize,
}

impl<'s, const N: usize, const D: usize> Sampling<'s, N, D> {
    /// # Panics
    ///
    /// When `goals` holds other than one goal for each arm of `arms`, or a target in a frame of
    /// an arm outside them.
    fn new(
        goals: &'s [ArmGoal<'s, N>],
        arms: &'s Arms<'s, N, D>,
        start: &[f64; D],
        goal_samples: NonZeroUsize,
        seed: u64,
        ended: &'s (dyn Fn() -> bool + Sync),
        valid: &'s (dyn Fn(&[f64; D], Moving) -> bool + Sync),
    ) -> Self {
        assert_eq!(
            goals.len(),
            arms.arms().len(),
            "a goal for each arm of the group"
        );
        assert_frames_in_group(
            goals.iter().flat_map(|goal| goal.goal.referenced_arms()),
            goals.len(),
        );
        Self {
            goals,
            order: sampling_order(goals, &arms.names()),
            arms,
            goal_samples,
            ended,
            valid,
            draws: (0..goals.len())
                .map(|k| Draws::new(seed + k as u64))
                .collect(),
            working: *start,
            kept: Vec::new(),
            found_so_far: 0,
            failing: 0,
        }
    }

    fn sample(&mut self, limit: &SampleLimit) -> Sampled<D> {
        if self.kept.len() >= self.goal_samples.get()
            || self.failing >= limit.attempts().saturating_sub(self.found_so_far)
            || (self.ended)()
        {
            return Sampled::Ended;
        }
        let Some(found) = sample_group(
            self.goals,
            &self.order,
            self.arms,
            &self.working,
            &mut self.draws,
            self.valid,
            limit,
        ) else {
            self.failing += 1;
            return Sampled::Missed;
        };
        (self.found_so_far, self.failing) = (self.found_so_far + 1, 0);
        self.working = found;
        let distance = |goal: &[f64; D]| (0..D).map(|i| (goal[i] - found[i]).abs()).sum::<f64>();
        if self.kept.iter().any(|goal| distance(goal) <= f64::EPSILON) {
            return Sampled::Missed;
        }
        self.kept.push(found);
        Sampled::Goal(found)
    }
}

/// Panics where `referenced`, the places of the arms in whose frames targets are, names an arm
/// outside a group of `count` arms.
fn assert_frames_in_group(referenced: impl IntoIterator<Item = usize>, count: usize) {
    for arm in referenced {
        assert!(
            arm < count,
            "a target is in a frame of the arm at place {arm}, and the plan's group holds {count} arms"
        );
    }
}

/// The states at which each arm of `arms` meets its goal of `goals`, in the group's order,
/// found from `start` by a `Sampling` of them sampled until it ends, the frames of the arms
/// placed by their chains.
///
/// # Panics
///
/// When `goals` holds other than one goal for each arm of `arms`, or a target in a frame of an
/// arm outside them.
pub fn sample_goals<const N: usize, const D: usize>(
    goals: &[ArmGoal<'_, N>],
    arms: &Arms<'_, N, D>,
    start: &[f64; D],
    goal_samples: NonZeroUsize,
    seed: u64,
    ended: &(dyn Fn() -> bool + Sync),
    valid: &(dyn Fn(&[f64; D], Moving) -> bool + Sync),
) -> Vec<[f64; D]> {
    let mut sampling = Sampling::new(goals, arms, start, goal_samples, seed, ended, valid);
    let limit = SampleLimit::new(goals);
    while !matches!(sampling.sample(&limit), Sampled::Ended) {}
    sampling.kept
}

/// The places of the arms of `goals`, named `names`, in the order a goal sample draws them, as
/// MoveIt's `UnionConstraintSampler` orders its arms' samplers (moveit2 2.15.2
/// union_constraint_sampler.cpp:54-132, `OrderSamplers`): an arm after each arm in whose frames
/// its goal's targets are, the frames its sampler depends on (`getFrameDependency`, set from a
/// constraint's mobile reference frame, default_constraint_samplers.cpp:280-283); among the arms
/// that leaves free, an arm whose goal names joints first, as MoveIt samples its joint constraints
/// first (:113-119), and then by name (:121-122), and by place where two arms share a name. The
/// arms of a group move no link of one another, so MoveIt's first rule, a sampler whose group
/// moves the links of another's first (:63-71), orders none of them. Where the frames of the arms
/// left name one another, the first of them by that order goes next, an order of this crate's
/// own: MoveIt's comparator holds each of two such arms before the other and warns that the
/// sampling will likely give invalid results (:100-107), which orders neither. The goal's
/// constraints decide on the state found.
fn sampling_order<const N: usize>(goals: &[ArmGoal<'_, N>], names: &[&str]) -> Vec<usize> {
    let depends_on = |k: usize| goals[k].goal.referenced_arms().filter(move |arm| *arm != k);
    let first = |arms: &[usize]| {
        arms.iter()
            .copied()
            .min_by_key(|k| (!goals[*k].goal.names_joints(), names[*k], *k))
    };
    (0..goals.len()).fold(Vec::with_capacity(goals.len()), |mut order, _| {
        let left: Vec<usize> = (0..goals.len()).filter(|k| !order.contains(k)).collect();
        let free: Vec<usize> = (left.iter().copied())
            .filter(|k| depends_on(*k).all(|arm| order.contains(&arm)))
            .collect();
        let next = first(&free)
            .or_else(|| first(&left))
            .expect("an arm is left while the order is short of the group");
        order.push(next);
        order
    })
}

/// One goal sample of the arms of `goals` from the working state `working`, as MoveIt's
/// `UnionConstraintSampler::sample` samples a group from its arms' samplers (moveit2 2.15.2
/// union_constraint_sampler.cpp:145-159): each arm in turn in `order`
/// (`GoalSampler::sample_from`), from its joints of the state the sample has reached, drawing
/// from its `draws`, `valid` deciding on that state with the arm at the configuration tried, the
/// arms sampled before it at their sampled joints and the others at `working`'s, asked of the
/// pairs of the arm's turn (`Moving::Arm`): each that holds a body of the arm and none of an arm
/// sampled after it. A pair with an arm sampled after it is asked on that arm's turn, where both
/// stand as the state the sample finds holds them, so that state keeps each pair `valid` judges
/// of it. A caller that judges the whole state on every turn samples as MoveIt's validity
/// callback does. An arm's targets in the frames of the group's other arms are placed where the
/// state the sample has reached puts those frames (`Goal::placed_for`), by their chains of
/// `arms`, as `UnionConstraintSampler` hands each arm's sampler the state the samplers before
/// it left. Once every arm is sampled, each goal in a frame of another arm is judged at the state
/// found, as MoveIt decides the goal's constraints on it (constrained_goal_sampler.cpp:126-137),
/// so a goal in a frame of an arm sampled after it, where the frames of the arms name one
/// another's, holds where that arm ends; each other goal its sampler met at the arm's joints of
/// that state. None when an arm finds none, or a goal does not hold at the state found.
fn sample_group<const N: usize, const D: usize>(
    goals: &[ArmGoal<'_, N>],
    order: &[usize],
    arms: &Arms<'_, N, D>,
    working: &[f64; D],
    draws: &mut [Draws],
    valid: &dyn Fn(&[f64; D], Moving) -> bool,
    limit: &SampleLimit,
) -> Option<[f64; D]> {
    let mut state = *working;
    for (turn, &k) in order.iter().enumerate() {
        let placed = |q: &[f64; N]| {
            let mut placed = state;
            placed[k * N..(k + 1) * N].copy_from_slice(q);
            placed
        };
        let moving = Moving::Arm {
            arm: k,
            before: ArmSet::of(order[..turn].iter().copied()),
        };
        let found = goals[k].sampler.sample_from(
            &placed_at(goals[k].goal, k, arms, &state),
            &Arms::<N, D>::slice(&state, k),
            MAX_STATE_SAMPLING_ATTEMPTS,
            &mut draws[k],
            &|q| {
                let clear = valid(&placed(q), moving);
                if !clear || turn + 1 == order.len() {
                    limit.candidate();
                }
                clear
            },
        )?;
        state = placed(&found);
    }
    let met = |(k, goal): (usize, &ArmGoal<'_, N>)| {
        !goal.goal.referenced_arms().any(|arm| arm != k)
            || placed_at(goal.goal, k, arms, &state).met(
                arms.arms()[k].geometry().chain(),
                &Arms::<N, D>::slice(&state, k),
            )
    };
    goals.iter().enumerate().all(met).then_some(state)
}

/// The goal of the arm at place `own` of the group of `arms` with its targets in the frames of
/// the group's other arms placed where `state` puts those frames, by their chains.
fn placed_at<const N: usize, const D: usize>(
    goal: &Goal,
    own: usize,
    arms: &Arms<'_, N, D>,
    state: &[f64; D],
) -> PlacedGoal {
    goal.placed_for(own, |arm, frame| {
        let chain = arms.arms()[arm].geometry().chain();
        frame_pose_at(&chain.at(&Arms::<N, D>::slice(state, arm)), frame)
    })
}

/// Where a walk breaks: the position of the last state it checks that keeps its
/// clearances, the walk's first among them, and the state that breaks it.
struct Break<const D: usize> {
    last_valid: f64,
    state: [f64; D],
}

/// A walk of a path that its caller ended before it reached the path's end: the plan's
/// stop flag, or the check's deadline.
struct Ended;

/// The checks of the plan's states and motions.
pub(crate) struct PathChecks<'a, const N: usize, const D: usize> {
    arms: &'a Arms<'a, N, D>,
    /// The plan's clearances.
    surroundings: Surroundings<'a>,
    /// The surroundings at which a state's distances are measured, exactly up to the
    /// distance a step of `MAX_STEP_M` needs.
    measuring: Surroundings<'a>,
    /// The clearance the caller asks of each term (`Clearances`).
    asked: [f64; TERMS],
    start: [f64; D],
    /// Whether the start falls short of the plan's clearance of each term.
    start_short: [bool; TERMS],
    /// The plan's clearance of each term.
    clearance: [f64; TERMS],
    /// The floor the start sets of each term, as the module says.
    floor: [f64; TERMS],
    /// The orientations the path holds.
    orientations: PathOrientations<'a, N, D>,
    /// The farthest apart, by the sum of the joints' changes, that the planner's search
    /// checks two states of a motion.
    longest_segment: f64,
    /// From when on the simplifier begins no walk of a motion that passes in the states the
    /// search checks; None for never.
    walks_until: Option<Instant>,
    /// The motions the simplifier has walked that passed, none of them by the start rule.
    walked: Mutex<Vec<([f64; D], [f64; D])>>,
}

impl<'a, const N: usize, const D: usize> PathChecks<'a, N, D> {
    /// The checks of `arms`' states and motions around `scene`, keeping each pair's
    /// requested clearance along every path from `start`, as the module
    /// says.
    pub(crate) fn new(
        arms: &'a Arms<'a, N, D>,
        scene: &Scene<'a>,
        start: [f64; D],
        policy: Clearances<'a>,
    ) -> Self {
        let asked = policy.for_walk();
        let clearance = std::array::from_fn(|term| asked[term] + MOVED[term] * MIN_SPARE_M);
        let measured = std::array::from_fn(|term| asked[term] + MOVED[term] * MAX_STEP_M);
        let measuring = scene
            .surroundings(measured)
            .with_policy(policy, clearance[WORLD]);
        let at_start = measuring.distances(arms, &start, Moving::All);
        Self {
            arms,
            surroundings: scene
                .surroundings(clearance)
                .with_policy(policy, clearance[WORLD]),
            measuring,
            asked,
            start,
            start_short: std::array::from_fn(|term| at_start[term] < clearance[term]),
            clearance,
            floor: std::array::from_fn(|term| floor_of(at_start[term], asked[term], MOVED[term])),
            orientations: PathOrientations::none(),
            longest_segment: VALID_SEGMENT_FRACTION
                * arms.limits().iter().map(|l| l.hi - l.lo).sum::<f64>(),
            walks_until: None,
            walked: Mutex::new(Vec::new()),
        }
    }

    /// The checks of a plan whose simplifier walks its motions until `deadline`.
    fn walking_until(self, deadline: Instant) -> Self {
        Self {
            walks_until: Some(deadline),
            ..self
        }
    }

    /// The checks that hold `orientations` as well.
    fn holding(self, orientations: PathOrientations<'a, N, D>) -> Self {
        Self {
            orientations,
            ..self
        }
    }

    /// The walk of the motion from `from` to `to`, the check of a plan from a start short
    /// of its clearances and of the simplifier, which keeps every state but the start at
    /// the plan's clearances: `from` keeps them unless
    /// it is the start, and the motion keeps them as `walk_run` walks it, a motion by the
    /// start rule ending where each term keeps them. A motion by the start rule that fails
    /// keeps no state.
    fn walk(&self, from: &[f64; D], to: &[f64; D]) -> Motion {
        if *from != self.start && !self.surroundings.clear(self.arms, from) {
            return Motion::Invalid { last_valid: 0.0 };
        }
        if self.walk_orientations(from, to).is_err() {
            return Motion::Invalid { last_valid: 0.0 };
        }
        // The planner's path to `from` is unknown here: a motion whose first state lies on
        // the straight line from the start to its end departs from the start.
        let along = [self.start, *from];
        let reached: &[[f64; D]] = if on_segment(from, &self.start, to) {
            &along
        } else {
            std::slice::from_ref(from)
        };
        let by_rule = self.departs_by_rule(reached, to);
        match self.walk_run(reached, to) {
            Ok(false) => Motion::Valid,
            Err(Break { last_valid, .. }) if !by_rule => Motion::Invalid { last_valid },
            Ok(true) | Err(_) => Motion::Invalid { last_valid: 0.0 },
        }
    }

    /// Whether the plan's start falls short of its clearances and the motion from `from` to
    /// `to` lies on a straight line from it or ends at it.
    fn leaves_a_short_start(&self, from: &[f64; D], to: &[f64; D]) -> bool {
        self.start_short.contains(&true) && (on_segment(from, &self.start, to) || *to == self.start)
    }

    /// The search's check of the motion from `from` to `to`, as OMPL's discrete motion
    /// check makes it and MoveIt's planners with it: the states that divide the motion
    /// into stretches of `longest_segment` at most, by the sum of the joints' changes, and
    /// `to`, each keeping the plan's clearances, in their order; `from` is taken as
    /// valid. The motion holds the path orientations as `walk` checks them.
    fn sampled(&self, from: &[f64; D], to: &[f64; D]) -> Motion {
        if self.walk_orientations(from, to).is_err() {
            return Motion::Invalid { last_valid: 0.0 };
        }
        let summed: f64 = from.iter().zip(to).map(|(a, b)| (a - b).abs()).sum();
        let stretches = (summed / self.longest_segment).ceil().max(1.0);
        let short = (1..=stretches as usize).find(|&j| {
            let state = toward(from, to, j as f64 / stretches);
            !self.surroundings.clear(self.arms, &state)
        });
        match short {
            None => Motion::Valid,
            Some(j) => Motion::Invalid {
                last_valid: (j - 1) as f64 / stretches,
            },
        }
    }

    fn fault(&self, place: Place, state: [f64; D]) -> PathFault {
        let pairs = self.measuring.nearest_pairs(self.arms, &state, Moving::All);
        let clearances = std::array::from_fn(|term| {
            pairs[term].as_ref().map_or(self.clearance[term], |pair| {
                self.surroundings.threshold(pair, term)
            })
        });
        let distances = std::array::from_fn(|term| {
            pairs[term]
                .as_ref()
                .map_or(f64::INFINITY, |pair| pair.distance)
        });
        let details = pairs
            .iter()
            .enumerate()
            .filter_map(|(term, pair)| {
                let reading = pair.as_ref()?;
                let threshold = clearances[term];
                (reading.distance < threshold).then(|| {
                    let limit = match reading.pair {
                        Contact::Object { .. } => "obstacle clearance",
                        Contact::Map { .. } | Contact::Own { .. } => "clearance",
                    };
                    format!("{reading}, nearer than the plan's {limit}, {threshold:.4} m")
                })
            })
            .collect::<Vec<_>>()
            .join(", and ");
        PathFault::Clearance {
            place,
            details,
            distances,
            clearances,
        }
    }

    /// What a message says of a state at `place` too near a path orientation's tolerance.
    fn turned(&self, place: Place, turned: &Turned) -> String {
        let (link, tolerance) = self.orientations.named(turned.orientation);
        format!(
            "{place}, {link} stands {:.4} rad from its path orientation, too near its \
             tolerance_rad {tolerance:.4}",
            turned.error
        )
    }

    /// Walks each path orientation along the straight run from `from` to `to`, and answers
    /// where along the run one breaks.
    fn walk_orientations(&self, from: &[f64; D], to: &[f64; D]) -> Result<(), (f64, Turned)> {
        let motion: [f64; D] = std::array::from_fn(|i| (to[i] - from[i]).abs());
        self.orientations
            .walk(0.0, 1.0, &motion, |t| toward(from, to, t))
    }

    /// How far `q` falls short of the plan's clearance of the term it falls shortest of, in
    /// the pairs that a body of a `moving` arm is one of, in meters; at or below 0 where it
    /// keeps each.
    pub(crate) fn shortfall(&self, q: &[f64; D], moving: Moving) -> f64 {
        let distances = self.surroundings.distances(self.arms, q, moving);
        (0..TERMS)
            .map(|term| self.clearance[term] - distances[term])
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// What `q` falls short of the plan's clearances against in the pairs that a body of a
    /// `moving` arm is one of, as a message names it: the limiting pair of each term it falls
    /// short of, the robot's own body first, then an attached object against the arm that
    /// carries it, then the map and the objects, and how far apart they stand.
    fn short_of(&self, q: &[f64; D], moving: Moving) -> String {
        let [world, own, held] = self.surroundings.nearest_pairs(self.arms, q, moving);
        [(own, OWN), (held, HELD), (world, WORLD)]
            .into_iter()
            .filter_map(|(pair, term)| {
                let reading = pair?;
                let clearance = self.surroundings.threshold(&reading, term);
                if reading.distance >= clearance {
                    return None;
                }
                Some(if term == WORLD && self.surroundings.has_overrides() {
                    format!("{reading}, nearer than the plan's clearance, {clearance:.4} m")
                } else {
                    reading.to_string()
                })
            })
            .collect::<Vec<_>>()
            .join(" and ")
    }

    /// The plan's clearances, as a message names them.
    fn plan_clearance(&self) -> String {
        let [world, own, held] = self.clearance;
        let terms = [
            Some(if self.surroundings.has_overrides() {
                format!("each link's world clearance plus {MIN_SPARE_M:.4} m")
            } else {
                format!("{world:.4} m from the map and the objects")
            }),
            (self.arms.self_model().is_some()
                || (self.arms.arms().len() > 1 && self.arms.carries_an_object()))
            .then(|| format!("{own:.4} m between the robot's own links and what they carry")),
            self.arms.carries_an_object().then(|| {
                format!("{held:.4} m between an attached object and the arm that carries it")
            }),
        ];
        let named: Vec<String> = terms.into_iter().flatten().collect();
        match named.as_slice() {
            [world] => format!("the plan's clearance, {world}"),
            _ => format!("the plan's clearances, {}", named.join(" and ")),
        }
    }

    /// Whether `walk_run` walks the run from the last of `reached`, the path's waypoints
    /// up to the run's first, to `to` by the start rule from the start: `reached` leaves
    /// the start and each of its waypoints after the start lies on the straight line from
    /// the start to `to`, while the start falls short of a term's plan clearance.
    fn departs_by_rule(&self, reached: &[[f64; D]], to: &[f64; D]) -> bool {
        let (first, after) = reached.split_first().expect("a run leaves a waypoint");
        self.start_short.contains(&true)
            && *first == self.start
            && after.iter().all(|q| on_segment(q, &self.start, to))
    }

    /// Walks the run from the last of `reached`, the path's waypoints from the start up to
    /// the run's first, to `to`, as the module says: a run on the straight line from the
    /// start by the start rule from the start, and any other run by its spare, as
    /// `advance_by_spare` walks it. Whether a term the start falls short of still falls
    /// short of its plan clearance at `to`; where the run breaks, the share of it before
    /// the state that breaks it, and that state.
    fn walk_run(&self, reached: &[[f64; D]], to: &[f64; D]) -> Result<bool, Break<D>> {
        self.walk_run_checking(reached, to, &mut |_| {})
    }

    /// The shares of the run from the last of `reached` to `to` at which `walk_run` checks
    /// a state that passes.
    fn walked_shares(&self, reached: &[[f64; D]], to: &[f64; D]) -> Vec<f64> {
        let mut shares = Vec::new();
        // A run that breaks leaves the shares of the states before the break.
        let _ = self.walk_run_checking(reached, to, &mut |share| shares.push(share));
        shares
    }

    /// `walk_run`, handing `checked` the share of the run at each state it checks that
    /// passes.
    fn walk_run_checking(
        &self,
        reached: &[[f64; D]],
        to: &[f64; D],
        checked: &mut dyn FnMut(f64),
    ) -> Result<bool, Break<D>> {
        let from = reached.last().expect("a run leaves a waypoint");
        if self.departs_by_rule(reached, to) {
            let skipped = self.arms.displacement(&self.start, from);
            let total = self.arms.displacement(&self.start, to);
            let mut past_from = |t: f64| {
                if t * total > skipped {
                    checked(share_past(t, skipped, total));
                }
            };
            return self
                .depart_from_start(to, &mut past_from)
                .map_err(|broken| Break {
                    last_valid: share_past(broken.last_valid, skipped, total),
                    ..broken
                });
        }
        let total = self.arms.displacement(from, to);
        self.advance_by_spare(0.0, 1.0, total, |t| toward(from, to, t), checked)
            .map(|()| false)
    }

    /// Walks a motion by conservative advancement, as the module says, from the position
    /// `from` of the motion to `to`, its state at a position `at`, a step of a unit of
    /// position moving any point of a link at most `lever` meters, handing `checked` each
    /// position past `from` at which it checks a state that keeps the plan's clearances.
    /// The motion's state at `from` sets the first step, and a state from which a step
    /// would move a point less than `MIN_SPARE_M` ends it. Where the motion breaks, the
    /// position of the last state it checks, `from` among them, and the state that breaks it.
    fn advance_by_spare(
        &self,
        from: f64,
        to: f64,
        lever: f64,
        at: impl Fn(f64) -> [f64; D],
        checked: &mut dyn FnMut(f64),
    ) -> Result<(), Break<D>> {
        let mut position = from;
        let mut here = self.distances(&at(from));
        while position < to {
            let broken = |state| Break {
                last_valid: position,
                state,
            };
            let step = self.spare_step(&here).ok_or_else(|| broken(at(position)))?;
            let next = if lever > 0.0 {
                (position + step / lever).min(to)
            } else {
                to
            };
            here = self.distances(&at(next));
            if !self.keeps_clearances(&here) {
                return Err(broken(at(next)));
            }
            checked(next);
            position = next;
        }
        Ok(())
    }

    /// The step, in meters any point of a link moves, that keeps every state up to the next
    /// checked one at the clearance asked of each term from a state `distances` meters
    /// from the bodies of each term: the least spare of the terms, at most `MAX_STEP_M`.
    /// None under `MIN_SPARE_M`.
    fn spare_step(&self, distances: &[f64; TERMS]) -> Option<f64> {
        (0..TERMS).try_fold(MAX_STEP_M, |step, term| {
            Some(step.min(self.spare(term, distances[term])?))
        })
    }

    fn spare(&self, term: usize, distance: f64) -> Option<f64> {
        // At exact equality, subtracting the requested gap can round the spare below
        // MIN_SPARE_M. Use the same threshold as the state check.
        (distance >= self.clearance[term])
            .then(|| ((distance - self.asked[term]) / MOVED[term]).max(MIN_SPARE_M))
    }

    /// Whether a state `distances` meters from the bodies of each term keeps each of the
    /// plan's clearances.
    fn keeps_clearances(&self, distances: &[f64; TERMS]) -> bool {
        (0..TERMS).all(|term| distances[term] >= self.clearance[term])
    }

    /// Walks the motion from the start to `to` by the start rule, as the module says,
    /// handing `checked` the share of the motion at each state it checks that passes.
    /// Whether a term the start falls short of still falls short of its plan clearance
    /// at `to`; where the rule breaks, the share of the motion before the state that
    /// breaks it, and that state.
    fn depart_from_start(
        &self,
        to: &[f64; D],
        checked: &mut dyn FnMut(f64),
    ) -> Result<bool, Break<D>> {
        let total = self.arms.displacement(&self.start, to);
        let mut state = self.start;
        let mut here = self.distances(&state);
        let mut before = here;
        let mut t = 0.0;
        while t < 1.0 {
            let broken = |state| Break {
                last_valid: t,
                state,
            };
            let step = self
                .step_from(&state, &here, &before)
                .ok_or_else(|| broken(state))?;
            let next = advance(t, step, total);
            state = toward(&self.start, to, next);
            here = self.distances(&state);
            if !self.keeps(&here, &before) {
                return Err(broken(state));
            }
            checked(next);
            before = std::array::from_fn(|term| before[term].max(here[term]));
            t = next;
        }
        Ok((0..TERMS).any(|term| self.start_short[term] && before[term] < self.clearance[term]))
    }

    /// The distance of the arms at `q` from the bodies of each term: exact up to the
    /// distance a step of `MAX_STEP_M` needs, and a lower bound past it.
    fn distances(&self, q: &[f64; D]) -> [f64; TERMS] {
        self.measuring.distances(self.arms, q, Moving::All)
    }

    /// The longest step by the start rule from a state `here` meters from the bodies of
    /// each term, after states at most `before` meters from them: a term that still falls
    /// short of the plan's clearance steps by its room, at least `MIN_DEPARTURE_STEP_M`,
    /// and any other term by its spare, as `spare_step` says. None where a term's step
    /// falls under its floor.
    fn step_from(
        &self,
        state: &[f64; D],
        here: &[f64; TERMS],
        before: &[f64; TERMS],
    ) -> Option<f64> {
        (0..TERMS).try_fold(MAX_STEP_M, |step, term| {
            if !self.start_short[term] || before[term] >= self.clearance[term] {
                return Some(step.min(self.spare(term, here[term])?));
            }
            let room = departing_step(before[term], self.floor[term], MOVED[term]);
            if room >= MIN_DEPARTURE_STEP_M {
                return Some(step.min(room));
            }
            // A small normalized gap can come from a different link's zero clearance.
            // The minimum departure step still needs twice its length in physical room.
            (term == WORLD
                && self.measuring.has_overrides()
                && self.measuring.world_gap(self.arms, state) >= 2.0 * MIN_DEPARTURE_STEP_M)
                .then_some(step.min(MIN_DEPARTURE_STEP_M))
        })
    }

    /// Whether a state `here` meters from the bodies of each term keeps the start rule
    /// after states at most `before` meters from them: a term the start falls short of
    /// no nearer than before or than its plan clearance, to `ROUNDING_SLACK_M`, and any
    /// other term at its plan clearance.
    fn keeps(&self, here: &[f64; TERMS], before: &[f64; TERMS]) -> bool {
        (0..TERMS).all(|term| {
            let clearance = self.clearance[term];
            if self.start_short[term] {
                here[term] >= before[term].min(clearance) - ROUNDING_SLACK_M
            } else {
                here[term] >= clearance
            }
        })
    }
}

/// The longest step by the start rule from a state `distance` meters from the bodies of a
/// term with `moved` moving bodies that falls short of its plan clearance, whose floor
/// the start set at `floor`: the term's room above its floor over twice its moving bodies.
fn departing_step(distance: f64, floor: f64, moved: f64) -> f64 {
    (distance - floor) / (2.0 * moved)
}

/// The share, of the motion from a point `skipped` meters along a straight motion of
/// `total` meters to its end, at which the share `t` of the whole motion lies; 0 at or
/// before that point.
fn share_past(t: f64, skipped: f64, total: f64) -> f64 {
    let rest = total - skipped;
    if rest > 0.0 {
        ((t * total - skipped) / rest).max(0.0)
    } else {
        0.0
    }
}

/// The share of a motion `step` meters on from the share `t`, where the motion moves a
/// point at most `total` meters in all.
fn advance(t: f64, step: f64, total: f64) -> f64 {
    if total > 0.0 {
        (t + step / total).min(1.0)
    } else {
        1.0
    }
}

impl<const N: usize, const D: usize> Checks for PathChecks<'_, N, D> {
    fn state(&self, state: &[f64]) -> Result<bool, CheckError> {
        let q: [f64; D] = state.try_into()?;
        Ok(q == self.start || self.surroundings.clear(self.arms, &q))
    }

    fn motion(&self, from: &[f64], to: &[f64]) -> Result<Motion, CheckError> {
        let (from, to) = (from.try_into()?, to.try_into()?);
        // A plan from a start short of its clearances walks each motion, leaving the start
        // by the start rule; any other plan checks a motion as MoveIt's planners check it.
        Ok(if self.start_short.contains(&true) {
            self.walk(from, to)
        } else {
            self.sampled(from, to)
        })
    }

    fn simplifier_motion(&self, from: &[f64], to: &[f64]) -> Result<Motion, CheckError> {
        let (from, to) = (from.try_into()?, to.try_into()?);
        if self.leaves_a_short_start(from, to) {
            return Ok(self.walk(from, to));
        }
        let walked = || self.walked.lock().unwrap_or_else(PoisonError::into_inner);
        if (walked().iter()).any(|(a, b)| on_segment(from, a, b) && on_segment(to, a, b)) {
            return Ok(Motion::Valid);
        }
        if *from != self.start && !self.surroundings.clear(self.arms, from) {
            return Ok(Motion::Invalid { last_valid: 0.0 });
        }
        // The states of the search take a small part of a walk's time.
        let sampled = self.sampled(from, to);
        if !matches!(sampled, Motion::Valid)
            || self
                .walks_until
                .is_some_and(|until| Instant::now() >= until)
        {
            return Ok(sampled);
        }
        let motion = self.walk(from, to);
        if matches!(motion, Motion::Valid) {
            walked().push((*from, *to));
        }
        Ok(motion)
    }
}

enum CornerFault<const D: usize> {
    Clearance([f64; D]),
    Orientation(Turned),
}

/// The planned waypoints, with waypoints added near each corner whose rounding, as
/// execute_joint_path rounds it, does not keep its clearance, until each does; or why some
/// corner cannot before `deadline`, when there is one, or which planned waypoint after the
/// start falls short of the plan's clearances. A set `stop` ends it before each walk of the
/// path.
fn rounded_clear<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    planned: &[[f64; D]],
    deadline: Option<Instant>,
    stop: Option<&AtomicBool>,
) -> Result<Vec<[f64; D]>, PlanFailure> {
    // Each planned waypoint after the start keeps the plan's clearances, so the start rule
    // holds at no corner, and each arc keeps the plan's clearances.
    if let Some((k, state)) = first_short_waypoint(checks, planned) {
        return Err(PlanFailure::NoPath(format!(
            "the planned path falls short {}",
            checks.fault(Place::Waypoint(k), state)
        )));
    }
    // For each planned waypoint, the share of its runs within which the waypoints added at
    // its corner lie, and those waypoints.
    let mut added: Vec<Option<(f64, [[f64; D]; 2])>> = vec![None; planned.len()];
    loop {
        let (waypoints, corner_of): (Vec<[f64; D]>, Vec<usize>) = planned
            .iter()
            .enumerate()
            .flat_map(|(k, &at)| match added[k] {
                None => vec![(at, k)],
                Some((_, [into, out])) => vec![(into, k), (at, k), (out, k)],
            })
            .unzip();
        let path = RoundedPath::joint_path(&vectors(&waypoints));
        let failing = first_failing_probe(checks, &path, &|| is_set(stop))
            .map_err(|Ended| PlanFailure::Stopped)?
            .map(|(corner, broken)| (corner_of[corner], CornerFault::Clearance(broken.state)));
        let turning = if failing.is_some() || checks.orientations.is_empty() {
            None
        } else {
            first_turning_arc(checks, &path, &|| is_set(stop))
                .map_err(|Ended| PlanFailure::Stopped)?
                .map(|(corner, turned)| (corner_of[corner], CornerFault::Orientation(turned)))
        };
        let Some((corner, failure)) = failing.or(turning) else {
            return Ok(waypoints);
        };
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Err(PlanFailure::NoPath(format!(
                "the plan's deadline passed before its rounded path kept its clearance{}",
                checks.orientations.kept()
            )));
        }
        let fraction = added[corner].map_or(FIRST_CORNER_FRACTION, |(f, _)| f / 2.0);
        let repair = (corner > 0 && corner + 1 < planned.len())
            .then(|| match failure {
                CornerFault::Clearance(_) => repair_waypoints(checks, planned, corner, fraction),
                CornerFault::Orientation(_) => {
                    turning_repair_waypoints(checks, planned, corner, fraction)
                }
            })
            .flatten()
            .filter(|added| {
                added
                    .iter()
                    .all(|q| stands_apart_from_corner(q, &planned[corner]))
            });
        let Some(repair) = repair else {
            return Err(PlanFailure::NoPath(match failure {
                CornerFault::Clearance(state) => format!(
                    "the rounded path falls short {}, however near it the waypoints added lie",
                    checks.fault(Place::Corner(corner), state)
                ),
                CornerFault::Orientation(turned) => format!(
                    "the rounded path falls short {}, however near it the waypoints added lie; \
                     send a wider tolerance_rad",
                    checks.turned(Place::Corner(corner), &turned)
                ),
            }));
        };
        added[corner] = Some((fraction, repair));
    }
}

/// The waypoints a repair of the corner of waypoint `corner` of `planned` adds, one on
/// each of its runs within the share `fraction` of the run from the corner: the state the
/// run's walk checks there farthest from the corner that keeps the plan's clearances, so
/// that each run they split walks only states the plan walked and each waypoint after the
/// start keeps them. `None` when the walk of a run checks no such state there.
fn repair_waypoints<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    planned: &[[f64; D]],
    corner: usize,
    fraction: f64,
) -> Option<[[f64; D]; 2]> {
    let (before, at, after) = (&planned[corner - 1], &planned[corner], &planned[corner + 1]);
    let keeps = |from: &[f64; D], to: &[f64; D], s: f64| {
        checks.surroundings.clear(checks.arms, &toward(from, to, s))
    };
    let into = checks
        .walked_shares(&planned[..corner], at)
        .into_iter()
        .find(|&s| s >= 1.0 - fraction && s < 1.0 && keeps(before, at, s))?;
    let out = checks
        .walked_shares(&planned[..=corner], after)
        .into_iter()
        .take_while(|&s| s <= fraction)
        .filter(|&s| s < 1.0 && keeps(at, after, s))
        .last()?;
    Some([toward(before, at, into), toward(at, after, out)])
}

/// Whether a waypoint added at a corner stands far enough from it for the path to round both.
fn stands_apart_from_corner<const D: usize>(q: &[f64; D], corner: &[f64; D]) -> bool {
    (0..D).any(|i| (q[i] - corner[i]).abs() > 2.0 * MIN_JOINT_CHANGE_RAD)
}

/// The waypoints a repair adds at the corner of waypoint `corner` of `planned` whose rounding
/// breaks a path orientation: on each run, the state at the largest of `fraction` and its
/// halves that keeps the plan's clearances. Each lies on a run that holds the orientations,
/// and the plan walks the runs they split, so the shares shrink an arc to its corner however
/// short the runs are. `None` when every such state of a run that stands apart from the corner
/// falls short of them.
fn turning_repair_waypoints<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    planned: &[[f64; D]],
    corner: usize,
    fraction: f64,
) -> Option<[[f64; D]; 2]> {
    let at = &planned[corner];
    let nearest_clear = |other: &[f64; D]| {
        std::iter::successors(Some(fraction), |share| Some(share / 2.0))
            .map(|share| toward(at, other, share))
            .take_while(|q| stands_apart_from_corner(q, at))
            .find(|q| checks.surroundings.clear(checks.arms, q))
    };
    Some([
        nearest_clear(&planned[corner - 1])?,
        nearest_clear(&planned[corner + 1])?,
    ])
}

/// Each configuration of `waypoints` as a vector of its joint values.
pub(crate) fn vectors<const N: usize>(waypoints: &[[f64; N]]) -> Vec<Vec<f64>> {
    waypoints.iter().map(|q| q.to_vec()).collect()
}

/// The point `fraction` of the way from `at` to `other`.
fn toward<const N: usize>(at: &[f64; N], other: &[f64; N], fraction: f64) -> [f64; N] {
    std::array::from_fn(|i| at[i] + (other[i] - at[i]) * fraction)
}

/// The first waypoint of `path` after the start that falls short of the plan's
/// clearances, by its index, and its distances from the bodies of each term.
fn first_short_waypoint<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    path: &[[f64; D]],
) -> Option<(usize, [f64; D])> {
    (1..path.len())
        .find(|&k| !checks.surroundings.clear(checks.arms, &path[k]))
        .map(|k| (k, path[k]))
}

/// The first run of `path`, which leaves from the start, by the waypoint it leaves from,
/// that does not keep its clearances as `PathChecks::walk_run` walks it, and where it
/// breaks. `ended` ends the walk before a run.
fn first_failing_run<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    path: &[[f64; D]],
    ended: &dyn Fn() -> bool,
) -> Result<Option<(usize, Break<D>)>, Ended> {
    for k in 0..path.len().saturating_sub(1) {
        if ended() {
            return Err(Ended);
        }
        if let Err(broken) = checks.walk_run(&path[..=k], &path[k + 1]) {
            return Ok(Some((k, broken)));
        }
    }
    Ok(None)
}

/// The first run of `path` along which a path orientation breaks, by the waypoint it leaves
/// from, and which. `ended` ends the walk before a run.
fn first_turning_run<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    path: &[[f64; D]],
    ended: &dyn Fn() -> bool,
) -> Result<Option<(usize, Turned)>, Ended> {
    for (k, run) in path.windows(2).enumerate() {
        if ended() {
            return Err(Ended);
        }
        if let Err((_, turned)) = checks.walk_orientations(&run[0], &run[1]) {
            return Ok(Some((k, turned)));
        }
    }
    Ok(None)
}

/// The first corner where the rounded path falls short of its clearances
/// and where the walk of its arc breaks.
fn first_failing_probe<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    path: &RoundedPath,
    ended: &dyn Fn() -> bool,
) -> Result<Option<(usize, Break<D>)>, Ended> {
    first_failing_arc(path, ended, &|from, to, share, at| {
        let lever = checks.arms.lever_along(share);
        checks.advance_by_spare(from, to, lever, at, &mut |_| {})
    })
}

/// The first corner where a path orientation breaks and the orientation there.
fn first_turning_arc<const N: usize, const D: usize>(
    checks: &PathChecks<N, D>,
    path: &RoundedPath,
    ended: &dyn Fn() -> bool,
) -> Result<Option<(usize, Turned)>, Ended> {
    first_failing_arc(path, ended, &|from, to, share, at| {
        checks
            .orientations
            .walk(from, to, share, at)
            .map_err(|(_, turned)| turned)
    })
}

type ArcWalk<'a, const D: usize, T> =
    dyn Fn(f64, f64, &[f64; D], &dyn Fn(f64) -> [f64; D]) -> Result<(), T> + 'a;

/// Each arc runs to its tangent point on the outgoing leg. A crossing of another
/// leg anywhere on that arc leaves its full extent to check.
fn first_failing_arc<const D: usize, T>(
    path: &RoundedPath,
    ended: &dyn Fn() -> bool,
    walk: &ArcWalk<'_, D, T>,
) -> Result<Option<(usize, T)>, Ended> {
    let at = |s: f64| -> [f64; D] { path.at(s).as_slice().try_into().expect("a configuration") };
    for (corner, from, to) in path.corner_arcs() {
        if ended() {
            return Err(Ended);
        }
        let share: [f64; D] = path
            .max_abs_tangent(from, to)
            .try_into()
            .expect("a share of the tangent per joint");
        if let Err(found) = walk(from, to, &share, &at) {
            return Ok(Some((corner, found)));
        }
    }
    Ok(None)
}

/// Whether `q` lies on the segment from `a` to `b`, to the rounding of the path's
/// arithmetic.
fn on_segment<const N: usize>(q: &[f64; N], a: &[f64; N], b: &[f64; N]) -> bool {
    let run: [f64; N] = std::array::from_fn(|i| b[i] - a[i]);
    let squared: f64 = run.iter().map(|r| r * r).sum();
    let t = if squared > 0.0 {
        ((0..N).map(|i| (q[i] - a[i]) * run[i]).sum::<f64>() / squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (0..N)
        .map(|i| (q[i] - (a[i] + run[i] * t)).powi(2))
        .sum::<f64>()
        .sqrt()
        <= ON_SEGMENT_RAD
}

#[cfg(test)]
pub(crate) mod tests {
    use chain_kinematics::{ChainSpec, JointSelection};
    use collision_geometry::chain::ChainGeometry;
    use collision_geometry::gjk::{EPA_TOL, Placed};
    use control_core::positive_finite::PositiveFinite;
    use frame_tree::FrameName;
    use frame_tree::Transform;
    use hegel::TestCase;
    use hegel::generators as gs;
    use nalgebra::{Isometry3, UnitQuaternion, Vector3};
    use occupancy_map::{Bounds, Scan};

    use super::*;
    use crate::arm::{Arm, Body, SelfModel};
    use crate::goal::{
        Frame, IkGoalSampler, JointTarget, OrientationTarget, PositionTarget, Reference,
    };
    use crate::scene::{ObjectRequest, PlanningScene, RobotLinks, ShapeFields, Vacated};

    // Waypoints inside a straight stretch go, the first and the last and each corner stay, and a
    // turn back on the same line stays: the path rests there.
    #[test]
    fn the_waypoints_inside_a_straight_stretch_go() {
        let path = [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.2, 0.0],
            [0.3, 0.1],
            [0.4, 0.2],
            [0.1, -0.1],
            [0.0, -0.2],
        ];
        assert_eq!(
            without_straight_waypoints(&path),
            [[0.0, 0.0], [0.2, 0.0], [0.4, 0.2], [0.0, -0.2]]
        );
        assert_eq!(without_straight_waypoints::<2>(&[]), Vec::<[f64; 2]>::new());
        assert_eq!(without_straight_waypoints(&[[1.0, 2.0]]), [[1.0, 2.0]]);
    }

    // RRT* takes no iteration bound from its caller's bound, and every other planner takes
    // the bound.
    #[test]
    fn rrt_star_alone_plans_with_no_iteration_bound() {
        let bound = NonZeroU64::new(20_000).expect("nonzero");
        assert_eq!(iteration_bound(Planner::RrtStar, bound), NonZeroU64::MAX);
        assert_eq!(iteration_bound(Planner::RrtConnect, bound), bound);
    }

    const MIN_CLEARANCE_M: f64 = 0.02;

    /// The voxels of the maps of these tests.
    const VOXEL_M: f64 = 0.01;

    /// How far a link point moves at most between two states of a dense check.
    const DENSE_M: f64 = 5e-4;

    /// An arm of one prismatic joint along x whose link is a box of `size`, its center
    /// `offset_y` meters along y from the joint.
    fn sliding_box(size: [f64; 3], offset_y: f64) -> ChainGeometry<1> {
        let [x, y, z] = size;
        let urdf = format!(
            r#"<robot name="sliding_box">
                <link name="base"/>
                <link name="link_1">
                  <collision><geometry><box size="{x} {y} {z}"/></geometry></collision>
                </link>
                <joint name="joint_1" type="prismatic">
                  <origin xyz="0 {offset_y} 0"/>
                  <parent link="base"/><child link="link_1"/><axis xyz="1 0 0"/>
                  <limit lower="-0.5" upper="0.5" effort="1" velocity="1"/>
                </joint>
              </robot>"#
        );
        ChainGeometry::from_urdf(&urdf, "", &spec("link_1")).expect("a sliding box")
    }

    /// An arm of two prismatic joints, along x and then along y, whose link is a 2 cm
    /// cube: its joint space is the cube's place.
    pub(crate) fn gantry() -> ChainGeometry<2> {
        const URDF: &str = r#"<robot name="gantry">
            <link name="base"/>
            <link name="link_1"/>
            <link name="link_2">
              <collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision>
            </link>
            <joint name="joint_1" type="prismatic">
              <parent link="base"/><child link="link_1"/><axis xyz="1 0 0"/>
              <limit lower="-1" upper="1" effort="1" velocity="1"/>
            </joint>
            <joint name="joint_2" type="prismatic">
              <parent link="link_1"/><child link="link_2"/><axis xyz="0 1 0"/>
              <limit lower="-1" upper="1" effort="1" velocity="1"/>
            </joint>
          </robot>"#;
        ChainGeometry::from_urdf(URDF, "", &spec("link_2")).expect("a gantry")
    }

    /// An arm of a revolute joint about z and then a prismatic joint along x, from 0 to
    /// 0.6 m, whose link is a 4 cm cube: the cube turns about the origin at the radius
    /// the second joint sets.
    fn turn_and_slide() -> ChainGeometry<2> {
        const URDF: &str = r#"<robot name="turn_and_slide">
            <link name="base"/>
            <link name="link_1"/>
            <link name="link_2">
              <collision><geometry><box size="0.04 0.04 0.04"/></geometry></collision>
            </link>
            <joint name="joint_1" type="revolute">
              <parent link="base"/><child link="link_1"/><axis xyz="0 0 1"/>
              <limit lower="-3" upper="3" effort="1" velocity="1"/>
            </joint>
            <joint name="joint_2" type="prismatic">
              <parent link="link_1"/><child link="link_2"/><axis xyz="1 0 0"/>
              <limit lower="0" upper="0.6" effort="1" velocity="1"/>
            </joint>
          </robot>"#;
        ChainGeometry::from_urdf(URDF, "", &spec("link_2")).expect("a turning slide")
    }

    /// A planar arm of two revolute joints about z, links of 30 cm and 25 cm.
    pub(crate) fn two_links() -> ChainGeometry<2> {
        const URDF: &str = r#"<robot name="two_links">
            <link name="base"/>
            <link name="link_1">
              <collision><origin xyz="0.15 0 0"/><geometry><box size="0.3 0.04 0.04"/></geometry></collision>
            </link>
            <link name="link_2">
              <collision><origin xyz="0.125 0 0"/><geometry><box size="0.25 0.04 0.04"/></geometry></collision>
            </link>
            <joint name="joint_1" type="revolute">
              <parent link="base"/><child link="link_1"/><axis xyz="0 0 1"/>
              <limit lower="-3" upper="3" effort="1" velocity="1"/>
            </joint>
            <joint name="joint_2" type="revolute">
              <origin xyz="0.3 0 0"/>
              <parent link="link_1"/><child link="link_2"/><axis xyz="0 0 1"/>
              <limit lower="-3" upper="3" effort="1" velocity="1"/>
            </joint>
          </robot>"#;
        ChainGeometry::from_urdf(URDF, "", &spec("link_2")).expect("a two-link arm")
    }

    fn spec(tip_link: &str) -> ChainSpec<'_> {
        ChainSpec {
            base_link: None,
            tip_link,
            joints: JointSelection::PathOrder,
        }
    }

    /// A map of `voxel_m` voxels over the box from `min` to `max`, each voxel of `points`
    /// occupied, and its distance field.
    pub(crate) fn world(
        voxel_m: f64,
        min: [f64; 3],
        max: [f64; 3],
        points: &[[f64; 3]],
    ) -> (VoxelMap, DistanceField) {
        let frame = FrameName::parse("world").expect("a frame name");
        let mut map = VoxelMap::new(
            frame.clone(),
            PositiveFinite::parse(voxel_m).expect("positive"),
            Bounds { min, max },
        )
        .expect("a valid map");
        let relative: Vec<[f32; 3]> = points
            .iter()
            .map(|p| std::array::from_fn(|i| p[i] as f32))
            .collect();
        map.insert(
            &Scan {
                frame: &frame,
                sensor: Transform::IDENTITY,
                points: &relative,
                max_range_m: PositiveFinite::parse(10.0).expect("positive"),
            },
            None,
        )
        .expect("the scan stands in the map's frame");
        let field = DistanceField::of(&map);
        (map, field)
    }

    /// The group of the one arm `geometry` holds, checked against `self_model`.
    pub(crate) fn one_arm<'a, const N: usize>(
        geometry: &'a ChainGeometry<N>,
        self_model: Option<&'a dyn SelfModel<N>>,
    ) -> Arms<'a, N, N> {
        Arms::new(vec![Arm::new("arm", geometry)], self_model)
    }

    /// A self model whose pair stands `apart` meters apart at every configuration.
    struct StandsApart(f64);

    impl<const N: usize> SelfModel<N> for StandsApart {
        fn clearance(&self, _: &[f64; N], _: Moving, _: f64) -> f64 {
            self.0
        }

        fn nearest_pair(&self, _: &[f64; N], _: Moving) -> (String, String) {
            ("a link".to_string(), "its neighbor".to_string())
        }
    }

    // A set stop flag ends the check of a rounded path before the walk of its corner, and
    // the check of a plan's answer before the walk of its run; the same paths with the
    // flag clear pass.
    #[test]
    fn a_stop_ends_the_check_of_the_rounded_path() {
        let geometry = two_links();
        let arms = one_arm(&geometry, None);
        let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], &[]);
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let checks = PathChecks::new(
            &arms,
            &scene,
            [0.0, 0.0],
            Clearances::uniform(MIN_CLEARANCE_M),
        );
        let path = [[0.0, 0.0], [0.5, 0.5], [1.0, 0.0]];
        let far = Instant::now() + Duration::from_secs(3600);
        let (clear, set) = (AtomicBool::new(false), AtomicBool::new(true));
        assert!(rounded_clear(&checks, &path, Some(far), Some(&clear)).is_ok());
        assert_eq!(
            rounded_clear(&checks, &path, Some(far), Some(&set)),
            Err(PlanFailure::Stopped)
        );
        let run = [vec![0.0, 0.0], vec![0.5, 0.5]];
        assert!(answered(&checks, &run, Some(far), Some(&clear)).is_ok());
        assert_eq!(
            answered(&checks, &run, Some(far), Some(&set)),
            Err(PlanFailure::Stopped)
        );
    }

    /// A wrist of three revolute joints about x, y and z at one point, its links with no body.
    fn wrist() -> ChainGeometry<3> {
        const URDF: &str = r#"<robot name="wrist">
            <link name="base"/>
            <link name="link_1"/>
            <link name="link_2"/>
            <link name="link_3"/>
            <joint name="joint_1" type="revolute">
              <parent link="base"/><child link="link_1"/><axis xyz="1 0 0"/>
              <limit lower="-3" upper="3" effort="1" velocity="1"/>
            </joint>
            <joint name="joint_2" type="revolute">
              <parent link="link_1"/><child link="link_2"/><axis xyz="0 1 0"/>
              <limit lower="-3" upper="3" effort="1" velocity="1"/>
            </joint>
            <joint name="joint_3" type="revolute">
              <parent link="link_2"/><child link="link_3"/><axis xyz="0 0 1"/>
              <limit lower="-3" upper="3" effort="1" velocity="1"/>
            </joint>
          </robot>"#;
        ChainGeometry::from_urdf(URDF, "", &spec("link_3")).expect("a wrist")
    }

    /// The target that the wrist's last link holds within `tolerance`, its z axis free to turn
    /// about: that axis opposite to where `q` holds it, so the error is a half turn at `q` and
    /// falls as the wrist leaves `q`, the way a state moves off the far side of a sphere.
    fn half_a_turn_from(
        geometry: &ChainGeometry<3>,
        q: &[f64; 3],
        tolerance: f64,
    ) -> OrientationTarget {
        let frame = crate::goal::Frame::Link {
            segment: 2,
            offset: nalgebra::Isometry3::identity(),
        };
        OrientationTarget {
            reference: Reference::Robot,
            frame,
            orientation: geometry.chain().at(q).link_pose_root(2).rotation
                * nalgebra::UnitQuaternion::from_axis_angle(
                    &nalgebra::Vector3::x_axis(),
                    std::f64::consts::PI,
                ),
            tolerance_rad: PositiveFinite::parse(tolerance).expect("a positive tolerance"),
            free_axis: Some(crate::goal::Axis::Z),
        }
    }

    /// The largest error of `target` on the wrist along the rounded path through `waypoints`.
    fn largest_on_the_wrist(
        geometry: &ChainGeometry<3>,
        target: &OrientationTarget,
        waypoints: &[[f64; 3]],
    ) -> f64 {
        const STEP_RAD: f64 = 1e-3;
        let path = RoundedPath::joint_path(&vectors(waypoints));
        let count = (path.length() / STEP_RAD).ceil() as usize;
        (0..=count)
            .map(|k| {
                let q: [f64; 3] = path
                    .at(path.length() * k as f64 / count as f64)
                    .as_slice()
                    .try_into()
                    .expect("a state of the wrist");
                target.error_at(geometry.chain(), &q)
            })
            .fold(0.0, f64::max)
    }

    /// Runs `body` on the wrist's checks from `start`, holding `target`.
    fn with_the_wrist_holding<T>(
        geometry: &ChainGeometry<3>,
        target: OrientationTarget,
        start: [f64; 3],
        body: impl Fn(&PathChecks<3, 3>) -> T,
    ) -> T {
        let arms = one_arm(geometry, None);
        let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], &[]);
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let orientations = [PathOrientation {
            holder: Holder::Arm(0),
            link_name: "link_3",
            target,
        }];
        let held = PathOrientations::new(&arms, &orientations, &start)
            .unwrap_or_else(|failure| panic!("{failure}"));
        body(
            &PathChecks::new(&arms, &scene, start, Clearances::uniform(MIN_CLEARANCE_M))
                .holding(held),
        )
    }

    // A corner's rounding can leave an orientation both of its runs hold: the held axis stands
    // opposite to its target at the arc's middle. The wrist has no body, so a clearance's walk
    // holds no state near the corner, and the repair adds waypoints that pull the arc in, which
    // then holds the orientation.
    #[test]
    fn a_corner_that_breaks_an_orientation_gains_waypoints_that_hold_it() {
        /// The share of a tolerance a state may hold: `FLOOR_SHARE` from the tolerance.
        const LARGEST_SHARE: f64 = 0.99;
        let geometry = wrist();
        let planned = [[0.4, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.4, 0.0]];
        let rounded = RoundedPath::joint_path(&vectors(&planned));
        let middle: [f64; 3] = rounded
            .at(rounded.length() / 2.0)
            .as_slice()
            .try_into()
            .expect("a state of the wrist");
        let measure = half_a_turn_from(&geometry, &middle, 1.0);
        let on_the_runs = largest_on_the_wrist(&geometry, &measure, &planned[..2])
            .max(largest_on_the_wrist(&geometry, &measure, &planned[1..]));
        let on_the_arc = largest_on_the_wrist(&geometry, &measure, &planned);
        assert!(
            on_the_arc > on_the_runs,
            "the arc holds {on_the_arc}, the runs {on_the_runs}: nothing to repair"
        );
        let tolerance = (on_the_arc + on_the_runs) / 2.0 / LARGEST_SHARE;
        let target = half_a_turn_from(&geometry, &middle, tolerance);
        let answer = with_the_wrist_holding(&geometry, target, planned[0], |checks| {
            let far = Instant::now() + Duration::from_secs(3600);
            assert!(
                first_turning_arc(checks, &rounded, &|| false)
                    .is_ok_and(|turning| turning.is_some()),
                "the arc holds the orientation: nothing to repair"
            );
            rounded_clear(checks, &planned, Some(far), None)
                .unwrap_or_else(|failure| panic!("{failure}"))
        });
        assert!(answer.len() > planned.len(), "{answer:?}");
        let largest = largest_on_the_wrist(&geometry, &target, &answer);
        assert!(largest <= tolerance, "{largest} rad, past {tolerance}");
    }

    // A repair of a turning corner takes, on each run, the largest of its share and its halves
    // that keeps the plan's clearances, and none where each stands too near. The arm's tip
    // sweeps past a block on the run into the corner.
    #[test]
    fn a_turning_repair_takes_the_largest_share_clear_of_the_bodies() {
        let geometry = two_links();
        let arms = one_arm(&geometry, None);
        let planned = [[1.0, 0.0], [0.0, 0.0], [0.0, 0.4]];
        let repair_with_a_block_at = |block: [f64; 3]| {
            let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], &[block]);
            let scene = Scene {
                map: &map,
                field: &field,
                stamp: 0,
                objects: Objects::none(),
            };
            let checks = PathChecks::new(
                &arms,
                &scene,
                planned[0],
                Clearances::uniform(MIN_CLEARANCE_M),
            );
            turning_repair_waypoints(&checks, &planned, 1, FIRST_CORNER_FRACTION)
        };
        let [into, out] = repair_with_a_block_at([0.533, 0.136, 0.0]).expect("a share clear of it");
        assert!(into[0] > 0.0 && into[0] < FIRST_CORNER_FRACTION, "{into:?}");
        assert_eq!(out, toward(&planned[1], &planned[2], FIRST_CORNER_FRACTION));
        assert_eq!(repair_with_a_block_at([0.56, 0.0, 0.0]), None);
    }

    // A corner that stands past an orientation's tolerance by more than a corner's deviation has
    // no repair: however near it the added waypoints pull the arc, the arc breaks the orientation,
    // and the plan says so.
    #[test]
    fn a_corner_past_its_tolerance_has_no_repair() {
        let geometry = wrist();
        let planned = [[0.4, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.4, 0.0]];
        let target = half_a_turn_from(&geometry, &planned[1], 3.0);
        let failure = with_the_wrist_holding(&geometry, target, planned[0], |checks| {
            let far = Instant::now() + Duration::from_secs(3600);
            rounded_clear(checks, &planned, Some(far), None)
                .expect_err("no repair holds the corner")
        });
        let PlanFailure::NoPath(message) = failure else {
            panic!("{failure:?}");
        };
        assert!(
            message.contains("from its path orientation, too near its tolerance_rad 3.0000")
                && message.contains("however near it the waypoints added lie"),
            "{message}"
        );
    }

    // A straight run whose middle breaks an orientation its ends hold is no motion of the
    // planner's, and it fails the answer's walk, naming the link; a set stop flag ends that walk
    // first.
    #[test]
    fn a_run_that_breaks_an_orientation_fails_the_answer() {
        let geometry = wrist();
        let run = [[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let target = half_a_turn_from(&geometry, &[0.2, 0.0, 0.0], 3.1);
        let (motion, failure, stopped) =
            with_the_wrist_holding(&geometry, target, run[0], |checks| {
                let far = Instant::now() + Duration::from_secs(3600);
                let set = AtomicBool::new(true);
                let path = vectors(&run);
                (
                    checks.motion(&run[0], &run[1]),
                    answered(checks, &path, Some(far), None),
                    answered(checks, &path, Some(far), Some(&set)),
                )
            });
        assert!(matches!(motion, Ok(Motion::Invalid { .. })), "{motion:?}");
        let Err(PlanFailure::NoPath(message)) = failure else {
            panic!("{failure:?}");
        };
        assert!(
            message.starts_with("the planned path falls short")
                && message.contains("link_3 stands")
                && message.contains("send a wider tolerance_rad"),
            "{message}"
        );
        assert_eq!(stopped, Err(PlanFailure::Stopped));
    }

    /// Whether the plain walk, a run from a state that is not the start, of the sliding
    /// box from x = -0.3 to 0.3 passes, at `gap` meters from a wall of voxels beside it or,
    /// with no wall, between a pair of its own body `apart` meters apart.
    fn sliding_walk_passes(gap: Option<f64>, apart: Option<f64>) -> bool {
        // The wall's face stands at y = 0.1, so the box's face, 5 cm from its center, at
        // y = 0.1 less the gap.
        let geometry = sliding_box([0.1; 3], 0.05 - gap.unwrap_or(0.0));
        let wall: Vec<[f64; 3]> = gap
            .map(|_| {
                (-50..=50)
                    .flat_map(|x| {
                        (-7..=7).map(move |z| [x as f64 * VOXEL_M, 0.105, z as f64 * VOXEL_M])
                    })
                    .collect()
            })
            .unwrap_or_default();
        let (map, field) = world(VOXEL_M, [-0.6, -0.2, -0.1], [0.6, 0.2, 0.1], &wall);
        let model = apart.map(StandsApart);
        let arms = one_arm(&geometry, model.as_ref().map(|m| m as &dyn SelfModel<1>));
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let checks = PathChecks::new(&arms, &scene, [0.45], Clearances::uniform(MIN_CLEARANCE_M));
        checks.walk_run(&[[-0.3]], &[0.3]).is_ok()
    }

    // A motion that holds 2 mm more than `MIN_CLEARANCE_M` from the map, a spare of 2 mm
    // over its one moving body, passes; one that holds 0.5 mm more, a spare under
    // `MIN_SPARE_M`, fails at its first state.
    #[test]
    fn a_motion_two_millimeters_past_its_clearance_from_the_map_passes() {
        assert!(sliding_walk_passes(Some(MIN_CLEARANCE_M + 2e-3), None));
        assert!(!sliding_walk_passes(Some(MIN_CLEARANCE_M + 5e-4), None));
    }

    // A motion whose own pair holds 3 mm more than `MIN_CLEARANCE_M`, a spare of 1.5 mm
    // over its two moving bodies, passes; one whose pair holds 0.5 mm more, a spare of
    // 0.25 mm, fails at its first state.
    #[test]
    fn a_motion_three_millimeters_past_its_clearance_between_its_own_links_passes() {
        assert!(sliding_walk_passes(None, Some(MIN_CLEARANCE_M + 3e-3)));
        assert!(!sliding_walk_passes(None, Some(MIN_CLEARANCE_M + 5e-4)));
    }

    /// The distance from the tip of `two_links` at `q` to a ball of radius 5 cm at
    /// (-0.1, 0, 0): a pair of its own body.
    struct TipAndBall;

    impl SelfModel<2> for TipAndBall {
        fn clearance(&self, q: &[f64; 2], _: Moving, _: f64) -> f64 {
            let tip = [
                0.3 * q[0].cos() + 0.25 * (q[0] + q[1]).cos(),
                0.3 * q[0].sin() + 0.25 * (q[0] + q[1]).sin(),
            ];
            ((tip[0] + 0.1).powi(2) + tip[1].powi(2)).sqrt() - 0.05
        }

        fn nearest_pair(&self, _: &[f64; 2], _: Moving) -> (String, String) {
            ("link_2".to_string(), "the ball".to_string())
        }
    }

    /// Where a corner of the outer end of `two_links`'s second link stands at `q`, on the
    /// side `side`, 1 or -1, of the link.
    fn outer_corner(q: &[f64; 2], side: f64) -> [f64; 3] {
        let (elbow, along) = (q[0], q[0] + q[1]);
        let (x, y) = (0.25, 0.02 * side);
        [
            0.3 * elbow.cos() + x * along.cos() - y * along.sin(),
            0.3 * elbow.sin() + x * along.sin() + y * along.cos(),
            0.0,
        ]
    }

    // On drawn worlds about a planar arm, at a drawn clearance, every straight
    // motion and every rounded path through three drawn configurations that the walk
    // passes, a path at the lever of its tangent (`Arms::lever_along`), keeps
    // the requested clearance from the map and between its own pair at every state of a dense
    // check, each link point moving at most `DENSE_M` between two. Each world
    // holds a voxel within 1.5 cm of where an outer corner of the second link passes
    // partway along the first motion, where a corner grazing a voxel's edge comes nearer
    // between two states than at either, and up to two drawn blocks besides.
    #[hegel::test(test_cases = 200)]
    fn conservative_advancement_misses_no_contact_a_dense_check_finds(tc: TestCase) {
        let joint = || -> f64 { tc.draw(gs::floats().min_value(-2.5).max_value(2.5)) };
        let turn = || -> f64 { tc.draw(gs::floats().min_value(-0.6).max_value(0.6)) };
        let from = [joint(), joint()];
        let via = [from[0] + turn(), from[1] + turn()];
        let to = [via[0] + turn(), via[1] + turn()];
        let partway = toward(
            &from,
            &via,
            tc.draw(gs::floats().min_value(0.2).max_value(0.8)),
        );
        let side = if tc.draw(gs::booleans()) { 1.0 } else { -1.0 };
        let corner = outer_corner(&partway, side);
        let near = || -> f64 { tc.draw(gs::floats().min_value(-0.015).max_value(0.015)) };
        let grazed = [corner[0] + near(), corner[1] + near(), 0.0];
        let blocks = tc.draw(gs::integers::<usize>().min_value(0).max_value(2));
        let points: Vec<[f64; 3]> = std::iter::once(grazed)
            .chain((0..blocks).flat_map(|_| {
                let angle: f64 = tc.draw(gs::floats().min_value(-3.1).max_value(3.1));
                let radius: f64 = tc.draw(gs::floats().min_value(0.15).max_value(0.55));
                let side = tc.draw(gs::integers::<i32>().min_value(1).max_value(4));
                let (cx, cy) = (radius * angle.cos(), radius * angle.sin());
                (0..side).flat_map(move |i| {
                    (0..side).map(move |j| {
                        [
                            cx + f64::from(i) * VOXEL_M,
                            cy + f64::from(j) * VOXEL_M,
                            0.0,
                        ]
                    })
                })
            }))
            .collect();
        let (map, field) = world(VOXEL_M, [-0.7, -0.7, -0.1], [0.7, 0.7, 0.1], &points);
        let geometry = two_links();
        let arms = one_arm(&geometry, Some(&TipAndBall));
        let min_clearance: f64 = tc.draw(gs::floats().min_value(0.0).max_value(0.01));
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let checks = PathChecks::new(
            &arms,
            &scene,
            [2.9, 2.9],
            Clearances::uniform(min_clearance),
        );
        tc.assume(checks.surroundings.clear(&arms, &from));
        let dense = Surroundings::for_request(&map, &field, Clearances::uniform(min_clearance));
        let keeps = |q: &[f64; 2]| dense.clear(&arms, q);
        if checks.walk_run(&[from], &via).is_ok() {
            let count = (arms.displacement(&from, &via) / DENSE_M).ceil() as usize;
            for k in 0..=count {
                let q = toward(&from, &via, k as f64 / count.max(1) as f64);
                assert!(
                    keeps(&q),
                    "the motion from {from:?} to {via:?} misses {q:?}"
                );
            }
        }
        let path = RoundedPath::joint_path(&vectors(&[from, via, to]));
        let share: [f64; 2] = path
            .max_abs_tangent(0.0, path.length())
            .try_into()
            .expect("a share of the tangent per joint");
        let lever = arms.lever_along(&share);
        let at =
            |s: f64| -> [f64; 2] { path.at(s).as_slice().try_into().expect("a configuration") };
        if checks
            .advance_by_spare(0.0, path.length(), lever, at, &mut |_| {})
            .is_ok()
        {
            let count = (path.length() * arms.lever() / DENSE_M).ceil() as usize;
            for k in 0..=count {
                let q = at(path.length() * k as f64 / count.max(1) as f64);
                assert!(
                    keeps(&q),
                    "the path through {from:?}, {via:?} and {to:?} misses {q:?}"
                );
            }
        }
    }

    // A departure from a start below the requested clearance keeps the floor 0 its start set as
    // its distance rises through the requested clearance: just above it, a step of either term
    // is its distance over twice its moving bodies. From a start at or above
    // the requested clearance, a step is the room above it over twice the moving bodies.
    #[test]
    fn a_departure_steps_by_the_room_above_the_floor_its_start_set() {
        let just_above = MIN_CLEARANCE_M + 1e-5;
        for moved in MOVED {
            let rising = departing_step(just_above, 0.0, moved);
            assert_eq!(rising, just_above / (2.0 * moved));
            assert!(rising >= MIN_DEPARTURE_STEP_M);
            assert_eq!(
                departing_step(MIN_CLEARANCE_M + 0.004, MIN_CLEARANCE_M, moved),
                (MIN_CLEARANCE_M + 0.004 - MIN_CLEARANCE_M) / (2.0 * moved)
            );
        }
    }

    // A start below the requested clearance sets the floor 0, and one far enough above it sets
    // the requested clearance. From one 0.1 mm above it, under twice the moving bodies times
    // the shortest step above it, a step of either term is the shortest step. The floor
    // is never below 0.
    #[test]
    fn a_start_just_above_the_minimum_clearance_steps_the_shortest_step() {
        for moved in MOVED {
            assert_eq!(
                floor_of(MIN_CLEARANCE_M - 1e-4, MIN_CLEARANCE_M, moved),
                0.0
            );
            assert_eq!(
                floor_of(MIN_CLEARANCE_M + 0.01, MIN_CLEARANCE_M, moved),
                MIN_CLEARANCE_M
            );
            let start = MIN_CLEARANCE_M + 1e-4;
            let step = departing_step(start, floor_of(start, MIN_CLEARANCE_M, moved), moved);
            assert!(
                (MIN_DEPARTURE_STEP_M..MIN_DEPARTURE_STEP_M + 1e-8).contains(&step),
                "{step}"
            );
            assert_eq!(floor_of(1e-4, 0.0, moved), 0.0);
        }
    }

    // A plate 1 mm thick slides along x through a voxel of 2 mm, from 5 mm before it to
    // 3 cm past it, at a clearance of 0: a step of the plate moves each of its points by
    // the step itself, so the walk steps the 5 mm of its spare onto the voxel's face,
    // which falls short, and refuses the motion. A step of twice the spare, of four times
    // it, or of `MAX_STEP_M`, lands past the voxel at 2 mm or more and passes over the
    // states in contact.
    #[test]
    fn a_plate_sliding_through_a_voxel_is_refused_however_far_it_steps() {
        const VOXEL: f64 = 0.002;
        const PLATE: [f64; 3] = [0.001, 0.04, 0.04];
        let (map, field) = world(VOXEL, [-0.1; 3], [0.1; 3], &[[0.011, 0.0, 0.0]]);
        let face =
            map.center(map.key([0.011, 0.0, 0.0]).expect("a voxel of the map"))[0] - VOXEL / 2.0;
        let geometry = sliding_box(PLATE, 0.0);
        let arms = one_arm(&geometry, None);
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let from = [face - 0.005 - PLATE[0] / 2.0];
        let to = [face + 0.03];
        let checks = PathChecks::new(&arms, &scene, [-0.4], Clearances::uniform(0.0));
        let touching = Surroundings::new(&map, &field, [0.0; TERMS]);
        assert!(touching.contact(&arms, &[face + VOXEL / 2.0]).is_some());
        let gap = checks.distances(&from)[0];
        assert!(
            (gap - 0.005).abs() < 1e-12,
            "the plate starts {gap} m from the voxel"
        );
        assert!(checks.walk_run(&[from], &to).is_err());
    }

    /// A goal sampler that answers one configuration where it is valid.
    struct At<const N: usize>([f64; N]);

    impl<const N: usize> GoalSampler<N> for At<N> {
        fn sample_from(
            &self,
            _: &PlacedGoal,
            _: &[f64; N],
            _: usize,
            _: &mut Draws,
            valid: &dyn Fn(&[f64; N]) -> bool,
        ) -> Option<[f64; N]> {
            valid(&self.0).then_some(self.0)
        }
    }

    /// The goal of a grasp point at the origin of the grasp point of the arm at
    /// `position_in`, and turned as the grasp point of the arm at `orientation_in`, each in the
    /// robot frame where it names no arm.
    fn in_frames(position_in: Option<usize>, orientation_in: Option<usize>) -> Goal {
        let reference = |arm: Option<usize>| {
            arm.map_or(Reference::Robot, |arm| Reference::Arm {
                arm,
                frame: Frame::GraspPoint,
            })
        };
        let within = PositiveFinite::parse(0.01).expect("a tolerance above 0");
        Goal::new(
            1,
            Vec::new(),
            vec![PositionTarget {
                frame: Frame::GraspPoint,
                reference: reference(position_in),
                position: Vector3::zeros(),
                tolerance_m: within,
            }],
            vec![OrientationTarget {
                frame: Frame::GraspPoint,
                reference: reference(orientation_in),
                orientation: UnitQuaternion::identity(),
                tolerance_rad: within,
                free_axis: None,
            }],
        )
        .expect("a valid goal")
    }

    /// The order in which a goal sample draws the arms of `goals`, named `names`.
    fn order_of(goals: &[Goal], names: &[&str]) -> Vec<usize> {
        let sampler = At([0.0]);
        let goals: Vec<ArmGoal<1>> = goals
            .iter()
            .map(|goal| ArmGoal {
                goal,
                sampler: &sampler,
            })
            .collect();
        sampling_order(&goals, names)
    }

    /// The goal of the one joint of an arm within 0.01 rad of 0.
    fn at_zero() -> Goal {
        let within = PositiveFinite::parse(0.01).expect("a tolerance above 0");
        let joint = JointTarget {
            joint: 0,
            position: 0.0,
            above: within,
            below: within,
        };
        Goal::new(1, vec![joint], Vec::new(), Vec::new()).expect("a valid goal")
    }

    // The arms sample in the group's order where no goal is in a frame of another arm and their
    // names follow it; an arm whose goal is in the frames of other arms samples after them,
    // through a chain of such arms; a frame of its own arm orders nothing; and the arms whose
    // frames name one another sample in the order of their names, after the arms whose frames
    // no arm left names, as MoveIt samples a circular dependency in the order its sort leaves.
    #[test]
    fn an_arm_samples_after_the_arms_in_whose_frames_its_goal_is() {
        let order = |goals: &[Goal]| order_of(goals, &["a", "b", "c"][..goals.len()]);
        let robot = in_frames(None, None);
        let in_arm = |arm: usize| in_frames(Some(arm), None);
        assert_eq!(order(&[robot.clone(), robot.clone()]), [0, 1]);
        assert_eq!(order(&[in_arm(1), robot.clone()]), [1, 0]);
        assert_eq!(order(&[robot.clone(), in_arm(0)]), [0, 1]);
        assert_eq!(order(&[in_frames(None, Some(1)), robot.clone()]), [1, 0]);
        assert_eq!(
            order(&[
                in_frames(Some(2), None),
                robot.clone(),
                in_frames(None, Some(1))
            ]),
            [1, 2, 0]
        );
        assert_eq!(order(&[in_arm(0)]), [0]);
        assert_eq!(order(&[in_arm(1), in_arm(0)]), [0, 1]);
        assert_eq!(order(&[in_arm(2), robot, in_arm(0)]), [1, 0, 2]);
    }

    // Among arms that no frame orders, an arm whose goal names joints samples first, and then
    // the arms by name, as MoveIt's OrderSamplers puts a joint sampler first and then the
    // groups by name; a goal in a frame of another arm still samples after that arm, and the
    // arms whose frames name one another sample by name.
    #[test]
    fn a_joint_goal_samples_first_and_then_the_arms_by_name() {
        let robot = in_frames(None, None);
        let names = ["right_arm", "left_arm"];
        assert_eq!(order_of(&[robot.clone(), robot.clone()], &names), [1, 0]);
        assert_eq!(order_of(&[robot.clone(), at_zero()], &["a", "b"]), [1, 0]);
        assert_eq!(order_of(&[at_zero(), robot.clone()], &names), [0, 1]);
        assert_eq!(order_of(&[at_zero(), at_zero()], &names), [1, 0]);
        assert_eq!(
            order_of(&[at_zero(), in_frames(Some(0), None)], &names),
            [0, 1]
        );
        assert_eq!(
            order_of(&[in_frames(Some(1), None), at_zero()], &["a", "b"]),
            [1, 0]
        );
        let one_another = [in_frames(Some(1), None), in_frames(Some(0), None)];
        assert_eq!(order_of(&one_another, &names), [1, 0]);
    }

    // From -0.6 rad to 0.6 rad with the slide out at 0.5 m, a point of the cube of
    // `turn_and_slide` moves over half a meter, within the reach bound: the reach of the
    // turn covers the slide's travel past it.
    #[test]
    fn the_reach_of_a_turn_covers_the_slide_past_it() {
        let geometry = turn_and_slide();
        let arm = Arm::new("arm", &geometry);
        let (from, to) = ([-0.6, 0.5], [0.6, 0.5]);
        let pieces = |q: &[f64; 2]| -> Vec<Placed> {
            arm.bodies(q)
                .into_iter()
                .map(|(_, body)| match body {
                    Body::Piece(piece) => piece,
                    Body::Shape(_) => panic!("the arm carries no object"),
                })
                .collect()
        };
        let moved = pieces(&from)
            .iter()
            .zip(&pieces(&to))
            .flat_map(|(a, b)| {
                a.vertices()
                    .zip(b.vertices())
                    .map(|(p, q)| (q - p).norm())
                    .collect::<Vec<_>>()
            })
            .fold(0.0, f64::max);
        assert!(moved > 0.5, "a point of the cube moves {moved} m");
        assert!(
            moved <= arm.displacement(&from, &to),
            "a point of the cube moves {moved} m, past the bound {} m",
            arm.displacement(&from, &to)
        );
    }

    // A wall of voxels along x from the origin to 0.75 m stands across every turn of the
    // cube of `turn_and_slide` from -0.6 rad to 0.6 rad, at any radius the slide sets, and
    // the turn's limits reach no way around it: the plan finds no path. The reach of the
    // turn covers the slide's travel, so no walk passes the cube through the wall.
    #[test]
    fn a_world_with_no_path_gives_no_path() {
        let wall: Vec<[f64; 3]> = (0..=75).map(|i| [f64::from(i) * 0.01, 0.0, 0.0]).collect();
        let (map, field) = world(0.02, [-0.8, -0.8, -0.2], [0.8, 0.8, 0.2], &wall);
        let geometry = turn_and_slide();
        let arms = one_arm(&geometry, None);
        let (start, end) = ([-0.6, 0.5], [0.6, 0.5]);
        let goal = joint_goal(end);
        let answer = plan_path(
            &arms,
            &Scene {
                map: &map,
                field: &field,
                stamp: 1,
                objects: Objects::none(),
            },
            &PlanRequest {
                start,
                start_tolerance: [0.0; 2],
                goals: vec![ArmGoal {
                    goal: &goal,
                    sampler: &At(end),
                }],
                path_orientations: &[],
                goal_samples: NonZeroUsize::new(1).expect("nonzero"),
                planner: Planner::RrtConnect,
                refiner: None,
                deadline: Instant::now() + Duration::from_secs(600),
                max_iterations: NonZeroU64::new(20_000).expect("nonzero"),
                attempts: NonZeroU32::MIN,
                seed: 7,
                clearances: Clearances::uniform(MIN_CLEARANCE_M),
                stop: None,
            },
        );
        assert_eq!(
            answer,
            Err(PlanFailure::NoPath(
                "RRTConnect found no path within 20000 iterations, keeping the plan's \
                 clearance, 0.0210 m from the map and the objects"
                    .to_string()
            ))
        );
    }

    // The gantry's cube runs 50 cm along x to the origin and then 50 cm along y, past a
    // block of voxels inside the corner, 6 cm from each run. Rounded within 0.1 m, the
    // corner sweeps the cube through the block. The plan adds a waypoint on each run near
    // the corner, and the rounded path through its answer keeps `MIN_CLEARANCE_M` at every
    // state of a dense check.
    #[test]
    fn a_corner_rounded_into_a_block_gets_waypoints_until_its_rounding_clears() {
        let block: Vec<[f64; 3]> = [-0.085, -0.075]
            .into_iter()
            .flat_map(|x| [0.075, 0.085].map(|y| [x, y, 0.0]))
            .collect();
        let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], &block);
        let geometry = gantry();
        let arms = one_arm(&geometry, None);
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let planned = [[-0.5, 0.0], [0.0, 0.0], [0.0, 0.5]];
        let checks = PathChecks::new(
            &arms,
            &scene,
            planned[0],
            Clearances::uniform(MIN_CLEARANCE_M),
        );
        let rounded_first = RoundedPath::joint_path(&vectors(&planned));
        let dense = Surroundings::for_request(&map, &field, Clearances::uniform(MIN_CLEARANCE_M));
        let at = |path: &RoundedPath, s: f64| -> [f64; 2] {
            path.at(s).as_slice().try_into().expect("a configuration")
        };
        let probes = |path: &RoundedPath| -> Vec<[f64; 2]> {
            let count = (path.length() * arms.lever() / DENSE_M).ceil() as usize;
            (0..=count)
                .map(|k| at(path, path.length() * k as f64 / count as f64))
                .collect()
        };
        assert!(
            probes(&rounded_first)
                .iter()
                .any(|q| !dense.clear(&arms, q)),
            "the corner's rounding clears the block: nothing to repair"
        );
        let deadline = Instant::now() + Duration::from_secs(3600);
        let answer = match answered(&checks, &vectors(&planned), Some(deadline), None) {
            Ok(answer) => answer,
            Err(failure) => panic!("the corner is not repaired: {failure}"),
        };
        for q in probes(&RoundedPath::joint_path(&vectors(&answer))) {
            assert!(
                dense.clear(&arms, &q),
                "the rounded path through {answer:?} touches the block at {q:?}"
            );
        }
        assert_eq!(answer.len(), planned.len() + 2, "{answer:?}");
        // A check of a caller's path finds the corner the plan repairs, and passes the
        // repaired path.
        let check = |waypoints: &[[f64; 2]]| {
            check_path(
                &arms,
                &scene,
                &CheckRequest {
                    start: planned[0],
                    start_tolerance: [0.0; 2],
                    waypoints,
                    clearances: Clearances::uniform(MIN_CLEARANCE_M),
                    deadline,
                },
            )
            .unwrap_or_else(|failure| panic!("{failure}"))
        };
        let unrepaired = check(&planned[1..]);
        assert_eq!(unrepaired.clear_waypoints, 1, "{unrepaired:?}");
        assert!(
            matches!(
                unrepaired.fault,
                Some(PathFault::Clearance {
                    place: Place::Corner(1),
                    ..
                })
            ),
            "{unrepaired:?}"
        );
        let repaired = check(&answer[1..]);
        assert_eq!(
            (repaired.clear_waypoints, repaired.fault),
            (answer.len() - 1, None)
        );
    }

    #[test]
    fn a_later_crossing_leaves_the_whole_rounded_corner_checked() {
        let start = [0.0, -0.5];
        let turn = [0.0, 0.0];
        let stop = [0.7, 0.0];
        let path = RoundedPath::joint_path(&vectors(&[start, turn, stop]));
        // A right-angle blend begins one radius before the turn. The last run
        // crosses it a quarter of the way from there to the stop. The voxel
        // touches the gantry farther around the arc, at 60 degrees.
        let radius =
            control_core::path_timing::JOINT_PATH_CORNER_DEVIATION * (1.0 + 2.0_f64.sqrt());
        let from = -start[1] - radius;
        let x = path.at(from + (path.length() - from) / 4.0)[0];
        let waypoints = [turn, stop, stop, [0.7, -0.5], [x, -0.5], [x, 0.5]];
        let block = [[0.125, -0.045, 0.0]];
        let check = gantry_check(start, &waypoints, &block, &|| false).expect("a path check");
        assert!(
            matches!(
                check.fault,
                Some(PathFault::Clearance {
                    place: Place::Corner(1),
                    ..
                })
            ),
            "{check:?}"
        );
    }

    /// The goal of a chain of two joints at `end`, each joint within 0.01 of it.
    fn joint_goal(end: [f64; 2]) -> Goal {
        let tolerance = PositiveFinite::parse(0.01).expect("a positive tolerance");
        Goal::new(
            2,
            (0..2)
                .map(|joint| crate::goal::JointTarget {
                    joint,
                    position: end[joint],
                    above: tolerance,
                    below: tolerance,
                })
                .collect(),
            Vec::new(),
            Vec::new(),
        )
        .expect("a valid goal")
    }

    fn gantry_position(x: f64) -> Goal {
        Goal::new(
            2,
            vec![],
            vec![PositionTarget {
                reference: Reference::Robot,
                frame: Frame::GraspPoint,
                position: Vector3::new(x, 0.0, 0.0),
                tolerance_m: PositiveFinite::parse(0.005).unwrap(),
            }],
            vec![],
        )
        .unwrap()
    }

    #[test]
    fn an_out_of_reach_pose_ends_at_the_empty_ik_bound_before_the_deadline() {
        let course = Course::gantry_past_the_block();
        let sampler = IkGoalSampler::new(course.geometry.chain().clone());
        let goal = gantry_position(2.0);
        let deadline = Instant::now() + Duration::from_secs(60);
        let failure = plan_path(
            &one_arm(&course.geometry, None),
            &course.scene(),
            &course.request(&goal, &sampler, None, deadline),
        );
        assert_eq!(
            failure,
            Err(PlanFailure::Unreachable(format!(
                "inverse kinematics found no configuration that meets the goal in {MAX_EMPTY_IK_SAMPLES} goal samples or by the deadline"
            )))
        );
        const { assert!(MAX_EMPTY_IK_SAMPLES < MAX_GOAL_SAMPLING_ATTEMPTS) };
    }

    #[test]
    fn a_candidate_in_one_attempt_leaves_the_other_at_the_empty_ik_bound() {
        struct OneCandidate(AtomicBool);

        impl GoalSampler<2> for OneCandidate {
            fn sample_from(
                &self,
                _: &PlacedGoal,
                working: &[f64; 2],
                _: usize,
                _: &mut Draws,
                valid: &dyn Fn(&[f64; 2]) -> bool,
            ) -> Option<[f64; 2]> {
                (self.0.swap(false, Ordering::Relaxed) && valid(working)).then_some(*working)
            }
        }

        let geometry = gantry();
        let plan = PlanGoals {
            goals: &[ArmGoal {
                goal: &gantry_position(0.0),
                sampler: &OneCandidate(AtomicBool::new(true)),
            }],
            arms: &one_arm(&geometry, None),
            start: [0.0; 2],
            goal_samples: NonZeroUsize::MIN,
            seed: 0,
            ended: &|| false,
            valid: &|_, _| true,
            found_a_goal: &AtomicBool::new(false),
            goals_alone: None,
        };
        let mut first = plan.sampling(0);
        let mut empty = plan.sampling(1);
        let mut goal = [0.0; 2];
        assert_eq!(first.sample(&mut goal).unwrap(), GoalSample::Found);
        for _ in 0..MAX_EMPTY_IK_SAMPLES {
            assert_eq!(empty.sample(&mut goal).unwrap(), GoalSample::Missed);
        }
        assert_eq!(empty.sample(&mut goal).unwrap(), GoalSample::Ended);
    }

    #[test]
    fn a_new_stamp_repeats_the_first_pose_goal() {
        let course = Course::new(gantry(), &[], [0.0; 2], [0.4, 0.0]);
        let sampler = IkGoalSampler::new(course.geometry.chain().clone());
        let goal = gantry_position(course.end[0]);
        let placed = goal.placed_for(0, |_, _| unreachable!());
        let request = course.request(
            &goal,
            &sampler,
            None,
            Instant::now() + Duration::from_secs(60),
        );
        let first = |stamp| {
            let arms = one_arm(&course.geometry, None);
            let scene = Scene {
                stamp,
                ..course.scene()
            };
            let path = plan_path(&arms, &scene, &request).expect("a reachable pose");
            let end = *path.last().unwrap();
            assert!(placed.met(course.geometry.chain(), &end));
            end
        };
        let expected = sampler
            .sample_from(
                &placed,
                &course.start,
                MAX_STATE_SAMPLING_ATTEMPTS,
                &mut Draws::new(u64::from(request.seed)),
                &|_| true,
            )
            .unwrap();
        assert_eq!(first(1), expected);
        assert_eq!(first(2), expected);
    }

    #[test]
    fn collision_rejections_keep_the_full_pose_sampling_budget() {
        let course = Course::new(gantry(), &[[0.4, 0.0, 0.0]], [0.0; 2], [0.4, 0.0]);
        let goal = gantry_position(course.end[0]);
        let sampler = At(course.end);
        let deadline = Instant::now() + Duration::from_secs(60);
        let failure = plan_path(
            &one_arm(&course.geometry, None),
            &course.scene(),
            &course.request(&goal, &sampler, None, deadline),
        );
        let Err(PlanFailure::Unreachable(message)) = failure else {
            panic!("a blocked goal: {failure:?}");
        };
        assert!(message.starts_with(&format!(
            "the goal sampling rejected {MAX_GOAL_SAMPLING_ATTEMPTS} configurations that meet the goal"
        )), "{message}");
    }

    /// A course of a chain of two joints, `geometry`, from `start` to `end` among the voxels
    /// of `block`, in a map of 1 cm voxels 1.2 m across.
    struct Course {
        map: VoxelMap,
        field: DistanceField,
        geometry: ChainGeometry<2>,
        start: [f64; 2],
        end: [f64; 2],
    }

    impl Course {
        fn new(
            geometry: ChainGeometry<2>,
            block: &[[f64; 3]],
            start: [f64; 2],
            end: [f64; 2],
        ) -> Self {
            let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], block);
            Self {
                map,
                field,
                geometry,
                start,
                end,
            }
        }

        /// The gantry from (0, 0) to (0.45, 0.45), past the block on its diagonal.
        fn gantry_past_the_block() -> Self {
            Self::new(
                gantry(),
                &diagonal_block().collect::<Vec<_>>(),
                [0.0, 0.0],
                [0.45, 0.45],
            )
        }

        fn scene(&self) -> Scene<'_> {
            Scene {
                map: &self.map,
                field: &self.field,
                stamp: 1,
                objects: Objects::none(),
            }
        }

        /// The plan of the course by RRTConnect, its path refined by `refiner`, by
        /// `deadline`.
        fn plan(
            &self,
            refiner: Option<Refiner>,
            deadline: Instant,
        ) -> Result<Vec<[f64; 2]>, PlanFailure> {
            let goal = joint_goal(self.end);
            let sampler = At(self.end);
            plan_path(
                &one_arm(&self.geometry, None),
                &self.scene(),
                &self.request(&goal, &sampler, refiner, deadline),
            )
        }

        fn request<'a>(
            &self,
            goal: &'a Goal,
            sampler: &'a dyn GoalSampler<2>,
            refiner: Option<Refiner>,
            deadline: Instant,
        ) -> PlanRequest<'a, 2, 2> {
            PlanRequest {
                start: self.start,
                start_tolerance: [0.0; 2],
                goals: vec![ArmGoal { goal, sampler }],
                path_orientations: &[],
                goal_samples: NonZeroUsize::new(1).expect("nonzero"),
                planner: Planner::RrtConnect,
                refiner,
                deadline,
                max_iterations: NonZeroU64::new(20_000).expect("nonzero"),
                attempts: NonZeroU32::MIN,
                seed: 7,
                clearances: Clearances::uniform(MIN_CLEARANCE_M),
                stop: None,
            }
        }

        /// RRTConnect's path and the path CHOMP refines it into, each passing a check of a
        /// caller's path, and the CHOMP cost of each.
        fn planned_and_refined(&self) -> ([Vec<[f64; 2]>; 2], [f64; 2]) {
            let far = Instant::now() + Duration::from_secs(600);
            let arms = one_arm(&self.geometry, None);
            let paths = [None, Some(Refiner::Chomp)].map(|refiner| {
                let path = self
                    .plan(refiner, far)
                    .unwrap_or_else(|failure| panic!("{refiner:?}: {failure}"));
                let check = check_path(
                    &arms,
                    &self.scene(),
                    &CheckRequest {
                        start: path[0],
                        start_tolerance: [0.0; 2],
                        waypoints: &path[1..],
                        clearances: Clearances::uniform(MIN_CLEARANCE_M),
                        deadline: far,
                    },
                )
                .unwrap_or_else(|failure| panic!("{failure}"));
                assert_eq!(
                    (check.clear_waypoints, check.fault),
                    (path.len() - 1, None),
                    "{refiner:?}"
                );
                path
            });
            let costs = paths
                .each_ref()
                .map(|path| chomp::path_cost(&arms, &self.field, path, MIN_CLEARANCE_M));
            (paths, costs)
        }
    }

    // Past the block on the diagonal, the plan that CHOMP refines answers a path other than
    // RRTConnect's on the same request, which a check of a caller's path passes, and whose
    // CHOMP cost lies below that of RRTConnect's path (criteria 1 and 2).
    #[test]
    fn a_refined_plan_passes_its_check_and_costs_less_than_the_planners() {
        let ([planned, refined], [planned_cost, refined_cost]) =
            Course::gantry_past_the_block().planned_and_refined();
        assert_ne!(refined, planned, "CHOMP refines RRTConnect's path");
        assert!(
            refined_cost < planned_cost,
            "{refined_cost} against {planned_cost}"
        );
    }

    // The two revolute joints turn their links around a block in their way: the refined
    // plan passes its check and costs no more than RRTConnect's path.
    #[test]
    fn a_refined_plan_of_turning_joints_passes_its_check_and_costs_no_more() {
        let block: Vec<[f64; 3]> = (0..4)
            .map(|k| [0.3 + 0.01 * f64::from(k), 0.3, 0.0])
            .collect();
        let course = Course::new(two_links(), &block, [0.0, 0.3], [1.4, -0.3]);
        let (_, [planned_cost, refined_cost]) = course.planned_and_refined();
        assert!(
            refined_cost <= planned_cost,
            "{refined_cost} against {planned_cost}"
        );
    }

    // The same request on the same map gives the same refined path (criterion 3).
    #[test]
    fn the_same_request_gives_the_same_refined_path() {
        let course = Course::gantry_past_the_block();
        let far = Instant::now() + Duration::from_secs(600);
        let plan = || {
            course
                .plan(Some(Refiner::Chomp), far)
                .unwrap_or_else(|failure| panic!("{failure}"))
        };
        assert_eq!(plan(), plan());
    }

    // A refinement past the plan's deadline answers what one before it answers: its walks
    // repair corners to their end whatever the time, so the refined path does not hang on
    // the plan's timing.
    #[test]
    fn a_refinement_past_its_deadline_answers_as_one_before_it() {
        let course = Course::gantry_past_the_block();
        let far = Instant::now() + Duration::from_secs(600);
        let planned = course
            .plan(None, far)
            .unwrap_or_else(|failure| panic!("{failure}"));
        let arms = one_arm(&course.geometry, None);
        let scene = course.scene();
        let checks = PathChecks::new(
            &arms,
            &scene,
            course.start,
            Clearances::uniform(MIN_CLEARANCE_M),
        );
        let goal = joint_goal(course.end);
        let sampler = At(course.end);
        let refine = |deadline: Instant| {
            let request = course.request(&goal, &sampler, Some(Refiner::Chomp), deadline);
            refined(&arms, &scene, &checks, &request, planned.clone())
                .unwrap_or_else(|failure| panic!("{failure}"))
        };
        let before = refine(far);
        assert_ne!(before, planned, "CHOMP refines RRTConnect's path");
        assert_eq!(refine(Instant::now()), before);
    }

    /// The check of `waypoints` from the start `start` of the gantry around `block`'s
    /// voxels, its walks ended once `ended` holds.
    fn gantry_check(
        start: [f64; 2],
        waypoints: &[[f64; 2]],
        block: &[[f64; 3]],
        ended: &dyn Fn() -> bool,
    ) -> Result<PathCheck, CheckFailure> {
        let (map, field) = world(VOXEL_M, [-1.2, -0.6, -0.1], [1.2, 0.6, 0.1], block);
        let geometry = gantry();
        let arms = one_arm(&geometry, None);
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let request = CheckRequest {
            start,
            start_tolerance: [0.0; 2],
            waypoints,
            clearances: Clearances::uniform(MIN_CLEARANCE_M),
            deadline: Instant::now(),
        };
        check_path_until(&arms, &scene, &request, ended)
    }

    /// The four voxels of a block on the gantry's diagonal, 12 cm out along each axis.
    fn diagonal_block() -> impl Iterator<Item = [f64; 3]> {
        [0.115, 0.125]
            .into_iter()
            .flat_map(|x| [0.115, 0.125].map(|y| [x, y, 0.0]))
    }

    /// A self model of the gantry whose pair stands 1 cm apart at the origin and farther by
    /// how far the cube stands from it.
    struct RisingFromTheOrigin;

    impl SelfModel<2> for RisingFromTheOrigin {
        fn clearance(&self, q: &[f64; 2], _: Moving, _: f64) -> f64 {
            0.01 + q[0].hypot(q[1])
        }

        fn nearest_pair(&self, _: &[f64; 2], _: Moving) -> (String, String) {
            ("link_2".to_string(), "its base".to_string())
        }
    }

    // A start short of the plan's clearance of the robot's own body, a path from it around a
    // block by a waypoint off the straight line to its end, then on through a waypoint on
    // that line: the run from that waypoint is walked by its spare, and the path passes. The
    // straight path to that waypoint runs into the block.
    #[test]
    fn a_run_on_the_starts_line_after_a_waypoint_off_it_walks_by_its_spare() {
        let block: Vec<[f64; 3]> = [0.115, 0.125]
            .into_iter()
            .flat_map(|x| [0.115, 0.125].map(|y| [x, y, 0.0]))
            .collect();
        let (map, field) = world(VOXEL_M, [-1.2, -0.6, -0.1], [1.2, 0.6, 0.1], &block);
        let geometry = gantry();
        let arms = one_arm(&geometry, Some(&RisingFromTheOrigin));
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let checked = |waypoints: &[[f64; 2]]| {
            check_path(
                &arms,
                &scene,
                &CheckRequest {
                    start: [0.0, 0.0],
                    start_tolerance: [0.0; 2],
                    waypoints,
                    clearances: Clearances::uniform(MIN_CLEARANCE_M),
                    deadline: Instant::now() + Duration::from_secs(3600),
                },
            )
            .unwrap_or_else(|failure| panic!("{failure}"))
        };
        let around = [[0.0, 0.25], [0.25, 0.25], [0.45, 0.45]];
        let check = checked(&around);
        assert_eq!((check.clear_waypoints, check.fault), (3, None));
        let straight = checked(&around[1..]);
        assert_eq!(check_place(&straight), Some(Place::Run(0)), "{straight:?}");
    }

    // A simplified path that runs through a block fails its check, and the plan answers
    // the planned path around it, which passes; with no block the simplified path passes
    // and is the answer.
    #[test]
    fn a_plan_whose_simplified_path_fails_its_check_answers_the_planned_path() {
        let planned: Vec<Vec<f64>> = [[0.0, 0.0], [0.0, 0.25], [0.4, 0.25], [0.4, 0.0]]
            .map(Vec::from)
            .to_vec();
        let simplified: Vec<Vec<f64>> = [[0.0, 0.0], [0.4, 0.0]].map(Vec::from).to_vec();
        let geometry = gantry();
        let arms = one_arm(&geometry, None);
        let deadline = Instant::now() + Duration::from_secs(3600);
        let answer = |block: &[[f64; 3]]| {
            let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], block);
            let scene = Scene {
                map: &map,
                field: &field,
                stamp: 0,
                objects: Objects::none(),
            };
            let checks = PathChecks::new(
                &arms,
                &scene,
                [0.0, 0.0],
                Clearances::uniform(MIN_CLEARANCE_M),
            );
            answer_of(&checks, &planned, &simplified, deadline, None)
                .unwrap_or_else(|failure| panic!("{failure}"))
        };
        let around = answer(&[[0.2, 0.0, 0.0]]);
        assert_eq!(around.first(), Some(&[0.0, 0.0]));
        assert_eq!(around.last(), Some(&[0.4, 0.0]));
        assert!(
            around.iter().any(|q| q[1] >= 0.2),
            "the answer does not go around the block: {around:?}"
        );
        assert_eq!(answer(&[]), [[0.0, 0.0], [0.4, 0.0]]);
    }

    /// A self model of the gantry: its pair stands as far apart as the cube stands along x
    /// from a wall across x at `at`, `thickness` thick, which ends at `end` along y, or
    /// `at_origin` plus the cube's distance from the origin where that is nearer. It records
    /// the x of each configuration it reads.
    struct WallAcrossX {
        at: f64,
        thickness: f64,
        end: f64,
        at_origin: f64,
        read: std::sync::Mutex<Vec<f64>>,
    }

    impl WallAcrossX {
        fn new(at: f64, thickness: f64, at_origin: f64) -> Self {
            Self {
                at,
                thickness,
                end: f64::INFINITY,
                at_origin,
                read: std::sync::Mutex::new(Vec::new()),
            }
        }

        /// The x of each configuration read since the last call, in their order.
        fn taken(&self) -> Vec<f64> {
            std::mem::take(&mut self.read.lock().expect("an unpoisoned record"))
        }
    }

    impl SelfModel<2> for WallAcrossX {
        fn clearance(&self, q: &[f64; 2], _: Moving, _: f64) -> f64 {
            self.read.lock().expect("an unpoisoned record").push(q[0]);
            let across = (q[0] - self.at).abs() - self.thickness / 2.0;
            let past_its_end = q[1] - self.end;
            let from_the_wall = if past_its_end > 0.0 {
                across.max(0.0).hypot(past_its_end)
            } else {
                across
            };
            from_the_wall.min(self.at_origin + q[0].hypot(q[1]))
        }

        fn nearest_pair(&self, _: &[f64; 2], _: Moving) -> (String, String) {
            ("link_2".to_string(), "the wall".to_string())
        }
    }

    /// What `check` gives of the checks of the gantry from the origin, on a map with no
    /// voxel, at a clearance of 0, its own body read by `wall`.
    fn with_the_wall<T>(wall: &WallAcrossX, check: impl FnOnce(&PathChecks<2, 2>) -> T) -> T {
        with_the_wall_walking(wall, None, check)
    }

    /// `with_the_wall`, the simplifier walking its motions until `until`.
    fn with_the_wall_walking<T>(
        wall: &WallAcrossX,
        until: Option<Instant>,
        check: impl FnOnce(&PathChecks<2, 2>) -> T,
    ) -> T {
        let (map, field) = world(VOXEL_M, [-1.2, -1.2, -0.1], [1.2, 1.2, 0.1], &[]);
        let geometry = gantry();
        let arms = one_arm(&geometry, Some(wall));
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        check(&PathChecks {
            walks_until: until,
            ..PathChecks::new(&arms, &scene, [0.0, 0.0], Clearances::uniform(0.0))
        })
    }

    /// The search's check of the gantry's motion from `from` to `to`.
    fn motion_of(checks: &PathChecks<2, 2>, from: [f64; 2], to: [f64; 2]) -> Motion {
        checks.motion(&from, &to).expect("states of the gantry")
    }

    /// The gantry's motion from the origin to 0.5 m along x divides into 13 stretches of the
    /// search, a hundredth of its extent of 4 m at most: a wall 1 cm thick between its
    /// seventh and eighth checked states.
    const THIN_WALL: (f64, f64) = (0.2885, 0.01);

    // The search checks a motion at the states that divide it into stretches of a hundredth
    // of the space's extent at most, by the sum of the joints' changes, its end among them
    // and its start left out: on the gantry, whose extent is 4 m, a motion of 0.5 m along x
    // and one of 0.25 m along each axis check 13 states each, and a motion that stays checks
    // its end.
    #[test]
    fn the_search_checks_a_motion_at_each_hundredth_of_the_extent_by_the_sum_of_the_changes() {
        let wall = WallAcrossX::new(5.0, 0.0, 1.0);
        with_the_wall(&wall, |checks| {
            let checked = |to: [f64; 2]| {
                wall.taken();
                assert_eq!(motion_of(checks, [0.0, 0.0], to), Motion::Valid);
                wall.taken()
            };
            let along_x = checked([0.5, 0.0]);
            let states: Vec<f64> = (1..=13).map(|j| 0.5 * f64::from(j) / 13.0).collect();
            assert_eq!(along_x.len(), states.len(), "{along_x:?}");
            assert!(
                along_x
                    .iter()
                    .zip(&states)
                    .all(|(x, at)| (x - at).abs() < 1e-12),
                "{along_x:?}"
            );
            assert_eq!(checked([0.25, 0.25]).len(), 13);
            assert_eq!(checked([0.0, 0.0]), [0.0]);
        });
    }

    // A wall thinner than a stretch of the search, between two of its checked states, passes
    // the search's check of the motion, and the walk of the same motion fails it, as the
    // simplifier's check, which walks it, does.
    #[test]
    fn a_wall_between_two_checked_states_passes_the_search_and_fails_the_walk() {
        let (at, thickness) = THIN_WALL;
        with_the_wall(&WallAcrossX::new(at, thickness, 1.0), |checks| {
            let (from, to) = ([0.0, 0.0], [0.5, 0.0]);
            assert_eq!(motion_of(checks, from, to), Motion::Valid);
            assert!(
                matches!(checks.walk(&from, &to), Motion::Invalid { .. }),
                "the walk passes the wall"
            );
            assert!(
                matches!(
                    checks.simplifier_motion(&from, &to),
                    Ok(Motion::Invalid { .. })
                ),
                "the simplifier's check passes the wall"
            );
        });
    }

    // A motion that falls short at a checked state of the search keeps the share of it up to
    // the checked state before: a wall 8 cm thick at 0.3 m along x first meets the seventh of
    // the 13 states of the gantry's motion to 0.5 m.
    #[test]
    fn a_motion_short_at_a_checked_state_keeps_the_share_up_to_the_state_before() {
        with_the_wall(&WallAcrossX::new(0.3, 0.08, 1.0), |checks| {
            assert_eq!(
                motion_of(checks, [0.0, 0.0], [0.5, 0.0]),
                Motion::Invalid {
                    last_valid: 6.0 / 13.0
                }
            );
        });
    }

    // The simplifier walks a motion that passes once for all of its parts. Past the plan's
    // deadline it begins no walk: it takes the motion through the thin wall, which the walk
    // of the plan's answer then refuses, and still no motion through a wall the search sees.
    #[test]
    fn the_simplifier_walks_a_passed_motion_once_and_begins_no_walk_past_the_deadline() {
        let open = WallAcrossX::new(5.0, 0.0, 1.0);
        with_the_wall(&open, |checks| {
            let passes = |from: [f64; 2], to: [f64; 2]| {
                open.taken();
                let answer = checks.simplifier_motion(&from, &to);
                assert_eq!(answer.expect("states of the gantry"), Motion::Valid);
                open.taken().len()
            };
            assert!(passes([0.0, 0.0], [0.5, 0.0]) > 13);
            assert_eq!(passes([0.1, 0.0], [0.4, 0.0]), 0);
            assert!(passes([0.1, 0.0], [0.4, 0.1]) > 0);
        });
        let (at, thickness) = THIN_WALL;
        for (thickness, passed_late) in [(thickness, true), (0.08, false)] {
            let passes = |until: Option<Instant>| {
                let wall = WallAcrossX::new(at, thickness, 1.0);
                with_the_wall_walking(&wall, until, |checks| {
                    let answer = checks.simplifier_motion(&[0.0, 0.0], &[0.5, 0.0]);
                    matches!(answer, Ok(Motion::Valid))
                })
            };
            let later = Instant::now() + Duration::from_secs(3600);
            assert!(!passes(None) && !passes(Some(later)));
            assert_eq!(passes(Some(Instant::now())), passed_late, "{thickness} m");
        }
    }

    // A plan from a start short of its clearances walks each motion: from a start 1 mm from
    // the robot's own body, inside the plan's clearance of 2 mm, the motion through the thin
    // wall that the search passes from a start clear of it fails, and so does one beside the
    // start, and the same motion with no wall on its way passes.
    #[test]
    fn a_plan_from_a_start_short_of_its_clearances_walks_each_motion() {
        let (at, thickness) = THIN_WALL;
        let short_start = MIN_SPARE_M;
        with_the_wall(&WallAcrossX::new(at, thickness, short_start), |checks| {
            for y in [0.0, 0.1] {
                assert!(
                    matches!(
                        motion_of(checks, [0.0, y], [0.5, y]),
                        Motion::Invalid { .. }
                    ),
                    "the walk passes the wall at y {y} from a start short of its clearance"
                );
            }
        });
        with_the_wall(&WallAcrossX::new(5.0, 0.0, short_start), |checks| {
            assert_eq!(motion_of(checks, [0.0, 0.0], [0.5, 0.0]), Motion::Valid);
        });
    }

    // A plan from a start short of its clearances goes around the end of the thin wall,
    // whatever its seed: its search joins no two states through the wall, between two of the
    // states another plan's search checks.
    #[test]
    fn a_plan_from_a_start_short_of_its_clearances_finds_the_way_around_a_thin_wall() {
        let (at, thickness) = THIN_WALL;
        let wall = WallAcrossX {
            end: 0.1,
            ..WallAcrossX::new(at, thickness, MIN_SPARE_M)
        };
        let (map, field) = world(VOXEL_M, [-1.2, -1.2, -0.1], [1.2, 1.2, 0.1], &[]);
        let geometry = gantry();
        let end = [0.5, 0.0];
        let goal = joint_goal(end);
        let sampler = At(end);
        let without_path: Vec<u32> = (1..=40)
            .filter(|&seed| {
                let answer = plan_path(
                    &one_arm(&geometry, Some(&wall)),
                    &Scene {
                        map: &map,
                        field: &field,
                        stamp: 1,
                        objects: Objects::none(),
                    },
                    &PlanRequest {
                        start: [0.0, 0.0],
                        start_tolerance: [0.0; 2],
                        goals: vec![ArmGoal {
                            goal: &goal,
                            sampler: &sampler,
                        }],
                        path_orientations: &[],
                        goal_samples: NonZeroUsize::MIN,
                        planner: Planner::RrtConnect,
                        refiner: None,
                        deadline: Instant::now() + Duration::from_secs(600),
                        max_iterations: NonZeroU64::new(20_000).expect("nonzero"),
                        attempts: NonZeroU32::MIN,
                        seed,
                        clearances: Clearances::uniform(0.0),
                        stop: None,
                    },
                );
                answer.is_err()
            })
            .collect();
        assert_eq!(without_path, [0_u32; 0], "seeds whose plan finds no path");
    }

    // A simplified path the search finds through the thin wall fails the walk of the plan's
    // answer, the planned path through it, by a waypoint before the wall, fails too, and the
    // plan answers no path.
    #[test]
    fn a_plan_whose_planned_and_simplified_paths_fail_their_walk_answers_no_path() {
        let (at, thickness) = THIN_WALL;
        let planned: Vec<Vec<f64>> = [[0.0, 0.0], [0.25, 0.0], [0.5, 0.0]]
            .map(Vec::from)
            .to_vec();
        let simplified: Vec<Vec<f64>> = [[0.0, 0.0], [0.5, 0.0]].map(Vec::from).to_vec();
        let deadline = Instant::now() + Duration::from_secs(3600);
        with_the_wall(&WallAcrossX::new(at, thickness, 1.0), |checks| {
            assert_eq!(motion_of(checks, [0.0, 0.0], [0.5, 0.0]), Motion::Valid);
            let answer = answer_of(checks, &planned, &simplified, deadline, None);
            assert!(matches!(answer, Err(PlanFailure::NoPath(_))), "{answer:?}");
        });
    }

    /// The fault of the check of the gantry's path from the origin to (0.3, 0) among `block`
    /// and `objects`, with `self_model`.
    fn fault_from_the_origin(
        block: &[[f64; 3]],
        objects: &[ObjectRequest],
        self_model: Option<&dyn SelfModel<2>>,
    ) -> Option<PathFault> {
        let (mut map, _) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], block);
        let mut scene = PlanningScene::new(RobotLinks::new(
            ["link_1", "link_2"].map(String::from),
            ["link_2".to_string()],
        ));
        scene
            .apply_collision_objects(objects, &mut map, Vacated::Cleared)
            .expect("the objects apply");
        let field = DistanceField::of(&map);
        let objects = scene.for_arms(&["link_2"], |link| panic!("{link} is no other arm's"));
        let geometry = gantry();
        let arms = one_arm(&geometry, self_model);
        let met = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: objects.objects(&[]),
        };
        check_path(
            &arms,
            &met,
            &CheckRequest {
                start: [0.0, 0.0],
                start_tolerance: [0.0; 2],
                waypoints: &[[0.3, 0.0]],
                clearances: Clearances::uniform(MIN_CLEARANCE_M),
                deadline: Instant::now() + Duration::from_secs(3600),
            },
        )
        .unwrap_or_else(|failure| panic!("{failure}"))
        .fault
    }

    /// A box of side `side` at `position`, as an object request adds it.
    pub(crate) fn box_at(id: &str, [x, y, z]: [f64; 3], side: f64) -> ObjectRequest {
        ObjectRequest::Add {
            id: id.to_string(),
            pose: Isometry3::translation(x, y, z),
            shapes: vec![ShapeFields {
                kind: "box".to_string(),
                dimensions: vec![side; 3],
                mesh_vertices: Vec::new(),
                mesh_triangles: Vec::new(),
                position: [0.0; 3],
                orientation: [0.0, 0.0, 0.0, 1.0],
            }],
        }
    }

    // A start 1 cm from a voxel or from an object, out of contact and nearer than
    // the requested clearance, is refused, naming the pair, its distance and the clearance; the
    // same starts 3 cm away pass. A start 1 cm from the robot's own body, which MoveIt does
    // not pad, and one in the spare above the clearance from an object, leave by the start
    // rule.
    #[test]
    fn a_start_inside_the_clearance_of_the_map_or_an_object_is_refused() {
        let cube = Contact::Map {
            body: "link_2".to_string(),
        };
        let shelf = Contact::Object {
            body: "link_2".to_string(),
            object: "shelf".to_string(),
        };
        let refused = |fault: &Option<PathFault>, pair: &Contact| {
            matches!(
                fault,
                Some(PathFault::Start(StartFault::InsideClearance { reading, clearance }))
                    if reading.pair == *pair
                        && (reading.distance - 0.01).abs() < 1e-9
                        && *clearance == MIN_CLEARANCE_M
            )
        };
        let near = fault_from_the_origin(&[[0.0, -0.025, 0.0]], &[], None);
        assert!(refused(&near, &cube), "{near:?}");
        assert_eq!(
            fault_from_the_origin(&[[0.0, -0.045, 0.0]], &[], None),
            None
        );
        let near = fault_from_the_origin(&[], &[box_at("shelf", [0.0, 0.04, 0.0], 0.04)], None);
        assert!(refused(&near, &shelf), "{near:?}");
        assert_eq!(
            fault_from_the_origin(&[], &[box_at("shelf", [0.0, 0.06, 0.0], 0.04)], None),
            None
        );
        let in_the_spare = MIN_CLEARANCE_M + MIN_SPARE_M / 2.0;
        let spare_shelf = box_at("shelf", [0.0, 0.03 + in_the_spare, 0.0], 0.04);
        assert_eq!(fault_from_the_origin(&[], &[spare_shelf], None), None);
        assert_eq!(
            fault_from_the_origin(&[], &[], Some(&RisingFromTheOrigin)),
            None
        );
    }

    // The gantry's link, a 2 cm cube about the origin at its start, holds a voxel of the
    // map wholly, 1 cm from the faces it leaves by: the start is refused in contact,
    // naming the pair and the 1 cm it overlaps by.
    #[test]
    fn a_start_in_contact_with_the_map_is_refused_naming_how_deep() {
        let fault = fault_from_the_origin(&[[0.005, -0.005, 0.005]], &[], None);
        let Some(PathFault::Start(StartFault::InCollision(overlap))) = &fault else {
            panic!("a start holding a voxel gives {fault:?}");
        };
        let link = Contact::Map {
            body: "link_2".to_string(),
        };
        assert_eq!(overlap.pair, link);
        assert!((overlap.depth - 0.01).abs() < EPA_TOL, "{overlap:?}");
        assert_eq!(
            fault.expect("a fault").to_string(),
            "the start is in contact: link_2 overlaps the occupancy map by 0.0100 m"
        );
    }

    /// Where the first fault of `check` lies, when it is a clearance fault.
    fn check_place(check: &PathCheck) -> Option<Place> {
        match check.fault {
            Some(PathFault::Clearance { place, .. }) => Some(place),
            _ => None,
        }
    }

    // A path whose first waypoint lies past joint 1's limit at 1 m, its run into a block
    // before it leaves the limits: the check answers the block on the run, the first
    // fault along the path. With the block past the limit, where the arm cannot go, and
    // with no block, the check answers the waypoint outside the limit.
    #[test]
    fn a_fault_on_the_run_to_a_waypoint_outside_a_limit_comes_first() {
        let check = gantry_check([0.0, 0.0], &[[1.2, 0.0]], &[[0.3, 0.0, 0.0]], &|| false)
            .unwrap_or_else(|failure| panic!("{failure}"));
        assert_eq!(check.clear_waypoints, 0, "{check:?}");
        assert_eq!(check_place(&check), Some(Place::Run(0)), "{check:?}");
        for block in [&[[1.1, 0.0, 0.0]][..], &[]] {
            let past = gantry_check([0.0, 0.0], &[[1.2, 0.0]], block, &|| false)
                .unwrap_or_else(|failure| panic!("{failure}"));
            assert!(
                matches!(
                    past.fault,
                    Some(PathFault::OutsideLimits { waypoint: 1, .. })
                ),
                "{block:?}: {past:?}"
            );
        }
    }

    // A waypoint a hair past joint 1's limit at 1 m runs at the limit, as
    // execute_joint_path runs it, and the path passes; one 1.1 mm past it lies outside.
    #[test]
    fn a_waypoint_a_hair_past_a_limit_runs_at_the_limit_and_one_farther_out_lies_outside() {
        let hair = gantry_check([0.0, 0.0], &[[1.0005, 0.0]], &[], &|| false)
            .unwrap_or_else(|failure| panic!("{failure}"));
        assert_eq!((hair.clear_waypoints, hair.fault), (1, None));
        let past = gantry_check([0.0, 0.0], &[[1.0011, 0.0]], &[], &|| false)
            .unwrap_or_else(|failure| panic!("{failure}"));
        assert!(
            matches!(
                past.fault,
                Some(PathFault::OutsideLimits { waypoint: 1, position, .. }) if position == 1.0011
            ),
            "{past:?}"
        );
    }

    // A waypoint with a value that is not finite answers that it lies outside the limits,
    // first on the path and after a waypoint that passes.
    #[test]
    fn a_waypoint_that_is_not_finite_lies_outside_the_limits() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for (waypoints, waypoint) in [
                (vec![[value, 0.0]], 1),
                (vec![[0.0, value]], 1),
                (vec![[0.3, 0.0], [value, 0.0]], 2),
            ] {
                let check = gantry_check([0.0, 0.0], &waypoints, &[], &|| false)
                    .unwrap_or_else(|failure| panic!("{failure}"));
                assert_eq!(check.clear_waypoints, waypoint - 1, "{check:?}");
                assert!(
                    matches!(
                        check.fault,
                        Some(PathFault::OutsideLimits { waypoint: k, .. }) if k == waypoint
                    ),
                    "{value} in {waypoints:?}: {check:?}"
                );
            }
        }
    }

    /// A self model whose pair stands a meter apart at every configuration, which counts
    /// the states it is asked about and refuses, by a panic, to be asked about more than
    /// `MOST_STATES`.
    struct CountsItsStates(std::sync::atomic::AtomicUsize);

    /// The states a check of one run along 1 m of a joint asks `CountsItsStates` about at
    /// most: its walk measures some 67, at steps of `MAX_STEP_M`.
    const MOST_STATES: usize = 1000;

    impl<const N: usize> SelfModel<N> for CountsItsStates {
        fn clearance(&self, _: &[f64; N], _: Moving, _: f64) -> f64 {
            let asked = self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            assert!(
                asked < MOST_STATES,
                "asked about more than {MOST_STATES} states"
            );
            1.0
        }

        fn nearest_pair(&self, _: &[f64; N], _: Moving) -> (String, String) {
            ("a link".to_string(), "its neighbor".to_string())
        }
    }

    // A waypoint 1e12 m along joint 1 answers that it lies outside the limit, and the walk
    // of the run to it stops where the run leaves the limit, 1 m from the start: steps of
    // `MAX_STEP_M` there, nothing near, take some 67 states, within `MOST_STATES`.
    #[test]
    fn a_waypoint_far_outside_a_limit_ends_the_walk_at_the_limit() {
        let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], &[]);
        let geometry = gantry();
        let model = CountsItsStates(std::sync::atomic::AtomicUsize::new(0));
        let arms = one_arm(&geometry, Some(&model));
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let request = CheckRequest {
            start: [0.0, 0.0],
            start_tolerance: [0.0; 2],
            waypoints: &[[1e12, 0.0]],
            clearances: Clearances::uniform(MIN_CLEARANCE_M),
            deadline: Instant::now(),
        };
        let check = check_path_until(&arms, &scene, &request, &|| false)
            .unwrap_or_else(|failure| panic!("{failure}"));
        assert!(
            matches!(
                check.fault,
                Some(PathFault::OutsideLimits { waypoint: 1, position, .. }) if position == 1e12
            ),
            "{check:?}"
        );
    }

    // A check whose deadline passes once it has walked its runs ends before it walks its
    // corner; the same check with no deadline passes.
    #[test]
    fn a_check_ends_at_its_deadline_before_the_walk_of_a_corner() {
        let path = [[0.3, 0.0], [0.3, 0.3]];
        let asked = std::cell::Cell::new(0);
        let after_the_runs = || {
            asked.set(asked.get() + 1);
            asked.get() > path.len()
        };
        assert_eq!(
            gantry_check([0.0, 0.0], &path, &[], &after_the_runs),
            Err(CheckFailure::TimeEnded)
        );
        assert_eq!(
            asked.get(),
            path.len() + 1,
            "the check asked past its corner"
        );
        let check = gantry_check([0.0, 0.0], &path, &[], &|| false)
            .unwrap_or_else(|failure| panic!("{failure}"));
        assert_eq!((check.clear_waypoints, check.fault), (2, None));
    }

    // From a start 1 cm from a voxel behind it, short of the plan's clearance, the
    // planner's motion from a state further along the x axis, clear of everything, departs
    // by the start rule from the start, and a block between the start and that state ends
    // it; the same motion beside the start's line walks by its spare and passes.
    #[test]
    fn a_planner_motion_from_the_starts_line_departs_by_the_rule() {
        let points = [[-0.025, 0.0, 0.0], [0.15, 0.0, 0.0]];
        let (map, field) = world(VOXEL_M, [-0.6, -0.6, -0.1], [0.6, 0.6, 0.1], &points);
        let geometry = gantry();
        let arms = one_arm(&geometry, None);
        let scene = Scene {
            map: &map,
            field: &field,
            stamp: 0,
            objects: Objects::none(),
        };
        let checks = PathChecks::new(
            &arms,
            &scene,
            [0.0, 0.0],
            Clearances::uniform(MIN_CLEARANCE_M),
        );
        assert!(
            checks.start_short[0],
            "the start keeps the plan's clearance"
        );
        assert_eq!(
            checks.walk(&[0.3, 0.0], &[0.45, 0.0]),
            Motion::Invalid { last_valid: 0.0 }
        );
        assert_eq!(checks.walk(&[0.3, 0.05], &[0.45, 0.05]), Motion::Valid);
    }
}
