//! The arms' control as a backbone brings it up once the robot's initializer
//! names the model ([`bringup`]): each arm's model from the description and
//! where its base stands, the self-collision governor from the description and
//! the collision meshes the model bundles, the checker of joint paths on a
//! copy of the governor's collision model, each arm's planner within its joint
//! limits, the lift that carries the arms on a robot with one, each arm's
//! mount and the collision model's held to the lift's joint, what the loop's
//! outputs stamp and work out each message from, and the channels
//! between the coordination loop and the node's handlers and listeners
//! ([`NodeEnds`]). A description the arms cannot be built from is refused,
//! naming what failed ([`BringupError`]).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use control_core::loop_time::{Instants, LoopTime};
use control_core::move_slot::MoveSlot;
use robot_description::{Driven, Lift, LiftError, PerArm, RobotDescription};
use srs_model::{ARM_DOF, Arm, BaseFrame, MountError, SrsError};
use tempfile::TempDir;
use tokio::sync::{mpsc, watch};
use tracing::info;

use crate::actions::MoveSlots;
use crate::config::ArmLaunch;
use crate::coordinator::{ArmChannels, CoordinatorRequest, RunConfig};
use crate::governor::{Governor, GovernorError};
use crate::gripper_move::GripperGoal;
use crate::liveness::{ArmReadiness, SharedReadiness};
use crate::outputs::Stamping;
use crate::path_checks::PathChecks;
use crate::planner::{Goal, GoalSenders, PathGuard, PlanConfig, Planner};
use crate::robot::{ARMS, JointLimits, arm_name};
use crate::streams::{
    Activity, ArmState, GovernorConfig, GripperCommand, GripperState, LeaderActivity,
};
use crate::transforms::JointTransforms;
use crate::upstream::Upstream;

/// How many requests of the actions and services wait for the coordinator.
const REQUEST_QUEUE: usize = 8;

/// A description the arms cannot be built from.
#[derive(Debug, thiserror::Error)]
pub enum BringupError {
    #[error("build the model of {arm}")]
    ArmModel { arm: &'static str, source: SrsError },

    #[error("place the base of {arm}")]
    ArmBase {
        arm: &'static str,
        source: MountError,
    },

    #[error("create a scratch dir for the collision meshes")]
    MeshesScratchDir(#[source] std::io::Error),

    #[error("write the collision meshes to {dir:?}")]
    MeshesWrite {
        dir: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("meshes dir path is not valid UTF-8: {0:?}")]
    MeshesPathNotUtf8(PathBuf),

    #[error("build the self-collision governor")]
    Governor(#[source] GovernorError),

    #[error("read the robot's lift")]
    Lift(#[source] LiftError),

    #[error(
        "the {carried} stands on the movable joints {found:?}, and the backbone moves the arms' \
         mount on {lift:?} alone: the lift's joint, or none for a robot with no lift"
    )]
    Mount {
        carried: &'static str,
        found: Vec<String>,
        lift: Vec<String>,
    },

    #[error("joint position limits must be finite and well-ordered (lo <= hi)")]
    JointLimits,
}

/// The collision meshes a model bundles, written into a scratch directory of
/// this process, which removes itself on drop: a builder of collision bodies
/// reads them from [`Meshes::path`] at bringup. A unique directory per process
/// keeps a start and a restart off each other's files.
pub struct Meshes {
    _dir: TempDir,
    path: String,
}

impl Meshes {
    /// The collision meshes of the model of `driven`, written into a new
    /// scratch directory.
    fn write(driven: &Driven<ARM_DOF, ARMS>) -> Result<Self, BringupError> {
        let dir = tempfile::tempdir().map_err(BringupError::MeshesScratchDir)?;
        driven
            .model()
            .write_meshes_to(dir.path())
            .map_err(|source| BringupError::MeshesWrite {
                dir: dir.path().to_path_buf(),
                source,
            })?;
        let path = dir
            .path()
            .to_str()
            .ok_or_else(|| BringupError::MeshesPathNotUtf8(dir.path().to_path_buf()))?
            .to_owned();
        Ok(Self { _dir: dir, path })
    }

    /// The directory that holds the meshes.
    pub fn path(&self) -> &str {
        &self.path
    }
}

/// The ends of the loop's channels that a node's handlers and listeners hold:
/// the listeners fill each arm's and gripper's command and measured state, the
/// leaders' activity and the governor controls; the action handlers claim the
/// move slots, refuse on the followers' freshness, and send the goals they
/// admit and the requests of the actions and services.
pub struct NodeEnds {
    pub commands: PerArm<watch::Sender<Option<Upstream>>, ARMS>,
    pub gripper_commands: PerArm<watch::Sender<Option<GripperCommand>>, ARMS>,
    pub measured: PerArm<watch::Sender<Option<ArmState>>, ARMS>,
    pub gripper_states: PerArm<watch::Sender<Option<GripperState>>, ARMS>,
    /// When a leader last streamed each limb.
    pub arm_activity: Activity,
    pub gripper_activity: Activity,
    pub governor_config: watch::Sender<GovernorConfig>,
    pub goals: GoalSenders<Goal>,
    pub gripper_goals: GoalSenders<GripperGoal>,
    pub move_slots: MoveSlots,
    pub gripper_move_slots: MoveSlots,
    /// Whether each limb can take a move, which the loop writes every tick.
    pub readiness: ArmReadiness,
    pub gripper_readiness: ArmReadiness,
    /// The requests of the limb_motion services, the posture moves and
    /// execute_joint_path, which the loop answers on the tick after each is
    /// queued.
    pub requests: mpsc::Sender<CoordinatorRequest>,
}

/// The arms' control, brought up: what `coordinator::run` takes besides the
/// port and the node's stop, what the node's handlers and listeners hold, and
/// what a node builds its other parts from.
pub struct Bringup {
    pub governor: Governor,
    pub planners: PerArm<Planner, ARMS>,
    pub channels: PerArm<ArmChannels, ARMS>,
    pub requests: mpsc::Receiver<CoordinatorRequest>,
    pub path_checks: PathChecks,
    pub governor_config: watch::Receiver<GovernorConfig>,
    pub run_config: RunConfig,
    /// What the loop's outputs stamp and work out each message from: the
    /// runtime clock, and the transforms of the joints the loop measures,
    /// every one started when the arms were brought up.
    pub stamping: Stamping,
    /// Each arm's joint limits, which the goal handlers hold each target to.
    pub limits: JointLimits,
    /// Where each arm's base stands, at the lift's lower limit on a robot
    /// with a lift.
    pub bases: PerArm<BaseFrame, ARMS>,
    /// The lift that carries the arms, on a robot with one.
    pub lift: Option<Lift>,
    pub meshes: Meshes,
    pub ends: NodeEnds,
}

/// Each arm's model (FK/IK/Jacobian/limits), from its arm of `description`:
/// its chain from its base link with the URDF's joint limits, for IK seeding,
/// trajectory sizing and the chase clamp, and its tool at the gripper's grasp
/// point, where every pose the backbone solves, reports, or caps the speed of
/// lies. The collision model walks the same chains from the same base links.
pub fn arm_models(description: &RobotDescription) -> Result<PerArm<Arm, ARMS>, BringupError> {
    PerArm::from_fn(|arm| {
        Arm::from_description(description, &description.arms()[arm.place()]).map_err(|source| {
            BringupError::ArmModel {
                arm: arm_name(arm),
                source,
            }
        })
    })
    .transpose()
}

/// Bring the arms of `driven` up on the parameters of `launch`, the
/// coordination loop and its leaders' activity on `time`, every result with no
/// measurement stamped on `time`'s runtime clock, and every transform of the
/// arms started at `started`.
pub fn bringup(
    driven: &'static Driven<ARM_DOF, ARMS>,
    launch: &ArmLaunch,
    time: LoopTime,
    started: SystemTime,
) -> Result<Bringup, BringupError> {
    let description = driven.description();
    let models = arm_models(description)?;
    info!("arm models loaded");
    // The arms' mount moves on the lift's joint alone, or on none for a robot
    // with no lift: every frame and every collision query of the loop takes
    // the lift's position as the mount's one position.
    let lift = description.lift().map_err(BringupError::Lift)?;
    let lift_joints: Vec<String> = lift.iter().map(|lift| lift.joint.clone()).collect();
    for arm in PerArm::<(), ARMS>::ids() {
        let found: Vec<String> = models[arm]
            .mount()
            .joints()
            .map(|joint| joint.name.clone())
            .collect();
        refuse_other_mount(arm_name(arm), found, &lift_joints)?;
    }
    // Where each arm's base stands, at the lift's lower limit on a robot with
    // a lift: the planners stand on the frame of the lift's measured position
    // at the head of each tick.
    let lower: Vec<f64> = lift.iter().map(|lift| lift.lower).collect();
    let bases = PerArm::from_fn(|arm| {
        models[arm]
            .base_frame_at(&lower)
            .map_err(|source| BringupError::ArmBase {
                arm: arm_name(arm),
                source,
            })
    })
    .transpose()?;

    // The collision model reads the description and the meshes on disk,
    // which `Governor::build` reads synchronously.
    let meshes = Meshes::write(driven)?;
    let launch_config = launch.governor.launch_config();
    let governor = Governor::build(description, meshes.path(), launch.governor)
        .map_err(BringupError::Governor)?;
    refuse_other_mount(
        "self-collision model",
        governor.mount_joints().to_vec(),
        &lift_joints,
    )?;
    // The joint paths are checked beside the coordination loop, on a copy of
    // the governor's collision model.
    let path_checker: Arc<Mutex<dyn PathGuard>> = Arc::new(Mutex::new(governor.path_checker()));
    info!(
        "self-collision governor ready (d_stop_m={} d_safe_m={} default {})",
        launch_config.d_stop,
        launch_config.d_safe,
        if launch_config.enabled {
            "ENABLED"
        } else {
            "DISABLED"
        },
    );

    let limits = PerArm::from_fn(|arm| models[arm].limits());
    // The chase clamps every streamed/planned target into these limits with
    // `f64::clamp`, which is total only for finite, well-ordered bounds: a
    // malformed URDF stops bringup here.
    if !limits
        .iter()
        .flatten()
        .all(|l| l.lo.is_finite() && l.hi.is_finite() && l.lo <= l.hi)
    {
        return Err(BringupError::JointLimits);
    }
    let plan_config = |limits| PlanConfig {
        cycle_period: launch.cycle_period,
        max_joint_velocity_rad_s: launch.max_joint_velocity_rad_s,
        max_joint_acceleration_rad_s2: launch.max_joint_acceleration_rad_s2,
        stream_ee_velocity_m_s: launch.max_stream_ee_velocity.get(),
        limits,
        start_tolerance_rad: launch.start_tolerance.get(),
        robot_frame: description.root_link(),
        time: time.clone(),
    };
    let planners =
        models.map(|arm, model| Planner::new(arm, model, &bases[arm], plan_config(limits[arm])));
    let (ends, channels, requests, governor_config) = wire(launch_config, time.instants());
    Ok(Bringup {
        governor,
        planners,
        channels,
        requests,
        path_checks: PathChecks::new(path_checker),
        governor_config,
        run_config: RunConfig {
            cycle_period: launch.cycle_period,
            stale_limit: launch.stale_limit,
            follower_state_rate_hz: launch.follower_state_rate_hz,
            velocity_filter_cutoff_hz: launch.velocity_filter_cutoff_hz,
            upstream_mode: launch.upstream_mode,
            parts: None,
            time: time.clone(),
        },
        stamping: Stamping::new(
            time.clock(),
            JointTransforms::new(description, lift.as_ref(), started),
        ),
        limits,
        bases,
        lift,
        meshes,
        ends,
    })
}

/// Refuse `found`, the movable joints the mount of the `carried` stands on,
/// unless they are `lift`, the lift's joint, or none for a robot with no lift.
fn refuse_other_mount(
    carried: &'static str,
    found: Vec<String>,
    lift: &[String],
) -> Result<(), BringupError> {
    if found == lift {
        return Ok(());
    }
    Err(BringupError::Mount {
        carried,
        found,
        lift: lift.to_vec(),
    })
}

/// The channels between the loop and the node, the governor controls
/// starting at `launch_config` and the leaders' activity read on `instants`.
/// Listeners fill the watch slots; action handlers send accepted goals; the
/// coordinator reads all of it and, while a move runs, clears that arm's
/// command watch. The command streams are held by the coordinator as their
/// sender (read + clear); the listener keeps a clone. State streams stay
/// reader-side: the coordinator reads a receiver subscribed to the listener's
/// sender.
fn wire(
    launch_config: GovernorConfig,
    instants: Instants,
) -> (
    NodeEnds,
    PerArm<ArmChannels, ARMS>,
    mpsc::Receiver<CoordinatorRequest>,
    watch::Receiver<GovernorConfig>,
) {
    let commands = PerArm::from_fn(|_| watch::channel(None).0);
    let gripper_commands = PerArm::from_fn(|_| watch::channel(None).0);
    let measured = PerArm::from_fn(|_| watch::channel(None).0);
    let gripper_states = PerArm::from_fn(|_| watch::channel(None).0);
    let (requests_tx, requests) = mpsc::channel(REQUEST_QUEUE);
    let move_slots = PerArm::from_fn(|_| MoveSlot::default());
    let gripper_move_slots = PerArm::from_fn(|_| MoveSlot::default());
    let readiness = PerArm::from_fn(|_| SharedReadiness::default());
    let gripper_readiness = PerArm::from_fn(|_| SharedReadiness::default());
    let (config_tx, config_rx) = watch::channel(launch_config);
    let arm_activity = PerArm::from_fn(|_| LeaderActivity::on(instants));
    let gripper_activity = PerArm::from_fn(|_| LeaderActivity::on(instants));
    // Each arm's channels, the goals of its arm and of its gripper received
    // there and sent by the action handlers.
    let (goal_txs, channels) = PerArm::from_fn(|arm| {
        let (goal_tx, goals) = mpsc::channel(1);
        let (gripper_goal_tx, gripper_goals) = mpsc::channel(1);
        let channels = ArmChannels {
            command: commands[arm].clone(),
            gripper_command: gripper_commands[arm].clone(),
            leader: arm_activity[arm].clone(),
            gripper_leader: gripper_activity[arm].clone(),
            measured: measured[arm].subscribe(),
            gripper: gripper_states[arm].subscribe(),
            goals,
            move_slot: move_slots[arm].clone(),
            gripper_goals,
            gripper_move_slot: gripper_move_slots[arm].clone(),
            readiness: readiness[arm].clone(),
            gripper_readiness: gripper_readiness[arm].clone(),
        };
        ((goal_tx, gripper_goal_tx), channels)
    })
    .unzip();
    let (goals, gripper_goals) = goal_txs.unzip();
    let ends = NodeEnds {
        commands,
        gripper_commands,
        measured,
        gripper_states,
        arm_activity,
        gripper_activity,
        governor_config: config_tx,
        goals,
        gripper_goals,
        move_slots,
        gripper_move_slots,
        readiness,
        gripper_readiness,
        requests: requests_tx,
    };
    (ends, channels, requests, config_rx)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;

    use crate::test_support::arm_launch;
    use arm_fixtures::{V1, V2, bundled_arm, driven};

    // Each OpenArm brings up both arms on their fixed bases, with the
    // meshes its URDF names on disk until the bringup drops.
    #[test]
    fn an_openarm_brings_up_both_arms_with_its_meshes_on_disk_until_dropped() {
        for model in [V1, V2] {
            let up = bringup(
                driven(model),
                &arm_launch(),
                LoopTime::host(|| Ok(0)),
                SystemTime::UNIX_EPOCH,
            )
            .expect("an OpenArm brings up");
            let meshes = PathBuf::from(up.meshes.path());
            let bundled = driven(model).model().meshes();
            assert!(!bundled.is_empty(), "{model}");
            for (name, _) in bundled {
                assert!(meshes.join(name).is_file(), "{model}: {name}");
            }
            for arm in PerArm::<(), ARMS>::ids() {
                assert_eq!(up.limits[arm], bundled_arm(model, arm).limits(), "{model}");
            }
            drop(up);
            assert!(!Path::new(&meshes).exists(), "{model}");
        }
    }
}
