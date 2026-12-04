//! What the streams the coordination loop reads deliver, as a node's
//! listeners parse them off the wire: each arm's measured joint state and
//! each gripper's measured state (the joint_link and gripper_link
//! back-channels), a leader's joint, pose or gripper command (the upstream
//! pairings' command direction), the runtime governor controls, when a
//! leader last streamed a limb, and the lift's measured state on its pairing
//! slot. The listen of a stream, which subscribes its slots and follows it
//! ([`listen_pair`], control_core's
//! [`listen_one`](control_core::receiving::listen_one)), the follower of
//! each stream, which parses each message and keeps the latest well-formed
//! one per arm, or the lift's newest ([`follow_joint_commands`],
//! [`follow_pose_commands`], [`follow_gripper_commands`],
//! [`follow_joint_states`], [`follow_gripper_states`],
//! [`follow_governor_controls`], [`follow_lift_states`]), and its receive
//! policy are here; a node's listeners, which
//! [`arm_listeners!`](crate::arm_listeners) and
//! [`lift_listener!`](crate::lift_listener) declare, hold the subscriptions
//! and hand each message over field for field.

use std::fmt::{Debug, Display};
use std::future::{Future, ready};
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use control_core::geometry::{Pose, Stamped};
use control_core::loop_time::Instants;
use control_core::receiving::{Tagged, receive, tagged};
use control_core::robot_tree::Placer;
use control_core::stream_window::StreamWindow;
use control_core::throttle::DropLog;
use robot_description::{ArmId, PerArm};
use srs_model::{ARM_DOF, JointVec};
use tokio::sync::watch;
use tracing::error;

use crate::lift::LiftState;
use crate::robot::{ARMS, arm_name};
use crate::upstream::Upstream;

/// The latest commanded opening for one gripper, fed by the upstream
/// pairing's `gripper_setpoints`: the raw wire opening fraction, clamped into
/// `[0, 1]` by the coordinator as it applies it, plus the commanded effort
/// cap (`None` when the wire carried no preference).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperCommand {
    pub opening: f64,
    pub max_effort: Option<f64>,
}

/// The latest measured joint state of a part of `N` joints, fed by its
/// joint_link pairing's `joint_states` back-channel: each joint's position and
/// velocity, and `timestamp`, the time of the measurement, as its follower
/// stamps it on the clock of transforms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointState<const N: usize> {
    pub positions: [f64; N],
    pub velocities: [f64; N],
    pub timestamp: SystemTime,
}

/// The latest measured joint state for one arm. The backbone anchors
/// trajectories and governor queries on position; the velocities ride along
/// for the upstream state relay only. The timestamp is the time of each pose
/// the backbone reports from these joints.
pub type ArmState = JointState<ARM_DOF>;

/// The latest measured state of one gripper: the opening clamped at ingestion
/// into `[0, 1]` (0 = closed, 1 = fully open), so downstream consumers never
/// see an out-of-range placement, plus the measured effort and the follower's
/// effort ceiling, which ride along for the upstream state relay only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperState {
    pub fraction: f64,
    pub effort: f64,
    pub max_effort: f64,
}

/// A leader command younger than this means a leader is streaming the limb:
/// the limb is the leader's, and a goal on it is refused until the stream
/// stops; a limb whose leader has stopped streaming holds its setpoint, its
/// last command dropped. The window is the SO-101 backbone's leader deadman and the
/// headset's release burst, both a quarter second: a refusal lasts as long as
/// a follower would still follow the stream, and the burst after a grip is
/// released reads as one unbroken stream. It covers the gaps of a stream at
/// 4 Hz or faster.
const LEADER_STREAMING_WINDOW: Duration = Duration::from_millis(250);

/// A leader's stream of one limb, on the loop's instants: live within
/// [`LEADER_STREAMING_WINDOW`] of its newest command.
const LEADER_STREAM: StreamWindow<Duration> = StreamWindow::new(LEADER_STREAMING_WINDOW);

/// When a leader last streamed a well-formed command for one limb, on the
/// instants of the coordination loop's time. Written by the limb's listener,
/// read by the goal handlers, which refuse a goal on a limb a leader is
/// streaming, and by the coordinator, which follows a command only while its
/// leader is streaming.
#[derive(Clone)]
pub struct LeaderActivity {
    last: Arc<Mutex<Option<Instant>>>,
    instants: Instants,
}

impl LeaderActivity {
    /// A limb's leader activity, each command's arrival and each look at the
    /// stream read on `instants`.
    pub fn on(instants: Instants) -> Self {
        Self {
            last: Arc::default(),
            instants,
        }
    }

    /// A leader that streams however long a test takes: its command and each
    /// look at the stream read a runtime clock that never moves.
    #[cfg(test)]
    pub(crate) fn streaming_always() -> Self {
        fn still() -> Result<i64, String> {
            Ok(0)
        }
        let time = control_core::loop_time::LoopTime::node(
            still,
            control_core::node_clock::NodeClock::simulation().0,
        );
        let activity = Self::on(time.instants());
        activity.note();
        activity
    }

    /// A leader command arrived now.
    pub(crate) fn note(&self) {
        *self.last.lock().expect("stamp lock poisoned") = Some(self.instants.now());
    }

    /// Whether a leader command arrived within [`LEADER_STREAMING_WINDOW`]. A
    /// command that arrived after now, on a clock that went back, counts as
    /// arrived now, so the window starts over at the step back.
    pub fn streaming(&self) -> bool {
        let now = self.instants.now();
        let mut last = self.last.lock().expect("stamp lock poisoned");
        *last = last.map(|arrived| arrived.min(now));
        LEADER_STREAM.streams(*last, now)
    }
}

/// The backbone's runtime governor controls from the commander: the on/off toggle plus
/// the live-tunable band and stream speed cap. Raw values; the governor and
/// planners validate them as they apply (an invalid band or speed is ignored,
/// keeping the last good one), so the toggle still takes effect regardless.
#[derive(Clone, Copy)]
pub struct GovernorConfig {
    pub enabled: bool,
    pub d_stop: f64,
    pub d_safe: f64,
    pub max_stream_ee_velocity_m_s: f64,
    pub max_gripper_rate_frac_s: f64,
}

/// Parses one paired part's inbound joint_states payload of `N` joints. The
/// followers of this backbone always measure velocity, so a message must carry
/// exactly `N` positions with matching velocities, all finite; the generic
/// contract's empty-velocities form is refused.
fn parse_joint_state<const N: usize>(
    timestamp: SystemTime,
    positions: Vec<f64>,
    velocities: Vec<f64>,
) -> Result<JointState<N>, &'static str> {
    let finite = positions
        .iter()
        .chain(velocities.iter())
        .all(|v| v.is_finite());
    let Ok(positions) = <[f64; N]>::try_from(positions) else {
        return Err("a joint count other than its part's");
    };
    let Ok(velocities) = <[f64; N]>::try_from(velocities) else {
        return Err("a velocity count that does not match its joints");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(JointState {
        positions,
        velocities,
        timestamp,
    })
}

/// Parses one of the lift's joint_states: its one joint's position and
/// velocity, as [`parse_joint_state`] parses a part's, at its stamp.
fn parse_lift_state(
    timestamp: SystemTime,
    positions: Vec<f64>,
    velocities: Vec<f64>,
) -> Result<LiftState, &'static str> {
    let JointState {
        positions: [position],
        velocities: [velocity],
        timestamp,
    } = parse_joint_state::<1>(timestamp, positions, velocities)?;
    Ok(LiftState {
        position,
        velocity,
        timestamp,
    })
}

/// Parses one commanded arm setpoint: exactly [`ARM_DOF`] finite
/// positions. The wire's velocities and efforts are not parsed: the backbone
/// plans its own velocity shaping over the governed position stream.
fn parse_joint_command(positions: Vec<f64>) -> Result<Upstream, &'static str> {
    let finite = positions.iter().all(|v| v.is_finite());
    let Ok(positions) = JointVec::try_from(positions) else {
        return Err("a non-arm joint count");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(Upstream::Joints(positions))
}

/// One commanded end-effector pose of pose_link, field for field.
pub struct PoseSetpoint {
    pub frame: Option<String>,
    pub timestamp: Option<SystemTime>,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
}

/// Parses one commanded end-effector pose into the geometry types, in its
/// frame or, with none, in the robot frame, and places it in the robot frame
/// by the robot's tree, as pose_link places a setpoint; a pose no contract
/// takes, as one whose orientation is no unit quaternion,
/// and one the tree cannot place are refused, and the listener drops them.
async fn place_pose_command(
    placer: Arc<Placer>,
    setpoint: PoseSetpoint,
) -> Result<Upstream, String> {
    let stamped = Pose::parse(setpoint.position, setpoint.orientation)
        .and_then(|pose| {
            let frame = placer.frame_of(setpoint.frame.as_deref());
            Stamped::parse(frame, setpoint.timestamp, pose)
        })
        .map_err(|e| format!("a pose no contract takes: {e}"))?;
    let placed = placer
        .place(&stamped)
        .await
        .map_err(|e| format!("a pose the robot's tree cannot place: {e}"))?;
    Ok(Upstream::Pose(placed.value.into()))
}

/// Parses one commanded gripper setpoint: finite fields, a non-negative effort
/// cap, with the wire's 0 (no preference) parsed to `None`. The opening is
/// clamped later by the coordinator, matching the arm command path.
fn parse_gripper_command(opening: f64, max_effort: f64) -> Result<GripperCommand, &'static str> {
    if !opening.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative max_effort");
    }
    Ok(GripperCommand {
        opening,
        max_effort: (max_effort > 0.0).then_some(max_effort),
    })
}

/// Parses one paired gripper's inbound measured state: finite fields, the
/// fraction clamped into the contract's `[0, 1]`, the ceiling non-negative.
fn parse_gripper_state(
    opening: f64,
    effort: f64,
    max_effort: f64,
) -> Result<GripperState, &'static str> {
    if !opening.is_finite() || !effort.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative effort ceiling");
    }
    Ok(GripperState {
        fraction: opening.clamp(0.0, 1.0),
        effort,
        max_effort,
    })
}

/// Receive a paired stream until `cancelled` resolves or a subscription
/// `next_message` receives closes, keeping the latest well-formed message per
/// arm: `next_message` gives the next message tagged with its arm, by a
/// select over both arms' subscriptions ([`follow_slots`]), or from one arm's
/// subscription alone, as [`follow_pose_commands`] follows each arm's on a
/// loop of its own.
///
/// This is the whole receive policy, in one place: a well-formed message
/// replaces that arm's latest and, on a leader's stream, notes the leader's
/// activity, and a malformed one is dropped with a throttled reason and
/// drives no arm. Receive errors take control_core's receive policy.
async fn follow_pair<Raw, Parsed, Reason: Display, Parsing, E: Display>(
    what: &'static str,
    cancelled: impl Future<Output = ()>,
    mut next_message: impl AsyncFnMut() -> Result<Option<(ArmId, Raw)>, Tagged<ArmId, E>>,
    parse: impl Fn(Raw) -> Parsing,
    latest: Latest<Parsed>,
    activity: Option<Activity>,
) where
    Parsing: Future<Output = Result<Parsed, Reason>>,
{
    let mut drop_log = DropLog::default();
    let stream = what.to_owned();
    let named_errors = async move || {
        next_message()
            .await
            .map_err(|Tagged { tag, error }| Tagged {
                tag: arm_name(tag),
                error,
            })
    };
    receive(what, cancelled, named_errors, async move |(arm, raw)| {
        match parse(raw).await {
            Ok(parsed) => {
                latest[arm].send_replace(Some(parsed));
                if let Some(activity) = &activity {
                    activity[arm].note();
                }
            }
            Err(reason) => drop_log.warn(format_args!(
                "{stream}: dropping {} message with {reason}",
                arm_name(arm)
            )),
        }
        ControlFlow::Continue(())
    })
    .await;
}

/// The latest well-formed message of each arm, which the coordinator reads.
pub type Latest<T> = PerArm<watch::Sender<Option<T>>, ARMS>;

/// When a leader last streamed each arm's limb.
pub type Activity = PerArm<LeaderActivity, ARMS>;

/// The name each stream's logs give it: a leader's joint, pose and gripper
/// commands, the paired arms' and grippers' measured states, and the governor
/// controls.
pub const JOINT_COMMANDS: &str = "upstream joint_setpoints";
pub const POSE_COMMANDS: &str = "upstream pose_setpoints";
pub const GRIPPER_COMMANDS: &str = "upstream gripper_setpoints";
pub const JOINT_STATES: &str = "joint_states";
pub const GRIPPER_STATES: &str = "gripper_states";
pub const GOVERNOR_CONTROLS: &str = "governor_control";
pub const LIFT_JOINT_STATES: &str = "lift joint_states";

/// The arms the `left_*` and the `right_*` pairing slots serve, in that order:
/// the first and the second arm, as the robot's limb names place `left_arm`
/// and `right_arm`.
fn slot_arms() -> [ArmId; ARMS] {
    PerArm::from_fn(|arm| arm).into_array()
}

/// Subscribe both of a pairing's slots, naming the stream `what` if either
/// fails. `None` ends the listener: a stream that cannot be subscribed never
/// delivers.
async fn subscribe_pair<L, R, E: Debug>(
    what: &str,
    left: impl Future<Output = Result<L, E>>,
    right: impl Future<Output = Result<R, E>>,
) -> Option<(L, R)> {
    match tokio::join!(left, right) {
        (Ok(l), Ok(r)) => Some((l, r)),
        (l, r) => {
            error!("{what} subscribe: left {:?}, right {:?}", l.err(), r.err());
            None
        }
    }
}

/// Subscribe both of a pairing's slots, then follow the stream with the two
/// subscriptions by `follow`. A failed subscribe, logged naming the stream
/// `what` once both slots have answered, ends the listener.
pub async fn listen_pair<L, R, E: Debug>(
    what: &str,
    left: impl Future<Output = Result<L, E>>,
    right: impl Future<Output = Result<R, E>>,
    follow: impl AsyncFnOnce(L, R),
) {
    let Some((left, right)) = subscribe_pair(what, left, right).await else {
        return;
    };
    follow(left, right).await;
}

/// Follow a pairing's two slots as [`follow_pair`] follows a stream:
/// `next_left` and `next_right` receive the next message of each slot, tagged
/// here with the arm it serves. Whichever slot delivers next wins the select;
/// the other stays queued in its own subscription, so neither arm can starve
/// the other.
async fn follow_slots<Raw, Parsed, Reason: Display, Parsing, E: Display>(
    what: &'static str,
    cancelled: impl Future<Output = ()>,
    mut next_left: impl AsyncFnMut() -> Result<Option<Raw>, E>,
    mut next_right: impl AsyncFnMut() -> Result<Option<Raw>, E>,
    parse: impl Fn(Raw) -> Parsing,
    latest: Latest<Parsed>,
    activity: Option<Activity>,
) where
    Parsing: Future<Output = Result<Parsed, Reason>>,
{
    let [left_arm, right_arm] = slot_arms();
    follow_pair(
        what,
        cancelled,
        async move || {
            tokio::select! {
                received = next_left() => tagged(left_arm, received),
                received = next_right() => tagged(right_arm, received),
            }
        },
        parse,
        latest,
        activity,
    )
    .await;
}

/// Follow a leader's joint commands of both arms (the joint_link command
/// direction) until `cancelled` resolves or either slot closes, keeping the
/// latest well-formed command per arm and noting the leader's activity:
/// `next_left` and `next_right` receive each slot's next positions.
pub async fn follow_joint_commands<E: Display>(
    cancelled: impl Future<Output = ()>,
    next_left: impl AsyncFnMut() -> Result<Option<Vec<f64>>, E>,
    next_right: impl AsyncFnMut() -> Result<Option<Vec<f64>>, E>,
    latest: Latest<Upstream>,
    activity: Activity,
) {
    follow_slots(
        JOINT_COMMANDS,
        cancelled,
        next_left,
        next_right,
        |positions| ready(parse_joint_command(positions)),
        latest,
        Some(activity),
    )
    .await;
}

/// Follow a leader's gripper commands of both arms, as
/// [`follow_joint_commands`] follows its joint commands: `next_left` and
/// `next_right` receive each slot's next opening and effort cap.
pub async fn follow_gripper_commands<E: Display>(
    cancelled: impl Future<Output = ()>,
    next_left: impl AsyncFnMut() -> Result<Option<(f64, f64)>, E>,
    next_right: impl AsyncFnMut() -> Result<Option<(f64, f64)>, E>,
    latest: Latest<GripperCommand>,
    activity: Activity,
) {
    follow_slots(
        GRIPPER_COMMANDS,
        cancelled,
        next_left,
        next_right,
        |(opening, max_effort)| ready(parse_gripper_command(opening, max_effort)),
        latest,
        Some(activity),
    )
    .await;
}

/// Follow both paired arms' measured joint states (the joint_link
/// back-channel) until `cancelled` resolves or either slot closes, keeping the
/// latest well-formed state per arm: `next_left` and `next_right` receive each
/// slot's next timestamp, positions and velocities.
pub async fn follow_joint_states<E: Display>(
    cancelled: impl Future<Output = ()>,
    next_left: impl AsyncFnMut() -> Result<Option<(SystemTime, Vec<f64>, Vec<f64>)>, E>,
    next_right: impl AsyncFnMut() -> Result<Option<(SystemTime, Vec<f64>, Vec<f64>)>, E>,
    latest: Latest<ArmState>,
) {
    follow_slots(
        JOINT_STATES,
        cancelled,
        next_left,
        next_right,
        |(timestamp, positions, velocities)| {
            ready(parse_joint_state(timestamp, positions, velocities))
        },
        latest,
        None,
    )
    .await;
}

/// Follow both paired grippers' measured states (the gripper_link
/// back-channel), as [`follow_joint_states`] follows the arms': `next_left`
/// and `next_right` receive each slot's next opening, effort and effort
/// ceiling.
pub async fn follow_gripper_states<E: Display>(
    cancelled: impl Future<Output = ()>,
    next_left: impl AsyncFnMut() -> Result<Option<(f64, f64, f64)>, E>,
    next_right: impl AsyncFnMut() -> Result<Option<(f64, f64, f64)>, E>,
    latest: Latest<GripperState>,
) {
    follow_slots(
        GRIPPER_STATES,
        cancelled,
        next_left,
        next_right,
        |(opening, effort, max_effort)| ready(parse_gripper_state(opening, effort, max_effort)),
        latest,
        None,
    )
    .await;
}

/// Follow a leader's pose commands of both arms as [`follow_joint_commands`]
/// follows its joint commands, each arm's on a loop of its own, until a future
/// of `cancelled` resolves or either arm's slot closes: `next_left` and
/// `next_right` receive the next setpoint of each arm, and `placer` places it,
/// waiting up to its lookup timeout for the tree, which holds back only the
/// setpoints of that arm.
pub async fn follow_pose_commands<E: Display, Cancelled: Future<Output = ()>>(
    cancelled: impl Fn() -> Cancelled,
    mut next_left: impl AsyncFnMut() -> Result<Option<PoseSetpoint>, E>,
    mut next_right: impl AsyncFnMut() -> Result<Option<PoseSetpoint>, E>,
    placer: Arc<Placer>,
    latest: Latest<Upstream>,
    activity: Activity,
) {
    let [left_arm, right_arm] = slot_arms();
    let left_placer = placer.clone();
    tokio::select! {
        () = follow_pair(
            POSE_COMMANDS,
            cancelled(),
            async move || tagged(left_arm, next_left().await),
            move |setpoint| place_pose_command(left_placer.clone(), setpoint),
            latest.clone(),
            Some(activity.clone()),
        ) => {}
        () = follow_pair(
            POSE_COMMANDS,
            cancelled(),
            async move || tagged(right_arm, next_right().await),
            move |setpoint| place_pose_command(placer.clone(), setpoint),
            latest,
            Some(activity),
        ) => {}
    }
}

/// Follow the governor controls until `cancelled` resolves or the
/// subscription closes, keeping the latest in `config`: `next` receives the
/// next controls.
pub async fn follow_governor_controls<E: Display>(
    cancelled: impl Future<Output = ()>,
    next: impl AsyncFnMut() -> Result<Option<GovernorConfig>, E>,
    config: watch::Sender<GovernorConfig>,
) {
    receive(GOVERNOR_CONTROLS, cancelled, next, async move |controls| {
        config.send_replace(controls);
        ControlFlow::Continue(())
    })
    .await;
}

/// Follow the lift's measured state on its pairing slot until `cancelled`
/// resolves or the subscription closes, keeping the newest in `latest`:
/// `next` receives each message's stamp, positions and velocities. A
/// measurement it does not parse is dropped, at most one logged per
/// [`LOG_WINDOW`](control_core::throttle::LOG_WINDOW) ([`DropLog`]).
pub async fn follow_lift_states<E: Display>(
    cancelled: impl Future<Output = ()>,
    next: impl AsyncFnMut() -> Result<Option<(SystemTime, Vec<f64>, Vec<f64>)>, E>,
    latest: watch::Sender<Option<LiftState>>,
) {
    let mut drop_log = DropLog::default();
    receive(
        LIFT_JOINT_STATES,
        cancelled,
        next,
        async move |(timestamp, positions, velocities)| {
            match parse_lift_state(timestamp, positions, velocities) {
                Ok(state) => {
                    latest.send_replace(Some(state));
                }
                Err(reason) => drop_log.warn(format_args!(
                    "{LIFT_JOINT_STATES}: dropping a measurement of {reason}"
                )),
            }
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Declares a node's listeners of the streams the coordination loop reads,
/// each holding its subscriptions until the node stops or a slot closes.
///
/// Input: the generated module of each slot the node has `use`d, the left
/// arm's before the right arm's, and the module of the governor controls:
///
/// ```text
/// arm_control_core::arm_listeners! {
///     joint_commands: [leader_left_arm::joint_setpoints, leader_right_arm::joint_setpoints],
///     pose_commands: [
///         leader_left_arm_pose::pose_setpoints,
///         leader_right_arm_pose::pose_setpoints,
///     ],
///     gripper_commands: [
///         leader_left_gripper::gripper_setpoints,
///         leader_right_gripper::gripper_setpoints,
///     ],
///     joint_states: [left_arm::joint_states, right_arm::joint_states],
///     gripper_states: [left_gripper::gripper_states, right_gripper::gripper_states],
///     governor_controls: governor_control,
/// }
/// ```
///
/// Emits, each taking `runner: Arc<NodeRunner>`: `run_joint_command_listener`
/// and `run_gripper_command_listener` (the [`Latest`] commands and the leader's
/// [`Activity`]), `run_pose_command_listener` (with the [`Placer`] of the
/// setpoints first), `run_joint_state_listener` and
/// `run_gripper_state_listener` (the [`Latest`] states) and
/// `run_governor_config_listener` (the watch of the [`GovernorConfig`]). Each
/// subscribes ([`listen_pair`],
/// [`listen_one`](control_core::receiving::listen_one)), a failed subscribe logged
/// naming the stream and ending the listener, then follows the stream
/// until the node stops or a slot closes ([`follow_joint_commands`] and its
/// siblings), each message handed over field for field.
///
/// Needs: in each slot's module, the generated `subscribe`, whose
/// subscription's `next` gives a message of the fields its follower reads
/// (`positions`; `frame`, `timestamp`, `position` and `orientation`;
/// `opening` and `max_effort`; `timestamp`, `positions` and `velocities`;
/// `opening`, `effort` and `max_effort`; and the governor controls'
/// `collision_governor_enabled`, `d_stop`, `d_safe`,
/// `max_stream_ee_velocity_m_s` and `max_gripper_rate_frac_s`); the node's
/// dependency `peppygen` under that name, as the path `::peppygen` names it
/// where the macro expands.
///
/// [`Placer`]: control_core::robot_tree::Placer
#[macro_export]
macro_rules! arm_listeners {
    (
        joint_commands: [
            $joint_left:ident :: $joint_left_topic:ident,
            $joint_right:ident :: $joint_right_topic:ident $(,)?
        ],
        pose_commands: [
            $pose_left:ident :: $pose_left_topic:ident,
            $pose_right:ident :: $pose_right_topic:ident $(,)?
        ],
        gripper_commands: [
            $gripper_left:ident :: $gripper_left_topic:ident,
            $gripper_right:ident :: $gripper_right_topic:ident $(,)?
        ],
        joint_states: [
            $state_left:ident :: $state_left_topic:ident,
            $state_right:ident :: $state_right_topic:ident $(,)?
        ],
        gripper_states: [
            $aperture_left:ident :: $aperture_left_topic:ident,
            $aperture_right:ident :: $aperture_right_topic:ident $(,)?
        ],
        governor_controls: $governor:ident $(,)?
    ) => {
        /// Receive both arms' upstream pose streams, keeping the latest
        /// well-formed pose per arm, placed in the robot frame by `placer`,
        /// until the node stops or a slot closes; a failed subscribe ends the
        /// listener. The Cartesian mirror of
        /// [`run_joint_command_listener`]; `upstream_mode` spawns exactly one
        /// of the two.
        pub(crate) async fn run_pose_command_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            placer: ::std::sync::Arc<$crate::__private::control_core::robot_tree::Placer>,
            latest: $crate::streams::Latest<$crate::upstream::Upstream>,
            activity: $crate::streams::Activity,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::streams::listen_pair(
                $crate::streams::POSE_COMMANDS,
                $pose_left::$pose_left_topic::subscribe(&runner),
                $pose_right::$pose_right_topic::subscribe(&runner),
                async move |mut left, mut right| {
                    $crate::streams::follow_pose_commands(
                        || stopped.cancelled(),
                        async move || {
                            left.next().await.map(|m| {
                                m.map(|(_, msg)| $crate::streams::PoseSetpoint {
                                    frame: msg.frame,
                                    timestamp: msg.timestamp,
                                    position: msg.position,
                                    orientation: msg.orientation,
                                })
                            })
                        },
                        async move || {
                            right.next().await.map(|m| {
                                m.map(|(_, msg)| $crate::streams::PoseSetpoint {
                                    frame: msg.frame,
                                    timestamp: msg.timestamp,
                                    position: msg.position,
                                    orientation: msg.orientation,
                                })
                            })
                        },
                        placer,
                        latest,
                        activity,
                    )
                    .await;
                },
            )
            .await;
        }

        /// Receive both upstream arm setpoint streams (the leading node's
        /// joint_link command direction), keeping the latest well-formed
        /// message per arm, until the node stops or a slot closes; a failed
        /// subscribe ends the listener. The slot IS the arm (a pairing
        /// delivers only its one peer), so each slot's message goes to the
        /// arm the slot serves.
        pub(crate) async fn run_joint_command_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            latest: $crate::streams::Latest<$crate::upstream::Upstream>,
            activity: $crate::streams::Activity,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::streams::listen_pair(
                $crate::streams::JOINT_COMMANDS,
                $joint_left::$joint_left_topic::subscribe(&runner),
                $joint_right::$joint_right_topic::subscribe(&runner),
                async move |mut left, mut right| {
                    $crate::streams::follow_joint_commands(
                        stopped.cancelled(),
                        async move || left.next().await.map(|m| m.map(|(_, msg)| msg.positions)),
                        async move || right.next().await.map(|m| m.map(|(_, msg)| msg.positions)),
                        latest,
                        activity,
                    )
                    .await;
                },
            )
            .await;
        }

        /// Receive both upstream gripper setpoint streams, keeping the latest
        /// well-formed command per arm, until the node stops or a slot
        /// closes; a failed subscribe ends the listener. The 1-DOF
        /// mirror of [`run_joint_command_listener`].
        pub(crate) async fn run_gripper_command_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            latest: $crate::streams::Latest<$crate::streams::GripperCommand>,
            activity: $crate::streams::Activity,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::streams::listen_pair(
                $crate::streams::GRIPPER_COMMANDS,
                $gripper_left::$gripper_left_topic::subscribe(&runner),
                $gripper_right::$gripper_right_topic::subscribe(&runner),
                async move |mut left, mut right| {
                    $crate::streams::follow_gripper_commands(
                        stopped.cancelled(),
                        async move || {
                            left.next()
                                .await
                                .map(|m| m.map(|(_, msg)| (msg.opening, msg.max_effort)))
                        },
                        async move || {
                            right
                                .next()
                                .await
                                .map(|m| m.map(|(_, msg)| (msg.opening, msg.max_effort)))
                        },
                        latest,
                        activity,
                    )
                    .await;
                },
            )
            .await;
        }

        /// Receive both paired arms' measured state (the joint_link
        /// back-channel), keeping the latest per arm, until the node stops or
        /// a slot closes; a failed subscribe ends the listener. The
        /// governor anchors only on its exclusive command-loop peers: a stray
        /// broadcast producer cannot pose as an arm. Non-finite states are
        /// dropped so the coordinator never anchors a trajectory or a
        /// governor query on a bad measurement.
        pub(crate) async fn run_joint_state_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            latest: $crate::streams::Latest<$crate::streams::ArmState>,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::streams::listen_pair(
                $crate::streams::JOINT_STATES,
                $state_left::$state_left_topic::subscribe(&runner),
                $state_right::$state_right_topic::subscribe(&runner),
                async move |mut left, mut right| {
                    $crate::streams::follow_joint_states(
                        stopped.cancelled(),
                        async move || {
                            left.next().await.map(|m| {
                                m.map(|(_, msg)| (msg.timestamp, msg.positions, msg.velocities))
                            })
                        },
                        async move || {
                            right.next().await.map(|m| {
                                m.map(|(_, msg)| (msg.timestamp, msg.positions, msg.velocities))
                            })
                        },
                        latest,
                    )
                    .await;
                },
            )
            .await;
        }

        /// Receive both paired grippers' measured state (the gripper_link
        /// back-channel), keeping each arm's latest well-formed state: the
        /// opening clamped into `[0, 1]`, the measured effort and the
        /// follower's effort ceiling, a state with a non-finite field or a
        /// negative ceiling dropped, until the node stops or a slot closes; a
        /// failed subscribe ends the listener. The collision model reads finger positions only
        /// from these exclusive command-loop peers, so a stray broadcast
        /// producer cannot spoof the modeled fingers.
        pub(crate) async fn run_gripper_state_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            latest: $crate::streams::Latest<$crate::streams::GripperState>,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::streams::listen_pair(
                $crate::streams::GRIPPER_STATES,
                $aperture_left::$aperture_left_topic::subscribe(&runner),
                $aperture_right::$aperture_right_topic::subscribe(&runner),
                async move |mut left, mut right| {
                    $crate::streams::follow_gripper_states(
                        stopped.cancelled(),
                        async move || {
                            left.next().await.map(|m| {
                                m.map(|(_, msg)| (msg.opening, msg.effort, msg.max_effort))
                            })
                        },
                        async move || {
                            right.next().await.map(|m| {
                                m.map(|(_, msg)| (msg.opening, msg.effort, msg.max_effort))
                            })
                        },
                        latest,
                    )
                    .await;
                },
            )
            .await;
        }

        /// Receive the `governor_control` stream, mirroring the latest
        /// governor config into `config`, until the node stops or the
        /// subscription closes; a failed subscribe ends the listener at once.
        /// The contract's topic is reliable and retains its newest message
        /// (contracts-hub's openarm/governor_control), so a listener that
        /// subscribes after the producer published reads the controls in
        /// force.
        pub(crate) async fn run_governor_config_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            config: $crate::__private::tokio::sync::watch::Sender<$crate::streams::GovernorConfig>,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::__private::control_core::receiving::listen_one(
                $crate::streams::GOVERNOR_CONTROLS,
                $governor::subscribe(&runner),
                async move |mut subscription| {
                    $crate::streams::follow_governor_controls(
                        stopped.cancelled(),
                        async move || {
                            subscription.next().await.map(|m| {
                                m.map(|(_, msg)| $crate::streams::GovernorConfig {
                                    enabled: msg.collision_governor_enabled,
                                    d_stop: msg.d_stop,
                                    d_safe: msg.d_safe,
                                    max_stream_ee_velocity_m_s: msg.max_stream_ee_velocity_m_s,
                                    max_gripper_rate_frac_s: msg.max_gripper_rate_frac_s,
                                })
                            })
                        },
                        config,
                    )
                    .await;
                },
            )
            .await;
        }
    };
}

/// Declares a node's listener of the lift's measured state on its pairing
/// slot, which holds its subscription until the node stops or the slot
/// closes.
///
/// Input: the generated module of the slot's topic, as the node has `use`d
/// it:
///
/// ```text
/// arm_control_core::lift_listener! {
///     joint_states: lift::joint_states,
/// }
/// ```
///
/// Emits `run_lift_state_listener`, taking `runner: Arc<NodeRunner>` and the
/// watch the coordination loop reads the lift's measurements on, which
/// subscribes ([`listen_one`](control_core::receiving::listen_one)), a failed
/// subscribe logged naming the stream and ending the listener, then follows
/// the stream until the node stops or the slot closes
/// ([`follow_lift_states`]), each message handed over field for field.
///
/// Needs: in the slot's module, the generated `subscribe`, whose
/// subscription's `next` gives a message of `timestamp`, `positions` and
/// `velocities`; the node's dependency `peppygen` under that name, as the
/// path `::peppygen` names it where the macro expands.
#[macro_export]
macro_rules! lift_listener {
    (joint_states: $slot:ident :: $topic:ident $(,)?) => {
        /// Receive the lift's measured state on its pairing slot, keeping the
        /// newest well-formed measurement in `latest`, until the node stops or
        /// the slot closes; a failed subscribe ends the listener at once.
        pub(crate) async fn run_lift_state_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            latest: $crate::__private::tokio::sync::watch::Sender<Option<$crate::lift::LiftState>>,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::__private::control_core::receiving::listen_one(
                $crate::streams::LIFT_JOINT_STATES,
                $slot::$topic::subscribe(&runner),
                async move |mut subscription| {
                    $crate::streams::follow_lift_states(
                        stopped.cancelled(),
                        async move || {
                            subscription.next().await.map(|m| {
                                m.map(|(_, msg)| {
                                    (
                                        msg.timestamp,
                                        msg.positions.to_vec(),
                                        msg.velocities.to_vec(),
                                    )
                                })
                            })
                        },
                        latest,
                    )
                    .await;
                },
            )
            .await;
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::geometry::pose_arrays;
    use control_core::loop_time::LoopTime;
    use control_core::node_clock::NodeClock;
    use control_core::robot_tree::RobotTree;
    use frame_tree::{FrameName, MovingMessage, Publisher, TransformRecord};
    use node_test_support::{RUNTIME_NS, runtime_clock};
    use srs_model::nalgebra::{Isometry3, Vector3};

    use std::collections::VecDeque;

    use crate::test_support::{placer_waiting, pose_setpoint};
    use arm_fixtures::{LEFT, RIGHT, measured_at};

    /// The time on the runtime's paused clock a test grants a follower to
    /// take what its slots give. The runtime moves the paused clock only once
    /// every task waits, so the follower has taken every message by then.
    const SETTLE: Duration = Duration::from_secs(1);

    /// One slot of a fake subscription pair: each of `messages` in order,
    /// then nothing more, as a slot whose peer stops sending.
    fn slot<T>(messages: Vec<T>) -> impl AsyncFnMut() -> Result<Option<T>, String> {
        let mut messages = VecDeque::from(messages);
        async move || match messages.pop_front() {
            Some(message) => Ok(Some(message)),
            None => std::future::pending().await,
        }
    }

    /// Runs `following` until it waits on its slots, having taken every
    /// message they give.
    async fn settle(following: impl Future<Output = ()>) {
        tokio::select! {
            () = following => panic!("the follower ended"),
            () = tokio::time::sleep(SETTLE) => {}
        }
    }

    fn latest<T>() -> Latest<T> {
        PerArm::from_fn(|_| watch::Sender::new(None))
    }

    fn activity() -> Activity {
        PerArm::from_fn(|_| LeaderActivity::on(Instants::Host))
    }

    /// A placer whose tree holds the frame `mount` fixed 1 m above the robot
    /// frame, `base_link`, and that waits for nothing.
    fn placer() -> Placer {
        placer_waiting(Duration::ZERO)
    }

    #[test]
    fn joint_state_requires_arm_dof_positions_with_matching_velocities() {
        let state =
            parse_joint_state::<ARM_DOF>(measured_at(), vec![0.1; ARM_DOF], vec![0.0; ARM_DOF])
                .unwrap();
        assert_eq!(state.positions, [0.1; ARM_DOF]);
        assert_eq!(state.timestamp, measured_at());
        assert!(
            parse_joint_state::<ARM_DOF>(
                measured_at(),
                vec![0.1; ARM_DOF - 1],
                vec![0.0; ARM_DOF - 1]
            )
            .is_err()
        );
        assert!(
            parse_joint_state::<ARM_DOF>(
                measured_at(),
                vec![0.1; ARM_DOF + 1],
                vec![0.0; ARM_DOF + 1]
            )
            .is_err()
        );
        assert!(parse_joint_state::<ARM_DOF>(measured_at(), vec![], vec![]).is_err());
        assert!(
            parse_joint_state::<ARM_DOF>(measured_at(), vec![0.1; ARM_DOF], vec![0.0; ARM_DOF - 1])
                .is_err()
        );
    }

    // A part of one joint, as a lift, parses by the same rule as an arm.
    #[test]
    fn a_joint_state_of_one_joint_takes_one_position_and_one_velocity() {
        let state = parse_joint_state::<1>(measured_at(), vec![0.2], vec![0.01]).unwrap();
        assert_eq!((state.positions, state.velocities), ([0.2], [0.01]));
        assert_eq!(
            parse_joint_state::<1>(measured_at(), vec![0.2, 0.3], vec![0.0, 0.0]),
            Err("a joint count other than its part's")
        );
        assert_eq!(
            parse_joint_state::<1>(measured_at(), vec![f64::NAN], vec![0.0]),
            Err("non-finite values")
        );
    }

    // A measurement of a finite position and velocity is the lift's state at
    // its stamp; one of a value that is not finite is dropped.
    #[test]
    fn a_finite_measurement_is_the_lifts_state_and_another_is_dropped() {
        assert_eq!(
            parse_lift_state(measured_at(), vec![0.2], vec![-0.01]),
            Ok(LiftState {
                position: 0.2,
                velocity: -0.01,
                timestamp: measured_at(),
            })
        );
        assert_eq!(
            parse_lift_state(measured_at(), vec![f64::NAN], vec![0.0]),
            Err("non-finite values")
        );
        assert_eq!(
            parse_lift_state(measured_at(), vec![0.2], vec![f64::INFINITY]),
            Err("non-finite values")
        );
    }

    #[test]
    fn joint_state_rejects_the_contracts_empty_velocities_form() {
        // The backbone's followers always measure velocity, so the generic
        // contract's unmeasured (empty) form is malformed here.
        assert_eq!(
            parse_joint_state::<ARM_DOF>(measured_at(), vec![0.1; ARM_DOF], vec![]),
            Err("a velocity count that does not match its joints")
        );
    }

    #[test]
    fn joint_state_rejects_non_finite_values() {
        let mut positions = vec![0.1; ARM_DOF];
        positions[3] = f64::NAN;
        assert_eq!(
            parse_joint_state::<ARM_DOF>(measured_at(), positions, vec![0.0; ARM_DOF]),
            Err("non-finite values")
        );
        let mut velocities = vec![0.0; ARM_DOF];
        velocities[6] = f64::INFINITY;
        assert_eq!(
            parse_joint_state::<ARM_DOF>(measured_at(), vec![0.1; ARM_DOF], velocities),
            Err("non-finite values")
        );
    }

    /// The robot frame of the tests' base standing at `x, y` (m) on the floor
    /// of odom, turned by `yaw` (rad) about +z.
    fn base_in_odom(x: f64, y: f64, yaw: f64) -> Isometry3<f64> {
        Isometry3::new(Vector3::new(x, y, 0.0), Vector3::new(0.0, 0.0, yaw))
    }

    /// A placer whose tree holds the robot frame, `base_link`, on a base that
    /// odom places at `base_then` at `then` and at `base_now` at `now`, the
    /// latest time it holds, on a clock that reads `now`, and that waits for
    /// nothing.
    fn placer_on_a_moving_base(
        then: SystemTime,
        base_then: &Isometry3<f64>,
        now: SystemTime,
        base_now: &Isometry3<f64>,
    ) -> Placer {
        let (clock, feed) = NodeClock::simulation();
        let now_ns = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .expect("a time after the epoch")
            .as_nanos();
        feed.tick(u64::try_from(now_ns).expect("a time within u64 nanoseconds"));
        let tree = RobotTree::new(Duration::from_secs(10), clock).expect("a window");
        let odometry = Publisher {
            core_node: "core".to_string(),
            instance_id: "base_inst".to_string(),
        };
        for (timestamp, base) in [(then, base_then), (now, base_now)] {
            let (position, orientation) = pose_arrays(base);
            let measured = MovingMessage {
                timestamp,
                transforms: vec![TransformRecord {
                    frame: "odom".to_string(),
                    child_frame: "base_link".to_string(),
                    position,
                    orientation,
                }],
                start_timestamp: then,
            };
            tree.take_moving(&odometry, &measured)
                .expect("a transform of the base");
        }
        Placer::new(
            Arc::new(tree),
            FrameName::parse("base_link").expect("a frame name"),
            Duration::ZERO,
        )
    }

    /// The pose `placer` places a setpoint at.
    async fn placed_by(
        placer: &Arc<Placer>,
        setpoint: PoseSetpoint,
    ) -> Result<Isometry3<f64>, String> {
        match place_pose_command(placer.clone(), setpoint).await? {
            Upstream::Pose(pose) => Ok(pose),
            Upstream::Joints(_) => panic!("the pose placement produced a joint command"),
        }
    }

    /// The pose a setpoint the placer takes is placed at.
    async fn placed(setpoint: PoseSetpoint) -> Result<Isometry3<f64>, String> {
        placed_by(&Arc::new(placer()), setpoint).await
    }

    // A setpoint in the robot frame of a robot whose robot frame is the root of
    // its tree is placed as it comes at any time; one in a frame of the tree is
    // placed by that frame.
    #[tokio::test]
    async fn a_pose_setpoint_is_placed_in_the_robot_frame_by_its_frame() {
        let identity = [0.0, 0.0, 0.0, 1.0];
        let long_ago = Some(SystemTime::now() - Duration::from_secs(3600));
        let in_robot = placed(pose_setpoint(
            "base_link",
            long_ago,
            [0.4, -0.1, 0.3],
            identity,
        ))
        .await
        .expect("a robot-frame setpoint");
        assert_eq!(in_robot.translation.vector, Vector3::new(0.4, -0.1, 0.3));
        let on_mount = placed(pose_setpoint("mount", None, [0.4, -0.1, 0.3], identity))
            .await
            .expect("a setpoint in a frame of the tree");
        assert_eq!(on_mount.translation.vector, Vector3::new(0.4, -0.1, 1.3));
    }

    // A setpoint in the robot frame at a time names where the robot frame
    // stood then, as pose_link places one: on a base that moved since, it is
    // placed where that place stands in the robot frame now. One with no
    // timestamp names where the robot frame stands at the latest time. A
    // setpoint with no frame lies in the robot frame.
    #[tokio::test]
    async fn a_robot_frame_setpoint_at_a_time_is_placed_where_the_robot_frame_stood_then() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000);
        let then = now - Duration::from_secs(2);
        let base_then = base_in_odom(-0.05, 0.02, -0.1);
        let base_now = base_in_odom(0.10, 0.05, 0.2);
        let placer = Arc::new(placer_on_a_moving_base(then, &base_then, now, &base_now));
        let pose = Isometry3::new(Vector3::new(0.4, -0.1, 0.3), Vector3::new(0.0, 0.0, 0.3));
        let (position, orientation) = pose_arrays(&pose);

        let stood_then = placed_by(
            &placer,
            pose_setpoint("base_link", Some(then), position, orientation),
        )
        .await
        .expect("a robot-frame setpoint at a time the tree holds");
        let expected = base_now.inverse() * base_then * pose;
        assert!(
            (stood_then.translation.vector - expected.translation.vector).norm() < 1e-12,
            "{stood_then} placed, {expected} expected"
        );
        assert!(stood_then.rotation.angle_to(&expected.rotation) < 1e-12);
        assert!(
            (stood_then.translation.vector - pose.translation.vector).norm() > 0.05,
            "the base moves far enough between the two times to tell the places apart"
        );
        let no_frame = PoseSetpoint {
            frame: None,
            ..pose_setpoint("", Some(then), position, orientation)
        };
        assert_eq!(placed_by(&placer, no_frame).await, Ok(stood_then));

        let stands_now = placed_by(
            &placer,
            pose_setpoint("base_link", None, position, orientation),
        )
        .await
        .expect("a robot-frame setpoint at the latest time");
        assert!((stands_now.translation.vector - pose.translation.vector).norm() < 1e-12);
        assert!(stands_now.rotation.angle_to(&pose.rotation) < 1e-12);
    }

    #[tokio::test]
    #[expect(
        clippy::approx_constant,
        reason = "a quarter turn typed to four places, as a caller types one"
    )]
    async fn a_pose_setpoint_typed_near_unit_is_normalized() {
        let typed = pose_setpoint("base_link", None, [0.0; 3], [0.0, 0.0, 0.7071, 0.7071]);
        let pose = placed(typed)
            .await
            .expect("an orientation within tf2's tolerance");
        assert!((pose.rotation.quaternion().norm() - 1.0).abs() < 1e-12);
        assert!((pose.rotation.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-3);
    }

    // A setpoint no contract takes and one the tree cannot place are dropped,
    // the reason naming why.
    #[tokio::test]
    async fn a_pose_setpoint_off_unit_or_in_a_frame_the_tree_lacks_is_dropped() {
        let latest = None;
        let refused =
            |orientation| placed(pose_setpoint("base_link", latest, [0.0; 3], orientation));
        for orientation in [[0.0, 0.0, 0.0, 1.006], [0.0; 4], [0.0, f64::NAN, 0.0, 1.0]] {
            let reason = refused(orientation).await.expect_err("no unit quaternion");
            assert!(reason.starts_with("a pose no contract takes: "), "{reason}");
        }
        let reason = placed(pose_setpoint(
            "odom",
            latest,
            [0.0; 3],
            [0.0, 0.0, 0.0, 1.0],
        ))
        .await
        .expect_err("a frame the tree does not hold");
        assert!(
            reason.starts_with("a pose the robot's tree cannot place: no transform of the tree names the frame odom"),
            "{reason}"
        );
        let reason = placed(pose_setpoint("", latest, [0.0; 3], [0.0, 0.0, 0.0, 1.0]))
            .await
            .expect_err("no frame");
        assert!(reason.starts_with("a pose no contract takes: "), "{reason}");
    }

    #[test]
    fn gripper_state_clamps_into_the_contract_range() {
        assert_eq!(parse_gripper_state(0.5, 0.0, 0.0).unwrap().fraction, 0.5);
        assert_eq!(parse_gripper_state(-0.2, 0.0, 0.0).unwrap().fraction, 0.0);
        assert_eq!(parse_gripper_state(1.7, 0.0, 0.0).unwrap().fraction, 1.0);
        assert!(parse_gripper_state(f64::NAN, 0.0, 0.0).is_err());
    }

    #[test]
    fn gripper_state_retains_effort_and_ceiling() {
        let state = parse_gripper_state(0.5, -0.4, 1.5).unwrap();
        assert_eq!(state.effort, -0.4);
        assert_eq!(state.max_effort, 1.5);
        assert!(parse_gripper_state(0.5, f64::NAN, 1.5).is_err());
        assert_eq!(
            parse_gripper_state(0.5, 0.0, -1.0),
            Err("a negative effort ceiling")
        );
    }

    #[test]
    fn joint_command_requires_arm_dof_finite_positions() {
        assert_eq!(
            parse_joint_command(vec![0.2; ARM_DOF]),
            Ok(Upstream::Joints([0.2; ARM_DOF]))
        );
        assert!(parse_joint_command(vec![0.2; ARM_DOF - 1]).is_err());
        let mut positions = vec![0.2; ARM_DOF];
        positions[0] = f64::NAN;
        assert_eq!(parse_joint_command(positions), Err("non-finite values"));
    }

    #[test]
    fn gripper_command_parses_the_effort_cap() {
        let command = parse_gripper_command(0.5, 1.5).unwrap();
        assert_eq!(command.opening, 0.5);
        assert_eq!(command.max_effort, Some(1.5));
        // The wire's 0 means no preference.
        assert_eq!(parse_gripper_command(0.5, 0.0).unwrap().max_effort, None);
    }

    #[test]
    fn gripper_command_rejects_malformed_fields() {
        assert_eq!(
            parse_gripper_command(f64::NAN, 0.0),
            Err("non-finite values")
        );
        assert_eq!(
            parse_gripper_command(0.5, f64::INFINITY),
            Err("non-finite values")
        );
        assert_eq!(
            parse_gripper_command(0.5, -1.0),
            Err("a negative max_effort")
        );
    }

    /// A leader's activity on the instants of a node's runtime clock, [`runtime_clock`].
    fn on_the_runtime_clock() -> LeaderActivity {
        let time = LoopTime::node(runtime_clock, NodeClock::simulation().0);
        LeaderActivity::on(time.instants())
    }

    // A leader streams a limb, on the loop's instants of a node's clock, through
    // the 250 ms of the clock after its last command, and stops past them.
    #[test]
    fn a_leader_streams_a_limb_for_the_window_after_its_last_command() {
        let activity = on_the_runtime_clock();
        let window_ns = i64::try_from(LEADER_STREAMING_WINDOW.as_nanos()).expect("250 ms");
        RUNTIME_NS.set(1_000_000_000);
        assert!(!activity.streaming());
        activity.note();
        assert!(activity.streaming());
        RUNTIME_NS.set(1_000_000_000 + window_ns);
        assert!(activity.streaming());
        RUNTIME_NS.set(1_000_000_000 + window_ns + 1);
        assert!(!activity.streaming());
    }

    // On a clock that went back, a leader's last command counts as arrived at the step back:
    // its window starts over there, and a leader silent since stops streaming once it passes.
    #[test]
    fn a_step_back_of_the_clock_starts_a_leaders_window_over() {
        let activity = on_the_runtime_clock();
        let window_ns = i64::try_from(LEADER_STREAMING_WINDOW.as_nanos()).expect("250 ms");
        RUNTIME_NS.set(10_000_000_000);
        activity.note();
        let back_ns = 1_000_000_000;
        RUNTIME_NS.set(back_ns);
        assert!(activity.streaming());
        RUNTIME_NS.set(back_ns + window_ns);
        assert!(activity.streaming());
        RUNTIME_NS.set(back_ns + window_ns + 1);
        assert!(!activity.streaming());
    }

    // A pair is followed when both its slots subscribe, and its listener
    // ends without following when either fails.
    #[tokio::test]
    async fn a_pair_is_followed_only_when_both_its_slots_subscribe() {
        let subscribed = |id: u8| ready(Ok::<_, String>(id));
        let refused = || ready(Err::<u8, _>("no session".to_string()));
        let mut followed = Vec::new();
        listen_pair(JOINT_STATES, subscribed(1), subscribed(2), async |l, r| {
            followed.push((l, r));
        })
        .await;
        listen_pair(JOINT_STATES, subscribed(1), refused(), async |l, r| {
            followed.push((l, r));
        })
        .await;
        listen_pair(JOINT_STATES, refused(), subscribed(2), async |l, r| {
            followed.push((l, r));
        })
        .await;
        assert_eq!(followed, [(1, 2)]);
    }

    // Each slot's command reaches the arm the slot serves and marks its
    // leader streaming; a malformed command before it is dropped.
    #[tokio::test(start_paused = true)]
    async fn each_slots_joint_command_reaches_its_arm_and_marks_its_leader() {
        let (latest, activity) = (latest(), activity());
        settle(follow_joint_commands(
            std::future::pending(),
            slot(vec![vec![0.0; ARM_DOF - 1], vec![0.1; ARM_DOF]]),
            slot(vec![vec![0.2; ARM_DOF]]),
            latest.clone(),
            activity.clone(),
        ))
        .await;
        assert_eq!(
            *latest[LEFT].borrow(),
            Some(Upstream::Joints([0.1; ARM_DOF]))
        );
        assert_eq!(
            *latest[RIGHT].borrow(),
            Some(Upstream::Joints([0.2; ARM_DOF]))
        );
        assert!(activity[LEFT].streaming());
        assert!(activity[RIGHT].streaming());
    }

    // A slot's malformed gripper command drives no arm and marks no leader;
    // the other slot's command reaches its arm.
    #[tokio::test(start_paused = true)]
    async fn a_malformed_gripper_command_drives_no_arm_and_marks_no_leader() {
        let (latest, activity) = (latest(), activity());
        settle(follow_gripper_commands(
            std::future::pending(),
            slot(vec![(0.5, 30.0)]),
            slot(vec![(0.5, -1.0)]),
            latest.clone(),
            activity.clone(),
        ))
        .await;
        assert_eq!(
            *latest[LEFT].borrow(),
            Some(GripperCommand {
                opening: 0.5,
                max_effort: Some(30.0),
            })
        );
        assert_eq!(*latest[RIGHT].borrow(), None);
        assert!(activity[LEFT].streaming());
        assert!(!activity[RIGHT].streaming());
    }

    // Each paired arm's measured state, and each paired gripper's, reaches
    // the arm its slot serves.
    #[tokio::test(start_paused = true)]
    async fn each_slots_measured_state_reaches_its_arm() {
        let (joints, grippers) = (latest(), latest());
        let at = measured_at();
        settle(follow_joint_states(
            std::future::pending(),
            slot(vec![(at, vec![0.1; ARM_DOF], vec![0.0; ARM_DOF])]),
            slot(vec![(at, vec![0.2; ARM_DOF], vec![0.0; ARM_DOF])]),
            joints.clone(),
        ))
        .await;
        settle(follow_gripper_states(
            std::future::pending(),
            slot(vec![(0.25, 1.0, 40.0)]),
            slot(vec![(0.75, 2.0, 40.0)]),
            grippers.clone(),
        ))
        .await;
        let joint_state = |position| ArmState {
            positions: [position; ARM_DOF],
            velocities: [0.0; ARM_DOF],
            timestamp: at,
        };
        assert_eq!(*joints[LEFT].borrow(), Some(joint_state(0.1)));
        assert_eq!(*joints[RIGHT].borrow(), Some(joint_state(0.2)));
        let gripper_state = |fraction, effort| GripperState {
            fraction,
            effort,
            max_effort: 40.0,
        };
        assert_eq!(*grippers[LEFT].borrow(), Some(gripper_state(0.25, 1.0)));
        assert_eq!(*grippers[RIGHT].borrow(), Some(gripper_state(0.75, 2.0)));
    }

    // A slot that closes ends its follower, whatever the other slot does.
    #[tokio::test(start_paused = true)]
    async fn a_slot_that_closes_ends_its_follower() {
        let closed = async || Ok::<Option<(SystemTime, Vec<f64>, Vec<f64>)>, String>(None);
        tokio::time::timeout(
            SETTLE,
            follow_joint_states(std::future::pending(), closed, slot(Vec::new()), latest()),
        )
        .await
        .expect("a slot that closes ends the follower");
    }

    // The governor controls keep the newest controls received.
    #[tokio::test(start_paused = true)]
    async fn the_governor_controls_keep_the_newest_received() {
        let controls = |enabled, d_stop| GovernorConfig {
            enabled,
            d_stop,
            d_safe: 0.1,
            max_stream_ee_velocity_m_s: 0.5,
            max_gripper_rate_frac_s: 2.0,
        };
        let config = watch::Sender::new(controls(true, 0.02));
        settle(follow_governor_controls(
            std::future::pending(),
            slot(vec![controls(false, 0.03), controls(false, 0.04)]),
            config.clone(),
        ))
        .await;
        let kept = *config.borrow();
        assert!(!kept.enabled);
        assert_eq!(kept.d_stop, 0.04);
    }

    // A setpoint that waits for the tree holds back only its own arm: the
    // other arm's setpoint, which comes after it, is placed while it waits.
    // Tokio's clock is paused and moves only while every task waits, so the
    // left arm's wait and the bound on the right arm's placement end on it
    // alone, the bound first.
    #[tokio::test(start_paused = true)]
    async fn a_setpoint_that_waits_for_the_tree_holds_back_only_its_own_arm() {
        type Received = Result<Option<PoseSetpoint>, String>;
        let identity = [0.0, 0.0, 0.0, 1.0];
        let placer = Arc::new(placer_waiting(Duration::from_secs(3600)));
        let latest = latest();
        let mut right_latest = latest[RIGHT].subscribe();
        let left_taken = tokio::sync::Notify::new();
        let mut left_sent = false;
        let next_left = async || -> Received {
            if left_sent {
                return std::future::pending().await;
            }
            left_sent = true;
            left_taken.notify_one();
            Ok(Some(pose_setpoint("nowhere", None, [0.0; 3], identity)))
        };
        let mut right_sent = false;
        let next_right = async || -> Received {
            if right_sent {
                return std::future::pending().await;
            }
            left_taken.notified().await;
            right_sent = true;
            Ok(Some(pose_setpoint(
                "base_link",
                None,
                [0.4, -0.1, 0.3],
                identity,
            )))
        };
        let following = follow_pose_commands(
            std::future::pending,
            next_left,
            next_right,
            placer,
            latest.clone(),
            activity(),
        );
        tokio::select! {
            () = following => panic!("the setpoints stopped being followed"),
            changed = tokio::time::timeout(Duration::from_secs(10), right_latest.changed()) => {
                changed
                    .expect("the right arm's setpoint is placed while the left arm's waits")
                    .expect("the right arm's latest is open");
            }
        }
        assert!(matches!(*right_latest.borrow(), Some(Upstream::Pose(_))));
        assert_eq!(*latest[LEFT].borrow(), None);
    }
}
