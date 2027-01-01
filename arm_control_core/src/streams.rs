//! The measured state and commands exchanged with the coordination loop.

pub mod input;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::clock::Clock;
use crate::robot::ARMS;
use control_core::positive_finite::PositiveFinite;
use control_core::stream_window::StreamWindow;
use robot_description::PerArm;
use srs_model::JointVec;

/// The latest commanded opening for one gripper, fed by the leader slot's
/// `gripper_setpoints`: the raw wire opening fraction, clamped into
/// `[0, 1]` by the coordinator as it applies it, plus the commanded effort
/// cap (`None` when the wire carried no preference).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperCommand {
    pub opening: f64,
    pub max_effort: Option<PositiveFinite>,
}

/// The latest measured joint state for one arm, fed by its follower's
/// `joint_states`. The backbone anchors trajectories and
/// governor queries on position; the velocities ride along for the upstream
/// state relay only. `timestamp` is the time of the measurement, as its
/// follower stamps it on the clock of transforms: the time of each pose the
/// backbone reports from these joints. `received` is the earlier of capture
/// and receipt on the monotonic clock, which starts its freshness window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmState {
    pub positions: JointVec,
    pub velocities: JointVec,
    pub timestamp: SystemTime,
    pub received: Instant,
}

/// The latest measured state of one gripper: the opening clamped at ingestion
/// into `[0, 1]` (0 = closed, 1 = fully open), so downstream consumers never
/// see an out-of-range placement, plus the measured effort and the follower's
/// effort ceiling, which ride along for the upstream state relay only.
/// `timestamp` and `received` are those of [`ArmState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperState {
    pub fraction: f64,
    pub effort: f64,
    pub max_effort: f64,
    pub timestamp: SystemTime,
    pub received: Instant,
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

/// A leader command younger than this means a leader is streaming the limb:
/// the limb is the leader's, and a goal on it is refused until the stream
/// stops; a limb whose leader has stopped streaming holds its setpoint, its
/// last command dropped. The window is the SO-101 backbone's leader deadman and the
/// headset's release burst, both a quarter second: a refusal lasts as long as
/// a follower would still follow the stream, and the burst after a grip is
/// released reads as one unbroken stream. It covers the gaps of a stream at
/// 4 Hz or faster.
pub const LEADER_STREAMING_WINDOW: Duration = Duration::from_millis(250);

/// A leader's stream of one limb, on the monotonic clock: live within
/// [`LEADER_STREAMING_WINDOW`] of its newest command.
const LEADER_STREAM: StreamWindow<Duration> = StreamWindow::new(LEADER_STREAMING_WINDOW);

/// When a leader last streamed a well-formed command for one limb, and the turn
/// the command came in. Written by the limb's listener, read by the goal
/// handlers, which refuse a goal on a limb a leader is streaming, and by the
/// coordinator, which follows a command only while its leader is streaming.
#[derive(Clone, Default)]
pub struct LeaderActivity {
    last: Arc<Mutex<Option<Command>>>,
}

/// The leaders of one kind of limb by arm: each arm's activity, noted as its
/// leader's commands arrive and judged as goals come, on the monotonic
/// reading of `clock`, the instance's clock.
#[derive(Clone)]
pub struct Leaders {
    pub activity: PerArm<LeaderActivity, ARMS>,
    pub clock: Clock,
}

struct Command {
    at: Instant,
    active: Box<dyn Fn() -> bool + Send + Sync>,
}

impl LeaderActivity {
    /// A leader command arrived at `now`, while its writer holds the turn.
    pub fn note(&self, now: Instant, active: impl Fn() -> bool + Send + Sync + 'static) {
        *self.last.lock().expect("stamp lock poisoned") = Some(Command {
            at: now,
            active: Box::new(active),
        });
    }

    /// Forget the last command: no leader streams the limb until the next one.
    pub fn forget(&self) {
        *self.last.lock().expect("stamp lock poisoned") = None;
    }

    /// Whether a leader command arrived within [`LEADER_STREAMING_WINDOW`]
    /// of `now`, in a turn that has not ended: the end of a turn ends its
    /// stream at once. A command noted after `now`, as one that arrived after
    /// the step being judged, counts as one at `now`.
    pub fn streaming(&self, now: Instant) -> bool {
        let last = self.last.lock().expect("stamp lock poisoned");
        let running = last.as_ref().filter(|command| (command.active)());
        LEADER_STREAM.streams(running.map(|command| command.at.min(now)), now)
    }
}
