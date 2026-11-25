//! What the streams the coordination loop reads deliver, as a node's listeners
//! parse them off the wire: each arm's measured joint state and each
//! gripper's measured state (the joint_link and gripper_link back-channels), a
//! leader's gripper command (the upstream pairings' command direction), the
//! runtime governor controls, and when a leader last streamed a limb.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use control_core::stream_window::StreamWindow;
use srs_model::JointVec;

/// The latest commanded opening for one gripper, fed by the upstream
/// pairing's `gripper_setpoints`: the raw wire opening fraction, clamped into
/// `[0, 1]` by the coordinator as it applies it, plus the commanded effort
/// cap (`None` when the wire carried no preference).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperCommand {
    pub opening: f64,
    pub max_effort: Option<f64>,
}

/// The latest measured joint state for one arm, fed by the joint_link
/// pairing's `joint_states` back-channel. The backbone anchors trajectories and
/// governor queries on position; the velocities ride along for the upstream
/// state relay only. `timestamp` is the time of the measurement, as its
/// follower stamps it on the clock of transforms: the time of each pose the
/// backbone reports from these joints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmState {
    pub positions: JointVec,
    pub velocities: JointVec,
    pub timestamp: SystemTime,
}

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
pub const LEADER_STREAMING_WINDOW: Duration = Duration::from_millis(250);

/// A leader's stream of one limb, on the monotonic clock: live within
/// [`LEADER_STREAMING_WINDOW`] of its newest command.
const LEADER_STREAM: StreamWindow<Duration> = StreamWindow::new(LEADER_STREAMING_WINDOW);

/// When a leader last streamed a well-formed command for one limb. Written by
/// the limb's listener, read by the goal handlers, which refuse a goal on a
/// limb a leader is streaming, and by the coordinator, which follows a command
/// only while its leader is streaming.
#[derive(Clone, Default)]
pub struct LeaderActivity {
    last: Arc<Mutex<Option<Instant>>>,
}

impl LeaderActivity {
    /// A leader that streams however long a test takes: its last command is
    /// stamped an hour ahead, so no test host is slow enough to end the
    /// stream.
    #[cfg(test)]
    pub fn streaming_always() -> Self {
        let ahead = Instant::now() + Duration::from_secs(3600);
        Self {
            last: Arc::new(Mutex::new(Some(ahead))),
        }
    }

    /// A leader command arrived now.
    pub fn note(&self) {
        *self.last.lock().expect("stamp lock poisoned") = Some(Instant::now());
    }

    /// Whether a leader command arrived within [`LEADER_STREAMING_WINDOW`].
    pub fn streaming(&self) -> bool {
        let last = *self.last.lock().expect("stamp lock poisoned");
        LEADER_STREAM.streams(last, Instant::now())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_leader_streams_a_limb_for_the_window_after_its_last_command() {
        let activity = LeaderActivity::default();
        assert!(!activity.streaming());
        activity.note();
        assert!(activity.streaming());
        std::thread::sleep(LEADER_STREAMING_WINDOW + Duration::from_millis(20));
        assert!(!activity.streaming());
    }
}
