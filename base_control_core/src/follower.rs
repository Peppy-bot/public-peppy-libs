//! Whether the base follows its leader of drive_link, by drive_link's rules,
//! on the node's clock: the arrival of each setpoint counts, never its stamp.
//!
//! The leader streams from each setpoint that arrives until more than
//! [`drive_link::WINDOW_NS`] pass with no setpoint. The base follows the leader's
//! setpoints while no hold keeps the base from it; a setpoint that arrives
//! during a hold is dropped, and counts for every rule here. The holds, in
//! the order drive_states names the first that holds:
//!
//! - base silence: the wheels' silence holds the base; when the leader
//!   streamed as the silence started, the hold lasts on after it ends until
//!   more than [`drive_link::WINDOW_NS`] pass with no setpoint. The node
//!   senses no state of the base's drives, so its mode is standing or moving
//!   while the wheels report, and drive_link's base_mode never holds.
//! - robot stop: from robot_stop's stop until more than [`drive_link::WINDOW_NS`]
//!   pass, from the stop on, with no setpoint.
//! - follower goal: a goal of base_motion holds the base while it runs; the
//!   caller says whether one does.

use control_core::drive_link::{self, FollowState};

/// The leader's stream and the holds that wait on it.
#[derive(Clone, Debug)]
pub(crate) struct Follower {
    /// When the leader's newest setpoint arrived (ns on the node's clock).
    last_ns: Option<i64>,
    /// Whether the wheels are silent: before their first measurement and
    /// while their newest is too old.
    silent: bool,
    /// Whether the silence's hold lasts on until the leader's stream ends:
    /// the leader streamed as the silence started.
    silence_lingers: bool,
    /// When the robot stop that holds the base came (ns), while it holds.
    stop_ns: Option<i64>,
}

impl Default for Follower {
    /// Before the wheels' first measurement: silent, with no leader heard.
    fn default() -> Self {
        Self {
            last_ns: None,
            silent: true,
            silence_lingers: false,
            stop_ns: None,
        }
    }
}

impl Follower {
    /// Whether the leader streams at `now_ns`.
    fn streams_at(&self, now_ns: i64) -> bool {
        drive_link::LEADER_STREAM.streams(self.last_ns, now_ns)
    }

    /// Ends each hold whose pause has passed by `now_ns`, for good: a later
    /// setpoint starts no hold again.
    fn release(&mut self, now_ns: i64) {
        if let Some(stop_ns) = self.stop_ns {
            let quiet_from = self.last_ns.map_or(stop_ns, |last_ns| last_ns.max(stop_ns));
            if !drive_link::LEADER_STREAM.streams(Some(quiet_from), now_ns) {
                self.stop_ns = None;
            }
        }
        if self.silence_lingers && !self.silent && !self.streams_at(now_ns) {
            self.silence_lingers = false;
        }
    }

    /// What drive_states tells the leader at `now_ns`, `goal_holds` saying
    /// whether a goal of the node holds the base.
    pub fn state(&mut self, now_ns: i64, goal_holds: bool) -> FollowState {
        self.release(now_ns);
        if self.silent || self.silence_lingers {
            return FollowState::BaseSilence;
        }
        if self.stop_ns.is_some() {
            return FollowState::RobotStop;
        }
        if goal_holds {
            return FollowState::FollowerGoal;
        }
        FollowState::Following
    }

    /// A setpoint of the leader arrived at `now_ns`: whether the base
    /// follows it, by [`Follower::state`].
    pub fn setpoint(&mut self, now_ns: i64, goal_holds: bool) -> bool {
        self.release(now_ns);
        self.last_ns = Some(now_ns);
        self.state(now_ns, goal_holds) == FollowState::Following
    }

    /// The wheels fell silent at `now_ns`: the hold lasts on after the
    /// silence when the leader streams now.
    pub fn silence_starts(&mut self, now_ns: i64) {
        self.release(now_ns);
        if !self.silent {
            self.silence_lingers = self.streams_at(now_ns);
            self.silent = true;
        }
    }

    /// The wheels report again at `now_ns`.
    pub fn silence_ends(&mut self, now_ns: i64) {
        self.silent = false;
        self.release(now_ns);
    }

    /// The robot stop at `now_ns`: whether the leader streamed at it.
    pub fn stop(&mut self, now_ns: i64) -> bool {
        self.release(now_ns);
        self.stop_ns = Some(now_ns);
        self.streams_at(now_ns)
    }

    /// The node's clock went back to `now_ns`: the leader's newest setpoint
    /// and the robot stop, when they came after it, take `now_ns` as their
    /// time, so the stream and each hold last on from it.
    pub fn clock_went_back(&mut self, now_ns: i64) {
        self.last_ns = self.last_ns.map(|last_ns| last_ns.min(now_ns));
        self.stop_ns = self.stop_ns.map(|stop_ns| stop_ns.min(now_ns));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ms` milliseconds on the node's clock, in nanoseconds.
    fn ms(ms: i64) -> i64 {
        ms * 1_000_000
    }

    /// A follower whose wheels report from `ms(0)` on.
    fn reporting() -> Follower {
        let mut follower = Follower::default();
        follower.silence_ends(ms(0));
        follower
    }

    #[test]
    fn the_silence_holds_the_base_before_the_wheels_report() {
        let mut follower = Follower::default();
        assert!(
            !follower.setpoint(ms(0), false),
            "dropped before the wheels report"
        );
        assert_eq!(follower.state(ms(0), false), FollowState::BaseSilence);
        assert!(
            follower.streams_at(ms(0)),
            "a dropped setpoint still streams"
        );
    }

    #[test]
    fn the_stream_lasts_until_more_than_half_a_second_passes_with_no_setpoint() {
        let mut follower = reporting();
        assert!(follower.setpoint(ms(100), false));
        assert!(follower.streams_at(ms(600)), "0.5 s exactly still streams");
        assert!(!follower.streams_at(ms(601)));
    }

    #[test]
    fn a_robot_stop_holds_until_more_than_half_a_second_passes_from_it_with_no_setpoint() {
        let mut follower = reporting();
        follower.setpoint(ms(0), false);
        assert!(follower.stop(ms(100)), "the leader streamed at the stop");
        assert!(
            !follower.setpoint(ms(400), false),
            "dropped during the hold"
        );
        assert_eq!(follower.state(ms(900), false), FollowState::RobotStop);
        assert_eq!(
            follower.state(ms(901), false),
            FollowState::Following,
            "0.5 s passed after the last setpoint, from the stop on"
        );
        assert!(follower.setpoint(ms(950), false), "the hold ended for good");
    }

    #[test]
    fn a_robot_stop_with_no_stream_holds_for_half_a_second_from_the_stop() {
        let mut follower = reporting();
        assert!(!follower.stop(ms(100)), "the leader did not stream");
        assert!(
            !follower.setpoint(ms(600), false),
            "within 0.5 s of the stop"
        );
        assert!(
            !follower.setpoint(ms(1_000), false),
            "the setpoint renewed the hold"
        );
        assert!(follower.setpoint(ms(1_501), false));
    }

    #[test]
    fn a_silence_that_starts_while_the_leader_streams_holds_on_until_the_stream_ends() {
        let mut follower = reporting();
        follower.setpoint(ms(0), false);
        follower.silence_starts(ms(200));
        assert!(!follower.setpoint(ms(400), false));
        follower.silence_ends(ms(500));
        assert!(
            !follower.setpoint(ms(800), false),
            "the stream that was live at the silence goes on"
        );
        assert_eq!(follower.state(ms(1_300), false), FollowState::BaseSilence);
        assert_eq!(follower.state(ms(1_301), false), FollowState::Following);
    }

    #[test]
    fn a_silence_that_starts_with_no_stream_holds_the_base_only_while_it_lasts() {
        let mut follower = reporting();
        follower.silence_starts(ms(200));
        assert!(!follower.setpoint(ms(300), false));
        follower.silence_ends(ms(400));
        assert!(follower.setpoint(ms(450), false));
    }

    #[test]
    fn the_holds_are_told_in_order_base_silence_robot_stop_follower_goal() {
        let mut follower = reporting();
        assert_eq!(follower.state(ms(0), true), FollowState::FollowerGoal);
        assert!(!follower.setpoint(ms(0), true), "a goal holds the base");
        follower.stop(ms(10));
        assert_eq!(follower.state(ms(20), true), FollowState::RobotStop);
        follower.silence_starts(ms(30));
        assert_eq!(follower.state(ms(40), true), FollowState::BaseSilence);
        assert_eq!(FollowState::FollowerGoal.as_str(), "follower_goal");
        assert_eq!(FollowState::BaseSilence.as_str(), "base_silence");
    }

    // After the clock went back, the stream and the robot stop's hold last on
    // from the new time, as if the setpoint and the stop came then.
    #[test]
    fn a_clock_that_went_back_keeps_the_stream_and_the_robot_stop_from_its_time() {
        let mut follower = reporting();
        follower.setpoint(ms(1_000), false);
        follower.stop(ms(1_000));
        follower.clock_went_back(ms(100));
        assert!(
            follower.streams_at(ms(600)),
            "the stream lasts 0.5 s from 100 ms"
        );
        assert!(!follower.streams_at(ms(601)));
        assert_eq!(follower.state(ms(600), false), FollowState::RobotStop);
        assert!(
            follower.setpoint(ms(1_101), false),
            "the stop held until 600 ms"
        );
    }
}
