//! What a leader keeps of a base's newest drive_states: when it arrived on the leader's
//! timeline, whether the base follows and the velocity ranges of its limits; and from it,
//! whether the base follows now and the setpoint the controls stream to it.

use thiserror::Error;

use super::{BaseLimits, Deflection, NotARange, VelocityRanges};
use crate::drive_link::{FollowState, UnknownFollowState};
use crate::stream_window::StreamWindow;
use crate::twist::PlanarTwist;

/// How long a base may send no drive_states the leader reads before it does not report (ns):
/// base_state's silence of 0.5 s, the bound drive_link's window shares.
const REPORTS_WITHIN: StreamWindow<i64> = StreamWindow::new(500_000_000);

/// Why a leader drops a drive_states: its follow_state is none of drive_link's, or one of its
/// velocity ranges is not finite or does not hold 0.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum UnreadableStates {
    #[error(transparent)]
    FollowState(#[from] UnknownFollowState),
    #[error(transparent)]
    Limits(#[from] NotARange),
}

/// A base's newest drive_states as the leader keeps it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaseReport {
    arrived_ns: i64,
    follow: FollowState,
    limits: BaseLimits,
}

impl BaseReport {
    /// The drive_states that arrived at `arrived_ns`, saying `follow_state` and giving the
    /// velocity ranges `ranges`: refused when its follow_state is none of drive_link's, and
    /// else when a range is not finite or does not hold 0.
    pub fn parse(
        follow_state: &str,
        ranges: &VelocityRanges,
        arrived_ns: i64,
    ) -> Result<Self, UnreadableStates> {
        let follow = FollowState::parse(follow_state)?;
        let limits = BaseLimits::parse(ranges)?;
        Ok(Self {
            arrived_ns,
            follow,
            limits,
        })
    }

    /// What the drive_states says of the base following.
    pub fn follow(&self) -> FollowState {
        self.follow
    }

    /// The limits that lay out and scale the controls.
    pub fn limits(&self) -> &BaseLimits {
        &self.limits
    }

    /// Whether the drive_states arrived within 0.5 s of `now_ns`.
    pub fn reports_at(&self, now_ns: i64) -> bool {
        REPORTS_WITHIN.streams(Some(self.arrived_ns), now_ns)
    }

    /// Whether the base follows now at `now_ns`: the drive_states says `following` and
    /// arrived within 0.5 s.
    pub fn follows_at(&self, now_ns: i64) -> bool {
        self.follow == FollowState::Following && self.reports_at(now_ns)
    }

    /// The setpoint `controls` stream to the base at `now_ns`: what they command under its
    /// limits, while the base follows now and that command is not zero. A sideways command on
    /// a base that drives no sideways is zero.
    pub fn setpoint_at(&self, now_ns: i64, controls: Deflection) -> Option<PlanarTwist> {
        if !self.follows_at(now_ns) {
            return None;
        }
        let twist = self.limits.setpoint(controls);
        (twist != PlanarTwist::ZERO).then_some(twist)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive_controls::limits::tests::{differential, ranges};

    const MS: i64 = 1_000_000;

    fn differential_ranges() -> VelocityRanges {
        ranges([-0.2, 0.5], [0.0, 0.0], [-0.8, 1.0])
    }

    fn report(follow_state: &str, arrived_ns: i64) -> BaseReport {
        BaseReport::parse(follow_state, &differential_ranges(), arrived_ns).unwrap()
    }

    #[test]
    fn a_drive_states_keeps_its_follow_state_its_limits_and_its_arrival() {
        let kept = report("robot_stop", 7 * MS);
        assert_eq!(kept.follow(), FollowState::RobotStop);
        assert_eq!(*kept.limits(), differential());
    }

    #[test]
    fn a_drive_states_with_an_unknown_follow_state_or_a_range_off_zero_is_dropped() {
        assert_eq!(
            BaseReport::parse("resting", &differential_ranges(), 0)
                .unwrap_err()
                .to_string(),
            "follow_state 'resting' is none of drive_link's: following, base_mode, \
             base_silence, robot_stop, follower_goal"
        );
        let off_zero = ranges([0.1, 0.5], [0.0, 0.0], [-0.8, 1.0]);
        assert!(matches!(
            BaseReport::parse("following", &off_zero, 0),
            Err(UnreadableStates::Limits(NotARange {
                name: "linear_limits along x",
                ..
            }))
        ));
        // The follow_state is judged first.
        assert!(matches!(
            BaseReport::parse("resting", &off_zero, 0),
            Err(UnreadableStates::FollowState(_))
        ));
    }

    #[test]
    fn a_base_follows_while_its_newest_report_says_following_and_is_half_a_second_old_at_most() {
        let following = report("following", 100 * MS);
        assert!(following.follows_at(100 * MS));
        assert!(following.follows_at(600 * MS));
        assert!(!following.follows_at(600 * MS + 1));
        assert!(following.reports_at(600 * MS));
        assert!(!following.reports_at(600 * MS + 1));
        for held in ["base_mode", "base_silence", "robot_stop", "follower_goal"] {
            let report = report(held, 100 * MS);
            assert!(report.reports_at(100 * MS), "{held}");
            assert!(!report.follows_at(100 * MS), "{held}");
        }
    }

    #[test]
    fn the_controls_stream_their_setpoint_while_the_base_follows_and_it_is_not_zero() {
        let forward = Deflection::parse(1.0, 0.0, 0.0).unwrap();
        let sideways = Deflection::parse(0.0, 1.0, 0.0).unwrap();
        let following = report("following", 0);
        assert_eq!(
            following.setpoint_at(0, forward).map(PlanarTwist::axes),
            Some([0.5, 0.0, 0.0])
        );
        assert_eq!(following.setpoint_at(0, Deflection::REST), None);
        assert_eq!(
            following.setpoint_at(0, sideways),
            None,
            "sideways on a base without"
        );
        assert_eq!(following.setpoint_at(501 * MS, forward), None, "silent");
        assert_eq!(report("follower_goal", 0).setpoint_at(0, forward), None);
    }
}
