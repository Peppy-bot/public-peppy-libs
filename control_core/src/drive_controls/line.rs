//! Whether the driven base follows the controls, or why not: the line a page shows under its
//! controls.

use super::BaseReport;
use crate::drive_link::FollowState;

/// Whether the driven base follows the controls, or why not: the first that holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseLine {
    /// The newest drive_states of the base was dropped: its follow_state is none of
    /// drive_link's, or one of its velocity ranges is not finite or does not hold 0.
    Unreadable,
    /// No drive_states of the base that the leader reads has arrived for more than 0.5 s, or
    /// none has yet.
    NotReporting,
    /// The newest drive_states reports that the base's mode holds it.
    BaseMode,
    /// The newest drive_states reports that a silence of the base's motion sensing holds it.
    BaseSilence,
    /// The newest drive_states reports that a robot stop holds it.
    RobotStop,
    /// The newest drive_states reports that a goal of the base node holds it.
    FollowerGoal,
    /// The base follows the controls.
    Following,
}

impl BaseLine {
    /// The line at `now_ns` of a base whose newest drive_states read is `report`, none before
    /// the first, `refused` while the newest drive_states the base sent was dropped.
    pub fn of(report: Option<&BaseReport>, refused: bool, now_ns: i64) -> Self {
        if refused {
            return Self::Unreadable;
        }
        report
            .filter(|report| report.reports_at(now_ns))
            .map_or(Self::NotReporting, |report| {
                Self::of_follow(report.follow())
            })
    }

    /// The line of a base whose newest drive_states reports `follow`.
    pub fn of_follow(follow: FollowState) -> Self {
        match follow {
            FollowState::Following => Self::Following,
            FollowState::BaseMode => Self::BaseMode,
            FollowState::BaseSilence => Self::BaseSilence,
            FollowState::RobotStop => Self::RobotStop,
            FollowState::FollowerGoal => Self::FollowerGoal,
        }
    }

    /// The name a page reads the line by.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unreadable => "unreadable",
            Self::NotReporting => "not_reporting",
            Self::BaseMode => "base_mode",
            Self::BaseSilence => "base_silence",
            Self::RobotStop => "robot_stop",
            Self::FollowerGoal => "follower_goal",
            Self::Following => "following",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive_controls::limits::tests::ranges;

    const MS: i64 = 1_000_000;

    fn report(follow_state: &str) -> BaseReport {
        let ranges = ranges([-0.2, 0.5], [0.0, 0.0], [-0.8, 1.0]);
        BaseReport::parse(follow_state, &ranges, 0).unwrap()
    }

    #[test]
    fn the_line_is_the_refusal_then_the_silence_then_the_follow_state() {
        let following = report("following");
        assert_eq!(BaseLine::of(None, false, 0), BaseLine::NotReporting);
        assert_eq!(
            BaseLine::of(Some(&following), false, 500 * MS),
            BaseLine::Following
        );
        assert_eq!(
            BaseLine::of(Some(&following), false, 500 * MS + 1),
            BaseLine::NotReporting
        );
        assert_eq!(
            BaseLine::of(Some(&following), true, 0),
            BaseLine::Unreadable
        );
        assert_eq!(BaseLine::of(None, true, 0), BaseLine::Unreadable);
        assert_eq!(
            BaseLine::of(Some(&report("base_silence")), false, 0),
            BaseLine::BaseSilence
        );
    }

    #[test]
    fn each_follow_state_has_the_line_of_its_name() {
        for follow in [
            "following",
            "base_mode",
            "base_silence",
            "robot_stop",
            "follower_goal",
        ] {
            let line = BaseLine::of_follow(FollowState::parse(follow).unwrap());
            assert_eq!(line.as_str(), follow);
        }
        assert_eq!(BaseLine::Unreadable.as_str(), "unreadable");
        assert_eq!(BaseLine::NotReporting.as_str(), "not_reporting");
    }
}
