//! Arm leader commands and the writer mode selected at startup.

use std::fmt;
use std::str::FromStr;

use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;

/// One arm's latest upstream command. Both variants are parsed and finite at
/// the wire boundary, so the planner never re-validates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Upstream {
    /// Joint positions to chase directly, in the arm's fixed joint order.
    Joints(JointVec),
    /// An end-effector pose in the robot frame to step toward.
    Pose(Isometry3<f64>),
}

/// The launcher's `upstream_mode` selects which leader slots the backbone follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpstreamMode {
    /// The leader sends joint positions over `joint_link`.
    Joints,
    /// The leader sends a pose over `pose_link` and the backbone solves it.
    Pose,
}

impl UpstreamMode {
    /// The mode that follows the arm slots this one leaves alone.
    fn other(self) -> Self {
        match self {
            Self::Joints => Self::Pose,
            Self::Pose => Self::Joints,
        }
    }

    /// The contract a leader of an arm writes in this mode.
    fn contract(self) -> &'static str {
        match self {
            Self::Joints => "joint_link:v1",
            Self::Pose => "pose_link:v1",
        }
    }

    /// Explain a refused writer and name the slot this arm follows in this mode.
    pub fn refusal(self, followed_slot: &str) -> String {
        format!(
            "this backbone runs with upstream_mode \"{self}\", so it follows no {unfollowed} writer: \
             link a node that writes {followed} to {followed_slot}, or start the backbone with \
             upstream_mode \"{other}\"",
            unfollowed = self.other().contract(),
            followed = self.contract(),
            other = self.other(),
        )
    }
}

/// Register writer refusals on both arms' inactive slots during setup.
/// The node supplies its generated `peppygen::write_access` bindings.
/// Returns `peppygen::Result<()>` and stops at the first registration error.
#[macro_export]
macro_rules! admit_arm_writers {
    ($mode:expr, $runner:expr $(,)?) => {{
        use peppygen::write_access::{
            leader_left_arm, leader_left_arm_pose, leader_right_arm, leader_right_arm_pose,
        };

        let mode: $crate::upstream::UpstreamMode = $mode;
        let runner: &peppygen::NodeRunner = &$runner;
        let refuse = |followed_slot| {
            let refusal = mode.refusal(followed_slot);
            move |_: &_, _| ::std::result::Result::Err(refusal.clone())
        };
        match mode {
            $crate::upstream::UpstreamMode::Joints => {
                leader_left_arm_pose::admit_writers(runner, refuse("leader_left_arm")).and_then(
                    |()| leader_right_arm_pose::admit_writers(runner, refuse("leader_right_arm")),
                )
            }
            $crate::upstream::UpstreamMode::Pose => {
                leader_left_arm::admit_writers(runner, refuse("leader_left_arm_pose")).and_then(
                    |()| leader_right_arm::admit_writers(runner, refuse("leader_right_arm_pose")),
                )
            }
        }
    }};
}

/// A launcher value outside the supported arm modes.
#[derive(Debug, thiserror::Error)]
#[error("unknown upstream_mode {0:?}: expected \"joints\" or \"pose\"")]
pub struct UnknownUpstreamMode(String);

impl FromStr for UpstreamMode {
    type Err = UnknownUpstreamMode;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "joints" => Ok(Self::Joints),
            "pose" => Ok(Self::Pose),
            other => Err(UnknownUpstreamMode(other.to_string())),
        }
    }
}

impl fmt::Display for UpstreamMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Joints => "joints",
            Self::Pose => "pose",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_modes_round_trip_through_their_labels() {
        for mode in [UpstreamMode::Joints, UpstreamMode::Pose] {
            assert_eq!(mode.to_string().parse::<UpstreamMode>().unwrap(), mode);
        }
    }

    #[test]
    fn a_refusal_names_the_mode_and_what_to_link() {
        assert_eq!(
            UpstreamMode::Joints.refusal("leader_left_arm"),
            "this backbone runs with upstream_mode \"joints\", so it follows no pose_link:v1 \
             writer: link a node that writes joint_link:v1 to leader_left_arm, or start the \
             backbone with upstream_mode \"pose\""
        );
        assert_eq!(
            UpstreamMode::Pose.refusal("leader_right_arm_pose"),
            "this backbone runs with upstream_mode \"pose\", so it follows no joint_link:v1 \
             writer: link a node that writes pose_link:v1 to leader_right_arm_pose, or start the \
             backbone with upstream_mode \"joints\""
        );
    }

    #[test]
    fn an_unknown_mode_is_refused_and_names_what_it_expected() {
        let err = "cartesian".parse::<UpstreamMode>().unwrap_err();
        assert_eq!(err.0, "cartesian");
        let shown = err.to_string();
        assert!(
            shown.contains("joints") && shown.contains("pose"),
            "{shown}"
        );
        assert!("Joints".parse::<UpstreamMode>().is_err());
        assert!("".parse::<UpstreamMode>().is_err());
    }
}
