//! Why the backbone refuses or fails a move, or gives an error reply on a
//! plan check or a check of points: a failure kind that peppy or the
//! limb_motion, postures and workspace contracts declare, and a message for a
//! person. Each generated member has a `FailureKind` of its own with these
//! names, and the moves pass one failure between them (a posture share ends
//! its posture goal, and a share of a joint path its execute_joint_path goal),
//! so the backbone keeps its own kind, and each member takes the kind of the
//! same name by its own parse (control_core's
//! [`Failure::for_member`](control_core::robot_tree::Failure::for_member), by
//! the kind's [`FailureName`]). A command the robot's tree cannot place fails
//! with the kind of the placement
//! (control_core's [`Unplaced`](control_core::robot_tree::Unplaced)), which
//! only the members that place a frame take:
//! `move_arm` and `check_arm_move` through [`TargetFailure`], and
//! `check_positions`. A move along a path the backbone plans or judges fails
//! with `unreachable` where no path reaches its target, which only the
//! members that run such a path take: `move_arm` and `execute_joint_path`
//! through [`PathFailure`].

use control_core::robot_tree::{self, FailureName};

/// A failure kind of the moves and of `check_arm_move`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FailureKind {
    /// A limb name or a value the backbone does not take.
    Rejected,
    /// A valid goal the state of the limb does not allow now: the limb
    /// executes another move, or an arm of a joint path stands past the start
    /// tolerance from the path's expected start, when the coordinator takes
    /// the goal or at the path's run start, or at its run start from where it
    /// stood when the goal was taken, or still moves after the path's last
    /// judgment.
    PreconditionFailed,
    /// The follower of a limb delivers no fresh state: before its first
    /// state, or after it stopped reporting; or the coordination loop's
    /// clock went back.
    ResourceUnavailable,
    /// The move cannot go on, and no other kind says why.
    AttemptFailed,
    /// An arm move did not settle by its timeout.
    Timeout,
    /// A leader streams a limb of the goal.
    LeaderStreaming,
}

impl FailureName for FailureKind {
    fn name(&self) -> &'static str {
        match self {
            Self::Rejected => "rejected",
            Self::PreconditionFailed => "precondition_failed",
            Self::ResourceUnavailable => "resource_unavailable",
            Self::AttemptFailed => "attempt_failed",
            Self::Timeout => "timeout",
            Self::LeaderStreaming => "leader_streaming",
        }
    }
}

/// Why a move is refused or failed.
pub type Failure = robot_tree::Failure<FailureKind>;

/// Why the backbone refuses a `move_arm` goal or gives an error reply on a
/// `check_arm_move` request, the moves that place a target: a failure of the
/// moves, or a target the robot's tree cannot place.
pub type TargetFailure = robot_tree::TargetFailure<FailureKind>;

/// The refusal of a goal, or a plan check, that reaches an arm executing a
/// move: the one message for both, whichever gate answers it.
pub(crate) const ARM_BUSY: &str = "arm is already executing a motion";

/// The refusal of a gripper goal that reaches a gripper executing a move.
pub(crate) const GRIPPER_BUSY: &str = "gripper is already executing a move";

/// The name of the failure kind `unreachable` of a move along a path the
/// backbone plans or judges: no path it planned or judged reaches the target.
const UNREACHABLE: &str = "unreachable";

/// Why the backbone fails a move along a path it plans or judges, the moves
/// of `move_arm` and `execute_joint_path`: a failure of the moves, or
/// `unreachable`, with the message that says why no path it planned or
/// judged reaches the target.
#[derive(Clone, Debug, PartialEq)]
pub enum PathFailure {
    Failed(Failure),
    Unreachable(String),
}

impl From<Failure> for PathFailure {
    fn from(failure: Failure) -> Self {
        Self::Failed(failure)
    }
}

impl PathFailure {
    /// The kind `Member`, the generated kind of a member that runs a path the
    /// backbone plans or judges, gives this failure, and its message: the
    /// member's kind of the name of a failure's own kind
    /// ([`Failure::for_member`](control_core::robot_tree::Failure::for_member)),
    /// or `unreachable`, through `parse`, the member's parse of a kind's name.
    pub fn for_member<Member>(
        self,
        parse: impl FnOnce(&str) -> Option<Member>,
    ) -> (Member, String) {
        match self {
            Self::Failed(failure) => failure.for_member(parse),
            Self::Unreachable(message) => {
                let kind = parse(UNREACHABLE)
                    .expect("a member that runs a path lists the failure kind unreachable");
                (kind, message)
            }
        }
    }
}

/// The failure of a goal that reaches a limb whose follower stream has gone
/// stale, and of a move whose follower goes stale while it runs.
pub(crate) fn stale_failure() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "the follower stopped reporting",
    )
}

/// The failure of each move the coordination loop runs when its clock reads
/// earlier than at its last tick, as a node's clock does when it steps back.
pub(crate) fn clock_went_back_failure() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "the arms' clock went back",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::robot::arm_name;
    use arm_fixtures::LEFT;

    #[test]
    fn a_labeled_failure_keeps_its_kind_and_names_the_label_first() {
        let failure = Failure::new(FailureKind::Timeout, "still 0.2 rad from the target");
        assert_eq!(
            failure.labelled(arm_name(LEFT)),
            Failure::new(
                FailureKind::Timeout,
                format!("{}: still 0.2 rad from the target", arm_name(LEFT))
            )
        );
    }
}
