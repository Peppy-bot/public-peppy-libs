//! The reasons an arm or gripper move is refused or fails. A target lookup
//! can also fail with a placement error. Paths and Cartesian moves can fail
//! with an unreachable target.

use control_core::halt::HoldRefusalKind;
use control_core::robot_tree;

/// A failure kind of the moves and of `check_arm_move`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// The follower of a limb delivers no fresh state, before its first
    /// state or after it stopped reporting; the backbone's clock went back
    /// while the move ran; or the backbone has no fleet listing, and
    /// robot_stop's fleet hold holds the robot.
    ResourceUnavailable,
    /// The move cannot go on, and no other kind says why.
    AttemptFailed,
    /// An arm move did not settle by its timeout.
    Timeout,
    /// A leader streams a limb of the goal.
    LeaderStreaming,
    /// The stack is halted: robot_stop's fleet hold holds the robot.
    Halted,
}

/// Why a move is refused or failed.
pub type Failure = robot_tree::Failure<FailureKind>;

impl From<HoldRefusalKind> for FailureKind {
    /// The kind of a refusal while robot_stop's fleet hold holds the robot.
    fn from(kind: HoldRefusalKind) -> Self {
        match kind {
            HoldRefusalKind::Halted => Self::Halted,
            HoldRefusalKind::ResourceUnavailable => Self::ResourceUnavailable,
        }
    }
}

/// Why the backbone refuses a `move_arm` goal or gives an error reply on a
/// `check_arm_move` request, the moves that place a target: a failure of the
/// moves, or a target the robot's tree cannot place.
pub type TargetFailure = robot_tree::TargetFailure<FailureKind>;

/// The refusal of a goal, or a plan check, that reaches an arm executing a
/// move: the one message for both, whichever gate answers it.
pub(crate) const ARM_BUSY: &str = "arm is already executing a motion";

/// The refusal of a gripper goal that reaches a gripper executing a move.
pub(crate) const GRIPPER_BUSY: &str = "gripper is already executing a move";

/// The failure kind `unreachable` of a move along a path the backbone plans
/// or judges: no path it planned or judged reaches the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnreachableKind;

/// Why the backbone fails a move along a path it plans or judges, the moves
/// of `move_arm` and `execute_joint_path`: a failure of the moves, or
/// `unreachable`, with the message that says why no path it planned or
/// judged reaches the target.
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// backbone plans or judges, gives this failure, and its message.
    pub fn for_member<Member: From<FailureKind> + From<UnreachableKind>>(self) -> (Member, String) {
        match self {
            Self::Failed(failure) => (failure.kind.into(), failure.message),
            Self::Unreachable(message) => (UnreachableKind.into(), message),
        }
    }
}

/// The failure of a goal that reaches a limb whose follower stream has gone
/// stale, and of a move whose follower goes stale while it runs.
pub fn stale_failure() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "the follower stopped reporting",
    )
}

/// The failure of a move in flight when the backbone's clock goes back, as
/// the simulation clock does when its simulator starts over.
pub(crate) fn clock_went_back_failure() -> Failure {
    Failure::new(
        FailureKind::ResourceUnavailable,
        "the backbone's clock went back, as when its simulation starts over; send the goal \
         again",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::robot::LIMBS;
    use crate::test_support::LEFT;

    #[test]
    fn a_labelled_failure_keeps_its_kind_and_names_the_label_first() {
        let failure = Failure::new(FailureKind::Timeout, "still 0.2 rad from the target");
        assert_eq!(
            failure.labelled(LIMBS.arm_name(LEFT)),
            Failure::new(
                FailureKind::Timeout,
                format!("{}: still 0.2 rad from the target", LIMBS.arm_name(LEFT))
            )
        );
    }
}
