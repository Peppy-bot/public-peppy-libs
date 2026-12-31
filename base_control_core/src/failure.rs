//! The base_motion actions share the failures used for admission and
//! execution. The node maps each failure to the action's generated type.
//! [`TargetFailure`] also preserves the reason a tree lookup failed.

use control_core::halt::HoldRefusalKind;
use control_core::robot_tree;

/// A failure kind of the base's goals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    /// A value the base does not take.
    Rejected,
    /// A valid goal the base cannot take now: another goal runs, or the
    /// base still comes to rest from one.
    PreconditionFailed,
    /// The wheels deliver no fresh state: before their first state and while
    /// they are silent, which includes the time the base has no write access
    /// to them; the base's odometry started over; the base's clock went back;
    /// or the node has no fleet listing.
    ResourceUnavailable,
    /// The stack is halted.
    Halted,
    /// A goal did not settle by its settle timeout.
    Timeout,
    /// A writer streams setpoints to the base.
    LeaderStreaming,
}

/// Why a goal is refused or failed.
pub type Failure = robot_tree::Failure<FailureKind>;

/// Why the base refuses a goal: a failure of the goals, or a goal the robot's
/// tree cannot place.
pub type TargetFailure = robot_tree::TargetFailure<FailureKind>;

impl From<HoldRefusalKind> for FailureKind {
    /// The kind of a refusal while robot_stop's fleet hold holds the base.
    fn from(kind: HoldRefusalKind) -> Self {
        match kind {
            HoldRefusalKind::Halted => Self::Halted,
            HoldRefusalKind::ResourceUnavailable => Self::ResourceUnavailable,
        }
    }
}
