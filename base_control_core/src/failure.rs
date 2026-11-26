//! Why the base refuses or fails a goal: a failure kind that peppy or the
//! base_motion contract declares, and a message for a person. drive_base and
//! move_base each have a generated `FailureKind` with these names, and the
//! admission and the control loop pass one failure for both, so the base
//! keeps its own kind, named as the contracts name it ([`FailureName`]), and
//! each member gets its kind of the same name
//! ([`Failure::for_member`](robot_tree::Failure::for_member)). A goal the
//! robot's tree cannot place is refused with the kind of the placement
//! (control_core's [`Unplaced`](control_core::robot_tree::Unplaced)), through
//! [`TargetFailure`].

use control_core::robot_tree::{self, FailureName};

/// A failure kind of the base's goals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    /// A value the base does not take.
    Rejected,
    /// A valid goal the base cannot take now: another goal runs or holds
    /// the base, or the base still comes to rest from one; or a hold of a
    /// base that moves.
    PreconditionFailed,
    /// The wheels deliver no fresh state: before their first state and while
    /// they are silent; the base's odometry started over; or the base's
    /// clock went back.
    ResourceUnavailable,
    /// A goal did not settle by its settle timeout.
    Timeout,
    /// A leader streams setpoints to the base.
    LeaderStreaming,
}

impl FailureName for FailureKind {
    /// The kind's name, as peppy or base_motion gives it.
    fn name(&self) -> &'static str {
        match self {
            Self::Rejected => "rejected",
            Self::PreconditionFailed => "precondition_failed",
            Self::ResourceUnavailable => "resource_unavailable",
            Self::Timeout => "timeout",
            Self::LeaderStreaming => "leader_streaming",
        }
    }
}

/// Why a goal is refused or failed.
pub type Failure = robot_tree::Failure<FailureKind>;

/// Why the base refuses a goal: a failure of the goals, or a goal the robot's
/// tree cannot place.
pub type TargetFailure = robot_tree::TargetFailure<FailureKind>;
