"""The one failure convention of every gateway operation.

An operation either returns its value or fails with a `RobotError` that keeps
the robot's own outcome: what the stack or the robot said, not a transport
status. The same fields travel over the worker pipe as the `error` of a reply.
"""

from __future__ import annotations

# The robot or the stack would not start the operation: a robot leased by
# another client, a halted stack, a value the robot rejects.
REFUSED = "refused"
# The operation started and did not succeed: unreachable, timeout, a brain
# action whose result says success false, a gripper that closed on nothing.
FAILED = "failed"
# A stop or a cancel ended the operation.
CANCELLED = "cancelled"
# The endpoint could not be reached or did not answer in time.
UNAVAILABLE = "unavailable"
# The gateway did not send it: a budget is spent, the task is stopping, motion
# is locked until the robot's state is reconciled, or the operation is not
# allowed.
BLOCKED = "blocked"

OUTCOMES = (REFUSED, FAILED, CANCELLED, UNAVAILABLE, BLOCKED)


class RobotError(Exception):
    """An operation that did not do what it was asked to do."""

    def __init__(self, operation: str, outcome: str, failure_kind: str, message: str):
        if outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        super().__init__(f"{operation}: {outcome} ({failure_kind}): {message}")
        self.operation = operation
        self.outcome = outcome
        self.failure_kind = failure_kind
        self.message = message

    def to_wire(self) -> dict:
        return {
            "operation": self.operation,
            "outcome": self.outcome,
            "failure_kind": self.failure_kind,
            "message": self.message,
        }

    @classmethod
    def from_wire(cls, data: dict) -> "RobotError":
        return cls(
            operation=str(data.get("operation", "")),
            outcome=str(data.get("outcome", FAILED)) if data.get("outcome") in OUTCOMES else FAILED,
            failure_kind=str(data.get("failure_kind", "")),
            message=str(data.get("message", "")),
        )


# The failure kind of an operation whose capability this deployment withholds.
WITHHELD = "unavailable"


def brain_backend_withheld(operation: str, reason: str) -> RobotError:
    """The refusal of every `brain.*` operation and of the
    `peppy_brain.pick_place` policy when the deployment withholds the
    robot's existing Peppy brain backend."""
    return RobotError(
        operation,
        REFUSED,
        WITHHELD,
        f"the existing Peppy brain backend (brain.* and the peppy_brain.pick_place policy) is withheld in this deployment: {reason}; "
        "use robot, skills and perception instead",
    )
