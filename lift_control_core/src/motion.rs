use control_core::move_seconds::{MAX_MOVE_DURATION_S, MoveSeconds};
use control_core::positive_finite::PositiveFinite;
use control_core::time::{elapsed_ns, nanoseconds, seconds};
use robot_description::Lift;

use crate::{End, Failure, FailureKind, LiftState, silent};

const LIMIT_MARGIN_M: f64 = 0.001;

#[derive(Clone, Copy, Debug)]
pub struct LiftGoalFields {
    pub joint_position: f64,
    pub duration_s: f64,
    pub settle_tolerance_m: f64,
    pub settle_timeout_s: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftCommand {
    pub position: f64,
    pub velocity: f64,
}

impl LiftCommand {
    pub(super) fn hold(position: f64) -> Self {
        Self {
            position,
            velocity: 0.0,
        }
    }
}

pub(super) struct Plan {
    from: f64,
    pub(super) target: f64,
    start_ns: i64,
    duration_ns: i64,
    velocity: f64,
    pub(super) tolerance: PositiveFinite,
    timeout_ns: i64,
    pub(super) lost_sensing: bool,
}

impl Plan {
    pub(super) fn new(
        lift: &Lift,
        goal: LiftGoalFields,
        measured: Option<LiftState>,
        now_ns: i64,
    ) -> Result<Self, Failure> {
        let rejected = |message| Failure::new(FailureKind::Rejected, message);
        let duration = MoveSeconds::from_wire("duration_s", goal.duration_s).map_err(rejected)?;
        let timeout =
            MoveSeconds::from_wire("settle_timeout_s", goal.settle_timeout_s).map_err(rejected)?;
        let tolerance = PositiveFinite::parse_field("settle_tolerance_m", goal.settle_tolerance_m)
            .map_err(rejected)?;
        let (lower, upper) = (lift.lower, lift.upper);
        let target = goal.joint_position;
        if !(lower - LIMIT_MARGIN_M..=upper + LIMIT_MARGIN_M).contains(&target) {
            return Err(rejected(format!(
                "joint_position {target} m is outside the lift limits. Set joint_position between {lower} and {upper} m"
            )));
        }
        let target = target.clamp(lower, upper);
        let from = measured.ok_or_else(silent)?.position.clamp(lower, upper);
        let fastest = (target - from).abs() / lift.max_velocity;
        if fastest > MAX_MOVE_DURATION_S {
            return Err(rejected(format!(
                "moving from {from} to {target} m takes {fastest} s. Choose a joint_position reachable within {MAX_MOVE_DURATION_S} s"
            )));
        }
        let travel = duration.get().max(fastest);
        let whole_ns = nanoseconds(travel);
        let duration_ns = whole_ns + i64::from(seconds(whole_ns) < travel);
        let velocity = if duration_ns == 0 {
            0.0
        } else {
            ((target - from) / seconds(duration_ns)).clamp(-lift.max_velocity, lift.max_velocity)
        };
        Ok(Self {
            from,
            target,
            start_ns: now_ns,
            velocity,
            duration_ns,
            tolerance,
            timeout_ns: nanoseconds(timeout.get()),
            lost_sensing: false,
        })
    }

    pub(super) fn command(&self, now_ns: i64) -> LiftCommand {
        let elapsed = elapsed_ns(self.start_ns, now_ns);
        if elapsed >= self.duration_ns {
            return LiftCommand::hold(self.target);
        }
        let fraction = elapsed as f64 / self.duration_ns as f64;
        LiftCommand {
            position: self.from + (self.target - self.from) * fraction,
            velocity: self.velocity,
        }
    }

    pub(super) fn ending(&self, now_ns: i64, measured: f64) -> Option<End> {
        let settling = elapsed_ns(self.start_ns, now_ns) - self.duration_ns;
        if settling < 0 {
            return None;
        }
        let distance = (self.target - measured).abs();
        if distance <= self.tolerance.get() {
            return Some(End::Completed(measured));
        }
        (settling >= self.timeout_ns).then(|| {
            End::Failed(Failure::new(FailureKind::Timeout, format!(
                "the lift is {distance} m from its target. Check the lift and increase settle_timeout_s if it needs more time"
            )))
        })
    }
}
