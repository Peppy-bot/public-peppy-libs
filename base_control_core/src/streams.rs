//! A drive_link setpoint at receipt and after placement in the robot frame.

use std::time::SystemTime;

use control_core::drive_link;
use control_core::move_slot::MoveSlot;
use control_core::robot_tree::Placer;
use control_core::twist::PlanarTwist;
use frame_tree::Stamp;

use crate::control::{Event, Setpoint};
use crate::goal::{Velocity, velocity_off_the_floor};
use crate::port::BasePort;
use crate::status::BaseStatus;

/// A wire time as nanoseconds on the node's clock, as its [`Stamp`] counts
/// them, or `None` for a time no stamp holds: one before the clock's origin.
pub(crate) fn ns_from_wire(time: SystemTime) -> Option<i64> {
    Stamp::from_time(time)
        .ok()
        .and_then(|stamp| i64::try_from(stamp.as_nanos()).ok())
}

/// What the control loop gets for `message`, a setpoint that arrived in `turn`
/// now: `None` while the clock reads no time or on another motion epoch than
/// the base's, and the reason to drop it when it gives no velocity.
pub async fn setpoint_event<P: BasePort>(
    placer: &Placer,
    status: &BaseStatus<P::Turn>,
    slot: &MoveSlot,
    turn: P::Turn,
    motion_epoch: u64,
    message: Velocity,
) -> Result<Option<Event<P>>, String> {
    let Some(received_ns) = P::now_ns() else {
        return Ok(None);
    };
    let Some(permit) = status.setpoint_permit(slot, motion_epoch) else {
        return Ok(None);
    };
    let (velocity, stamp_ns) = placed_setpoint(placer, message, received_ns).await?;
    Ok(Some(Event::Setpoint(Setpoint {
        velocity,
        stamp_ns,
        received_ns,
        permit,
        turn,
    })))
}

/// A zero brings the base to rest even when its writer has lost feedback.
fn command_stamp(message: &Velocity, received_ns: i64) -> Result<i64, &'static str> {
    if message.linear_velocity == [0.0; 3] && message.angular_velocity == [0.0; 3] {
        return Ok(received_ns);
    }
    let stamp_ns = message
        .timestamp
        .and_then(ns_from_wire)
        .ok_or("send a timestamp on the base's clock with a nonzero velocity")?;
    if stamp_ns > received_ns || !drive_link::LEADER_STREAM.streams(Some(stamp_ns), received_ns) {
        return Err("send a timestamp from the last 0.5 s on the base's clock");
    }
    Ok(stamp_ns)
}

/// The velocity in the robot frame and the start of the limiter's timeout.
async fn placed_setpoint(
    placer: &Placer,
    message: Velocity,
    received_ns: i64,
) -> Result<(PlanarTwist, i64), String> {
    let stamp_ns = command_stamp(&message, received_ns)?;
    let stamped = message.parse(placer).map_err(|e| e.to_string())?;
    let placed = placer
        .place_velocity(&stamped)
        .await
        .map_err(|e| format!("the robot's tree cannot place it: {e}"))?;
    let velocity = placed
        .planar()
        .map_err(|refusal| velocity_off_the_floor(&refusal))?;
    Ok((velocity, stamp_ns))
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::node_clock::wire_from_ns;

    #[test]
    fn a_wire_time_and_its_nanoseconds_round_trip() {
        let time_ns = 1_234_567_891_011;
        assert_eq!(ns_from_wire(wire_from_ns(time_ns)), Some(time_ns));
    }

    #[test]
    fn a_time_before_the_clock_origin_reads_none() {
        let before = SystemTime::UNIX_EPOCH - std::time::Duration::from_secs(1);
        assert_eq!(ns_from_wire(before), None);
    }

    #[test]
    fn motion_needs_a_current_stamp_and_zero_can_always_stop_it() {
        let now = 2 * drive_link::WINDOW_NS;
        let oldest = now - drive_link::WINDOW_NS;
        let mut message = Velocity {
            frame: None,
            timestamp: None,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
        };
        for stamp in [None, Some(oldest - 1), Some(now + 1)] {
            message.timestamp = stamp.map(wire_from_ns);
            assert_eq!(command_stamp(&message, now), Ok(now));
            message.angular_velocity[2] = 0.5;
            assert!(command_stamp(&message, now).is_err());
            message.angular_velocity[2] = 0.0;
            message.linear_velocity[0] = -0.2;
            assert!(command_stamp(&message, now).is_err());
            message.linear_velocity[0] = 0.0;
        }
        message.linear_velocity[0] = 0.2;
        for stamp in [oldest, now] {
            message.timestamp = Some(wire_from_ns(stamp));
            assert_eq!(command_stamp(&message, now), Ok(stamp));
        }
    }
}
