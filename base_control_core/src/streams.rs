//! The streams the base receives: the wheels' measured angles on the `base` pair, with the
//! instance that sent them, and the leader's velocity setpoints on the `leader_base` pair, each
//! handed to the control loop in arrival order ([`follow_wheels`], [`follow_drive_setpoints`]).
//! A measurement with an angle that is not finite, or a time no stamp holds, is dropped. A
//! setpoint is placed in the robot frame by the robot's tree, at its timestamp or at the latest
//! time for none, and is dropped, as drive_link counts it as no setpoint, when a value is not
//! finite, when the tree cannot place it, and when, placed, its linear_velocity's z or its
//! angular_velocity's x or y lies farther than 1e-9 from 0. A setpoint's y reaches the limiter,
//! whose range along y on a differential base is 0 alone. Each stream logs at most one dropped
//! message per [`LOG_WINDOW`](control_core::throttle::LOG_WINDOW) ([`DropLog`]). A node declares
//! its listeners of the two streams over its generated ones
//! ([`base_listeners!`](crate::base_listeners)).

use std::fmt::Display;
use std::future::Future;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::SystemTime;

use control_core::node_clock::{RuntimeClock, ns_from_wire};
use control_core::receiving::receive;
use control_core::robot_tree::Placer;
use control_core::throttle::DropLog;
use control_core::twist::PlanarTwist;

use crate::control::{Event, EventSender, WheelState};
use crate::goal::{stamped_velocity, velocity_off_the_floor};
use crate::port::BasePort;

/// The name the logs of the wheels' measured angles give their stream.
pub const WHEEL_JOINT_STATES: &str = "wheel joint_states";

/// The name the logs of the leader's setpoints give their stream.
pub const DRIVE_SETPOINTS: &str = "drive_setpoints";

/// One measurement of the wheels as the `base` pair's joint_states carries it: when the wheels
/// measured it, their angles [left, right] (rad), and the instance of the wheel follower that
/// sent it.
pub struct WheelMeasurement {
    pub timestamp: SystemTime,
    pub positions: [f64; 2],
    pub follower: String,
}

/// One setpoint as drive_link's drive_setpoints carries it: in `frame` at `timestamp`, the
/// robot frame and the latest time for none, its linear_velocity (m/s) and its
/// angular_velocity (rad/s).
pub struct DriveSetpoint {
    pub frame: Option<String>,
    pub timestamp: Option<SystemTime>,
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
}

/// Follow the wheels' measured angles until `cancelled` resolves, the subscription closes or
/// the control loop has ended: `next` receives the next measurement, and each one with every
/// angle finite and a time a stamp holds goes to the control loop over `events`; each other
/// one is dropped, logged as one that is not finite. A control loop that has ended ends the
/// follower with no log line.
pub async fn follow_wheels<P: BasePort, E: Display>(
    cancelled: impl Future<Output = ()>,
    next: impl AsyncFnMut() -> Result<Option<WheelMeasurement>, E>,
    events: EventSender<P>,
) {
    let mut drop_log = DropLog::default();
    receive(
        WHEEL_JOINT_STATES,
        cancelled,
        next,
        async move |measurement| {
            let Some(state) = wheel_state(measurement) else {
                drop_log.warn(format_args!(
                    "{WHEEL_JOINT_STATES}: dropping a measurement that is not finite"
                ));
                return ControlFlow::Continue(());
            };
            to_the_loop(&events, Event::Wheels(state)).await
        },
    )
    .await;
}

/// The wheels' state `measurement` gives, `None` for an angle that is not finite or a time no
/// stamp holds.
fn wheel_state(measurement: WheelMeasurement) -> Option<WheelState> {
    let WheelMeasurement {
        timestamp,
        positions,
        follower,
    } = measurement;
    if !positions.iter().all(|angle| angle.is_finite()) {
        return None;
    }
    let timestamp_ns = ns_from_wire(timestamp)?;
    Some(WheelState {
        positions,
        timestamp_ns,
        follower,
    })
}

/// Follow the leader's setpoints until `cancelled` resolves, the subscription closes or the
/// control loop has ended: `next` receives the next setpoint, stamped with its arrival on the
/// node's `clock`, then placed in the robot frame by `placer`, and each one placed goes to the
/// control loop over `events`. A setpoint that arrives while the clock reads no time is
/// dropped unlogged. A control loop that has ended ends the follower with no log line.
pub async fn follow_drive_setpoints<P: BasePort, E: Display>(
    cancelled: impl Future<Output = ()>,
    next: impl AsyncFnMut() -> Result<Option<DriveSetpoint>, E>,
    placer: Arc<Placer>,
    clock: RuntimeClock,
    events: EventSender<P>,
) {
    let mut drop_log = DropLog::default();
    receive(DRIVE_SETPOINTS, cancelled, next, async move |setpoint| {
        let Ok(received_ns) = clock() else {
            return ControlFlow::Continue(());
        };
        let velocity = match placed_setpoint(&placer, setpoint).await {
            Ok(velocity) => velocity,
            Err(reason) => {
                drop_log.warn(format_args!(
                    "{DRIVE_SETPOINTS}: dropping a setpoint: {reason}"
                ));
                return ControlFlow::Continue(());
            }
        };
        let event = Event::Setpoint {
            velocity,
            received_ns,
        };
        to_the_loop(&events, event).await
    })
    .await;
}

/// Hand `event` to the control loop over `events`: `Continue` once the loop takes it, and
/// `Break` once the loop has ended, which ends the follower with no log line, as a node that
/// stops ends its loop and its listeners in either order.
async fn to_the_loop<P: BasePort>(events: &EventSender<P>, event: Event<P>) -> ControlFlow<()> {
    match events.send(event).await {
        Ok(()) => ControlFlow::Continue(()),
        Err(_) => ControlFlow::Break(()),
    }
}

/// The velocity of `setpoint` placed in the robot frame on the floor plane, or why drive_link
/// counts the setpoint as no setpoint.
async fn placed_setpoint(placer: &Placer, setpoint: DriveSetpoint) -> Result<PlanarTwist, String> {
    let DriveSetpoint {
        frame,
        timestamp,
        linear_velocity,
        angular_velocity,
    } = setpoint;
    let stamped = stamped_velocity(
        placer,
        frame.as_deref(),
        timestamp,
        linear_velocity,
        angular_velocity,
    )
    .map_err(|e| e.to_string())?;
    let placed = placer
        .place_velocity(&stamped)
        .await
        .map_err(|e| format!("the robot's tree cannot place it: {e}"))?;
    placed
        .planar()
        .map_err(|refusal| velocity_off_the_floor(&refusal))
}

/// Declares a node's listeners of the base's streams: the wheels' measured angles and the
/// leader's velocity setpoints.
///
/// Input: the node's port, the node's clock, and the generated module of each stream's topic,
/// as the node has `use`d them:
///
/// ```text
/// base_control_core::base_listeners! {
///     port: Port,
///     clock: clock::now_ns,
///     wheel_joint_states: joint_states,
///     drive_setpoints: drive_setpoints,
/// }
/// ```
///
/// Emits `run_wheel_listener` and `run_setpoint_listener`. Each subscribes its stream and
/// follows it until the node cancels, the subscription closes or the control loop has ended
/// ([`follow_wheels`], [`follow_drive_setpoints`]), each message handed over field for field;
/// a failed subscribe, logged naming the stream, ends the listener.
///
/// Needs: in each topic's module, the generated `subscribe`, whose subscription's `next` gives
/// the sending peer and a message of the fields its follower reads (`timestamp` and
/// `positions`; `frame`, `timestamp`, `linear_velocity` and `angular_velocity`); the node's
/// port a [`BasePort`]; the clock a [`RuntimeClock`]; the node's dependency `peppygen` under
/// that name, as the path `::peppygen` names it where the macro expands.
#[macro_export]
macro_rules! base_listeners {
    (
        port: $port:ty,
        clock: $clock:path,
        wheel_joint_states: $wheels:ident,
        drive_setpoints: $setpoints:ident $(,)?
    ) => {
        /// Receive the wheels' measured angles until the node cancels, the subscription
        /// closes or the control loop has ended; a failed subscribe, logged, ends it at once.
        pub async fn run_wheel_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            events: $crate::control::EventSender<$port>,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::__private::control_core::receiving::listen_one(
                $crate::streams::WHEEL_JOINT_STATES,
                $wheels::subscribe(&runner),
                async move |mut subscription| {
                    $crate::streams::follow_wheels(
                        stopped.cancelled(),
                        async move || {
                            subscription.next().await.map(|m| {
                                m.map(|(peer, msg)| $crate::streams::WheelMeasurement {
                                    timestamp: msg.timestamp,
                                    positions: msg.positions,
                                    follower: peer.producer.instance_id,
                                })
                            })
                        },
                        events,
                    )
                    .await;
                },
            )
            .await;
        }

        /// Receive the leader's setpoints until the node cancels, the subscription closes or
        /// the control loop has ended, each stamped with its arrival on the node's clock, then
        /// placed in the robot frame by `placer`; a failed subscribe, logged, ends it at once.
        pub async fn run_setpoint_listener(
            runner: ::std::sync::Arc<::peppygen::NodeRunner>,
            placer: ::std::sync::Arc<$crate::__private::control_core::robot_tree::Placer>,
            events: $crate::control::EventSender<$port>,
        ) {
            let stopped = runner.cancellation_token().clone();
            $crate::__private::control_core::receiving::listen_one(
                $crate::streams::DRIVE_SETPOINTS,
                $setpoints::subscribe(&runner),
                async move |mut subscription| {
                    $crate::streams::follow_drive_setpoints(
                        stopped.cancelled(),
                        async move || {
                            subscription.next().await.map(|m| {
                                m.map(|(_, msg)| $crate::streams::DriveSetpoint {
                                    frame: msg.frame,
                                    timestamp: msg.timestamp,
                                    linear_velocity: msg.linear_velocity,
                                    angular_velocity: msg.angular_velocity,
                                })
                            })
                        },
                        placer,
                        $clock,
                        events,
                    )
                    .await;
                },
            )
            .await;
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_PI_2;
    use std::future::pending;
    use std::time::{Duration, UNIX_EPOCH};

    use control_core::test_support::Logged;
    use frame_tree::TransformRecord;
    use frame_tree::arithmetic::quaternion_of_yaw;
    use tokio::sync::mpsc;

    use crate::test_rig::{Unsent, at_one_second, placer, placer_holding};
    use crate::transforms::ROBOT_FRAME;

    /// A subscription that gives each of `messages` in order, then closes; a read past the
    /// first `reads` fails the test at once.
    fn subscription<T>(
        messages: Vec<T>,
        reads: usize,
    ) -> impl AsyncFnMut() -> Result<Option<T>, &'static str> {
        let mut messages = messages.into_iter();
        let mut read = 0;
        async move || {
            read += 1;
            assert!(
                read <= reads,
                "read {read} is past the {reads} the test expects"
            );
            Ok(messages.next())
        }
    }

    /// The wheels at `angle` and its opposite, measured at `timestamp` by `follower`.
    fn measured(angle: f64, timestamp: SystemTime, follower: &str) -> WheelMeasurement {
        WheelMeasurement {
            timestamp,
            positions: [angle, -angle],
            follower: follower.to_owned(),
        }
    }

    /// A setpoint in `frame`, the robot frame for none, at the latest time.
    fn setpoint(
        frame: Option<&str>,
        linear_velocity: [f64; 3],
        angular_velocity: [f64; 3],
    ) -> DriveSetpoint {
        DriveSetpoint {
            frame: frame.map(str::to_owned),
            timestamp: None,
            linear_velocity,
            angular_velocity,
        }
    }

    /// The node's clock before its first tick.
    fn unticked() -> Result<i64, String> {
        Err("clock not ready: no tick yet".to_owned())
    }

    // Each measurement with every value finite reaches the control loop in arrival order, as
    // the wheels' state at its time on the node's clock (ns) with the follower that sent it;
    // one with an angle that is not finite, or at a time before the clock's origin, is
    // dropped.
    #[tokio::test]
    async fn the_wheels_reach_the_control_loop_in_order_and_a_measurement_not_finite_is_dropped() {
        let at = |s| UNIX_EPOCH + Duration::from_secs(s);
        let measurements = vec![
            measured(0.1, at(1), "first"),
            measured(f64::NAN, at(2), "first"),
            measured(0.2, UNIX_EPOCH - Duration::from_secs(1), "first"),
            measured(0.3, at(3), "second"),
        ];
        let reads = measurements.len() + 1;
        let (events, mut control_loop) = mpsc::channel(8);
        follow_wheels::<Unsent, _>(pending(), subscription(measurements, reads), events).await;
        let mut states = Vec::new();
        while let Some(Event::Wheels(state)) = control_loop.recv().await {
            states.push((state.positions, state.timestamp_ns, state.follower));
        }
        assert_eq!(
            states,
            [
                ([0.1, -0.1], 1_000_000_000, "first".to_owned()),
                ([0.3, -0.3], 3_000_000_000, "second".to_owned()),
            ]
        );
    }

    // Each setpoint reaches the control loop placed in the robot frame, stamped with its
    // arrival on the node's clock: 0.1 m/s along the -y of a frame turned a quarter turn about
    // +z is 0.1 m/s ahead, and its turn about z keeps its rate. A setpoint with a value that is
    // not finite, in a frame the robot's tree does not hold, or off the floor plane once placed
    // is dropped.
    #[tokio::test]
    async fn a_setpoint_is_placed_in_the_robot_frame_and_one_drive_link_counts_as_none_is_dropped()
    {
        let placer = placer_holding(vec![TransformRecord::new(
            ROBOT_FRAME,
            "turned",
            [0.2, 0.0, 0.3],
            quaternion_of_yaw(FRAC_PI_2),
        )]);
        let setpoints = vec![
            setpoint(Some("turned"), [0.0, -0.1, 0.0], [0.0, 0.0, 0.2]),
            setpoint(None, [f64::NAN, 0.0, 0.0], [0.0; 3]),
            setpoint(Some("elsewhere"), [0.1, 0.0, 0.0], [0.0; 3]),
            setpoint(None, [0.1, 0.0, 0.0], [0.1, 0.0, 0.0]),
            setpoint(None, [0.2, 0.0, 0.0], [0.0; 3]),
        ];
        let reads = setpoints.len() + 1;
        let (events, mut control_loop) = mpsc::channel(8);
        follow_drive_setpoints::<Unsent, _>(
            pending(),
            subscription(setpoints, reads),
            Arc::new(placer),
            at_one_second,
            events,
        )
        .await;
        let mut placed = Vec::new();
        while let Some(Event::Setpoint {
            velocity,
            received_ns,
        }) = control_loop.recv().await
        {
            placed.push((
                [
                    velocity.linear_x(),
                    velocity.linear_y(),
                    velocity.angular_z(),
                ],
                received_ns,
            ));
        }
        let expected = [
            ([0.1, 0.0, 0.2], 1_000_000_000),
            ([0.2, 0.0, 0.0], 1_000_000_000),
        ];
        assert_eq!(placed.len(), expected.len(), "{placed:?}");
        for ((velocity, received_ns), (expected_velocity, expected_ns)) in
            placed.iter().zip(expected)
        {
            assert_eq!(*received_ns, expected_ns);
            assert!(
                velocity
                    .iter()
                    .zip(expected_velocity)
                    .all(|(axis, expected)| (axis - expected).abs() < 1e-12),
                "{placed:?}"
            );
        }
    }

    // A setpoint that arrives while the node's clock reads no time is dropped.
    #[tokio::test]
    async fn a_setpoint_while_the_clock_reads_no_time_is_dropped() {
        let (events, mut control_loop) = mpsc::channel(8);
        follow_drive_setpoints::<Unsent, _>(
            pending(),
            subscription(vec![setpoint(None, [0.1, 0.0, 0.0], [0.0; 3])], 2),
            Arc::new(placer()),
            unticked,
            events,
        )
        .await;
        assert!(control_loop.recv().await.is_none());
    }

    // A follower ends once the control loop has ended, with no log line: the measurement or
    // the setpoint it cannot hand over is the last it reads.
    #[tokio::test]
    async fn a_follower_ends_once_the_control_loop_has_ended() {
        let (logged, _guard) = Logged::capture();
        let (events, control_loop) = mpsc::channel::<Event<Unsent>>(1);
        drop(control_loop);
        let measurements = vec![
            measured(0.1, UNIX_EPOCH, "first"),
            measured(0.2, UNIX_EPOCH, "first"),
        ];
        follow_wheels(pending(), subscription(measurements, 1), events.clone()).await;
        let setpoints = vec![
            setpoint(None, [0.1, 0.0, 0.0], [0.0; 3]),
            setpoint(None, [0.2, 0.0, 0.0], [0.0; 3]),
        ];
        follow_drive_setpoints(
            pending(),
            subscription(setpoints, 1),
            Arc::new(placer()),
            at_one_second,
            events,
        )
        .await;
        assert_eq!(logged.lines_holding(""), 0);
    }
}
