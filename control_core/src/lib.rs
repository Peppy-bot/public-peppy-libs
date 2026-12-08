//! Shared control-loop and runtime primitives: pacing, filtering, rate
//! limiting, the timing of a motion, the health of a motor, a mobile base's
//! footprint, its body velocity, its limiter and its wheel odometry, where a
//! frame sits on the floor plane, the geometry types of the contracts, the
//! setpoint stream, the single-flight move slot of a goal, the failures of a
//! node's port and their throttled log, the service,
//! receive and ask loops, the fault that ends a node, the tasks a node runs
//! for its life, whose first to end ends it, the model a component is
//! configured for, latched failure logging, a node's wall or simulation clock,
//! a robot's tree of frames with the lookups that wait on that clock and the
//! two frames base_state names on it, waiting, locking and reading a watch
//! from synchronous code, the reason a robot stop gives each move it ends,
//! drive_link's window and follow_state, the mapping of a person's drive
//! controls to drive_link's setpoints, the arms a request
//! names, and the messaging a node's port sends through with its outputs,
//! for robot nodes and the kinematics crates that plan their moves; and
//! the glue a robot node expands over its generated crate: its messaging, its
//! followers of a link of transforms, the payload of its transforms and of its
//! static transforms, its clock, its reading of the runtime's clock and its
//! bringup gate.
//!
//! - [`pacer`]: fixed-rate pacing for a control loop, on the host's time or a
//!   node's clock, with overrun accounting.
//! - [`loop_time`]: the time a node's control loop runs on, the host's or the
//!   node's clock, each tick's time one reading of it, the instants of the
//!   readers beside the loop, and a loop's last tick on a clock that can step
//!   back ([`LastTick`](loop_time::LastTick)).
//! - [`chase`]: the rate-limited chase that absorbs a setpoint's target jumps
//!   ([`chase_step`](chase::chase_step)), and the chase along the line to a
//!   target ([`chase_along`](chase::chase_along)).
//! - [`filters`]: scalar signal filters ([`LowPassFilter`](filters::LowPassFilter),
//!   [`ButterworthFilter`](filters::ButterworthFilter),
//!   [`HampelFilter`](filters::HampelFilter)).
//! - [`time`]: a configured rate or seconds value as a `Duration` to wait on,
//!   a parameter of seconds refused by its name,
//!   the ticks a window spans, waits a cancel ends, async and blocking, and
//!   times on a ROS clock as integer nanoseconds.
//! - [`minimum_jerk`]: the quintic blend between two values and its peak rate.
//! - [`path_timing`]: a path through waypoints rounded at each corner
//!   within a deviation, its time-optimal timing under velocity and
//!   acceleration limits, and the trajectory that plays a joint path.
//! - [`timing`]: the clock a motion plays on and the duration a caller may ask
//!   of it.
//! - [`node_clock`](mod@node_clock): the clock a node reads, the wall clock or
//!   a simulation clock fed the ticks the node receives, the time now, a wait
//!   until a deadline on it, whether it went back between two looks, a time of
//!   it on the wire and back, and the end of a node whose simulation clock's
//!   ticks ended ([`clock_closed`](node_clock::clock_closed)).
//! - [`robot_tree`]: a robot's tree of frames as a node holds it, its followers
//!   that fill it from the messages of transforms, a node as a publisher of it
//!   ([`measured_by`](robot_tree::measured_by)), the lookups in it that wait
//!   on the node's clock until the tree answers them
//!   ([`lookup_within`](robot_tree::RobotTree::lookup_within),
//!   [`lookup_within_through`](robot_tree::RobotTree::lookup_within_through)),
//!   and a value of the geometry types placed in a frame
//!   ([`place`](robot_tree::RobotTree::place)) or in the root of its frame's
//!   chain ([`place_in_root`](robot_tree::RobotTree::place_in_root)), refused
//!   with a [`PlaceError`](robot_tree::PlaceError), the failure of a command
//!   the tree cannot place in a node's own failure kinds
//!   ([`TargetFailure`](robot_tree::TargetFailure)), the
//!   [`Placer`](robot_tree::Placer) of a node's commands, and the two frames
//!   base_state names on transforms ([`ODOMETRY_FRAME`](robot_tree::ODOMETRY_FRAME),
//!   [`MOBILE_ROBOT_FRAME`](robot_tree::MOBILE_ROBOT_FRAME)).
//! - [`motor_health`]: judging one motor's load, temperature and condition
//!   against its ratings.
//! - [`move_slot`]: the single-flight move slot a goal claims on its admission and
//!   releases on its end, which a stop marks for a goal its loop has not taken, and
//!   which a holder that is no goal of it holds by its words.
//! - [`planar_pose`]: where one frame sits in another on the floor plane, composed with another
//!   as tf2 composes two transforms, and seen from another with its heading read as Nav2's
//!   controller reads it, each in frame_tree's arithmetic.
//! - [`twist`]: a body velocity on the floor plane in the robot frame, finite by construction.
//! - [`geometry`]: the geometry types of the contracts, each parsed from a generated record's
//!   fields, their planar forms, and behind the `nalgebra` feature their nalgebra forms.
//! - [`limiter`]: the limiter of a base's body velocity, as Nav2 1.5.2's
//!   velocity smoother limits a stream of setpoints in open loop: each axis
//!   clamped to its velocity range, ramped at its acceleration and
//!   deceleration limits, the axes scaled together, and brought to rest once
//!   the setpoints stop.
//! - [`odometry`]: the wheel odometry of a differential base, the robot frame
//!   in the odometry frame integrated from the wheel positions as
//!   ros2_controllers 6.9.0's diff drive controller integrates it; the wheel
//!   rates of a body velocity, as that controller mixes them; and the wheel
//!   setpoints that drive the base, each wheel's angle anchored by
//!   [`odometry::WheelSetpoint::next`].
//! - [`non_negative_finite`]: a finite float of at least zero, carried as proof it was
//!   checked.
//! - [`move_seconds`]: the seconds a move goal asks for, within the bound
//!   limb_motion and base_motion state
//!   ([`MAX_MOVE_DURATION_S`](move_seconds::MAX_MOVE_DURATION_S)), parsed off the wire.
//! - [`footprint`]: a mobile base's footprint, the outline it covers about its
//!   center, whether a body's outline on the floor lies within it, and
//!   base_state's parts_within_footprint as a base reads it.
//! - [`positive_finite`]: a positive finite float, carried as proof it was checked,
//!   and a field of a request parsed into one
//!   ([`PositiveFinite::parse_field`](positive_finite::PositiveFinite::parse_field)).
//! - [`receiving`]: the loop that receives one subscription for the life of
//!   a node, with the pause after a receive error, and a listener's subscribe
//!   of one stream and its follow ([`listen_one`](receiving::listen_one)).
//! - [`serving`]: the loop that serves one service for the life of a node,
//!   with the pause after a runtime error, the goal an action's decider
//!   accepts, kept until its handler takes it, the loop that serves an
//!   action's goals one at a time, the hand-over of a goal or a message
//!   to the loop that runs it ([`hand_over`](serving::hand_over)), and the
//!   error of a goal's end in words.
//! - [`asking`]: the loop that asks another node until it answers, with the
//!   pause after a failed ask, the wait until another node is ready
//!   ([`ask_until_ready`](asking::ask_until_ready)), the timeout of each ask of a
//!   node's bringup gate ([`READY_ASK_TIMEOUT`](asking::READY_ASK_TIMEOUT)), and
//!   the ask of a loop of the node's own within a timeout
//!   ([`ask_loop`](asking::ask_loop)).
//! - [`fault`]: the fault that ends a node after its setup has returned, the
//!   error the node exits with for it, and the task whose panic raises it.
//! - [`supervision`]: the tasks a node runs for its whole life as one set,
//!   whose first to end, by returning, failing or panicking, ends the node.
//! - [`component_model`]: the model of the robot a component is a part of, as
//!   the robot's initializer names it on each readiness call.
//! - [`setpoint_stream`]: the latest setpoint, published to a sink on a fixed
//!   interval until cancelled, with one warning per failure burst.
//! - [`throttle`]: admitting a repeating event at most once per window, the
//!   window of a node's throttled failure log, and a stream's log of the
//!   messages it drops ([`DropLog`](throttle::DropLog)).
//! - [`port`]: why a message a library's loop sends through its node's port
//!   did not go out, the throttled failure log of each of its outputs, the
//!   messaging the port sends through ([`Messaging`](port::Messaging)), and
//!   one output of the port, its publisher declared with the output's build
//!   ([`Outbound`](port::Outbound)), the build of a message of
//!   transforms among them ([`TransformsBuild`](port::TransformsBuild)).
//! - [`report_once`]: marking a run of repeated failures, so only its first is
//!   reported.
//! - [`latched_log`]: one log line per run of repeated failures, re-armed by
//!   a success.
//! - [`sync`]: waiting on a future, taking a lock and reading a watch's
//!   newest value from synchronous code inside the runtime.
//! - [`stop_reason`]: the reason a robot stop gives each move it ends, the
//!   stop and the reason of the stop request.
//! - [`stream_window`]: whether a leader's stream of commands is live, its
//!   newest command within the window its link's contract states, and whether
//!   a part's sensing reports, its newest measurement at most 0.5 s old.
//! - [`drive_link`]: drive_link's window of the leader's stream and the
//!   follow_state of each drive_states, shared by its leaders and its follower.
//! - [`drive_controls`]: a person's drive controls as drive_link's leader of a
//!   page maps them to setpoints: the deflection the page reports, the velocity
//!   ranges of the base's drive_states that lay them out and scale them, whether
//!   the base follows now and why not, the stream of setpoints with its release
//!   burst, and the node's clock read so that it never goes back; and the steps
//!   of a lift: the stick that turns the base or steps the lift one axis at a
//!   time, and the move_lift goals of a held step.
//! - [`requested_arms`]: the arms a request names, their places among the robot's arms in
//!   the request's order, the place of an arm or a gripper it names by name, the limb a
//!   node's parameter names by its place, and the waypoints every arm of a joint path
//!   passes through.
//!
//! The macros a robot node expands over its generated crate, each documented
//! with its input, the items it emits and the generated members it needs:
//!
//! - [`messaging!`]: the node's [`Messaging`](port::Messaging) over peppylib's
//!   publishers.
//! - [`follow_tree!`]: the node's followers of a link of transforms, which fill
//!   its [`RobotTree`](robot_tree::RobotTree).
//! - [`transforms_payload!`]: the payload of a message of transforms as the
//!   node's emitted transforms topic carries it.
//! - [`static_transforms_payload!`]: the payload of a message of static
//!   transforms as the node's emitted static_transforms topic carries it.
//! - [`node_clock!`]: the clock the launcher binds the node to, the wall clock
//!   or the simulation clock of its domain, and the end of the node at the end
//!   of that clock's ticks.
//! - [`runtime_now_ns!`]: the node's reading of the clock peppy's runtime binds
//!   it to, a [`RuntimeClock`](node_clock::RuntimeClock).
//! - [`clock_now!`]: the node's reading of that clock as a time on the wire,
//!   the time it stamps its messages with.
//! - [`bringup_gate!`]: the node's wait until the robot's initializer reports
//!   the robot ready.
//!
//! Each fallible operation names its own failure, so a signature says exactly
//! what can go wrong with it.

pub mod asking;
pub mod chase;
pub mod component_model;
pub mod drive_controls;
pub mod drive_link;
pub mod fault;
pub mod filters;
pub mod footprint;
pub mod geometry;
pub mod latched_log;
pub mod limiter;
pub mod loop_time;
pub mod minimum_jerk;
pub mod motor_health;
pub mod move_seconds;
pub mod move_slot;
pub mod node_clock;
pub mod non_negative_finite;
pub mod odometry;
pub mod pacer;
pub mod path_timing;
pub mod planar_pose;
pub mod port;
pub mod positive_finite;
pub mod receiving;
pub mod report_once;
pub mod requested_arms;
pub mod robot_tree;
pub mod serving;
pub mod setpoint_stream;
pub mod stop_reason;
pub mod stream_window;
pub mod supervision;
pub mod sync;
#[cfg(test)]
mod test_support;
pub mod throttle;
pub mod time;
pub mod timing;
pub mod twist;

/// The crates the macros' bodies name, reached through this crate from the
/// node that expands them.
#[doc(hidden)]
pub mod __private {
    pub use frame_tree;
    pub use tokio;
    pub use tracing;
}
