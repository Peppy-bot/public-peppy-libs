//! The control of a differential mobile base, as its backbone runs it: the node drives the two
//! wheels over joint_link, reports the base's odometry and its limits (base_state, drive_link's
//! drive_states) and the transforms it measures (transforms), follows its leader's velocity
//! setpoints (drive_link), and runs the base's planned moves (base_motion) and the robot stop
//! (robot_stop). The node holds its contracts' generated types and the glue around them: it
//! hands this crate its parameters ([`config::BaseParams`]), each goal's request
//! ([`goal::DriveGoal`], [`goal::MoveGoal`]), each message of its streams
//! ([`streams::WheelMeasurement`], [`streams::DriveSetpoint`]) and each robot stop, an event of
//! the control loop ([`control::Event::Stop`]), and the control loop sends every message and goal
//! reply back through the node's port ([`port::BasePort`]).
//!
//! One velocity path carries every motion: the leader's setpoint that the base follows, or the
//! setpoint a goal plans each step, passes control_core's limiter, stepped once per
//! `1 / smoothing_frequency_hz` on the node's clock, and the limited body velocity is mixed into
//! the two wheel rates. Each step the limiter gives a velocity streams one wheel setpoint by
//! control_core's `WheelSetpoint::next`, its anchor bound one step of travel at the fastest
//! wheel rate the base's limits allow. The measured wheel angles feed control_core's wheel
//! odometry.
//!
//! - [`config`]: the node's parameters, taken from its generated parameters by
//!   [`base_params!`], parsed once at setup, and the base's configuration for the robot's model,
//!   with the limits describe_base answers and drive_states carries.
//! - [`model`]: the differential base a robot model's URDF gives: its wheels and its outline.
//! - [`control`]: the control loop, its events and its run.
//! - [`port`]: what the control loop sends through its node: the messages of the base's
//!   streams and the replies of its goals, and the port over a node's messaging, each message
//!   built from the fields its topic carries.
//! - [`goal`]: the base_motion goals, parsed off the wire, placed by the robot's tree, held to
//!   the floor plane and to the base's limits, and admitted on the base's state.
//! - [`status`]: what the goal handlers admit a goal on, the admitted goal's claim on the
//!   base, and the hold of the resting base by a goal of another part of the robot.
//! - [`failure`]: why the base refuses or fails a goal.
//! - [`transforms`]: the transforms the base measures as the transforms contract carries
//!   them.
//! - [`streams`]: the wheels' measured angles and the leader's setpoints the base receives,
//!   each handed to the control loop.
//!
//! The macros a node expands over its generated crate, each documented with its input, what it
//! gives and the generated members it needs:
//!
//! - [`base_params!`]: the base's parameters of the node's generated parameters, field for field.
//! - [`base_port!`]: the node's port of the base's control loop, a
//!   [`BaseWirePort`](port::BaseWirePort) over its messaging, and its declaration, with the
//!   node's goal contexts of drive_base and move_base, each generated context behind
//!   [`GoalContext`](port::GoalContext) and move_base's behind
//!   [`MoveFeedback`](port::MoveFeedback).
//! - [`base_motion_handlers!`]: the node's handlers of drive_base and move_base, each goal
//!   admitted ([`goal::admit_drive`], [`goal::admit_move`]) and handed to the control loop
//!   ([`goal::start_drive`], [`goal::start_move`]).
//! - [`base_listeners!`]: the node's listeners of the wheels' measured angles and the leader's
//!   setpoints ([`streams::follow_wheels`], [`streams::follow_drive_setpoints`]).
//! - [`describe_base_handler!`]: the node's handler of describe_base, which answers the base's
//!   name, its limits ([`config::BaseConfig::motion_limits`]) and its outline.

#![forbid(unsafe_code)]

pub mod config;
pub mod control;
pub mod failure;
mod follower;
pub mod goal;
pub mod model;
mod move_control;
pub mod port;
mod reports;
mod rest;
pub mod status;
pub mod streams;
#[cfg(test)]
mod test_support;
pub mod transforms;

/// The crates the macros' bodies name, reached through this crate from the
/// node that expands them.
#[doc(hidden)]
pub mod __private {
    pub use control_core;
}
