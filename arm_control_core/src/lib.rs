//! The control of a robot's two 7-joint arms with grippers, as a backbone runs
//! it. A node gives it the generated glue: it fills the streams the loop reads,
//! hands it each goal its handlers admit here, implements the output port over
//! its publishers and the goal contexts over its generated ones.
//!
//! - [`robot`]: the arms this library drives ([`robot::ARMS`], named by
//!   robot_description's [`TWO_ARM_LIMBS`](robot_description::TWO_ARM_LIMBS)),
//!   the limb a request names, and each arm's posture of a state.
//! - [`types`]: every arm's joints in one vector, and the limb name tables.
//! - [`config`]: the arms' parameters as the launcher gives them, taken from
//!   a node's generated parameters by [`arm_params!`], parsed once at setup.
//! - [`bringup`]: the arms' control built from the robot's description once
//!   its initializer names the model: the models, the governor, the planners
//!   and the channels between the loop and the node.
//! - [`streams`]: what the streams the loop reads deliver: each arm's measured
//!   joints, each gripper's measured opening and a leader's command, the
//!   runtime governor controls, when a leader last streamed a limb, and the
//!   lift's measured state; the subscription of a pairing's two slots, the
//!   follower of each stream, which parses each message, and the receive
//!   policy of a paired stream.
//! - [`upstream`]: what a leader commands an arm with, and which kind a
//!   backbone follows.
//! - [`failure`]: why a move is refused or fails, and the kind of the same
//!   name each generated member takes.
//! - [`actions`]: the admission of each goal, the parse of its fields and the
//!   claim of its limbs, a goal of the lift with its hold on the limbs and
//!   the base, the start of each admitted move, and the end of a posture goal
//!   and of a joint path from the ends of their shares.
//! - [`planner`]: each arm's planner, which turns its inputs into a candidate
//!   setpoint each tick, and the joint paths of both arms.
//! - [`settle`]: how a move settles, and the contact gap it ends on.
//! - [`gripper_move`]: the gripper moves the loop runs.
//! - [`lift`]: the lift that carries the arms on a robot with one: the lift
//!   of the robot's model a backbone runs, its measurements, whether its
//!   sensing reports, its goals, the run of each goal on the base the lift
//!   stands on, and its sends.
//! - [`governor`]: the self-collision governor over both arms and grippers.
//! - [`path_checks`]: the judgments of joint paths beside the loop.
//! - [`liveness`]: each follower's delivery watchdog and cadence, and each
//!   limb's readiness for a move.
//! - [`arm_order`]: the arms a goal names, in its order.
//! - [`coordinator`]: the coordination loop, on the host's time or a node's
//!   clock, and the requests it answers.
//! - [`outputs`]: the output port the loop sends through, and the outputs it
//!   sends on, each by its name, each message stamped and each failed send
//!   logged once per window.
//! - [`port`]: the output port over a node's messaging, and the lift's, each
//!   slot's publisher declared with its generated build, and the shaping of
//!   each message.
//! - [`transforms`]: the transforms of the joints the loop measures, as each
//!   snapshot's message on transforms.
//!
//! Each arm's poses in the robot frame come from its planner
//! ([`planner::Planner::root_ee_pose`]), on the base frame the planner stands
//! on, the lift's measured position of the tick on a robot with a lift, which
//! every pose a result gives and a leader's pose stream steps toward passes
//! through; a reported pose stands on the frame of the lift at the time of
//! its joints.
//!
//! The macros a node expands over its generated crate, each documented with
//! its input, what it gives and the generated members it needs:
//!
//! - [`arm_params!`]: the arms' parameters of the node's generated
//!   parameters, field for field.
//! - [`arm_port!`]: the node's output port of the coordination loop, an
//!   [`ArmPort`](port::ArmPort) over its messaging, and its declaration.
//! - [`arm_listeners!`]: the node's listeners of the streams the loop reads,
//!   each subscribing a pairing's two slots and following the stream.
//! - [`arm_move_handlers!`]: the node's handlers of `move_arm_joints`,
//!   `move_arm` and `check_arm_move`, with the context of each action.
//! - [`gripper_move_handler!`]: the node's handler of `move_gripper`, with its
//!   context.
//! - [`joint_path_handler!`]: the node's handler of `execute_joint_path`, with
//!   its context.
//! - [`posture_handlers!`]: the node's handlers of `move_to_ready` and
//!   `move_to_home`, with the context of each action.
//! - [`lift_port!`]: the node's port of the lift's sends, a
//!   [`LiftPort`](port::LiftPort) over its messaging, and its declaration.
//! - [`lift_listener!`]: the node's listener of the lift's measured state.
//! - [`lift_move_handler!`]: the node's handler of `move_lift`, with its
//!   context.

#![forbid(unsafe_code)]

// The node's crates the macros name by the paths `::peppygen` and `::peppylib`, which the crate
// root stands in for in the unit tests' build with the items of `node_macros_tests`.
#[cfg(test)]
extern crate self as peppygen;
#[cfg(test)]
extern crate self as peppylib;
#[cfg(test)]
use node_macros_tests::{Error, NodeRunner, Parameters, Payload, Result, TopicPublisher, runtime};

pub mod actions;
mod arm_order;
pub mod bringup;
pub mod config;
pub mod coordinator;
pub mod failure;
mod governor;
pub mod gripper_move;
pub mod lift;
pub mod liveness;
#[cfg(test)]
mod node_macros_tests;
pub mod outputs;
mod path_checks;
pub mod planner;
pub mod port;
pub mod robot;
mod settle;
pub mod streams;
#[cfg(test)]
mod test_support;
pub mod transforms;
pub mod types;
pub mod upstream;

/// The crates the macros' bodies name, reached through this crate from the
/// node that expands them.
#[doc(hidden)]
pub mod __private {
    pub use control_core;
    pub use srs_model;
    pub use tokio;
}
