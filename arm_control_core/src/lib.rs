//! Coordinated motion for two arms and their grippers.
//!
//! The node supplies a clock, streams, action replies and publishers. The
//! coordinator checks the fleet hold and the leader of each limb, advances
//! both planners and applies one collision governor to the entire posture.

#![forbid(unsafe_code)]

pub mod actions;
mod arm_order;
pub mod clock;
pub mod coordinator;
pub mod failure;
#[cfg(any(test, feature = "test_support"))]
pub mod fixtures;
pub mod fleet;
pub mod goal_queue;
pub mod governor;
mod gripper_move;
pub mod liveness;
mod path_checks;
pub mod placement;
pub mod planner;
pub mod publish;
pub mod robot;
pub mod settle;
pub mod streams;
#[cfg(test)]
mod test_support;
pub mod transforms;
pub mod types;
pub mod upstream;
