//! Differential base motion for a robot backbone. The node supplies its clock,
//! writer turns, publishers and action contexts. The loop owns the limiter,
//! goal, follower, wheel odometry, rest and silence decisions.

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
mod test_rig;
#[cfg(any(test, feature = "test_support"))]
pub mod test_support;
pub mod transforms;
