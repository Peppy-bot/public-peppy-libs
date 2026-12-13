//! What the integration suites share.
//!
//! Each integration test is its own crate, so items unused by one suite are
//! expected; the allow keeps clippy's -D warnings gate meaningful for the rest.
#![allow(dead_code)]

pub mod clouds;
pub mod controllers;
pub mod finite;
pub mod footprints;
pub mod layers;
pub mod masks;
pub mod paths;
pub mod placements;
pub mod planners;
pub mod poses;
pub mod properties;
pub mod scenes;
