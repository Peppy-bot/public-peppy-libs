//! Cost map filters of Nav2 1.5.2 (nav2_costmap_2d plugins/costmap_filters),
//! each reading a [`crate::mask::Mask`] in the mask's frame:
//!
//! - [`keepout`]: the keepout filter, which raises a cost grid's cells to the
//!   mask's cost, after every layer of the grid, inflation included.
//! - [`speed`]: the speed filter, which gives the speed limit of the mask's
//!   cell under the base, or the least limit along the path ahead of it.

pub mod keepout;
pub mod speed;
