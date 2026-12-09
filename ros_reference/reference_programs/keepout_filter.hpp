// Keepout filter: Nav2's keepout filter (nav2_costmap_2d 1.5.2), configured with each
// case's parameters in a layered cost map of the scenario's grid and costs, filters the
// costs with the scenario's mask the case names, in the grid's frame or in a frame the
// case places the grid's in:
// it takes the mask through its mask callback, runs updateBounds twice at the base's pose
// (the first update after a new mask takes the mask's bounds, the second tests the pose,
// keepout_filter.cpp:186-245), and processes the case's window of the grid. The output
// holds, for each case, whether the filter found the base on a lethal mask cell and the
// grid's costs after the filter, one row of cells a member from the first row.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json keepout_filter(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
