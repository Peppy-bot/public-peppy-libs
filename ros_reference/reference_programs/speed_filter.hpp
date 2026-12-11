// Speed filter: Nav2's speed filter (nav2_costmap_2d 1.5.2), configured with each case's
// parameters in a layered cost map in the mask's frame, takes the case's filter info, an
// absolute limit of `base` and `multiplier`, and the scenario's mask through its
// callbacks, then runs each update of the case in order: the scenario's path of the
// update's index, as a new path through its path callback, where the update names one,
// the update's speed as the one odometry message of
// the odometry smoother's 0.3 s window (each update's message stamped a second after the
// one before, so the window holds it alone), then updateBounds at the base's pose and the
// filter's process. The output holds, for each case, the filter's limit after each update
// in m/s, 0 for no limit.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json speed_filter(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
