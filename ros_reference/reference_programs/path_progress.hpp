// Path progress: the distance left along a navigation's path that Nav2's navigators give in
// their feedback (nav2_bt_navigator 1.5.2 NavigateThroughPosesNavigator::onLoop,
// src/navigators/navigate_through_poses.cpp:157-176), transliterated here over the
// packaged functions of nav2_util 1.5.2 that it calls (isPathUpdated, isGoalUpdated,
// distance_from_path and calculate_path_length), with the navigator's search_window, for
// one navigation from its start: at each tick of the scenario, the tick's path on the
// blackboard, or one of no pose where the tick names none, and the base's pose. A path is
// given, or named by planned_by (path_through_poses.hpp). The output
// holds, for each tick, the index of the segment the distance runs from (start_index_),
// and the distance, or null where the navigator gives none.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json path_progress(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
