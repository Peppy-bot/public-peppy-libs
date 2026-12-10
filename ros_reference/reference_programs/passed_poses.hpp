// Passed poses: Nav2's RemovePassedGoals node (nav2_behavior_tree 1.5.2), loaded from its
// packaged library and ticked in a tree of that one node, drops the goals a base has
// passed: at each tick of the scenario, with the base's pose in tf, the node reads the
// goals the tick before left and writes those it leaves. The output holds the number of
// goals left after each tick, which are the last of the scenario's goals.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json passed_poses(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
