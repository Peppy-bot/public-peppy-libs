// Goal nearby: the branch of Nav2's default trees that decides whether a navigation keeps
// its path (nav2_bt_navigator 1.5.2 behavior_trees
// navigate_through_poses_w_replanning_and_recovery.xml:18-25), its nodes of
// nav2_behavior_tree 1.5.2 loaded from their packaged libraries. At each tick of the
// scenario, with the base's pose in tf and the tick's path on the blackboard, a path other
// than the tick before's as a new plan of the planner, IsGoalNearby is ticked in a tree of
// that one node and TruncatePathLocal, at the trees' values, in a tree of its own; and
// ValidatePath's search of the truncated path for the pose nearest the base
// (IsPathValidService::findClosestPointIndex of nav2_planner 1.5.2) is transliterated here.
// The output holds, for each tick, whether IsGoalNearby finds the goal near, the index of
// the pose it found, from which its next tick searches, the index where the truncated path
// starts, and the index where ValidatePath's check starts, each in the tick's path.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json goal_nearby(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
