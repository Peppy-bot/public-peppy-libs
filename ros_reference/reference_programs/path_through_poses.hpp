// Path through poses: the loop of Nav2's planner server that plans through poses
// (nav2_planner 1.5.2 PlannerServer::computePlanThroughPoses), transliterated here over
// the Smac 2D reference's planners, plans each start and goals of the scenario on its cost
// grid: a leg to each goal, the first from the start and each later one from the last pose
// of the path so far, joined into one path. The output holds, for each start and goals,
// the record of the planner with the smoother off and of the one that smooths at the
// scenario's iteration bound: the joined path's poses, or the failure that ended the plan
// with the leg it ended at, or that the plan has no goal.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json path_through_poses(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
