// Controller server: the cycle of Nav2's controller server (nav2_controller 1.5.2
// ControllerServer::computeControl) with the rule that ends a follow, transliterated here
// over the pure pursuit reference's plugins, follows a plan on the scene the scenario
// names, a pure pursuit scenario's cost grid, footprint and plugin parameters: the scene's
// plan, or the scenario's own. Each step is a cycle at its own time: a goal reached ends
// the follow, then a failed progress check, then a cycle with no valid command, at once
// with a failure tolerance of 0 and once none has been valid for longer than the tolerance
// above 0, counted from the follow's start or from its newest valid command. The output
// holds the record of each step up to the one that ends the follow, as the pure pursuit
// reference gives it, and how the follow ends: reached, failed_to_make_progress,
// no_valid_control, patience_exceeded, or steps where the scenario's steps run out first.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json controller_server(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
