#include "controller_server.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>

#include "nav2_node.hpp"
#include "pure_pursuit.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

// The scenario `name` of the harness, a pure pursuit scenario, read as an input, its grid,
// costs and plan as given or as planned_by names them (scene_planned).
nlohmann::json scene_of(const std::string& name, Inputs& inputs) {
  const auto scene =
      nlohmann::json::parse(inputs.read("ros_reference/scenarios/" + name + ".json"));
  if (scene.at("kind") != "pure_pursuit") {
    throw std::runtime_error("the scene " + name +
                             " is no pure pursuit scenario: name one of ros_reference/scenarios/");
  }
  return scene_planned(scene, inputs);
}

}  // namespace

nlohmann::json controller_server(const nlohmann::json& scenario, Inputs& inputs) {
  const auto scene = scene_of(scenario.at("scene").get<std::string>(), inputs);
  const auto failure_tolerance = scenario.at("failure_tolerance").get<double>();
  ControllerPlugins plugins("controller_server_reference", scene);
  const auto& node = plugins.node();

  // ControllerServer::computeControl from setPlannerPath to the end of its loop
  // (nav2_controller 1.5.2 controller_server.cpp:535-588), with the checks of
  // computeAndPublishVelocity that end a follow (:746-750, :767-791), the node's clock at
  // the follow's start and then at each step's time.
  const auto& plan = scenario.at("plan").is_null() ? scene.at("plan") : scenario.at("plan");
  plugins.set_plan(plan);  // :535-538
  set_ros_time(node->get_clock(), scenario.at("start_ns").get<std::int64_t>());
  rclcpp::Time last_valid_cmd_time = node->now();  // :540
  std::string ends = "steps";
  auto steps = nlohmann::json::array();
  for (const auto& step : scenario.at("steps")) {  // :542
    const auto record = plugins.cycle(step);       // :568, :570, :575
    steps.push_back(record);
    const auto outcome = record.at("outcome").get<std::string>();
    if (outcome == "plan_off_grid" || outcome == "base_off_grid") {
      throw std::runtime_error("the follow ends with " + outcome + " at step " +
                               std::to_string(steps.size() - 1) +
                               ", an ending the output has no name for: give steps on the grid");
    }
    if (outcome == "goal_reached") {  // :570
      ends = "reached";
      break;  // :572
    }
    if (!record.at("progress").get<bool>()) {  // :747
      ends = "failed_to_make_progress";        // :748
      break;
    }
    if (outcome == "command") {           // :759-766
      last_valid_cmd_time = node->now();  // :767
      continue;
    }
    // The controller threw NoValidControl (:772).
    if (failure_tolerance > 0 || failure_tolerance == -1.0) {  // :773
      if ((node->now() - last_valid_cmd_time).seconds() > failure_tolerance &&
          failure_tolerance != -1.0) {  // :783-784
        ends = "patience_exceeded";     // :786
        break;
      }
    } else {
      ends = "no_valid_control";  // :789
      break;
    }
  }

  return {
      {"kind", "controller_server"},
      {"steps", steps},
      {"ends", ends},
  };
}

}  // namespace ros_reference
