#include "path_through_poses.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_core/planner_exceptions.hpp>
#include <nav_msgs/msg/path.hpp>

#include "costmap.hpp"
#include "scenario.hpp"
#include "smac_2d.hpp"

namespace ros_reference {

namespace {

// The planner server's global frame, in which the scenario gives the start and the goals.
constexpr const char* global_frame = "map";

// The record of a plan that `failure` ended at the leg `leg`, the place of its goal among
// the goals, from 0.
nlohmann::json failed(const nav2_core::PlannerException& failure, unsigned int leg) {
  return {{"outcome", failure_name(failure)}, {"leg", leg}};
}

// PlannerServer::computePlanThroughPoses from `start` through `goals` with `planner` as its
// planner (nav2_planner 1.5.2 planner_server.cpp:388-390 and :403-469), allow_partial_planning
// false: the record of the joined path, or of the failure the server throws.
nlohmann::json planned_through(Smac2dPlanner& planner,
                               const geometry_msgs::msg::PoseStamped& start,
                               const std::vector<geometry_msgs::msg::PoseStamped>& goals) {
  nav_msgs::msg::Path concat_path;                        // :372
  geometry_msgs::msg::PoseStamped curr_start, curr_goal;  // :375
  if (goals.empty()) {                                    // :388
    return {{"outcome", "no_viapoints_given"}};           // :389
  }
  for (unsigned int i = 0; i != goals.size(); i++) {  // :403
    if (i == 0) {                                     // :405
      curr_start = start;                             // :406
    } else {
      curr_start = concat_path.poses.back();   // :410
      curr_start.header = concat_path.header;  // :411
    }
    curr_goal = goals[i];  // :413
    // :416-418 transform both poses into the global frame, the frame they are in.
    nav_msgs::msg::Path curr_path;  // :421
    try {
      curr_path = planner.create_plan(curr_start, curr_goal);  // :424
    } catch (const nav2_core::PlannerException& ex) {          // :425
      return failed(ex, i);                                    // :426-427
    }
    if (curr_path.poses.empty()) {  // :436, validatePath :346
      return failed(nav2_core::NoValidPathCouldBeFound("generated a empty path"), i);  // :437-441
    }
    std::size_t curr_path_size = curr_path.poses.size();  // :452
    if (i == 0 || curr_path_size == 1) {                  // :453
      concat_path.poses.insert(concat_path.poses.end(), curr_path.poses.begin(),
                               curr_path.poses.end());  // :455-456
    } else if (curr_path_size > 1) {                    // :457
      concat_path.poses.insert(concat_path.poses.end(), curr_path.poses.begin() + 1,
                               curr_path.poses.end());  // :459-460
    }
    concat_path.header = curr_path.header;  // :462
  }
  auto poses = nlohmann::json::array();
  for (const auto& pose : concat_path.poses) {
    poses.push_back(pose_read(pose.pose));
  }
  return {{"outcome", "path"}, {"poses", poses}};
}

}  // namespace

nlohmann::json planned(const nlohmann::json& field, const std::string& member, Inputs& inputs) {
  if (!field.is_object() || !field.contains("planned_by")) {
    return field;
  }
  const auto name = field.at("planned_by").get<std::string>();
  if (member == "path") {
    const auto output = inputs.output_of(name);
    const auto& smoothed = output.at("plans").at(0).at("smoothed");
    if (smoothed.at("outcome") != "path") {
      throw std::runtime_error(name + " plans no path to take by planned_by: " + smoothed.dump());
    }
    return smoothed.at("poses");
  }
  const auto scenario =
      nlohmann::json::parse(inputs.read("ros_reference/scenarios/" + name + ".json"));
  if (scenario.at("kind") != "path_through_poses") {
    throw std::runtime_error("planned_by names " + name +
                             ", which is no path through poses scenario");
  }
  return scenario.at(member);
}

nlohmann::json path_through_poses(const nlohmann::json& scenario, Inputs&) {
  Smac2dPlanners planners(scenario);
  auto plans = nlohmann::json::array();
  for (const auto& entry : scenario.at("plans")) {
    const auto start = pose_stamped_of(entry.at("start"), global_frame);
    std::vector<geometry_msgs::msg::PoseStamped> goals;
    for (const auto& goal : entry.at("goals")) {
      goals.push_back(pose_stamped_of(goal, global_frame));
    }
    plans.push_back({
        {"raw", planned_through(planners.raw, start, goals)},
        {"smoothed", planned_through(planners.smoothed, start, goals)},
    });
  }
  return {
      {"kind", "path_through_poses"},
      {"plans", plans},
  };
}

}  // namespace ros_reference
