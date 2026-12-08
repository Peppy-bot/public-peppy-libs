#include "path_progress.hpp"

#include <cstddef>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_util/geometry_utils.hpp>
#include <nav2_util/path_utils.hpp>
#include <nav_msgs/msg/path.hpp>

#include "costmap.hpp"
#include "path_through_poses.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

// The navigator's global frame, in which the scenario gives the paths and the base's pose.
constexpr const char* global_frame = "map";

}  // namespace

nlohmann::json path_progress(const nlohmann::json& scenario, Inputs& inputs) {
  const auto search_window_ = scenario.at("search_window").get<double>();
  std::vector<nav_msgs::msg::Path> paths;
  for (const auto& given : scenario.at("paths")) {
    nav_msgs::msg::Path path;
    path.header.frame_id = global_frame;
    for (const auto& pose : planned(given, "path", inputs)) {
      path.poses.push_back(pose_stamped_of(pose, global_frame));
    }
    paths.push_back(path);
  }

  // The navigator's members, as a navigation starts: initializeGoalPoses empties
  // previous_path_ (:286), and start_index_ starts over at the first path (:164).
  std::size_t start_index_ = 0;
  nav_msgs::msg::Path previous_path_;
  auto ticks = nlohmann::json::array();
  for (const auto& tick : scenario.at("ticks")) {
    const auto current_pose = pose_stamped_of(tick.at("base"), global_frame);  // :147-155
    nav_msgs::msg::Path current_path;                                          // :158
    if (!tick.at("path").is_null()) {
      current_path = paths.at(tick.at("path").get<std::size_t>());  // :159
    }
    nlohmann::json distance = nullptr;
    if (current_path.poses.size() > 0u) {  // :160
      if (nav2_util::isPathUpdated(current_path, previous_path_) ||
          nav2_util::isGoalUpdated(current_path, previous_path_) ||
          previous_path_.poses.size() == 0u) {  // :162-165
        start_index_ = 0;                       // :166
        previous_path_ = current_path;          // :167
      }
      const auto path_search_result = nav2_util::distance_from_path(
          current_path, current_pose.pose, start_index_, search_window_);  // :170-171
      start_index_ = path_search_result.closest_segment_index;             // :174
      distance = nav2_util::geometry_utils::calculate_path_length(current_path,
                                                                   start_index_);  // :175-176
    }
    ticks.push_back({{"start_index", start_index_}, {"distance_remaining", distance}});
  }

  return {
      {"kind", "path_progress"},
      {"ticks", ticks},
  };
}

}  // namespace ros_reference
