#include "speed_filter.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nav2_costmap_2d/costmap_filters/filter_values.hpp>
#include <nav2_costmap_2d/costmap_filters/speed_filter.hpp>
#include <nav2_costmap_2d/layered_costmap.hpp>
#include <nav2_msgs/msg/costmap_filter_info.hpp>
#include <nav2_util/odometry_utils.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.hpp>

#include "costmap.hpp"
#include "nav2_node.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

// The name of the filter, under which the node holds its parameters.
constexpr const char* filter_name = "speed_filter";
// The frame of the mask, of the cost map, of the base's pose and of every path.
constexpr const char* map_frame = "map";
// The time between the odometry messages of two updates, in nanoseconds: longer than the
// smoother's window of 0.3 s.
constexpr std::int64_t odometry_gap_ns = 1'000'000'000;

// The odometry smoother's message callback, in reach: the smoother takes a message only
// through the callback its subscription calls.
struct OdomSmootherAccess : nav2_util::OdomSmoother {
  using OdomSmoother::odomCallback;
};

// The filter with its callbacks and its limit in reach.
class Filter : public nav2_costmap_2d::SpeedFilter {
 public:
  void take_info(const nav2_msgs::msg::CostmapFilterInfo::ConstSharedPtr& info) {
    filterInfoCallback(info);
  }

  void take_mask(const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& mask) { maskCallback(mask); }

  void take_path(const nav_msgs::msg::Path::ConstSharedPtr& path) { pathCallback(path); }

  // The odometry message `odometry`, which a filter that looks along its path smooths.
  void take_odometry(const nav_msgs::msg::Odometry::ConstSharedPtr& odometry) {
    if (!odom_smoother_) {
      throw std::runtime_error("the filter smooths no odometry: it looks along no path");
    }
    ((*odom_smoother_).*(&OdomSmootherAccess::odomCallback))(odometry);
  }

  bool looks_along_path() const { return enable_path_lookahead_; }

  double limit() const { return speed_limit_; }
};

nav_msgs::msg::OccupancyGrid::ConstSharedPtr mask_of(const nlohmann::json& mask) {
  const auto& grid = mask.at("grid");
  const auto origin = grid.at("origin").get<std::vector<double>>();
  if (origin.size() != 2) {
    throw std::runtime_error("a mask's origin is not x and y");
  }
  auto map = std::make_shared<nav_msgs::msg::OccupancyGrid>();
  map->header.frame_id = map_frame;
  map->info.width = grid.at("size_x").get<std::uint32_t>();
  map->info.height = grid.at("size_y").get<std::uint32_t>();
  map->info.resolution = grid.at("resolution").get<float>();
  map->info.origin.position.x = origin[0];
  map->info.origin.position.y = origin[1];
  map->info.origin.orientation.w = 1.0;
  const auto& rows = mask.at("values");
  if (rows.size() != map->info.height) {
    throw std::runtime_error("a mask holds a row of values a row of cells");
  }
  for (const auto& row : rows) {
    const auto values = row.get<std::vector<std::int8_t>>();
    if (values.size() != map->info.width) {
      throw std::runtime_error("a mask's row holds a value a cell");
    }
    map->data.insert(map->data.end(), values.begin(), values.end());
  }
  return map;
}

nav_msgs::msg::Path::ConstSharedPtr path_of(const nlohmann::json& poses) {
  auto path = std::make_shared<nav_msgs::msg::Path>();
  path->header.frame_id = map_frame;
  for (const auto& pose : poses) {
    path->poses.push_back(pose_stamped_of(pose, map_frame));
  }
  return path;
}

nav_msgs::msg::Odometry::ConstSharedPtr odometry_of(double speed_m_s, std::int64_t stamp_ns) {
  auto odometry = std::make_shared<nav_msgs::msg::Odometry>();
  odometry->header.frame_id = "odom";
  odometry->header.stamp = rclcpp::Time(stamp_ns, RCL_ROS_TIME);
  odometry->twist.twist.linear.x = speed_m_s;
  return odometry;
}

// The limits of `entry`, a case of `scenario`, run on the scenario's mask.
nlohmann::json limits_of(const nlohmann::json& scenario, const nlohmann::json& entry) {
  const auto& parameters = entry.at("filter");
  auto node = nav2_node("speed_filter_reference", {{filter_name, parameters}},
                        nlohmann::json::object());
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  const auto mask = mask_of(scenario.at("mask"));
  nav2_costmap_2d::LayeredCostmap layered(map_frame, false, true);
  layered.resizeMap(mask->info.width, mask->info.height, mask->info.resolution,
                    mask->info.origin.position.x, mask->info.origin.position.y);

  auto filter = std::make_shared<Filter>();
  filter->initialize(&layered, filter_name, tf.get(), node, nullptr);
  filter->activate();
  check_declared(node, filter_name, parameters);
  auto info = std::make_shared<nav2_msgs::msg::CostmapFilterInfo>();
  info->type = nav2_costmap_2d::SPEED_FILTER_ABSOLUTE;
  info->filter_mask_topic = "speed_filter_mask";
  info->base = entry.at("base").get<float>();
  info->multiplier = entry.at("multiplier").get<float>();
  filter->take_info(info);
  filter->take_mask(mask);

  auto& master = *layered.getCostmap();
  auto limits = nlohmann::json::array();
  std::int64_t stamp_ns = 0;
  for (const auto& update : entry.at("updates")) {
    if (!update.at("path").is_null()) {
      filter->take_path(path_of(update.at("path")));
    }
    stamp_ns += odometry_gap_ns;
    if (filter->looks_along_path()) {
      filter->take_odometry(odometry_of(update.at("speed").get<double>(), stamp_ns));
    }
    const auto pose = update.at("pose").get<std::vector<double>>();
    if (pose.size() != 3) {
      throw std::runtime_error("a base's pose is not x, y and yaw");
    }
    double min_x = 0.0, min_y = 0.0, max_x = 0.0, max_y = 0.0;
    filter->updateBounds(pose[0], pose[1], pose[2], &min_x, &min_y, &max_x, &max_y);
    filter->updateCosts(master, 0, 0, static_cast<int>(master.getSizeInCellsX()),
                        static_cast<int>(master.getSizeInCellsY()));
    limits.push_back(filter->limit());
  }
  return {{"limits", limits}};
}

}  // namespace

nlohmann::json speed_filter(const nlohmann::json& scenario, Inputs&) {
  auto cases = nlohmann::json::array();
  for (const auto& entry : scenario.at("cases")) {
    cases.push_back(limits_of(scenario, entry));
  }
  return {{"kind", "speed_filter"}, {"cases", cases}};
}

}  // namespace ros_reference
