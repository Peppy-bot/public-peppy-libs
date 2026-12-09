#include "keepout_filter.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav2_costmap_2d/costmap_filters/keepout_filter.hpp>
#include <nav2_costmap_2d/layered_costmap.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2_ros/buffer.hpp>

#include "costmap.hpp"
#include "nav2_node.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

// The name of the filter, under which the node holds its parameters.
constexpr const char* filter_name = "keepout_filter";
// The frame of the mask, and of the grid when the case places no frame.
constexpr const char* map_frame = "map";
// The frame of the grid when the case places it in the mask's.
constexpr const char* odometry_frame = "odom";

// The filter with its mask callback and its pose test in reach.
class Filter : public nav2_costmap_2d::KeepoutFilter {
 public:
  void take_mask(const nav_msgs::msg::OccupancyGrid::ConstSharedPtr& mask) { maskCallback(mask); }

  bool pose_lethal() const { return is_pose_lethal_; }
};

// The occupancy grid of `mask` in `frame`: its grid's size, resolution, which the map holds
// in single precision, and origin, and its values, one row of cells a member from the first
// row, -1 for unknown and 0 to 100 for the rest.
nav_msgs::msg::OccupancyGrid::ConstSharedPtr mask_of(const nlohmann::json& mask,
                                                     const std::string& frame) {
  const auto& grid = mask.at("grid");
  const auto origin = grid.at("origin").get<std::vector<double>>();
  if (origin.size() != 2) {
    throw std::runtime_error("a mask's origin is not x and y");
  }
  auto map = std::make_shared<nav_msgs::msg::OccupancyGrid>();
  map->header.frame_id = frame;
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

// The grid's frame, `odometry_frame`, placed in the mask's at `placement`, x, y and a yaw,
// as a static transform: lookupTransform(mask frame, grid frame) gives it.
geometry_msgs::msg::TransformStamped placement_of(const nlohmann::json& placement) {
  const auto p = placement.get<std::vector<double>>();
  if (p.size() != 3) {
    throw std::runtime_error("a placement is not x, y and yaw");
  }
  geometry_msgs::msg::TransformStamped transform;
  transform.header.frame_id = map_frame;
  transform.child_frame_id = odometry_frame;
  transform.transform.translation.x = p[0];
  transform.transform.translation.y = p[1];
  tf2::Quaternion rotation;
  rotation.setRPY(0.0, 0.0, p[2]);
  transform.transform.rotation.x = rotation.x();
  transform.transform.rotation.y = rotation.y();
  transform.transform.rotation.z = rotation.z();
  transform.transform.rotation.w = rotation.w();
  return transform;
}

// The filter of `entry`, a case of `scenario`, run on the scenario's grid and costs with the
// mask the case names.
nlohmann::json filtered(const nlohmann::json& scenario, const nlohmann::json& entry) {
  const auto& parameters = entry.at("filter");
  auto node = nav2_node("keepout_filter_reference", {{filter_name, parameters}},
                        nlohmann::json::object());
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  const auto& placement = entry.at("mask_from_grid");
  const std::string grid_frame = placement.is_null() ? map_frame : odometry_frame;
  if (!placement.is_null()) {
    tf->setTransform(placement_of(placement), "keepout_filter_reference", true);
  }

  const auto given = costmap_of(scenario.at("grid"), scenario.at("costs"));
  nav2_costmap_2d::LayeredCostmap layered(grid_frame, false, true);
  layered.resizeMap(given->getSizeInCellsX(), given->getSizeInCellsY(), given->getResolution(),
                    given->getOriginX(), given->getOriginY());
  auto& master = *layered.getCostmap();
  for (unsigned int y = 0; y < master.getSizeInCellsY(); ++y) {
    for (unsigned int x = 0; x < master.getSizeInCellsX(); ++x) {
      master.setCost(x, y, given->getCost(x, y));
    }
  }

  auto filter = std::make_shared<Filter>();
  filter->initialize(&layered, filter_name, tf.get(), node, nullptr);
  filter->activate();
  check_declared(node, filter_name, parameters);
  filter->take_mask(
      mask_of(scenario.at("masks").at(entry.at("mask").get<std::size_t>()), map_frame));

  const auto base = entry.at("base").get<std::vector<double>>();
  if (base.size() != 3) {
    throw std::runtime_error("a base's pose is not x, y and yaw");
  }
  double min_x = 0.0, min_y = 0.0, max_x = 0.0, max_y = 0.0;
  for (int update = 0; update < 2; ++update) {
    filter->updateBounds(base[0], base[1], base[2], &min_x, &min_y, &max_x, &max_y);
  }
  const auto window = entry.at("window").get<std::vector<int>>();
  if (window.size() != 4) {
    throw std::runtime_error("a window is min_i, min_j, max_i and max_j");
  }
  filter->updateCosts(master, window[0], window[1], window[2], window[3]);
  return {{"pose_lethal", filter->pose_lethal()}, {"costs", costs_read(master)}};
}

}  // namespace

nlohmann::json keepout_filter(const nlohmann::json& scenario, Inputs&) {
  auto cases = nlohmann::json::array();
  for (const auto& entry : scenario.at("cases")) {
    cases.push_back(filtered(scenario, entry));
  }
  return {{"kind", "keepout_filter"}, {"cases", cases}};
}

}  // namespace ros_reference
