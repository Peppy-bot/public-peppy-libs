#include "keepout_filter.hpp"

#include <cstddef>
#include <memory>
#include <string>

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

// The grid's frame, `odometry_frame`, placed in the mask's at `placement`, x, y and a yaw,
// as a static transform: lookupTransform(mask frame, grid frame) gives it.
geometry_msgs::msg::TransformStamped placement_of(const nlohmann::json& placement) {
  const auto p = pose_of(placement);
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
// mask the case names, over every cell of the grid.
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
  filter->take_mask(occupancy_grid_of(
      scenario.at("masks").at(entry.at("mask").get<std::size_t>()), map_frame));

  const auto base = pose_of(entry.at("base"));
  double min_x = 0.0, min_y = 0.0, max_x = 0.0, max_y = 0.0;
  for (int update = 0; update < 2; ++update) {
    filter->updateBounds(base[0], base[1], base[2], &min_x, &min_y, &max_x, &max_y);
  }
  filter->updateCosts(master, 0, 0, static_cast<int>(master.getSizeInCellsX()),
                      static_cast<int>(master.getSizeInCellsY()));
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
