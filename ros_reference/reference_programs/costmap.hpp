// What the Nav2 references share: a scenario's grid as Nav2's Costmap2D, a scenario's mask
// as an occupancy grid, a scenario's footprint as Nav2's polygon, a scenario's pose as its
// x, y and yaw and as Nav2's stamped pose, a base's pose as tf holds it, and the grid, the
// footprint and the pose as a reference output holds them.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav2_costmap_2d/costmap_2d.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <nlohmann/json.hpp>

namespace ros_reference {

// The Costmap2D of `grid`, its size in cells, its resolution and the corner of its first
// cell, every cell free.
std::unique_ptr<nav2_costmap_2d::Costmap2D> free_costmap_of(const nlohmann::json& grid);

// The Costmap2D of `grid` with `costs`, one row of cells a member from the first row.
std::unique_ptr<nav2_costmap_2d::Costmap2D> costmap_of(const nlohmann::json& grid,
                                                      const nlohmann::json& costs);

// The occupancy grid of `mask` in `frame`: its grid's size, resolution, which the map holds
// in single precision, and origin, and its values, one row of cells a member from the first
// row, -1 for unknown and 0 to 100 for the rest.
nav_msgs::msg::OccupancyGrid::ConstSharedPtr occupancy_grid_of(const nlohmann::json& mask,
                                                               const std::string& frame);

// The footprint of `points`, each x and y in meters.
std::vector<geometry_msgs::msg::Point> footprint_of(const nlohmann::json& points);

// The footprint of `points` padded by `padding` meters, as Costmap2DROS pads the robot's
// footprint before its layers read it (padFootprint): each x and y moved by the padding
// away from the axes.
std::vector<geometry_msgs::msg::Point> padded_footprint_of(const nlohmann::json& points,
                                                           double padding);

// The x, y and yaw of `pose`, x and y in meters and a yaw in radians.
std::array<double, 3> pose_of(const nlohmann::json& pose);

// The pose of `pose`, x and y in meters and a heading in radians, in `frame`, its
// quaternion made from the heading as nav2_util's orientationAroundZAxis makes it.
geometry_msgs::msg::PoseStamped pose_stamped_of(const nlohmann::json& pose,
                                                const std::string& frame);

// The pose `pose` of a base in the pose's frame, at the pose's stamp, as tf holds it: the
// transform of `base_frame` in that frame.
geometry_msgs::msg::TransformStamped base_transform(const geometry_msgs::msg::PoseStamped& pose,
                                                    const std::string& base_frame);

// The x, y and heading of `pose`, the heading read back from its quaternion, as a
// reference output holds them.
nlohmann::json pose_read(const geometry_msgs::msg::Pose& pose);

// The size, resolution and origin of `costmap`, as a reference output holds them.
nlohmann::json grid_read(const nav2_costmap_2d::Costmap2D& costmap);

// The costs of `costmap`, one row of cells a member from the first row.
nlohmann::json costs_read(const nav2_costmap_2d::Costmap2D& costmap);

// The points of `footprint`, as a reference output holds them.
nlohmann::json footprint_read(const std::vector<geometry_msgs::msg::Point>& footprint);

}  // namespace ros_reference
