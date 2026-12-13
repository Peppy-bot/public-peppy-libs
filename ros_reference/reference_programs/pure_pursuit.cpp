#include "pure_pursuit.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav2_controller/plugins/feasible_path_handler.hpp>
#include <nav2_controller/plugins/simple_goal_checker.hpp>
#include <nav2_controller/plugins/simple_progress_checker.hpp>
#include <nav2_core/controller_exceptions.hpp>
#include <nav2_costmap_2d/costmap_2d_ros.hpp>
#include <nav2_costmap_2d/layered_costmap.hpp>
#include <nav2_regulated_pure_pursuit_controller/regulated_pure_pursuit_controller.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.hpp>

#include "costmap.hpp"
#include "nav2_node.hpp"
#include "path_through_poses.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

// The frames of the cost grid, the plan and the base's pose, and of the base.
constexpr const char* odometry_frame = "odom";
constexpr const char* base_frame = "base_link";
// The plugins' names, under which the node holds their parameters.
constexpr const char* controller_name = "FollowPath";
constexpr const char* goal_checker_name = "goal_checker";
constexpr const char* progress_checker_name = "progress_checker";
constexpr const char* path_handler_name = "path_handler";
// How long a transform may be missing before tf gives up, in seconds.
constexpr double transform_tolerance = 0.1;

// The cost map the controller and the path handler read: the scenario's grid as the
// master grid of a layered cost map of no layer, the scenario's footprint, unpadded, and
// the reference's tf buffer. The node is neither configured nor activated, so it runs no
// map update and no tf listener.
class GridCostmap : public nav2_costmap_2d::Costmap2DROS {
 public:
  GridCostmap(const nav2_costmap_2d::Costmap2D& grid, bool track_unknown_space,
              const std::vector<geometry_msgs::msg::Point>& footprint,
              const nav2::TransformBuffer::SharedPtr& tf)
      : Costmap2DROS("local_costmap", "/", false) {
    layered_costmap_ = std::make_unique<nav2_costmap_2d::LayeredCostmap>(
        odometry_frame, false, track_unknown_space);
    layered_costmap_->resizeMap(grid.getSizeInCellsX(), grid.getSizeInCellsY(),
                                grid.getResolution(), grid.getOriginX(), grid.getOriginY());
    auto& master = *layered_costmap_->getCostmap();
    for (unsigned int y = 0; y < master.getSizeInCellsY(); ++y) {
      for (unsigned int x = 0; x < master.getSizeInCellsX(); ++x) {
        master.setCost(x, y, grid.getCost(x, y));
      }
    }
    layered_costmap_->setFootprint(footprint);
    padded_footprint_ = std::make_shared<std::vector<geometry_msgs::msg::Point>>(footprint);
    unpadded_footprint_ = std::make_shared<std::vector<geometry_msgs::msg::Point>>(footprint);
    global_frame_ = odometry_frame;
    robot_base_frame_ = base_frame;
    transform_tolerance_ = transform_tolerance;
    tf_buffer_ = tf;
  }
};

geometry_msgs::msg::Twist twist_of(const nlohmann::json& axes) {
  const auto values = axes.get<std::vector<double>>();
  if (values.size() != 3) {
    throw std::runtime_error("a speed is not linear x, linear y and angular z");
  }
  geometry_msgs::msg::Twist twist;
  twist.linear.x = values[0];
  twist.linear.y = values[1];
  twist.angular.z = values[2];
  return twist;
}

nlohmann::json twist_read(const geometry_msgs::msg::Twist& twist) {
  return {twist.linear.x, twist.linear.y, twist.angular.z};
}

}  // namespace

ControllerPlugins::ControllerPlugins(const std::string& node_name, const nlohmann::json& scene) {
  const auto& controller_parameters = scene.at("controller");
  const auto& goal_checker_parameters = scene.at("goal_checker");
  const auto& progress_checker_parameters = scene.at("progress_checker");
  const auto& path_handler_parameters = scene.at("path_handler");
  if (path_handler_parameters.at("enforce_path_inversion").get<bool>() ||
      path_handler_parameters.at("enforce_path_rotation").get<bool>()) {
    throw std::runtime_error(
        "a constraint of the path handler erases poses its cycle did not pass, which the index "
        "of the pruned plan's first pose does not count: give enforce_path_inversion and "
        "enforce_path_rotation false");
  }
  node_ = nav2_node(node_name,
                    {{controller_name, controller_parameters},
                     {goal_checker_name, goal_checker_parameters},
                     {progress_checker_name, progress_checker_parameters},
                     {path_handler_name, path_handler_parameters}},
                    {{"controller_frequency", scene.at("controller_frequency")}});
  tf_ = std::make_shared<tf2_ros::Buffer>(node_->get_clock());
  const auto grid = costmap_of(scene.at("grid"), scene.at("costs"));
  const auto footprint = footprint_of(scene.at("footprint"));
  const auto track_unknown_space = scene.at("track_unknown_space").get<bool>();
  costmap_ = std::make_shared<GridCostmap>(*grid, track_unknown_space, footprint, tf_);

  controller_.configure(node_, controller_name, tf_, costmap_);
  check_declared(node_, controller_name, controller_parameters);
  goal_checker_.initialize(node_, goal_checker_name, costmap_);
  check_declared(node_, goal_checker_name, goal_checker_parameters);
  progress_checker_.initialize(node_, progress_checker_name);
  check_declared(node_, progress_checker_name, progress_checker_parameters);
  path_handler_.initialize(node_, node_->get_logger(), path_handler_name, costmap_, tf_);
  check_declared(node_, path_handler_name, path_handler_parameters);
}

void ControllerPlugins::set_plan(const nlohmann::json& plan) {
  plan_ = nav_msgs::msg::Path();
  plan_.header.frame_id = odometry_frame;
  for (const auto& entry : plan) {
    plan_.poses.push_back(pose_stamped_of(entry, odometry_frame));
  }
  controller_.newPathReceived(plan_);
  path_handler_.setPlan(plan_);
  passed_ = 0;
  goal_checker_.reset();
  progress_checker_.reset();
}

nlohmann::json ControllerPlugins::cycle(const nlohmann::json& step) {
  const auto at_ns = step.at("at_ns").get<std::int64_t>();
  set_ros_time(node_->get_clock(), at_ns);
  auto pose = pose_stamped_of(step.at("pose"), odometry_frame);
  pose.header.stamp = rclcpp::Time(at_ns, RCL_ROS_TIME);
  tf_->setTransform(base_transform(pose, base_frame), node_->get_name(), false);
  const auto speed = twist_of(step.at("speed"));
  nlohmann::json record = nlohmann::json::object();
  nav_msgs::msg::Path pruned;
  try {
    const auto [closest_point, pruned_plan_end] = path_handler_.findPlanSegment(pose);
    // transformLocalPlan erases the poses before the one found from the handler's plan
    // (nav2_controller 1.5.2 plugins/feasible_path_handler.cpp:236), also where it throws.
    passed_ += path_handler_.index_of(closest_point);
    pruned = path_handler_.transformLocalPlan(closest_point, pruned_plan_end);
  } catch (const nav2_core::InvalidPath&) {
    record.update({{"pruned", nlohmann::json::array()},
                   {"outcome", "plan_off_grid"},
                   {"goal_reached", nullptr},
                   {"progress", nullptr},
                   {"twist", nlohmann::json::array()}});
    return record;
  }
  record["pruned"] = {passed_, pruned.poses.size()};
  const auto goal = path_handler_.getTransformedGoal(pose.header.stamp);
  const bool reached = goal_checker_.isGoalReached(pose.pose, goal.pose, speed, pruned);
  record["goal_reached"] = reached;
  if (reached) {
    record.update({{"outcome", "goal_reached"},
                   {"progress", nullptr},
                   {"twist", nlohmann::json::array()}});
    return record;
  }
  record["progress"] = progress_checker_.check(pose);
  try {
    const auto command =
        controller_.computeVelocityCommands(pose, speed, &goal_checker_, pruned, goal);
    record.update({{"outcome", "command"}, {"twist", twist_read(command.twist)}});
  } catch (const nav2_core::NoValidControl&) {
    record.update({{"outcome", "no_valid_control"}, {"twist", nlohmann::json::array()}});
  } catch (const nav2_core::ControllerException&) {
    record.update({{"outcome", "base_off_grid"}, {"twist", nlohmann::json::array()}});
  }
  return record;
}

void ControllerPlugins::set_speed_limit(double speed_limit) {
  controller_.setSpeedLimit(speed_limit, false);
}

double ControllerPlugins::inscribed_radius() const {
  return costmap_->getLayeredCostmap()->getInscribedRadius();
}

double ControllerPlugins::circumscribed_radius() const {
  return costmap_->getLayeredCostmap()->getCircumscribedRadius();
}

nlohmann::json scene_planned(nlohmann::json scene, Inputs& inputs) {
  scene["grid"] = planned(scene.at("grid"), "grid", inputs);
  scene["costs"] = planned(scene.at("costs"), "costs", inputs);
  scene["plan"] = planned(scene.at("plan"), "path", inputs);
  return scene;
}

nlohmann::json pure_pursuit(const nlohmann::json& scenario, Inputs& inputs) {
  const auto scene = scene_planned(scenario, inputs);
  ControllerPlugins plugins("pure_pursuit_reference", scene);
  plugins.set_plan(scene.at("plan"));
  const auto& speed_limits = scenario.at("speed_limits");
  auto steps = nlohmann::json::array();
  for (const auto& step : scenario.at("steps")) {
    for (const auto& limit : speed_limits) {
      if (limit.at("before_step").get<std::size_t>() == steps.size()) {
        plugins.set_speed_limit(limit.at("speed_limit").get<double>());
      }
    }
    steps.push_back(plugins.cycle(step));
  }
  return {
      {"kind", "pure_pursuit"},
      {"inscribed_radius", plugins.inscribed_radius()},
      {"circumscribed_radius", plugins.circumscribed_radius()},
      {"steps", steps},
  };
}

}  // namespace ros_reference
