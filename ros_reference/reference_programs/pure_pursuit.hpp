// Pure pursuit: Nav2's regulated pure pursuit controller
// (nav2_regulated_pure_pursuit_controller 1.5.2), configured with the scenario's
// parameters on the scenario's cost grid and footprint, follows the scenario's plan as
// Nav2's controller server runs it (nav2_controller 1.5.2): at each step, at its own time
// on the node's clock with the base's pose in tf, the feasible path handler prunes the
// plan, the simple goal checker judges the goal, the simple progress checker the
// progress, and the controller computes the command. The output holds, for each step,
// the pruned plan, the goal checker's and the progress checker's verdicts, each null when
// the step ended before it, and the command or the exception that ended the step, with
// the inscribed and circumscribed radii of the footprint. Before a step, the controller takes
// each speed limit the scenario gives it there, as the controller server hands each limit it
// takes to its controllers (nav2_controller 1.5.2 controller_server.cpp:987-993). The
// controller server reference runs the same plugins, cycle by cycle.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include <nav2_controller/plugins/feasible_path_handler.hpp>
#include <nav2_controller/plugins/simple_goal_checker.hpp>
#include <nav2_controller/plugins/simple_progress_checker.hpp>
#include <nav2_core/path_handler.hpp>
#include <nav2_costmap_2d/costmap_2d_ros.hpp>
#include <nav2_regulated_pure_pursuit_controller/regulated_pure_pursuit_controller.hpp>
#include <nav2_ros_common/lifecycle_node.hpp>
#include <nav_msgs/msg/path.hpp>
#include <nlohmann/json.hpp>
#include <tf2_ros/buffer.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json pure_pursuit(const nlohmann::json& scenario, Inputs& inputs);

// `scene`, a pure pursuit scenario, its grid, its costs and its plan each as given or as
// the path through poses scenario it names by planned_by gives it (path_through_poses.hpp).
nlohmann::json scene_planned(nlohmann::json scene, Inputs& inputs);

// The feasible path handler, with the place of a pose that findPlanSegment found among the
// poses the handler holds.
class IndexedPathHandler : public nav2_controller::FeasiblePathHandler {
 public:
  // The index of `pose`, an iterator findPlanSegment gave, among the poses of the plan the
  // handler holds: those from the first that transformLocalPlan has not erased.
  std::size_t index_of(const nav2_core::PathIterator& pose) const {
    return static_cast<std::size_t>(pose - global_plan_up_to_constraint_.poses.begin());
  }
};

// The controller server's plugins as a pure pursuit scenario configures them: regulated
// pure pursuit, the simple goal checker, the simple progress checker and the feasible path
// handler, on the scenario's cost grid and footprint, with the node that holds their
// parameters and the tf buffer that holds the base's pose.
class ControllerPlugins {
 public:
  // The plugins of `scene`, a pure pursuit scenario's grid, costs, track_unknown_space,
  // footprint, controller_frequency and plugin parameters, on a node named `node_name`.
  ControllerPlugins(const std::string& node_name, const nlohmann::json& scene);

  // ControllerServer::setPlannerPath with `plan`, each pose x, y and a heading, and the
  // reset of the progress checker, as computeControl starts a follow.
  void set_plan(const nlohmann::json& plan);

  // One cycle of the controller server at `step`, its time on the node's clock and the
  // base's pose in tf: ControllerServer::transformedPlanAndGoal, isGoalReached and
  // computeAndPublishVelocity, in that order. Gives the step's record: the pruned plan,
  // the checkers' verdicts, and the command or the exception that ended the step.
  nlohmann::json cycle(const nlohmann::json& step);

  // ControllerServer::speedLimitCallback with an absolute `speed_limit` in m/s, 0 for no
  // limit: the controller's setSpeedLimit.
  void set_speed_limit(double speed_limit);

  // The node that holds the plugins' parameters, whose clock a cycle sets.
  const nav2::LifecycleNode::SharedPtr& node() const { return node_; }

  // The footprint's radii as the layered cost map takes them.
  double inscribed_radius() const;
  double circumscribed_radius() const;

 private:
  nav2::LifecycleNode::SharedPtr node_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_;
  nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController controller_;
  nav2_controller::SimpleGoalChecker goal_checker_;
  nav2_controller::SimpleProgressChecker progress_checker_;
  IndexedPathHandler path_handler_;
  nav_msgs::msg::Path plan_;
  // How many of the plan's poses transformLocalPlan has erased from the handler's plan: the
  // index in the plan of the pose the newest cycle found.
  std::size_t passed_ = 0;
};

}  // namespace ros_reference
