// Smac 2D: Nav2's Smac 2D planner (nav2_smac_planner 1.5.2) plans each start and goal of
// the scenario on its cost grid, by SmacPlanner2D::createPlan's steps on its own A*
// (AStarAlgorithm<Node2D>), collision checker and smoother: the path with the smoother
// off, and the path smoothed at the scenario's iteration bound. The output holds, for each
// start and goal, how each planner ended and its poses. The path through poses reference
// plans each of its legs with the same planners.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_core/planner_exceptions.hpp>
#include <nav2_costmap_2d/costmap_2d.hpp>
#include <nav2_smac_planner/a_star.hpp>
#include <nav2_smac_planner/collision_checker.hpp>
#include <nav2_smac_planner/node_2d.hpp>
#include <nav2_smac_planner/smoother.hpp>
#include <nav_msgs/msg/path.hpp>
#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json smac_2d(const nlohmann::json& scenario, Inputs& inputs);

// One planner as SmacPlanner2D holds it after configure: its A*, collision checker and
// smoother, over the scenario's costmap.
class Smac2dPlanner {
 public:
  // The planner's parameters, each read from the scenario as SmacPlanner2D::configure reads
  // it from its node, with the same type.
  struct Parameters {
    float tolerance;
    float cost_travel_multiplier;
    bool allow_unknown;
    int max_iterations;
    int max_on_approach_iterations;
    int terminal_checking_interval;
    double max_planning_time;
    bool use_final_approach_orientation;
  };

  Smac2dPlanner(nav2_costmap_2d::Costmap2D* costmap, const Parameters& parameters,
                const nav2_smac_planner::SmootherParams& smoother_params,
                const std::vector<geometry_msgs::msg::Point>& footprint);

  // SmacPlanner2DT<Node2D>::createPlan, step for step, with the costmap not downsampled,
  // no viapoints and no cancel, and the robot's footprint, a polygon, given to the
  // smoother.
  nav_msgs::msg::Path create_plan(const geometry_msgs::msg::PoseStamped& start,
                                  const geometry_msgs::msg::PoseStamped& goal);

 private:
  nav2_costmap_2d::Costmap2D* costmap_;
  Parameters parameters_;
  std::vector<geometry_msgs::msg::Point> footprint_;
  nav2_smac_planner::GridCollisionChecker collision_checker_;
  std::unique_ptr<nav2_smac_planner::AStarAlgorithm<nav2_smac_planner::Node2D>> a_star_;
  nav2_smac_planner::Smoother smoother_;
};

// The planners of a scenario's grid, costs, footprint, planner and smoother, over one
// costmap: Smac 2D with its smoother off, and Smac 2D smoothing at the scenario's iteration
// bound.
struct Smac2dPlanners {
  explicit Smac2dPlanners(const nlohmann::json& scenario);

  std::unique_ptr<nav2_costmap_2d::Costmap2D> costmap;
  Smac2dPlanner raw;
  Smac2dPlanner smoothed;
};

// The name a reference output gives `failure`, a failure of a plan that Smac 2D throws, by
// its exception: start_occupied, goal_occupied, no_valid_path or timed_out. Throws on
// another exception.
std::string failure_name(const nav2_core::PlannerException& failure);

}  // namespace ros_reference
