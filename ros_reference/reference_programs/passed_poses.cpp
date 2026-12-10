#include "passed_poses.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/utils/shared_library.h>
#include <nav2_behavior_tree/bt_utils.hpp>
#include <nav2_ros_common/lifecycle_node.hpp>
#include <nav2_ros_common/tf2_factories.hpp>
#include <nav_msgs/msg/goals.hpp>
#include <tf2_ros/buffer.hpp>

#include "costmap.hpp"
#include "nav2_node.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

// The frame of the goals and of the base's pose, and the frame of the base.
constexpr const char* goals_frame = "map";
constexpr const char* base_frame = "base_link";
// The library of nav2_behavior_tree that registers the RemovePassedGoals node.
constexpr const char* node_library = "nav2_remove_passed_goals_action_bt_node";
// How long the node waits for the base's pose, in seconds: the parameter transform_tolerance
// of its ROS node, which it reads into a member that has no other value.
constexpr double transform_tolerance = 0.1;

// A tree of the RemovePassedGoals node alone. Its radius and its goals are entries of the
// blackboard, the goals it writes are the goals it reads at the next tick, and the base's
// frame is its port. Those are the ports the tree gives it: with no
// input_waypoint_statuses, the node marks no waypoint's status.
std::string tree_xml() {
  return std::string(R"(<root BTCPP_format="4">
  <BehaviorTree ID="PassedPoses">
    <RemovePassedGoals radius="{radius}" input_goals="{goals}" output_goals="{goals}"
                       robot_base_frame=")") +
         base_frame + R"("/>
  </BehaviorTree>
</root>
)";
}

}  // namespace

nlohmann::json passed_poses(const nlohmann::json& scenario, Inputs&) {
  auto node = nav2_node("passed_poses_reference", nlohmann::json::object(),
                        {{"transform_tolerance", transform_tolerance}});
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  nav_msgs::msg::Goals goals;
  goals.header.frame_id = goals_frame;
  for (const auto& goal : scenario.at("goals")) {
    goals.goals.push_back(pose_stamped_of(goal, goals_frame));
  }

  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(BT::SharedLibrary::getOSName(node_library));
  // The entries the node reads from the blackboard, each of its port's or its member's
  // type; bt_utils.hpp of nav2_behavior_tree declares how the blackboard holds the goals.
  auto blackboard = BT::Blackboard::create();
  blackboard->set<nav2::LifecycleNode::SharedPtr>("node", node);
  blackboard->set<nav2::TransformBuffer::SharedPtr>("tf_buffer", tf);
  blackboard->set<double>("radius", scenario.at("radius").get<double>());
  blackboard->set<nav_msgs::msg::Goals>("goals", goals);
  auto tree = factory.createTreeFromText(tree_xml(), blackboard);

  auto remaining = nlohmann::json::array();
  for (const auto& tick : scenario.at("ticks")) {
    // The base's pose of the tick, as a static transform: the node asks tf for the newest.
    const auto base = base_transform(pose_stamped_of(tick, goals_frame), base_frame);
    tf->setTransform(base, node->get_name(), true);
    if (tree.tickExactlyOnce() != BT::NodeStatus::SUCCESS) {
      throw std::runtime_error("RemovePassedGoals failed the tick " +
                               std::to_string(remaining.size()));
    }
    const auto left = blackboard->get<nav_msgs::msg::Goals>("goals").goals;
    if (left.size() > goals.goals.size() ||
        !std::equal(left.begin(), left.end(), goals.goals.end() - left.size())) {
      throw std::runtime_error("RemovePassedGoals left goals that are not the last of the " +
                               std::string("scenario's after the tick ") +
                               std::to_string(remaining.size()));
    }
    remaining.push_back(left.size());
  }

  return {
      {"kind", "passed_poses"},
      {"remaining", remaining},
  };
}

}  // namespace ros_reference
