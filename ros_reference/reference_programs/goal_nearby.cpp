#include "goal_nearby.hpp"

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <behaviortree_cpp/bt_factory.h>
#include <behaviortree_cpp/utils/shared_library.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_behavior_tree/bt_utils.hpp>
#include <nav2_behavior_tree/plugins/condition/is_goal_nearby_condition.hpp>
#include <nav2_ros_common/lifecycle_node.hpp>
#include <nav2_ros_common/tf2_factories.hpp>
#include <nav2_util/geometry_utils.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/buffer.hpp>

#include "costmap.hpp"
#include "nav2_node.hpp"
#include "private_member.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

using nav2_behavior_tree::IsGoalNearbyCondition;

// IsGoalNearby keeps the pose its tick found, from which the next tick searches, as an
// iterator into its own copy of the path, both private; the reference reads the pose's
// index through the tags below and PrivateMember (private_member.hpp).
struct ClosestPoseDetectionBegin {
  using type = std::vector<geometry_msgs::msg::PoseStamped>::iterator IsGoalNearbyCondition::*;
  friend type pointer(ClosestPoseDetectionBegin);
};
template struct PrivateMember<ClosestPoseDetectionBegin,
                              &IsGoalNearbyCondition::closest_pose_detection_begin_>;
struct NodePath {
  using type = nav_msgs::msg::Path IsGoalNearbyCondition::*;
  friend type pointer(NodePath);
};
template struct PrivateMember<NodePath, &IsGoalNearbyCondition::path_>;

// The frame of the paths and of the base's pose, and the frame of the base.
constexpr const char* path_frame = "map";
constexpr const char* base_frame = "base_link";
// The libraries of nav2_behavior_tree that register the two nodes.
constexpr const char* nearby_library = "nav2_is_goal_nearby_condition_bt_node";
constexpr const char* local_library = "nav2_truncate_path_local_action_bt_node";
// How long IsGoalNearby waits for the base's pose, in seconds: the parameter
// transform_tolerance of its ROS node, which it reads into a member that has no other value.
constexpr double transform_tolerance = 0.1;

// A tree of IsGoalNearby alone and a tree of TruncatePathLocal alone, on one blackboard:
// the path, the threshold and the search distance are its entries, and the frames are
// ports. TruncatePathLocal takes the trees' distance_forward and distance_backward
// (navigate_through_poses_w_replanning_and_recovery.xml:23) and its other ports' defaults.
std::string trees_xml() {
  return std::string(R"(<root BTCPP_format="4">
  <BehaviorTree ID="GoalNearby">
    <IsGoalNearby path="{path}" proximity_threshold="{proximity_threshold}"
                  max_robot_pose_search_dist="{max_robot_pose_search_dist}"
                  global_frame=")") +
         path_frame + R"(" robot_base_frame=")" + base_frame + R"("/>
  </BehaviorTree>
  <BehaviorTree ID="LocalPath">
    <TruncatePathLocal input_path="{path}" output_path="{remaining_path}"
                       distance_forward="-1" distance_backward="0.0"
                       robot_base_frame=")" +
         base_frame + R"("/>
  </BehaviorTree>
</root>
)";
}

// The path of `poses`, each x, y and a heading, in the paths' frame, stamped at `stamp_s`
// seconds: each path of a scenario carries its own stamp, as each plan of the planner does.
nav_msgs::msg::Path path_of(const nlohmann::json& poses, int stamp_s) {
  nav_msgs::msg::Path path;
  path.header.frame_id = path_frame;
  path.header.stamp = rclcpp::Time(stamp_s, 0, RCL_ROS_TIME);
  for (const auto& pose : poses) {
    path.poses.push_back(pose_stamped_of(pose, path_frame));
  }
  return path;
}

// IsPathValidService::findClosestPointIndex (nav2_planner 1.5.2
// include/nav2_planner/is_path_valid_service.hpp:149-167), transliterated: the index of the
// pose of `path` nearest `current_pose`, by the distances in single precision, the first of
// equally near ones.
unsigned int find_closest_point_index(const geometry_msgs::msg::PoseStamped& current_pose,
                                      const nav_msgs::msg::Path& path) {
  unsigned int closest_point_index = 0;                                 // :153
  float closest_distance = std::numeric_limits<float>::max();           // :154
  const auto& current_point = current_pose.pose.position;               // :155
  for (unsigned int i = 0; i < path.poses.size(); ++i) {                // :157
    const auto& path_point = path.poses[i].pose.position;               // :158
    float distance =                                                    // :159
        nav2_util::geometry_utils::euclidean_distance(current_point, path_point);
    if (distance < closest_distance) {  // :161
      closest_point_index = i;          // :162
      closest_distance = distance;      // :163
    }
  }
  return closest_point_index;  // :167
}

// The index in `path` where `local`, the path TruncatePathLocal wrote, starts: with
// distance_forward -1 it runs to the path's end, so it holds the path's last poses.
std::size_t local_start(const nav_msgs::msg::Path& path, const nav_msgs::msg::Path& local,
                        std::size_t tick) {
  const auto start = path.poses.size() - local.poses.size();
  for (std::size_t i = 0; i < local.poses.size(); ++i) {
    if (local.poses[i].pose != path.poses[start + i].pose) {
      throw std::runtime_error("TruncatePathLocal wrote a path that is not the last poses of " +
                               std::string("the tick's path at the tick ") +
                               std::to_string(tick));
    }
  }
  return start;
}

}  // namespace

nlohmann::json goal_nearby(const nlohmann::json& scenario, Inputs&) {
  auto node = nav2_node("goal_nearby_reference", nlohmann::json::object(),
                        {{"transform_tolerance", transform_tolerance}});
  auto tf = std::make_shared<tf2_ros::Buffer>(node->get_clock());
  std::vector<nav_msgs::msg::Path> paths;
  for (const auto& poses : scenario.at("paths")) {
    paths.push_back(path_of(poses, static_cast<int>(paths.size()) + 1));
  }

  BT::BehaviorTreeFactory factory;
  factory.registerFromPlugin(BT::SharedLibrary::getOSName(nearby_library));
  factory.registerFromPlugin(BT::SharedLibrary::getOSName(local_library));
  factory.registerBehaviorTreeFromText(trees_xml());
  // The entries the nodes read from the blackboard, each of its port's or its member's type.
  auto blackboard = BT::Blackboard::create();
  blackboard->set<nav2::LifecycleNode::SharedPtr>("node", node);
  blackboard->set<nav2::TransformBuffer::SharedPtr>("tf_buffer", tf);
  blackboard->set<double>("proximity_threshold",
                          scenario.at("proximity_threshold").get<double>());
  blackboard->set<double>("max_robot_pose_search_dist",
                          scenario.at("max_robot_pose_search_dist").get<double>());
  auto nearby_tree = factory.createTree("GoalNearby", blackboard);
  auto local_tree = factory.createTree("LocalPath", blackboard);
  auto* nearby_node = nearby_tree.rootNode();
  if (nearby_node->registrationName() != "IsGoalNearby") {
    throw std::runtime_error("the tree GoalNearby holds no IsGoalNearby node");
  }
  const auto& nearby = *static_cast<const IsGoalNearbyCondition*>(nearby_node);

  auto ticks = nlohmann::json::array();
  for (const auto& tick : scenario.at("ticks")) {
    const auto& path = paths.at(tick.at("path").get<std::size_t>());
    const auto base = pose_stamped_of(tick.at("base"), path_frame);
    // The base's pose of the tick, as a static transform: the nodes ask tf for the newest.
    tf->setTransform(base_transform(base, base_frame), node->get_name(), true);
    blackboard->set<nav_msgs::msg::Path>("path", path);
    const auto near = nearby_tree.tickExactlyOnce() == BT::NodeStatus::SUCCESS;
    const auto& searched = nearby.*pointer(NodePath{});
    const auto closest = static_cast<std::size_t>(nearby.*pointer(ClosestPoseDetectionBegin{}) -
                                                  searched.poses.begin());
    if (local_tree.tickExactlyOnce() != BT::NodeStatus::SUCCESS) {
      throw std::runtime_error("TruncatePathLocal failed the tick " +
                               std::to_string(ticks.size()));
    }
    const auto local = blackboard->get<nav_msgs::msg::Path>("remaining_path");
    const auto start = local_start(path, local, ticks.size());
    ticks.push_back({
        {"nearby", near},
        {"closest", closest},
        {"local", start},
        {"checked", start + find_closest_point_index(base, local)},
    });
  }

  return {
      {"kind", "goal_nearby"},
      {"ticks", ticks},
  };
}

}  // namespace ros_reference
