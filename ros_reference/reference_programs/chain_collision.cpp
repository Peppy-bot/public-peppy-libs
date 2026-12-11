#include "chain_collision.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include <moveit/collision_distance_field/collision_distance_field_types.hpp>
#include <moveit/robot_state/robot_state.hpp>

#include "robot.hpp"
#include "scenario.hpp"

namespace ros_reference {
namespace {

// The resolution of the distance field of CHOMP's collision checker, its default
// (moveit2 2.15.2 collision_env_distance_field.hpp:53), at which a link's decomposition
// finds its internal points; its collision spheres do not depend on it.
constexpr double distance_field_resolution = 0.02;

// The links with collision geometry whose pose the chain's `joints` decide: each link
// whose walk up toward the root reaches a joint of `joints` across fixed joints and
// across the movable joints of the path from the root to `tip_link` that `joints` does
// not name, which stand at 0, in the order of the model's links.
std::vector<std::string> carried_links(const moveit::core::RobotModel& model,
                                       const std::vector<std::string>& joints,
                                       const std::string& tip_link) {
  std::vector<const moveit::core::JointModel*> path;
  for (const auto* joint = model.getLinkModel(tip_link)->getParentJointModel(); joint != nullptr;
       joint = joint->getParentLinkModel() == nullptr
                   ? nullptr
                   : joint->getParentLinkModel()->getParentJointModel()) {
    path.push_back(joint);
  }
  std::vector<std::string> carried;
  for (const auto* link : model.getLinkModelsWithCollisionGeometry()) {
    for (const auto* joint = link->getParentJointModel(); joint != nullptr;
         joint = joint->getParentLinkModel() == nullptr
                     ? nullptr
                     : joint->getParentLinkModel()->getParentJointModel()) {
      if (std::find(joints.begin(), joints.end(), joint->getName()) != joints.end()) {
        carried.push_back(link->getName());
        break;
      }
      const bool on_path = std::find(path.begin(), path.end(), joint) != path.end();
      if (joint->getType() != moveit::core::JointModel::FIXED && !on_path) {
        break;
      }
    }
  }
  return carried;
}

// For each padding of `paddings`, in their order, the collision spheres of each of
// `links`, in their order, in the link's frame: the spheres of CHOMP's collision checker,
// which decomposes each link's bodies grown by the link's padding
// (BodyDecomposition, moveit2 2.15.2 collision_env_distance_field.cpp:1064-1066).
nlohmann::json collision_spheres(const moveit::core::RobotModel& model,
                                 const std::vector<std::string>& links,
                                 const nlohmann::json& paddings) {
  auto by_padding = nlohmann::json::array();
  for (const auto& padding : paddings) {
    auto by_link = nlohmann::json::array();
    for (const auto& link : links) {
      const auto* link_model = model.getLinkModel(link);
      const collision_detection::BodyDecomposition decomposition(
          link_model->getShapes(), link_model->getCollisionOriginTransforms(),
          distance_field_resolution, padding.get<double>());
      auto spheres = nlohmann::json::array();
      for (const auto& sphere : decomposition.getCollisionSpheres()) {
        const auto& center = sphere.relative_vec_;
        spheres.push_back({{"center", {center.x(), center.y(), center.z()}},
                           {"radius", sphere.radius_}});
      }
      by_link.push_back(spheres);
    }
    by_padding.push_back(by_link);
  }
  return by_padding;
}

}  // namespace

nlohmann::json chain_collision(const nlohmann::json& scenario, Inputs& inputs) {
  const auto model = description_model(inputs, scenario.at("description").get<std::string>());
  moveit::core::RobotState state(model);
  auto arms = nlohmann::json::array();
  for (const auto& posed : scenario.at("arms")) {
    const auto arm = the_arm(*model, posed.at("name").get<std::string>());
    const auto& joints = arm.joints;
    require_named_path(*model, arm.tip_link, joints);
    const auto links = carried_links(*model, joints, arm.tip_link);
    auto configurations = nlohmann::json::array();
    for (const auto& configuration : posed.at("configurations")) {
      const auto positions = configuration.at("positions").get<std::vector<double>>();
      if (positions.size() != joints.size()) {
        throw std::runtime_error("a configuration of " + arm.name +
                                 " does not hold one position per joint");
      }
      state.setToDefaultValues();
      for (std::size_t i = 0; i < joints.size(); ++i) {
        state.setVariablePosition(joints[i], positions[i]);
      }
      state.update();
      auto poses = nlohmann::json::array();
      for (const auto& link : links) {
        poses.push_back(link_pose(state, link));
      }
      configurations.push_back({{"links", poses}});
    }
    arms.push_back({{"name", arm.name},
                      {"links", links},
                      {"spheres", collision_spheres(*model, links, scenario.at("sphere_paddings"))},
                      {"configurations", configurations}});
  }
  return {{"kind", "chain_collision"}, {"arms", arms}};
}

}  // namespace ros_reference
