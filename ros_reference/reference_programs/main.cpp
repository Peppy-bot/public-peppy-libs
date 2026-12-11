// The reference program of the ROS reference harness. It checks the writer of the numbers
// of its output with check_shortest_decimals, reads the scenario at argv[1], runs the
// reference that the scenario's kind names, writes the reference output to argv[2], and
// appends the path of each file it read, the scenario among them, to the list at argv[4].
// The scenario's path and the paths inside it are relative to the repository root,
// argv[3]. Run as `ros_reference room_dataset_run ...`, it runs one run of a room dataset
// scenario, which room_dataset.hpp describes.

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>

#include <nlohmann/json.hpp>

#include "amcl_global_localization.hpp"
#include "arm_planning.hpp"
#include "cartesian_paths.hpp"
#include "chain_collision.hpp"
#include "chomp_refinement.hpp"
#include "collision_monitor.hpp"
#include "controller_server.hpp"
#include "diff_drive_odometry.hpp"
#include "forward_kinematics.hpp"
#include "global_costmap.hpp"
#include "goal_nearby.hpp"
#include "inflation.hpp"
#include "keepout_filter.hpp"
#include "laser_projection.hpp"
#include "map_export.hpp"
#include "obstacle_projection.hpp"
#include "occupancy.hpp"
#include "orientation_constraints.hpp"
#include "passed_poses.hpp"
#include "path_progress.hpp"
#include "path_through_poses.hpp"
#include "path_timing.hpp"
#include "planning.hpp"
#include "planning_scene.hpp"
#include "pure_pursuit.hpp"
#include "room_dataset.hpp"
#include "scenario.hpp"
#include "self_distance.hpp"
#include "smac_2d.hpp"
#include "speed_filter.hpp"
#include "transform_lookup.hpp"
#include "vector_object_mask.hpp"
#include "velocity_smoother.hpp"

namespace {

using Reference = nlohmann::json (*)(const nlohmann::json&, ros_reference::Inputs&);

const std::map<std::string, Reference> references = {
    {"amcl_global_localization", ros_reference::amcl_global_localization},
    {"arm_planning", ros_reference::arm_planning},
    {"cartesian_paths", ros_reference::cartesian_paths},
    {"chain_collision", ros_reference::chain_collision},
    {"chomp_refinement", ros_reference::chomp_refinement},
    {"collision_monitor", ros_reference::collision_monitor},
    {"controller_server", ros_reference::controller_server},
    {"diff_drive_odometry", ros_reference::diff_drive_odometry},
    {"forward_kinematics", ros_reference::forward_kinematics},
    {"global_costmap", ros_reference::global_costmap},
    {"goal_nearby", ros_reference::goal_nearby},
    {"inflation", ros_reference::inflation},
    {"keepout_filter", ros_reference::keepout_filter},
    {"laser_projection", ros_reference::laser_projection},
    {"map_export", ros_reference::map_export},
    {"obstacle_projection", ros_reference::obstacle_projection},
    {"occupancy", ros_reference::occupancy},
    {"orientation_constraints", ros_reference::orientation_constraints},
    {"passed_poses", ros_reference::passed_poses},
    {"path_progress", ros_reference::path_progress},
    {"path_through_poses", ros_reference::path_through_poses},
    {"path_timing", ros_reference::path_timing},
    {"planning", ros_reference::planning},
    {"planning_scene", ros_reference::planning_scene},
    {"pure_pursuit", ros_reference::pure_pursuit},
    {"room_dataset", ros_reference::room_dataset},
    {"self_distance", ros_reference::self_distance},
    {"smac_2d", ros_reference::smac_2d},
    {"speed_filter", ros_reference::speed_filter},
    {"transform_lookup", ros_reference::transform_lookup},
    {"vector_object_mask", ros_reference::vector_object_mask},
    {"velocity_smoother", ros_reference::velocity_smoother},
};

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == ros_reference::room_dataset_run_command) {
    return ros_reference::room_dataset_run(argc, argv);
  }
  if (argc != 5) {
    std::cerr << "usage: ros_reference <scenario.json> <output.json> <repository root> "
                 "<inputs list>\n";
    return 2;
  }
  try {
    ros_reference::check_shortest_decimals();
    ros_reference::Inputs inputs(argv[3], std::filesystem::path(argv[2]).parent_path());
    const auto scenario = nlohmann::json::parse(inputs.read(argv[1]));
    const auto kind = scenario.at("kind").get<std::string>();
    const auto reference = references.find(kind);
    if (reference == references.end()) {
      std::cerr << argv[1] << ": no reference runs the kind " << kind << '\n';
      return 2;
    }
    ros_reference::write_json(argv[2], reference->second(scenario, inputs));
    inputs.append_to(argv[4]);
  } catch (const std::exception& error) {
    std::cerr << argv[1] << ": " << error.what() << '\n';
    return 1;
  }
  // The outputs are closed. libompl's exit handlers end the process with a segmentation fault
  // after a plan in a projected state space, so the program leaves without them.
  std::quick_exit(0);
}
