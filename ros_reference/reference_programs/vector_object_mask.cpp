#include "vector_object_mask.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <nav2_map_server/vector_object_server.hpp>
#include <nav2_map_server/vector_object_utils.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/rclcpp.hpp>

#include "nav2_node.hpp"
#include "scenario.hpp"

namespace ros_reference {

namespace {

// The frame of the server's map and of every polygon.
constexpr const char* map_frame = "map";

// The overlay of each name a case gives it (vector_object_utils.hpp:49-54).
const std::map<std::string, nav2_map_server::OverlayType> overlays = {
    {"seq", nav2_map_server::OverlayType::OVERLAY_SEQ},
    {"max", nav2_map_server::OverlayType::OVERLAY_MAX},
    {"min", nav2_map_server::OverlayType::OVERLAY_MIN},
};

// The server with its drawing and its map in reach: configured with the global frame
// enforced, so it makes no tf listener and draws each polygon where its points lie, and
// left inactive, so it runs no timer and no bond; the reference draws its map on its own
// thread.
class Server : public nav2_map_server::VectorObjectServer {
 public:
  using VectorObjectServer::VectorObjectServer;

  // The map the configured server draws once, as on_activate draws it (processMap).
  nav_msgs::msg::OccupancyGrid drawn_map() {
    if (on_configure(get_current_state()) != nav2::CallbackReturn::SUCCESS) {
      throw std::runtime_error("the vector object server refuses the scenario's parameters");
    }
    process_map_ = true;
    processMap();
    if (!map_) {
      throw std::runtime_error("the vector object server drew no map");
    }
    return *map_;
  }
};

// The server's parameters for `entry`, a case of the scenario: its resolution, its default
// value and its overlay, the defaults of the rest, those its services and publisher declare
// among them, and each polygon, filled, in the map's frame, under the name
// polygon_<index> in the case's order, its points flat as the server reads them.
nlohmann::json parameters_of(const nlohmann::json& entry) {
  const auto overlay = overlays.find(entry.at("overlay").get<std::string>());
  if (overlay == overlays.end()) {
    throw std::runtime_error("an overlay is seq, max or min");
  }
  nlohmann::json parameters = {
      {"map_topic", "vo_map"},
      {"global_frame_id", map_frame},
      {"enforce_global_frame_id", true},
      {"resolution", entry.at("resolution").get<double>()},
      {"default_value", entry.at("default_value").get<int>()},
      {"overlay_type", static_cast<int>(overlay->second)},
      {"update_frequency", 1.0},
      {"transform_tolerance", 0.1},
      {"allow_parameter_qos_overrides", true},
      {"introspection_mode", "disabled"},
  };
  auto names = nlohmann::json::array();
  for (const auto& polygon : entry.at("polygons")) {
    const auto name = "polygon_" + std::to_string(names.size());
    auto points = nlohmann::json::array();
    for (const auto& point : polygon.at("points")) {
      const auto p = point.get<std::vector<double>>();
      if (p.size() != 2) {
        throw std::runtime_error("a polygon's point is not x and y");
      }
      points.push_back(p[0]);
      points.push_back(p[1]);
    }
    parameters[name] = {
        {"type", "polygon"},
        {"frame_id", map_frame},
        {"value", polygon.at("value").get<int>()},
        {"closed", true},
        {"points", points},
    };
    names.push_back(name);
  }
  parameters["shapes"] = names;
  return parameters;
}

nlohmann::json values_read(const nav_msgs::msg::OccupancyGrid& map) {
  auto rows = nlohmann::json::array();
  for (unsigned int y = 0; y < map.info.height; ++y) {
    auto row = nlohmann::json::array();
    for (unsigned int x = 0; x < map.info.width; ++x) {
      row.push_back(static_cast<int>(map.data.at(y * map.info.width + x)));
    }
    rows.push_back(row);
  }
  return rows;
}

}  // namespace

nlohmann::json vector_object_mask(const nlohmann::json& scenario, Inputs&) {
  start_ros();
  auto masks = nlohmann::json::array();
  for (const auto& entry : scenario.at("cases")) {
    const auto parameters = parameters_of(entry);
    rclcpp::NodeOptions options;
    options.parameter_overrides(parameter_overrides(parameters));
    auto server = std::make_shared<Server>(options);
    const auto map = server->drawn_map();
    check_node_declared(server, parameters);
    masks.push_back({
        {"grid",
         {{"size_x", map.info.width},
          {"size_y", map.info.height},
          {"resolution", static_cast<double>(map.info.resolution)},
          {"origin", {map.info.origin.position.x, map.info.origin.position.y}}}},
        {"values", values_read(map)},
    });
  }
  return {{"kind", "vector_object_mask"}, {"masks", masks}};
}

}  // namespace ros_reference
