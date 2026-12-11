// Map export: Nav2's map saver writes each occupancy grid of the scenario as a trinary map,
// with its free and occupied thresholds, and map_server's loader reads each map back. The
// output holds two lists of a record a grid, in the grids' order: `maps`, the bytes of the
// image and the text of the description that `nav2_map_server::saveMapToFile` writes, and
// `loaded`, the grid that `loadMapFromYaml` loads from them: its size, resolution and
// origin, and the SHA-256 digest of its cells, one byte a cell from the first row, which
// stands for cells that repeat the scenario's.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json map_export(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
