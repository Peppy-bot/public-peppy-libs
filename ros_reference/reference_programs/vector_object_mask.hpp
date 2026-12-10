// Vector object mask: Nav2's vector object server (nav2_map_server 1.5.2) draws the
// polygons of each case of the scenario, filled, in their order, on a map of the case's
// resolution and default value by its default overlay, OVERLAY_SEQ, in a server of its own.
// The server reads each polygon from its parameters, as it reads the shapes it starts with,
// and draws its map once, as its activation draws it (VectorObjectServer::processMap): the
// map grows to the polygons' bounds, its origin at their lowest corner. The output holds,
// for each case, the map's size, its resolution as the map holds it, in single precision,
// its origin, and its values, one row of cells a member from the first row.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json vector_object_mask(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
