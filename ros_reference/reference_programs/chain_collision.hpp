// The collision geometry of a chain: MoveIt's robot model names the links with collision
// geometry that each chain of the scenario carries; its robot state, posed at each
// configuration of the chain, gives the global transform of each carried link; and
// CHOMP's collision checker gives the collision spheres of each carried link at each
// sphere padding of the scenario.
#pragma once

#include <nlohmann/json.hpp>

#include "scenario.hpp"

namespace ros_reference {

nlohmann::json chain_collision(const nlohmann::json& scenario, Inputs& inputs);

}  // namespace ros_reference
