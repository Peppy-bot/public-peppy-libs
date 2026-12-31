# Arm control

`arm_control_core` coordinates two seven-joint arms and their grippers.
The node binds the generated actions, services, topics and writer turns.
It hands admitted goals and measured states to `coordinator::run` and
implements `publish::ArmPort` to send the governed setpoints and reports.

Build the two planners and the collision governor from the same robot
description. Supply a `clock::Schedule` and clock readings from the same
instance. A backward time step or a change in the simulation rewind count
ends active moves. Each limb waits for a new measurement before following
commands again.

A fixed mount takes `None` for the lift feed. For a moving mount, supply
a watch receiver with the measured joint position in meters. The caller
keeps that position fresh, aligns it with the arm measurements and
coordinates lift motion with the arms. Each path check holds the height
from the start of its check. A missing or closed feed ends the loop.

Run `cargo test --locked --all-features` here. The `test_support` feature
provides model and goal fixtures for node harnesses.
