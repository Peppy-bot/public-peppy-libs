# Arm control

`arm_control_core` coordinates two seven-joint arms and their grippers.
The node binds the generated actions, services, topics and writer turns.
Parse `upstream_mode` as `upstream::UpstreamMode` and call
`arm_control_core::admit_arm_writers!(mode, runner)` during setup to refuse
writers on the inactive slots. Parse follower reports and leader commands
with `streams::input`. Pass admitted goals and measured states to
`coordinator::run` and implement `publish::ArmPort` to send the governed
setpoints and reports.

Build the two planners and the collision governor from the same robot
description. Supply a `clock::Schedule` and clock readings from the same
instance. A backward time step or a change in the simulation rewind count
ends active moves. Each limb waits for a new measurement before following
commands again.

A fixed mount takes `None` for the lift feed. For a moving mount, supply
a `LiftPosition` function that returns the measured height in meters.
Return `Err(MountFailure::Unavailable(...))` for a missing or stale
measurement and `Err(MountFailure::Moving(...))` for a moving mount.
Either failure holds both arms and grippers until the mount is ready
and the limbs report fresh measurements. Each path check uses the
height at its start.

Run `cargo test --locked --all-features` here. The `test_support` feature
provides model and goal fixtures for node harnesses.
