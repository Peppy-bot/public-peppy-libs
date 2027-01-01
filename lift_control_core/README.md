# Lift control

`lift_control_core` controls one vertical prismatic joint. Build a
`LiftModel` from the lift in `robot_description` and the name of its
endpoint. The step is the smallest spacing between adjacent named states.

Pass joint measurements in meters and meters per second to
`LiftControl::observe`. Publish the accepted measurements and the joint's
transform with the measurement timestamp. The instance clock supplies
the time in nanoseconds. A sample can arrive up to 0.5 s before its
clock tick. The controller buffers up to 500 early samples, keeping
the nearest stamps. Admission checks use the newest measurement the
clock has reached. If that sample has expired, motion waits for a fresh
one. Call `advance` on each tick and publish any measurement it returns.
Samples expire 0.5 s after measurement or arrival, whichever comes first.
Duplicate and older stamps are discarded.
Use `measured` for a fresh sample and `at_rest`
to check for an idle lift within 1 mm of its hold and moving at most
1 mm/s. A successful move can settle more than 1 mm from the target.
The first quiet reading within the goal tolerance then sets the hold
position for this check. Once the lift settles within 1 mm of the target,
the check uses the target.

The node checks the other moving parts, starts a goal with `start` and
calls `tick` on the instance clock. The goal travels at constant speed
within the joint limit, then waits for the measured position to settle.
Each tick supplies the command for the driver and any goal outcome for
the node. Success holds the target. Send `Signal::Cancel` once on a stop
or entry into a fleet hold, even with no active goal. A stop or failure
holds the measured position. Silent sensing ends the move and holds the last
command at zero speed until a fresh measurement arrives.

Call `reset` on a simulation reset, including one between ticks. It ends
an active move and clears the measurement and command. A tick earlier
than the preceding tick also resets the controller.

Run `cargo test --locked --all-features` here.
