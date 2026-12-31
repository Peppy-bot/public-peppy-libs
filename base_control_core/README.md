# Base control

`base_control_core` implements differential drive for a standalone or
combined backbone. The node supplies the generated endpoints and writer
turns through `port::BasePort` and feeds events to `control::run`.

Parse the drive limits with `config::BaseParameters::parse` and configure
them against the bundled robot model. A standalone base can ask
`BaseConfig::standalone_footprint` for its footprint. Wheel geometry and
wheel transforms also work on a base with a moving upper body.

Drive goals and streamed setpoints share the limiter, motion epoch,
odometry and rest detection. Supply the instance clock for the control
steps, measurements and reset count. A rewind ends the running goal even
if the clock recovers before the next step.

Run `cargo test --locked --all-features` here. The `test_support` feature
provides helpers for node tests.
