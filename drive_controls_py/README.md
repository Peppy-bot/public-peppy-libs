# drive_controls_py

The Python bindings of [`control_core`](../control_core)'s drive controls
(`control_core::drive_controls`), for a leader of `drive_link` in Python. They
give a person's steps of a robot's lift as `lift_motion`'s `move_lift` goals:
the goal of each step held, from what the lift's `describe_lift` gives, its
newest measured position and `drive_link`'s window of the leader's own stream,
the cancel at its release, and the line of the steps; the stick that turns
the base or steps the lift one axis at a time, and how far a stick lies from
its center while it rests; and `drive_link`'s window itself, for a leader that
times its own rules by it. The rules are those of
`control_core`, which the OpenArm web commander runs in Rust, so a push of the
stick and a step held go alike on either leader.

## Build and install

The package is a PyO3 extension module that maturin builds for the stable ABI
of Python 3.12 (`abi3`): one build loads on every Python from 3.12. An install
compiles the module from the committed `Cargo.lock` exactly (`locked`), so the
host needs a Rust toolchain (`cargo`) and a C compiler to link it. The module
does not link libpython: the Python that loads it supplies the Python API.

A consumer pins a commit of this repository:

```
drive_controls_py @ git+https://github.com/Peppy-bot/public-peppy-libs.git@<commit>#subdirectory=drive_controls_py
```

or, with uv:

```toml
[tool.uv.sources]
drive_controls_py = { git = "https://github.com/Peppy-bot/public-peppy-libs", subdirectory = "drive_controls_py", rev = "<commit>" }
```

## What it gives

Positions are in meters along the lift's joint, and times are nanoseconds on
the leader's timeline, the node's clock read so that it never goes back. A
refusal is a `ValueError` whose text is `control_core`'s.

| Name | What it is |
|---|---|
| `WINDOW_NS` | `drive_link`'s window, 0.5 s in nanoseconds: a leader streams from each setpoint that arrives until more than this passes with no setpoint, and every hold that waits on the leader's silence counts it |
| `window_ends_ns(last_sent_ns, loop_step_ns)` | when `drive_link`'s window of the leader's own stream ends: its last setpoint sent, a zero of a release burst included, plus 0.5 s and one step of the leader's loop, the setpoint's time on its way to the base, which counts the window from its arrival. A step below 0 is refused |
| `LiftStep.UP`, `LiftStep.DOWN`, `LiftStep.of(lift)` | a step of the lift, and the step a control of the lift pushed from -1 to 1 asks for: up above 0, down below, None at rest. A deflection outside -1 to 1 is refused |
| `STICK_REST_BAND` | how far a stick lies from its center while it rests, as a fraction of its travel: joy's `deadzone` at the default of ROS's joy_node. A leader applies it to each stick before it reads a deflection, so a stick within it lies at 0 |
| `OneAxisStick()` | the stick that turns the base with its left and right and steps the lift with its up and down, one axis at a time: `register(turn, lift)` at each reading, each a deflection from -1 to 1 with the rest band applied, gives the turn as the stick registers it, 0 while the lift holds the stick, and the step the lift asks for while the lift holds it, else None. The axis that leaves the rest band first holds the stick until both axes rest again; when both leave it in one reading, the larger holds it, the turn on a tie. A deflection outside -1 to 1 is refused, and the stick stays as it was |
| `LiftLimits.parse(lower_limit, upper_limit, max_velocity)` | the limits of `describe_lift`: finite, the upper above the lower, and a finite velocity above 0 |
| `LiftDescription.parse(limits, named_states, step_length)` | what `describe_lift` gives: its limits, the positions of its named states (any iterable of numbers), ascending within the limits, each at a position of its own, and its step length above 0. The steps go to the named states, or on a lift with none, by the step length |
| `DescriptionRead.unread()`, `.read(description)`, `.unreadable(why)` | how far the leader has read the lift's `describe_lift` |
| `LiftReport.parse(joint_position, arrived_ns)` | the newest `lift_states`, its position finite |
| `LiftView.no_lift()`, `LiftView.of(description, report, stream_ends_ns, now_ns)` | what the leader knows at `now_ns` of the lift of the robot it drives: none reached; else the description first, then whether a `lift_states` arrived within 0.5 s, then whether its own stream is within its window (`stream_ends_ns` from `window_ends_ns`, None before its first setpoint), else the description and the measured position |
| `LiftSteps(warn)` | the steps: `step(held, view)` at each reading of the controls, `answered(why)` when the lift's node answers the goal sent (`why` None for accepted, else why it refused), `ended(end)` when the accepted goal ends, and `line(view)`. `step` and `answered` give the order for the lift's node or None, and `warn` takes the text of each warning of the steps: an answer that comes to no goal sent, and an end that comes to no goal accepted |
| `LiftOrder.send(goal)`, `LiftOrder.cancel()` | an order for the lift's node: its `goal`, a `StepGoal`, or None for a cancel of the goal the node accepted |
| `StepGoal(joint_position=, duration_s=, settle_tolerance_m=, settle_timeout_s=)` | the fields of a `move_lift` request |
| `StepEnd.completed()`, `.cancelled(reason)`, `.failed(why)` | how an accepted goal ended: completed, cancelled by another caller than the leader, or failed or ended with no result |
| `LiftLine` | what the leader tells of its steps: `name`, the name a page reads it by, `target` for `raising` and `lowering`, and `why` for `refused`, `failed`, `ended` and `description_unreadable` |

Every class but `OneAxisStick` and `LiftSteps` compares by value and does not
hash. The types of the module are in `drive_controls_py.pyi`.

## How a leader steps a lift

1. At each step of its loop, the leader takes the step its controls hold,
   `LiftStep.of(lift)`, or on a stick that also turns the base, the step that
   `stick.register(turn, lift)` gives, and the view of the lift of the robot
   it drives:
   `LiftView.of(read, report, window_ends_ns(last_sent_ns, loop_step_ns), now_ns)`,
   with `last_sent_ns` when its own stream to the base last sent a setpoint.
2. `order = steps.step(held, view)`: it sends `order.goal`, or cancels the
   accepted goal, and hands the node's answer to `steps.answered` and the
   goal's end to `steps.ended`, whose order it carries out the same way.
3. A change of the robot it drives reaches the steps as a release:
   `steps.step(None, view)`.
4. Its page shows `steps.line(view)`.

## Tests

```
uv sync
uv run pytest
```

`uv sync` builds the module and installs it into `.venv`, and builds it again
when a Rust source of this package or of `control_core` changes. `cargo test`
builds and links the module as maturin does, without libpython
(`.cargo/config.toml`); the tests of the bindings are in Python, and those of
the steps and of the stick are `control_core`'s. `tests/test_types.py`
compares the types in `drive_controls_py.pyi` with the module: through mypy's
stubtest, and for the classes that do not hash, which stubtest does not
compare.
