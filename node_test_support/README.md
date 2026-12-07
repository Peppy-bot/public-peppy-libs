# node_test_support

What the tests of [`control_core`](../control_core), of the crates on it and of
the robot nodes share. A crate of this repository takes it as a dev-dependency
by path, and a node by git:

```toml
[dev-dependencies]
node_test_support = { path = "../node_test_support" }
```

```toml
[dev-dependencies]
node_test_support = { git = "https://github.com/Peppy-bot/public-peppy-libs", package = "node_test_support" }
```

| Item | What it is |
|---|---|
| `ANSWER_BUDGET` | how long a node's test rig waits in real time for what the node answers |
| `within(what, answer)` | `answer` within `ANSWER_BUDGET`, or a failed test that names `what` |
| `ns(time)` | a wire time as nanoseconds of the rig's clock |
| `Logged` | the text logged on a thread while its capture's guard lives |
| `RUNTIME_NS`, `runtime_clock` | the runtime clock a test sets on its own thread |
| `SharedRuntimeClock`, `shared_runtime_clock` | the runtime clock every thread of a test reads, held by one test at a time |
| `unticked` | a runtime clock before its domain's first tick |
| `clock_closed_reason(waiting)` | the reason a node ends for once its simulation clock's ticks end, `waiting` its `WAITS_ON_THE_CLOCK` |
| `generated` | the stand-ins of a node's generated crate that the tests of the macros a node expands hold at their root, where the macros reach them as `::peppygen` and `::peppylib` |
| `parameters` | the launch parameters the tests run a backbone with: the base's (`base`), the arms' (`arms`), and `CACHE_WINDOW_S` and `LOOKUP_TIMEOUT_S`, which both take |
| `get_identity_answer!` | the robot's model as the robot's initializer answers it, which a node's test rig declares over its generated mocks: `name_model` on robot_identity |
| `initializer_answers!` | every answer of the robot's initializer, for a rig whose node binds both links: `answer_readiness` on robot_init, `name_model`, `serve_description` and the two at once, `identify_as`, on robot_identity |

A helper that only one crate's own unit tests use, such as `control_core`'s
scripted loops, lives in that crate under `#[cfg(test)]`.
