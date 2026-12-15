# camera_core_testing

What the tests of the camera nodes of the nodes hub share. A node takes it as a
dev-dependency, as it takes [`camera_core`](../camera_core), and both at one
commit, so that the types of the one are the types of the other:

```toml
[dev-dependencies]
camera_core_testing = { git = "https://github.com/Peppy-bot/public-peppy-libs", package = "camera_core_testing" }
```

| Item | What it is |
|---|---|
| `FakeDevice` | a camera's device played in memory, a `camera_core::controls::ControlDevice`: it rounds what is written to it to a multiple of its step, or gives no reading, or refuses the writes of one control, and keeps the writes in their order |
| `assert_refuses!` | asserts that each exposed control gives an error reply with `rejected` and one message, such as a relay whose control slot is vacant or a camera asked for a setpoint its mode does not take |
| `assert_forwards!` | asserts that each exposed control goes to its twin on the response model once, under the camera's name with no robot, and the relay answers the reading of the model's answer |

Each assertion takes the relay's generated members by their modules, and the harness, the
mock of the response model, the timeout, the camera and the expected message
from the test:

```rust,ignore
assert_refuses!(
    harness: harness,
    timeout: TIMEOUT,
    message: NO_RESPONSE_MODEL_MESSAGE,
    set_gain => set_gain::RequestData { value: 10 },
);
assert_forwards!(
    harness: harness,
    model: control,
    camera: CAMERA,
    timeout: TIMEOUT,
    set_gain => set_camera_gain {
        request: set_gain::RequestData { value: 12 },
        answer: control_mock::set_camera_gain::ResponseData::new(10),
        reading: current_value,
        expect: |request: &control_mock::set_camera_gain::Request| assert_eq!(request.value, 12),
    },
);
```

Each expands inside an async test that returns a `Result`. The crate's own tests
run the assertions over a relay played in memory, and
[`camera_core`'s](../camera_core/tests/controls.rs) run `FakeDevice`.
