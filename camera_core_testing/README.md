# camera_core_testing

The assertions the harness tests of the simulated camera relays,
`sim_rgb_camera` and `sim_rgbd_camera` of the nodes hub, share. A relay takes it
as a dev-dependency, as it takes [`camera_core`](../camera_core):

```toml
[dev-dependencies]
camera_core_testing = { git = "https://github.com/Peppy-bot/public-peppy-libs", package = "camera_core_testing" }
```

| Item | What it asserts |
|---|---|
| `assert_refuses!` | each exposed control of a relay whose control slot is vacant gives an error reply with `rejected` and the message of the vacant slot |
| `assert_forwards!` | each exposed control goes to its twin on the response model once, under the camera's name with no robot, and the relay answers the reading of the model's answer |

Each takes the relay's generated members by their modules, and the harness, the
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
        answer: control_mock::set_camera_gain::ResponseData::new(12),
        reading: current_value,
        expect: |request: &control_mock::set_camera_gain::Request| assert_eq!(request.value, 12),
    },
);
```

Each expands inside an async test that returns a `Result`. The crate's own tests
run the assertions over a relay played in memory.
