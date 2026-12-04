# arm_fixtures

The bundled arm robots as the tests of
[`arm_control_core`](../arm_control_core) and of the backbones on it read
them. A crate of this repository takes it as a dev-dependency by path, and a
node by git:

```toml
[dev-dependencies]
arm_fixtures = { path = "../arm_fixtures" }
```

```toml
[dev-dependencies]
arm_fixtures = { git = "https://github.com/Peppy-bot/public-peppy-libs", package = "arm_fixtures" }
```

| Item | What it is |
|---|---|
| `LEFT`, `RIGHT` | the arms, in place order |
| `V1`, `V2`, `PLATFORM` | the models the tests drive: the two OpenArms, and botshare's platform, whose lift carries an OpenArm v2 |
| `driven(model)` | the model held to a backbone's two arms, on a fixed body or on the platform's lift |
| `description(model)` | the model's bundled description |
| `bundled_arm(model, arm)` | an arm of the model, built from its bundled description |
| `fixed_base(arm)` | where an OpenArm arm's base stands, on fixed joints alone |
| `platform_meshes()` | the directory the platform's collision meshes are written to, once per test binary |
| `platform_lift()` | the platform's lift |
| `POSE_TEST_Q`, `BOTH_HELD` | an in-limit pose of v1's left arm, and where both arms stand in the path tests |
| `measured_at()` | when the tests measure the arms: a time of its own, apart from a node's clock |

A model's posture of a named state is `arm_control_core::robot::postures_of`
over `driven(model)`.
