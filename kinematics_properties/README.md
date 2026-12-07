# kinematics_properties

What the tests over chains share: the [Hegel](https://hegel.dev) generators of their
properties, the tolerance the properties compare at, and the frame of a chain's base that
fixed joints alone carry. [`chain_kinematics`](../chain_kinematics),
[`srs_model`](../srs_model), [`collision_geometry`](../collision_geometry),
[`motion_planning_core`](../motion_planning_core), [`occupancy_map`](../occupancy_map),
[`robot_description`](../robot_description) and [`arm_control_core`](../arm_control_core)
take it as a dev-dependency, beside `hegeltest` for the `#[hegel::test]` attribute:

```toml
[dev-dependencies]
hegeltest = { version = "0.50", features = ["static-engine"] }
kinematics_properties = { path = "../kinematics_properties" }
```

| Item | What it is |
|---|---|
| `angles()` | draws an angle in `[-π, π]`, both ends included |
| `unit_vectors()` | draws a unit vector, uniform on the sphere |
| `rotations()` | draws any rotation: any angle about any axis |
| `configs(limits)` | draws a configuration inside `limits`, bounds included |
| `placements()` | draws a frame on a link: any offset within 0.2 m along each axis, any orientation |
| `on_a_drawn_robot::<P>(tc)` | checks the `ChainProperty` `P` on a drawn robot whose links form one serial chain of 1 to 7 revolute or prismatic joints, `link_0` to `link_{joints}`, then a fixed `TIP` link, each joint placed anywhere, about any axis, with any range, and each link with its own mass |
| `TOLERANCE` | the largest miss a property allows, in metres or radians |
| `fixed_base(chain)` | the frame of `chain`'s base, which fixed joints alone carry: `Chain::base_frame_at` with no mount positions; it panics, naming the mount's joints, on a chain whose mount has a joint that moves |

A generator that only one crate draws from, such as `chain_kinematics`' poses past
a chain's reach or `srs_model`'s arm sides, lives in that crate's
`tests/common/properties.rs`.

`HEGEL_TEST_CASES` sets the cases each property runs, 100 by default.
