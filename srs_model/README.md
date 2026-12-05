# srs_model

Kinematics, dynamics and Cartesian planning for a **7-DOF SRS arm** (spherical
shoulder, revolute elbow, spherical wrist): forward kinematics, closed-form
arm-angle inverse kinematics, gravity/Coriolis validation on the real arm, and
the plan of a Cartesian move, a straight line walked by KDL's descent
(`plan_line`). Robot-agnostic: every dimension comes from
the URDF the caller supplies, and a chain that is not SRS is refused at load.
Pure Rust; no hardware, messaging, or async dependencies.

The topology-agnostic half of this lives in
[`chain_kinematics`](../chain_kinematics): the chain, the Jacobian, the damped
resolved-rate step, and the gravity/Coriolis feedforward. What stays here is
what is genuinely SRS; the dynamics are validated here, on this arm, against
KDL reference values (`tests/dynamics.rs`).

## Quick start

```rust
use srs_model::{Arm, ArmAnglePolicy};

let arm = Arm::from_urdf(urdf, "openarm_left_link0")?;
let base = arm.base_frame_at(&[])?;       // no mount joint: the base stands fixed

let posed = arm.at(&base, &q);
let ee = posed.ee_pose();                 // arm base frame
let tau = posed.gravity_torques();        // root frame, payload included

let solution = arm.solve_ik(&target, ArmAnglePolicy::FromSeed, &q)?;
```

## What it does

| | |
|---|---|
| `Arm::at(base, q)` | pose for FK and dynamics, the base at a `BaseFrame`; `&self`, so two configurations compare side by side |
| `Posed::{ee_pose, tip_pose}` | the tool control point, and the wrist before any tool |
| `Posed::{gravity_torques, coriolis_torques}` | feedforward dynamics (the chain's, at seven joints), payload included |
| `Posed::jacobian` | the 6x7 geometric Jacobian and its damped inverse |
| `Arm::solve_ik` | closed-form arm-angle (Shimizu) IK under an [`ArmAnglePolicy`] |
| `Arm::wrist_reach` | the nearest and farthest the wrist center stands from the shoulder within the elbow's limits |
| `Arm::reach_shortfall` | how far a target lies beyond the arm's reach: its wrist center's distance outside `wrist_reach` |
| `Arm::solve_ik_within` | `solve_ik`, or, for a target whose wrist center stands within a tolerance of an edge of its reach, outside or inside it, the same orientation moved into the reach: the end-effector stops within the tolerance of the target |
| `Arm::position_shortfall` | how far a point lies beyond the arm's reach in every orientation: the least `reach_shortfall` of a pose there |
| `Arm::arm_angle` | the arm angle a configuration is already at |
| `Arm::root_ee_pose(base, q)` | the end effector in the root frame, the base at a `BaseFrame` |
| `Arm::rate_step` | one damped resolved-rate step (`chain_kinematics`'s, at seven joints) |
| `Arm::chain` | the arm as a plain serial chain, for the generic laws |
| `plan_line` | the Cartesian plan of a move: the configurations of a straight line's walk, one descent of `chain_kinematics`' KDL search per step, which a caller times and plays as a joint path |
| `Arm::mount` / `Arm::base_frame_at` | the joints that carry the base, such as a lift, and the `BaseFrame` where the base stands at their positions; its `base_pose` and `root_pose` convert between the frames there |

## The redundancy

Seven joints reaching a six-dimensional pose leaves a one-parameter family of
solutions: the elbow sweeps a circle about the shoulder-wrist axis, and its
position on that circle is the **arm angle**. `solve_ik` resolves it by policy -
hold the seed's or take a fixed one - and reports it back on the
[`Solution`].

The feasible arm angles are computed **analytically**, as the exact intervals of
psi that keep every joint in limits, rather than sampled. A sampled sweep misses
narrow feasible bands, and near a workspace edge that is where the answers are.
`tests/psi_completeness.rs` is the standing proof: 3000 seeded targets per side,
zero misses.

## Frames

FK and IK work in the **arm base frame** (the arm's own mounting link). Gravity
and Coriolis compute in the **root frame**, the frame of the URDF's root link,
with gravity along its -Z.
The transform between them is read from the URDF, so for gravity to point the right
way the URDF must carry the tree from its root down to the mount, not just the bare
arm chain.

The joints above the base are its mount, and a `BaseFrame` is where the base stands
at the mount's positions. A mount of fixed joints holds the base at one pose, the
frame `Arm::base_frame_at(&[])` gives once. A mount with a joint that moves, such as
a lift, holds the base where the joint stands: a control tick takes
`Arm::base_frame_at` once from the measured mount, a `Copy` value with no
allocation. Every read that poses the arm takes the frame: `Arm::at`,
`Arm::root_ee_pose`, `Arm::rate_step` and `plan_line`.

```rust
let base = arm.base_frame_at(&[lift_m])?;
let target_in_base = base.base_pose(&target_in_root);
let ee_in_root = arm.root_ee_pose(&base, &q);
let walk = plan_line(&arm, &base, &end_in_root, q);
```

Left and right are two chains in one URDF, selected by base link. The mirror is
re-derived from the geometry, never sign-flipped.

## What it refuses

`ArmModel::from_fk` checks that the chain really is SRS before anything trusts
the closed form: the three shoulder axes concurrent and orthonormal, the three
wrist axes likewise, the elbow axis perpendicular to and intersecting the
shoulder-wrist line, and the tip clear of the wrist centre. A chain that fails
any of them is an `Err`, not an approximation, because the closed form would
otherwise return a pose the arm cannot hold.

## Layout

```
src/
  lib.rs      Arm, ArmAnglePolicy, Solution, the plan types and the re-exports
  model.rs    the SRS model read off the URDF: link lengths, offsets, the frames
  arm.rs      the arm and its posed view: forward kinematics, dynamics, limits, the IK entry
  fk.rs       forward kinematics over the model
  ik.rs       closed-form arm-angle inverse kinematics and its feasible intervals
  line.rs     the Cartesian plan: the walk of a straight line on chain_kinematics' walk_line and KDL search
  error.rs    what can go wrong building an arm
tools/
  kdl_reference.py  the KDL reference tables of tests/dynamics.rs
```

## Testing

```sh
cargo test                                     # unit, round-trip, psi completeness, parity fixture
HEGEL_TEST_CASES=100000 cargo test --release   # every property at 100000 cases
cargo bench                                    # FK, Jacobian, dynamics and IK on the control path
```

The fixture is the OpenArm v1.0 as robot_description bundles it
(`tests/common/openarm_v1.rs`). The kinematics are checked as
[Hegel](https://hegel.dev) properties over drawn configurations, seeds, arm
angles and targets on both arms of the fixture, drawn by the generators [`kinematics_properties`](../kinematics_properties)
shares with `chain_kinematics`. Four suites carry most of the weight:

- **`tests/psi_completeness.rs`** - `FromSeed` solves every reachable target
  from any seed.
- **`tests/round_trip.rs`** - IK inverts FK for every bent elbow and refuses
  every straight-arm pose.
- **`tests/parity.rs`** - a recorded fixture of FK, Jacobians, dynamics, IK
  solutions and damped steps, asserted through the public API only. It is the
  parity gate: a refactor that changes a number fails here rather than on the
  robot. Regenerate deliberately with `SRS_PARITY_REGENERATE=1`, and never to
  make a change pass.
- **Dynamics** are checked against KDL's recursive Newton-Euler reference
  values over the arm's chain with every link below its last joint folded into
  it, so the branched gripper is included, and gravity additionally against the
  potential-energy gradient. `tools/kdl_reference.py` prints those tables in
  the image of the ROS reference harness, which carries KDL's Python bindings,
  from the repository root:

  ```sh
  docker build --quiet ros_reference > /tmp/ros_reference.iid
  docker run --rm --network none --volume "$PWD:/repository:ro" \
      "$(cat /tmp/ros_reference.iid)" bash -c \
      'source /opt/ros/lyrical/setup.bash && python3 /repository/srs_model/tools/kdl_reference.py /repository'
  ```

  FK is cross-checked against `k` (a dev-dependency only) as an independent
  implementation.
