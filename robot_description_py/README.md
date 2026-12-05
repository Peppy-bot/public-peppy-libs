# robot_description_py

The Python bindings of [`robot_description`](../robot_description), for the
Python nodes and the simulation engines. They give each bundled robot model by
its model id, and a robot's description read from its URDF and SRDF with the
same reader as the Rust nodes: its arms with their grippers, its named states,
its cameras, its lidars, its joint limits, its differential base and its
lift. A file the reader refuses raises
the same refusal the Rust nodes give.

## Build and install

The package is a PyO3 extension module that maturin builds for the stable ABI
of Python 3.12 (`abi3`): one build loads on every Python from 3.12. An install
compiles the module from the committed `Cargo.lock` exactly (`locked`), so the
host needs a Rust toolchain (`cargo`). The module does not link libpython: the
Python that loads it supplies the Python API. The bundled models, their
collision meshes included, are compiled into the module.

A consumer pins a commit of this repository:

```
robot_description_py @ git+https://github.com/Peppy-bot/public-peppy-libs.git@<commit>#subdirectory=robot_description_py
```

or, with uv:

```toml
[tool.uv.sources]
robot_description_py = { git = "https://github.com/Peppy-bot/public-peppy-libs", subdirectory = "robot_description_py", rev = "<commit>" }
```

## What it gives

| Name | What it is |
|---|---|
| `model(id)` | The bundled `Model` of a model id, as robot_identity gives it. An id of no model raises `ValueError`, naming the models. |
| `models()` | Every bundled `Model`, in the order of their ids. |
| `Model` | A model's `id`, `urdf`, `srdf`, `digest` and `meshes` (`(file name, bytes)` pairs), `write_to(directory)`, which writes `<id>.urdf`, `<id>.srdf` and `meshes/` for a reader that takes files from disk, and `description()`. |
| `RobotDescription.parse(urdf, srdf)` | The description two files make. A refusal raises `ValueError` with the reader's message. |
| `RobotDescription` | Its `urdf` and `srdf`, its `arms`, `state(group, name)` (a position per joint of the group; `KeyError` for a state the SRDF does not give the group), `cameras`, `root_link`, the URDF's root link and the robot frame, `arm_carrying(link)`, the `Arm` whose chain carries the link (of the joints of every arm, the arm that holds the one nearest above the link, the first in the SRDF's order of two that hold it), or `None` for a link no arm's joint moves, such as one fixed to the root (`KeyError` for a link the URDF lacks), `joint_limits(joint)` (`KeyError` for a joint the URDF lacks), `differential_base()`, the `DifferentialBase` the description gives (`NoDifferentialBase` for one that gives none), `lift()`, the `Lift` the description gives, or `None` for a robot of no lift (`LiftError` for a lift robot_description refuses), `fixed_transforms()`, the `LinkTransform` of every fixed joint, `link_frames_at_zero()`, where each link stands in the root link with every joint at zero, a `LinkTransform` from the root link to the link, the root link first at the identity, then the links below it breadth first, and `transforms_at(positions)`, that of every joint that moves and has a position in the `positions` dict, by joint name, a joint that mimics another standing where its mimic puts it from the followed joint's position. |
| `Arm` | An arm group: `name`, `base_link`, `grasp_link`, `joints` (base to tip) and `gripper`. |
| `Gripper` | A gripper group: `name`, `fingers` and `finger_positions_at(opening)`, the position of every finger joint at an opening fraction by joint name, a finger that mimics another included. |
| `Finger` | A finger's `joint`, `link`, `span`, the `FingerSpan` where the gripper's `closed` and `open` states put the joint, and `mimic`, the `Mimic` it follows, or `None` for a joint that moves of its own. |
| `FingerSpan(closed, open)` | Where a finger joint stands at the gripper's `closed` and `open` states, two finite positions farther apart than robot_description's least finger travel (`ValueError` otherwise, with robot_description's message): `closed`, `open`, `travel`, `position_at(opening)`, the joint's position at an opening fraction, 0 at `closed` and 1 at `open`, and `opening_at(position)`, its inverse. |
| `Mimic(joint, multiplier, offset)` | How a joint follows another, as its URDF `<mimic>` gives it: the `joint` followed, and the finite `multiplier` and `offset` that place it at `multiplier` times that joint's position plus `offset`, which `position_from(leader)` gives (`ValueError` for one that is not finite, with chain_kinematics' message). |
| `LinkTransform` | Where a child link stands in its parent link: `parent`, `child`, `position` (meters) and `orientation`, a unit quaternion `(x, y, z, w)`. |
| `CameraFrame` | A camera's optical frame (+z along the view, +x right, +y down): `name`, `frame`, the link `<name>_optical_frame`, `parent_link`, `xyz`, its origin in the parent link's frame, and `depth_range`, the `DepthRange` the URDF's depth sensor on the frame gives, or `None` for a camera the URDF gives no depth sensor. |
| `DepthRange` | The depths a camera measures, meters along its view: its `near` and `far`. |
| `NoDifferentialBase` | The `ValueError` of a description that gives no differential base, its message robot_description's: `kind`, the rule its wheels break, one of its class attributes `WHEEL_COUNT` (`"wheel_count"`), `WHEEL_AXIS`, `NO_AXLE`, `NO_TRACK`, `AXLE_OFF_ORIGIN`, `WHEEL_SHAPE`, `WHEEL_OFF_AXIS` and `WHEEL_CARRIES`, each the kind's name in lower case, and for `WHEEL_COUNT`, `found`, the continuous joints on the base body that no group of the SRDF holds, and `grouped`, those a group holds, each empty for every other kind. |
| `DifferentialBase` | The two wheels a base drives on, robot_description's: `left`, the `Wheel` further along the robot frame's +y, `right`, and `separation_m`, the distance between the two wheel joints' origins along y. |
| `Wheel` | A wheel of a differential base: `joint`, its continuous joint, `radius_m`, the radius of its link's one collision cylinder, and `width_m`, its length, the width of the wheel's tire. |
| `Lift` | A robot's lift, robot_description's: `name`, its group's, `joint`, its prismatic joint, which moves along +z of the root link's frame, `lower` and `upper`, the joint's lowest and highest positions in meters, `max_velocity`, its fastest speed in meters a second, and `max_effort`, its largest force in newtons, as the joint's URDF `<limit>` gives them, `named_states`, the `NamedState`s the SRDF gives its group by joint position from lowest to highest, and `step_length`, the least spacing between adjacent ones in meters, or `None` on a lift with fewer than two. |
| `LiftError` | The `ValueError` of a description whose lift robot_description refuses, its message robot_description's: `kind`, the rule its lift breaks, one of its class attributes `TWO_LIFTS` (`"two_lifts"`), `ON_A_MOVING_LINK`, `AXIS`, `LIMITS`, `MIMICS` and `SHARED_POSITION`, each the kind's name in lower case. |
| `NamedState` | A state the SRDF gives a lift's group: `name` and `joint_position`, the position of the lift's joint in meters. |
| `JointLimits` | A joint's `lower` and `upper` position limits, the URDF's, unbounded for a continuous joint and 0 and 0 for a fixed one, and its `velocity` and `effort` limits, as the URDF gives them. |
| `READY`, `HOME`, `PARK`, `CLOSED`, `OPEN` | The names of the states the SRDFs give. |

## Testing

```sh
uv sync --group dev
uv run pytest
```

`tests/test_types.py` holds `robot_description_py.pyi` to the module with
mypy's stubtest.
