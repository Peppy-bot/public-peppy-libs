# robot_description

Each robot model of Peppy as two files that every node builds from: its URDF,
which holds its links, joints, limits, inertias and collision geometry, and its
SRDF, which holds its groups, its end effectors, its named states and the pairs
of links whose collisions are disabled. The crate reads the two together and
bundles the models of `models/` by their model id, the id robot_identity
carries.

## The models

Each directory of `models/` is one model, named by its model id, and holds
`<id>.urdf`, `<id>.srdf`, `<id>.capabilities.json5` and, where it holds collision meshes, those meshes
under `meshes/`. Each collision mesh a model's URDF names comes, by its file
name, from the one `meshes/` folder of `models/` that holds a file of that
name, so models that name one mesh read one file: botshare_openarm_v2's arms
and grippers and openarm_v1's torso pieces read openarm_v2's files. A mesh
resolves by its file name alone, whatever path the URDF gives it, and the build
fails on a name that no folder holds or that two folders hold.

| Model id | Robot |
|---|---|
| `botshare_base` | botshare.ai's OpenAMRobot 2.0 base, a differential base of two driven hub-motor wheels and four casters, with an Orbbec Gemini 336L depth camera at its front and an RPLIDAR S3 2-D lidar |
| `botshare_openarm_v2` | botshare.ai's OpenArm-ready platform: the OpenAMRobot 2.0 base with a DOLD Hexalift V4 lift and two OpenArm 2.0 arms with their grippers, a ZED Mini on the lift's carriage, a camera on each wrist, the base's Gemini 336L and RPLIDAR S3 |
| `openarm_v1` | OpenArm v1.0, two seven-joint arms with a parallel gripper each |
| `openarm_v2` | OpenArm v2.0, two seven-joint arms with a two-finger revolute gripper each, two wrist cameras and a chest camera |
| `so101` | SO-101, one five-joint arm with a one-jaw gripper and a wrist camera |

The OpenArm URDFs are Enactic's (`openarm_description`), and their SRDFs start
from Enactic's `openarm_bimanual_moveit_config`, both Apache-2.0. The SO-101
URDF is TheRobotStudio's `so101_new_calib.urdf` (Apache-2.0), with the convex
hull of each part's mesh as its collision mesh, which
`tools/so101_collision_hulls.py` writes. The OpenArm torso uses the eight
collision pieces that `collision_geometry`'s `openarm_torso_pieces` example writes.

`tools/botshare_base.py` generates `botshare_base` from [Botshare's base][platform].
`tools/botshare_openarm_v2.py` expands [`combined_robot.xacro`][combined] with
`arm_package=openarm`, `base_plate=bp000` and `head_pitch=hp30`. It uses the same
base corrections, [Enactic's arms][arms], Botshare's lift stops and
`openarm_v2`'s gripper limits, grasp points and wrist optical frames.
Run either script with `uv run` and `--check` to verify the URDF and SRDF.
The combined generator's `--diff` shows every adjustment to the expansion.

Botshare licenses its software and configuration under MIT and its CAD-derived
URDF, xacro and meshes under CERN-OHL-P-2.0. See the [base notice][platform]
and [upper body licensing][licensing]. Enactic's arms use Apache-2.0.

The simulated Hexalift V4 travels 0 to 0.350 m at up to 0.018 m/s with an
800 N effort limit. [Botshare's datums][datums] give provisional collision
boxes of 0.240 × 0.060 × 0.505 m for the fixed column and
0.2095 × 0.0533 × 0.470 m for the moving stage. The [mass estimates][masses]
assign 9.132 kg to `lift_column_base_link` and 6.721 kg to `lift_carriage_link`.

[platform]: https://github.com/openAMRobot/openamr-platform-sw/blob/69847ab7c9c6cd49b3022dc1a62f86c044ba10ff/NOTICE.md
[combined]: https://github.com/openAMRobot/openamr-upperbody-sw/blob/d351fe1e3e95c695bf817eaeebef8d83a8711318/ros2/src/openamrobot_upperbody_description/urdf/combined_robot.xacro
[arms]: https://github.com/enactic/openarm_description/tree/14ff67b638ff1c738a1b9a6be8aaa5ce5ed2c831
[licensing]: https://github.com/openAMRobot/openamr-upperbody-sw/blob/d351fe1e3e95c695bf817eaeebef8d83a8711318/LICENSING.md
[datums]: https://github.com/openAMRobot/openamr-upperbody-sw/blob/d351fe1e3e95c695bf817eaeebef8d83a8711318/ros2/src/openamrobot_upperbody_description/config/datums.yaml#L71-L103
[masses]: https://github.com/openAMRobot/openamr-upperbody-sw/blob/d351fe1e3e95c695bf817eaeebef8d83a8711318/ros2/src/openamrobot_upperbody_description/config/roadmap_mass_export.yaml#L5-L8

The SRDF of every model gives:

- each arm as a group of one chain from its base link to its grasp link, with
  an end effector whose parent link is the grasp link, and each gripper as the
  group of its finger joints. The group names are the names limb_motion
  addresses the limbs by: `left_arm`, `right_arm`, `left_gripper`,
  `right_gripper` on an OpenArm, `arm` and `gripper` on an SO-101.
- the states `ready` and `home` of each arm, `park` where the arm has one, and
  `closed` and `open` of each gripper ([`states`]).
- the disabled pairs, each with its reason, as MoveIt's setup assistant names
  them: `Adjacent` for two links that one joint joins, or that links with no
  collision geometry alone join between them, `Never` for two links the joint
  limits keep apart, `Default` for two that touch with every joint at zero,
  `Always` for two that touch wherever the robot stands.

A camera the robot carries is a link `<camera>_optical_frame` of the URDF
([`CameraFrame::frame`]), on a fixed joint, in the optical frame of REP-103: +z
along the view, +x to the right of the picture and +y down it. A camera that
measures depth carries a depth sensor in the form of Gazebo's URDF extension, on
its optical frame: the `<near>` and `<far>` of its `<clip>` are the nearest and
the farthest depths it measures, meters along its view ([`DepthRange`]):

```xml
<gazebo reference="chest_optical_frame">
  <sensor name="chest" type="depth">
    <camera><clip><near>0.1</near><far>15</far></clip></camera>
  </sensor>
</gazebo>
```

A 2-D lidar the robot carries is a `gpu_lidar` sensor in the form of Gazebo's URDF
extension, named for the lidar, on the link that is its frame, which hangs on a fixed
joint ([`LidarFrame`]): the `<min>` and `<max>` of its `<range>` are the nearest and the
farthest ranges it measures, meters along its rays ([`LidarRange`]). No two sensors share
a name.

```xml
<gazebo reference="lidar_frame">
  <sensor name="lidar" type="gpu_lidar">
    <lidar><range><min>0.05</min><max>40</max></range></lidar>
  </sensor>
</gazebo>
```

[`RobotDescription::lift`] reads a single prismatic joint in its own SRDF
group, outside the arms and grippers. Its parent is fixed to the root and
the joint moves along the root frame's +z axis. The URDF specifies a finite
range of travel and positive velocity and effort limits. Every link below
the joint moves with the carriage.

A differential base's wheels, as `RobotDescription::differential_base` reads them, are
the URDF's two continuous joints that no group of the SRDF holds, on a link that fixed
joints alone join to the root link, so a continuous joint below a joint that moves, and
an arm's on the base that a group holds, such as Kinova Gen3's `joint_1`, are no wheels.
Each turns about +y in the root link's frame, the left one further along +y than the
right, both on one axle (the same x and z) whose midpoint stands at the root link's
origin in x and y. Each wheel's link holds one
collision cylinder about its joint's axis and centered on it, whose radius is the
wheel's and whose length is the width of its tire, each above 0, and carries no other
link: a link that a wheel carries, such as a hub cap, turns with the wheel, so it hangs
on a link that does not turn.

## Reading a description

```rust
let model = robot_description::model("openarm_v2")?;
let description = model.description();
for arm in description.arms() {
    let ready = description.state(&arm.name, robot_description::states::READY)?;
    println!("{}: {:?} from {} to {}", arm.name, ready, arm.base_link, arm.grasp_link);
}
```

[`RobotDescription::parse`] reads any URDF and SRDF, such as the ones the
attach goal of simulation_robot carries. The reader is strict: an element or
an attribute of the SRDF or of a `<gazebo>` element of the URDF that it does
not read, and a name the URDF lacks, is a refusal ([`DescriptionError`]) that
names it. The URDF's links and joints are held to one tree by the rules of
chain_kinematics, which poses every chain of it.
[`RobotDescription::position_limits`] gives a joint's position limits, the
URDF's, unbounded for a continuous joint and `[0, 0]` for a fixed one, the
limits each [`Arm`] carries. [`RobotDescription::fixed_transforms`] and
[`RobotDescription::transforms_at`] give where each link stands in its parent
link, a [`LinkTransform`] per joint: the fixed joints' for the life of the
robot, and the moving joints' at their positions by joint name, a joint that
mimics another standing where its mimic puts it from the followed joint's
position. [`LinkTransform::frame_transform`] gives one as the transforms
contract carries it, a `frame_tree::FrameTransform` checked as frame_tree checks
each transform it takes, or a [`LinkTransformError`] that names the joint's two
links and the reason; robot_description depends on frame_tree for it.
[`Gripper::finger_positions_at`] gives each finger joint's position at
an opening, for a publisher that holds a gripper's opening alone.
[`RobotDescription::root_link`] gives the URDF's root link, the robot frame,
and [`RobotDescription::arm_carrying`] the arm whose chain carries a link: of
the joints of every arm, the arm that holds the one nearest above the link, the
first in the SRDF's order of two that hold it, and none for a link no arm's
joint moves, such as one fixed to the root.
[`Model::digest`] covers the files `robot_identity` serves. It hashes the URDF,
SRDF and each collision mesh's name and contents with SHA-256.
[`Model::capabilities`] returns the
model's physical capabilities ([`RobotCapabilities`]) merged from
`<id>.capabilities.json5` and its URDF/SRDF description, and
[`Model::directory`] is the directory of `models/` the build bundled the model
from, for a reader on the building machine that takes the files from disk.

The `meshes` feature embeds the collision meshes: [`Model::meshes`] gives them
and [`Model::write_meshes_to`] writes them where a builder of the URDF's
collision geometry reads them, by the file name the URDF gives each
([`mesh_name`]).

Code compiled for the shapes of a robot's arms runs at a description's with
[`on_shape`]: an [`OnShape`] visitor runs at `K` arms of `N` joints each, `D`
joints in all, and a description of no arm, of arms of two joint counts or of a
shape no code is compiled for is refused ([`UnsupportedShape`]). A node compiled
for its own arms holds the table of them, [`NodeArms`]: each arm's name and its
gripper's name, the names its contract slots carry, in place order. It names an
arm by its [`ArmId`] and gives the bundled model a launcher names as a
[`Driven`]: the model, its description, and each arm's joint limits and states,
one value per joint. A model whose arms are not these is refused
([`UndrivenModel`]), naming both and the bundled models whose arms are these. A
node that holds something of its own for each model it drives, such as the
friction constants of its arms, lists them by model id in a [`DrivenModels`]
table, which gives a listed model with what the node holds for it and refuses
any other, naming the listed ones. [`ArmId`] names an arm by its place among
the description's arms, and [`PerArm`] holds a value for each, in place.
[`write_meshes`] writes the meshes a robot_identity answer carries, refusing a
name that is not one file's.

`robot_description_py` gives the descriptions from Python.

## Adding a robot

1. Put its files in `models/<id>/`: `<id>.urdf`, `<id>.srdf`, `<id>.capabilities.json5` and, under
   `meshes/`, the collision meshes the URDF names that no other model's
   `meshes/` holds. A description holds its meshes by file name, so two
   collision meshes of one file name from different paths are refused, and the
   build fails on a name that no folder holds or that two folders hold, and on
   a file that no model names.
2. The URDF is one tree: its links and its joints are each named once, each
   joint is revolute, continuous, prismatic or fixed and names two of its
   links, and the links hang from one root link, every other link on one
   joint. Each arm's grasp link stands at its grasp point, its +z pointing from
   the grasp point away from the hand, so the origin of every link of the
   gripper with collision geometry lies at -z of it; the motion planner
   approaches an item along that +z.
3. The SRDF gives each arm as a group of one chain from its base link to its
   grasp link, with an end effector on the grasp link; each gripper as the
   group of its finger joints, with its `closed` and `open` states, which put
   each finger at one of its joint's limits, a different one each; each arm's
   `ready` and `home` states; and every pair of links whose collisions it
   disables, with its reason.
4. Build: `build.rs` bundles the model by its id with the digest of its
   files, each of its meshes from the folder that holds it, and the crate's
   tests hold every bundled model to the rules above, naming none of them.
5. The generic suites take it with no edit when its arms are one or two of
   five, six or seven joints each, all of one joint count, the shapes
   [`on_shape`] runs at. They check [`models_with_arms`], the bundled models
   with an arm; a model of no arm, such as `botshare_base`, drives no node
   of arms and has no self model. self_collision_model's `tests/models.rs` builds its
   self model, which stands clear at home and checks every pair of bodies but
   the disabled ones, and holds each `Never` pair apart over a grid of the
   joints between the pair's two bodies, which walks a pair of at most three
   such arm joints, and of a joint that carries one of the two and not the
   other, such as a lift, at its limits and midway. The motion planner's model
   tests build its planning model.
6. The self model takes each link with collision geometry on a moving joint
   off an arm's chain as a finger, which the arm's gripper group names, and
   gives each arm its own base link. The motion planner plans an arm whose
   base link stands fixed to the root and whose gripper moves one or more
   fingers, each one link, closing along an axis of the grasp frame.
7. A robot_initializer whose `model` names the id serves it to the robot's
   nodes; the planner and the self model need nothing more. The robot's
   drivers are nodes of their own: a node compiled for its arms lists them in
   a [`NodeArms`] table, and a node that holds constants of its own for each
   model lists the models in a [`DrivenModels`] table.
8. The simulation engines' needs: see sim_robot_core's README.

## Testing

```sh
cargo test --all-features
cargo test
```

The tests hold every bundled model to the rules above: each of its arms with
its `ready` and `home` states, each finger's `closed` and `open` positions at its
joint's limits, the origin of each gripper link with collision geometry at -z
of its grasp frame, its digest, its meshes the ones its URDF names, and its
files in its directory; each bundled model with arms drives a node compiled for its
own arms, and a node's table of the models it drives gives each listed
model. They read botshare_openarm_v2's base, lift and arms, each arm's chain
openarm_v2's joint for joint, and its shoulders at botshare's heights at the lift's
lowest and highest. They
run each shape [`on_shape`] names at its counts, read each disabled pair's
reason back from its name, read each camera's depth range from its depth
sensor, and refuse, by name, every element and attribute the reader does not
read, a `<gazebo>` element that is neither one camera's depth sensor nor one 2-D
lidar, a clip that is not a range of depths, a lidar's range that is not a range of
meters, two sensors of one name, every name the URDF lacks, a link or a joint given twice,
a joint naming a link the URDF lacks, a joint of more than one position, a link
on two joints, joints in a loop, links on no joint beside the root, two meshes
of one file name, a lift off the vertical, on a moving link, of a limit that is no
range of motion or given twice, a mesh of no one folder, a model of other arms and a model
a node's table does not list.
