# ROS reference harness

A parity test of this repository checks a library that follows ROS code: it states what
the library guarantees, and the agreement of the library's outputs with those of the ROS
code, within a stated bound, is the evidence. The ROS code runs with ROS 2, in a reference
image: developers run it through `run.sh`, and the parity tests read the outputs that it
wrote.

A parity test reads a **scenario**, an input that the test and the reference both read,
and the **reference output** that the reference wrote for it. The reference outputs are
committed with the digests of them and of their inputs, so the parity tests run in the
routine `cargo test` of each crate, with no ROS on the machine, and fail on an output, a
scenario, a URDF, an SRDF or a mesh that differs from its digest. A change of the digests is a
change of the reference, which `run.sh --check` proves.

| Kind of scenario | Reference | Parity test |
|---|---|---|
| `forward_kinematics` | MoveIt's robot state: the global transform of each link of a chain | `chain_kinematics/tests/ros_reference_forward_kinematics.rs` |
| `chain_collision` | MoveIt's robot model, robot state and robot filter: the links with collision geometry that a chain carries and the center MoveIt grows each of their bodies about, the global transform of each carried link, whether each probe point lies inside the links' bodies (a convex mesh for a mesh, the primitive itself for a box, a cylinder or a sphere) grown by a padding, and the collision spheres that CHOMP's collision checker places on each carried link, its bodies grown by each sphere padding | `collision_geometry/tests/ros_reference_chain_collision.rs` |
| `self_distance` | MoveIt's FCL collision environment: the signed distance between the collision meshes of each pair of links | `self_collision_model/tests/ros_reference_self_distance.rs` |
| `path_timing` | MoveIt's time-optimal trajectory generation (TOTG): the blended path through waypoints at a maximum deviation, and its time-optimal duration under velocity and acceleration limits, or its refusal of a path that turns back | `control_core/tests/ros_reference_path_timing.rs` |
| `planning` | OMPL's geometric planners, in a real vector space measured as MoveIt measures a joint group, the bridge's: the status of each plan through worlds of box obstacles, and for every planner but PRM its ending, its path and the path's simplification | `ompl_bridge/tests/ros_reference_planning.rs` |
| `occupancy` | MoveIt's point cloud updater: the log-odds of every voxel of MoveIt's occupancy map after a sequence of point clouds, with a sphere cut out as the robot's own body | `occupancy_map/tests/ros_reference_occupancy.rs` |
| `amcl_global_localization` | Nav2's AMCL global localization in karto's grid of a drawn room's map scans at their poses: the `amcl_pose` it publishes after each scan of a drive through the room, the mean of the filter's heaviest cluster and the covariance of the whole filter, every draw on `drand48` seeded by the search (`tools/draw_amcl_global_localization.py` writes it) | `mapping_core/tests/ros_reference_amcl_global_localization.rs` |
| `laser_projection` | pointcloud_to_laserscan: the 2-D scan of each point cloud with no target frame, the range of the nearest point of each bearing's bin among the points inside a height band and range limits | `mapping_core/tests/ros_reference_laser_projection.rs` |
| `map_export` | Nav2's map saver: the bytes of the image and the text of the description that `nav2_map_server::saveMapToFile` writes of each occupancy grid as a trinary map, at the thresholds its caller leaves it, and map_server's loader (`nav2_map_server::loadMapFromYaml`) on those files: the size, resolution and origin of the grid it loads, and the SHA-256 digest of its cells, which repeat the scenario's (`tools/draw_map_export.py` writes it) | `mapping_core/tests/ros_reference_map_export.rs` |
| `arm_planning` | MoveIt's planning pipeline with the OMPL planner the scenario names, RRTConnect for `rrt_connect` and RRTstar for `rrt_star`, its default request adapters and the response adapters AddTimeOptimalParameterization and ValidateSolution, the path it answers refined by MoveIt's CHOMP where the scenario's refiner is `chomp`, as the CHOMP refinement reference refines one, on scenes of an arm of OpenArm v2, or of both its arms planned as one group, the fingers of each gripper checked with its arm, among boxes of voxels as an octomap, or among collision objects of each shape kind, or of SO-101's arm among collision objects, a group under six joints searching with `position_only_ik`, a hand holding a cube, attached with its gripper as its touch links, in some of them; a plan of a group that holds every arm of the robot, both of OpenArm v2's arms or SO-101's arm, checks every pair of the robot's own links but those its SRDF disables: MoveIt's answer to each scene, planned to the goal state itself or to a pose or a position of each grasp point in the robot frame or in a link of an arm, a frame MoveIt places where each state it judges puts it, which MoveIt's KDL inverse kinematics reaches, its search ended by passes (rule 2), of each arm for a plan of both, whose goal MoveIt samples from the union of the arms' samplers, built in the order of the arms' names (rule 2), and MoveIt's collision check, smallest distances, to the scene and, where the plans check pairs, between the robot's own bodies, whether its kinematic constraints of the goal hold at the path's last waypoint, each in its frame, and length along its path and along motion_planning_core's, which the scenario carries, and of each path rounded by MoveIt's time-optimal path at the scenario's corner tolerance, its turning and its bending, the integrals of its curvature's norm and squared norm over its length, and its duration, timed by MoveIt's time-optimal trajectory at each joint's bounds (`tools/draw_arm_planning.py` writes it, with the answers and the search budget of `motion_planning_core`'s example `plan_arm_scenes`, and with `--episodes` the scenes of episodes recorded in simulation, which the example `scenes_from_episodes` makes, with `--objects` the scenes among collision objects, with `--poses` the scenes whose goal is a pose of the grasp point, with `--both-arms` the scenes of both arms, to a pose of each grasp point with `--poses`, with `--robot so101` SO-101's scenes, to what `--goal` names, and with `--hand-frame` the scenes of both arms whose constraints name the arms' links: the left hand's goal and orientation in the right hand's frame, and the right hand's orientation in its wrist link's frame) | `motion_planning_core/tests/ros_reference_arm_planning.rs` |
| `planning_scene` | MoveIt's planning scene, its FCL collision environment, its path check and its octomap updater's shape mask: the objects, the attached objects and the allowed pairs that name an object after calls of motion_planning's scene members, as MoveIt's planning scene message holds them, the scenario's voxels its octomap from the start; at each configuration the signed distance of each pair of a link or an attached object and an object or the octomap, and of an attached object and a link it may not touch, with whether one body of a pair FCL finds apart lies wholly inside the other's closed mesh; the waypoints of each path of the arm that MoveIt's path check (`PlanningScene::isPathValid`) finds invalid, the rest of the robot standing still, and its dense probe of the path, a state every 1e-3 rad, whether a state is in collision and how far the arm stands from the objects and the octomap, and both again with the robot's links padded by the scenario's path padding; and whether each probe of the scenario lies inside an object the calls leave standing, grown by each padding as the shape mask grows it | `motion_planning_core/tests/ros_reference_planning_scene.rs` |
| `orientation_constraints` | MoveIt's kinematic constraint under rotation-vector tolerances about the axes of the target: whether a link at each configuration keeps each target within a box of tolerances inside a contract's `tolerance_rad` and within one around it (`tools/draw_orientation_constraints.py` writes it) | `motion_planning_core/tests/ros_reference_orientation_constraints.rs` |
| `cartesian_paths` | MoveIt's Cartesian interpolator, as move_group's compute_cartesian_path service runs it at its precision's defaults, with MoveIt's KDL as the inverse kinematics, its search ended by passes (rule 2), on cases of an arm of OpenArm v2 among boxes of voxels as an octomap and collision objects, each state held clear of them by the service's validity check where the case avoids collisions, the robot's links padded by the scenario's clearance: the fraction of each path, and the link's pose and the joints at each of its states (`tools/draw_cartesian_paths.py` writes it, with the answers, the step and the search budget of `motion_planning_core`'s example `cartesian_scenes`) | `motion_planning_core/tests/ros_reference_cartesian_paths.rs` |
| `chomp_refinement` | MoveIt's CHOMP optimizer (`chomp::ChompPlanner` of chomp_motion_planner) at the parameters MoveIt's CHOMP plugin loads by default, its initial trajectory the scene's input path (`fillTrajectory`), in a diff of the scene in MoveIt's hybrid collision environment, as the plugin plans, on scenes of an arm of OpenArm v2 among boxes of voxels as an octomap: CHOMP's error code, its path of 101 waypoints where its optimizer ran, and MoveIt's collision check, the robot's links padded by the scenario's clearance, smallest distance to the scene and length along CHOMP's path and along the input path, each straight between its waypoints, and along `motion_planning_core`'s CHOMP refinement of it with its corners rounded as MoveIt's time-optimal trajectory generation rounds them, with each path's turning, bending and duration as arm planning measures them, the input path the one `motion_planning_core`'s RRTConnect plans through the scene, which the scenario carries with our refinement (`tools/draw_chomp_refinement.py` writes it, with the paths and the probe spacing of `motion_planning_core`'s example `plan_arm_scenes`) | `motion_planning_core/tests/ros_reference_chomp_refinement.rs` |
| `room_dataset` | slam_toolbox, which maps a room in synchronous mode and localizes in the saved map, and Nav2's AMCL, which localizes globally in it, on the 2-D scans that pointcloud_to_laserscan projects from the depth frames of a TUM RGB-D sequence, with odometry made from its ground truth and seeded noise, or on the scans cast on a lidar drive (Lidar drives), which the references take with every ray at its scan's stamp, with odometry made from its route and seeded noise: the statistics of each seed's run, scored by `ros_reference::metrics`. A local-only kind | `mapping_core/tests/ros_reference_room_dataset.rs`, and `ros_reference/tests/ros_reference_room_dataset.rs`, which checks the numbers of `reports/ROBOTCTRL-60.md` |
| `transform_lookup` | tf2's buffer (`tf2::BufferCore` of geometry2 0.45.10), which takes the scenario's transforms in order, a static transform as tf2_ros's static broadcaster sends it, with every static transform sent before it: whether it takes each transform, and its answer to each lookup and to each lookup through a fixed frame (its advanced `lookupTransform`), the source frame's transform in the target frame and the time it holds at, or the exception it throws, on a drawn tree of static and moving transforms and on a few steps for each rule of the buffer (`tools/draw_transform_lookup.py` writes them) | `frame_tree/tests/ros_reference_transform_lookup.rs` |
| `smac_2d` | Nav2's Smac 2D planner: on a cost grid, the path of each start and goal by `SmacPlanner2D::createPlan`'s steps at a goal tolerance of 0, with its smoother off and smoothed at an iteration bound, or the failure it throws | `navigation_core/tests/ros_reference_smac_2d.rs` |
| `path_through_poses` | The loop of Nav2's planner server that plans through poses (`PlannerServer::computePlanThroughPoses` of nav2_planner 1.5.2), transliterated in the reference program over the Smac 2D reference's planners: on a cost grid, the path from each start through its goals, a leg to each goal by `SmacPlanner2D::createPlan`'s steps, the first from the start and each later one from the last pose of the path so far, the legs joined with the pose where two meet held once, with the smoother off and smoothed at an iteration bound, or the failure that ends the plan with the leg it ends at. The kind shows that the library's join and this transliteration give the same path over Smac's packaged search and smoother; it does not run Nav2's planner server | `navigation_core/tests/ros_reference_path_through_poses.rs` |
| `passed_poses` | Nav2's RemovePassedGoals node (nav2_behavior_tree 1.5.2), loaded from its packaged library and ticked in a tree of that node alone, with the base's pose in tf at each tick: the number of goals it leaves after each tick, the last of the scenario's goals | `navigation_core/tests/ros_reference_passed_poses.rs` |
| `goal_nearby` | The branch of Nav2's default trees that keeps a path: its IsGoalNearby and TruncatePathLocal nodes (nav2_behavior_tree 1.5.2), loaded from their packaged libraries, each ticked in a tree of that node alone, TruncatePathLocal at the trees' values, with the base's pose in tf and the tick's path on the blackboard at each tick, a path other than the tick before's as a new plan; and ValidatePath's search of the truncated path for the pose nearest the base (`IsPathValidService::findClosestPointIndex` of nav2_planner 1.5.2), transliterated in the reference program: at each tick, whether IsGoalNearby finds the goal near, the index of the pose it found, the index where the truncated path starts and the index where ValidatePath's check starts | `navigation_core/tests/ros_reference_goal_nearby.rs` |
| `path_progress` | The distance left along a navigation's path that Nav2's navigators give in their feedback (`NavigateThroughPosesNavigator::onLoop` of nav2_bt_navigator 1.5.2), transliterated in the reference program over the packaged functions of nav2_util 1.5.2 it calls, for one navigation from its start: at each tick, with the tick's path or none and the base's pose, the index of the segment the distance runs from and the distance, or none with no path. It does not run Nav2's navigator | `navigation_core/tests/ros_reference_path_progress.rs` |
| `inflation` | Nav2's inflation layer: the costs of a grid inflated around its lethal cells for a footprint padded as Costmap2DROS pads it, over the whole grid, the padded footprint, and the inscribed radius it takes from it | `navigation_core/tests/ros_reference_inflation.rs` |
| `obstacle_projection` | Nav2's obstacle layer: the lethal cells of the points of a depth frame in a height band, from one observation source with clearing off, after it clears the cells under a padded footprint at a base pose, and the points in the grid's frame as it transforms them | `navigation_core/tests/ros_reference_obstacle_projection.rs` |
| `global_costmap` | A Nav2 global cost map of a static, an obstacle and an inflation layer: the costs after one update at a base pose, with a saved map that map_io reads as a trinary map, the points of a depth frame and a padded footprint the obstacle layer clears under, and the map and the points as the layers read them | `navigation_core/tests/ros_reference_global_costmap.rs` |
| `velocity_smoother` | Nav2's velocity smoother in open loop with the axes scaled together: the velocity each cycle of its timer publishes, or that it publishes none, for setpoints and cycles at their own times on the node's clock | `control_core/tests/ros_reference_velocity_smoother.rs` |
| `pure_pursuit` | Nav2's regulated pure pursuit as its controller server runs it with the feasible path handler, the simple goal checker and the simple progress checker: at each step of a base along a plan on a cost grid, after each speed limit the controller takes before the step through its `setSpeedLimit`, the pruned plan, by the index in the plan of the pose the path handler found and its count of poses, the checkers' verdicts, and the command or the exception that ended the step | `navigation_core/tests/ros_reference_pure_pursuit.rs` |
| `controller_server` | The cycle of Nav2's controller server (`ControllerServer::computeControl` of nav2_controller 1.5.2) with the rule that ends a follow, transliterated in the reference program over the pure pursuit reference's plugins: on a pure pursuit scenario's cost grid, footprint and plugin parameters, the follow of that scenario's plan, or of the scenario's own, from the time it starts, each step's record as the pure pursuit kind gives it, up to the step that ends the follow, and how the follow ends: at a goal reached, at a failed progress check, at a step with no valid command, at once with a failure tolerance of 0 and once none has been valid for longer than a tolerance above 0, or not within the scenario's steps. It does not run Nav2's controller server | `navigation_core/tests/ros_reference_controller_server.rs` |
| `collision_monitor` | Nav2's collision monitor with the base's footprint in approach mode, a contact at one point, and one point cloud source stamped at its arrival: the action it takes and the velocity it allows for a velocity and the newest cloud, points at the centers of a grid's cells, which the stop under test reads as a source's newest points, or a depth frame's points, or for no cloud or a stale one | `navigation_core/tests/ros_reference_collision_monitor.rs` |
| `vector_object_mask` | Nav2's vector object server (nav2_map_server 1.5.2): the map it draws of polygons, filled, in their order, at a resolution and a default value, by its default overlay, SEQ, grown to the polygons' bounds: its size, its resolution in single precision, its origin and its values, every coordinate a whole number of 2^-6 m | `navigation_core/tests/ros_reference_vector_object_mask.rs` |
| `keepout_filter` | Nav2's keepout filter (nav2_costmap_2d 1.5.2) in a layered cost map of a grid's costs, with a mask in the grid's frame or in a frame the grid's lies in, its override of lethal costs on or off: after updateBounds at the base's pose and the filter's process over the whole grid, whether the base stands on a lethal mask cell and the grid's costs | `navigation_core/tests/ros_reference_keepout_filter.rs` |
| `speed_filter` | Nav2's speed filter (nav2_costmap_2d 1.5.2) with absolute limits on a speed mask, its path lookahead on or off: the limit after each update, a new path, one of the scenario's paths by its index, or none, the base's pose and its measured speed, the one odometry message of the smoother's window | `navigation_core/tests/ros_reference_speed_filter.rs` |
| `diff_drive_odometry` | The odometry of ros2_controllers' diff drive controller: the pose and the velocity after each update from the wheel positions at a fixed period | `control_core/tests/ros_reference_diff_drive_odometry.rs` |

## Layout

| Path | What it holds |
|---|---|
| `scenarios/` | One JSON file per scenario. Its `kind` names the reference that runs on it. The grid, the costs and the plan of a pure pursuit scenario, and each path of a path progress scenario, take `{"planned_by": <name>}` in place of their value: the grid and the costs of the path through poses scenario `<name>`, and the smoothed path of its first plan, which the reference of that scenario writes in the same run. |
| `drives/` | The lidar drives that room dataset scenarios name, each a lidar, the walls of a room and a timed route through it (see Lidar drives). |
| `robots/` | The model directories of the robots that the tools draw for scenarios, each in robot_description's layout, its URDF, its SRDF and its meshes: `primitive_arm/`, an arm of 7 joints dressed in boxes, cylinders and spheres and in `meshes/wedge.stl`, turned about its origin. A scenario that poses a robot names its model directory as its `description`: `robot_description/models/<model id>` for a robot model of the repository, or a directory of `robots/`. |
| `reference/` | The reference output of each scenario, under the scenario's file name; `SHA256SUMS`, the SHA-256 digest of each output; and `INPUTS.SHA256SUMS`, the SHA-256 digest of each file of the repository that an output depends on, by its path from the repository root: each scenario and the files it names, which the reference program lists as it reads them, and the sources of each local-only kind, which the statistics program adds. Every number of an output is a JSON number, the shortest decimal that reads back to the reference's own bits. |
| `packages-amd64.txt`, `packages-arm64.txt` | The version of every package of the reference image, on each architecture. |
| `reference_programs/` | The reference program `ros_reference`: one function per kind of scenario; and its plugins of MoveIt's base classes, which `moveit_plugins.xml` names to pluginlib, in the package that `package.xml` names. `amcl_map_cspace.cpp` is a changed copy of a file of Nav2's AMCL, under the GPL-3.0-or-later, as section 3 of AMCL's LGPL-2.1-or-later lets code copied into a program be; the copy carries the upstream notice, changed to name the GPL, with the notice of its changes, and `LICENSE-GPL-3.0` holds the GPL's text. |
| `src/` | The Rust crate `ros_reference`: one module per kind of scenario, which lists the scenarios of the kind and reads each with its reference output, checked with the scenario and the files it names against their digests, for the parity test. |
| `tools/` | The scripts that write the scenarios, one per kind, with the robots they draw, each run as `uv run ros_reference/tools/<script>.py`, which builds this repository's `robot_description_py` into the script's environment, and `drawing.py`, what they share: the paths, the generator of each scenario's draws, the `--drawn` option, the model directory of each robot the scenarios pose, its parsed URDF, its arms and the limits of its joints as `robot_description_py` reads its URDF and SRDF, the links of an arm's chain and of its gripper, the finger joint of a gripper that moves of its own, the configurations of a chain, the origin of a URDF element, the bounds of a link's collision elements, a rotation drawn uniformly, the constants of a Rust file, the running of an example of `motion_planning_core`, `write`, which writes a scenario, and `write_input`, which writes a file that scenarios name. |
| `Dockerfile`, `CMakeLists.txt`, `ros-snapshots.asc` | The reference image and the build of the reference program and its plugins in it. |
| `run.sh` | Runs the reference of every scenario in the reference image. |
| `datasets.txt`, `NOTICE`, `LICENSE-GPL-3.0` | The datasets that the local-only kinds read, one archive a line: its SHA-256, its address and the name by which a scenario names it; the attribution of their data and the notice of `reference_programs/amcl_map_cspace.cpp`; and the text of that file's license. |
| `reports/` | The reports of the spikes that the harness runs, each checked against the outputs it cites. |

## Running the references

```sh
ros_reference/run.sh             # writes what the reference image gives
ros_reference/run.sh --check     # fails when that differs from the committed files
ros_reference/run.sh --datasets  # runs the local-only kinds too, in either mode
ros_reference/run.sh --jobs 4    # runs at most 4 references at once, in either mode
```

The script builds the reference image for the architecture of the host, and runs the
reference program on each scenario in it, each scenario in a container of its own, at most
`--jobs` of them at once, as many as the CPUs `nproc` counts without it, so a run takes
about the time of its longest scenario, or of a mapping scenario and the longest scenario
that localizes in its map. A scenario that names another by `map_scenario` or by
`planned_by`, in itself or in the scene it names, starts once the reference of that one has
ended. It prints the run time of each reference as it
ends, and the output of a reference that fails. It runs the image by the id that its build
gives, so each checkout runs the image of its own files, and `docker image prune` removes
the images of earlier builds. It names each container that it starts
`ros_reference-<checkout>-<digest>-<step>`: the checkout's path, each character outside
letters, digits, `_`, `.` and `-` written as `-` and its leading dashes dropped; the first
12 hexadecimal digits of the SHA-256 of that path, which tell apart paths that the
rewriting makes alike; and the step, `reference-<scenario>`, the scenario's file name
without `.json`, or `digests`. A run holds an flock on `target/run.lock` of the harness
from start to end, through a descriptor that the processes it starts inherit, and refuses
to start while another run holds it or a container of its names exists; the kernel
releases the lock when the run and those processes end, however they end. When it starts,
it takes the digest of each file of the checkout outside `.git` and the `target/`
directories: `INPUTS.SHA256SUMS` holds those digests of the files that the outputs it
writes depend on, and the run fails, naming the file, when one of them differs from its
digest at the end. When it exits, on an error or on SIGTERM as well, it removes the
containers that it started and its scratch directory. On a host without the base image,
the build fetches about 751 MB on amd64 (the base image, 341 MB; the apt indexes, 54.7 MB;
and 355 MB of packages) and about 708 MB on arm64 (326 MB, 55.3 MB and 327 MB), and the
image takes about 3.7 GB of disk on amd64 and 2.6 GB on arm64. The reference outputs and
their checks run on the developer's machine; the Tests workflow runs the parity tests on
the committed outputs.

The host runs bash 5.1 or later and a container engine as the `docker` command: Docker, rootful or
rootless, with buildx (its default builder or one of the docker-container driver) or with
its legacy builder; or Podman, rootful or rootless, which names itself in
`docker --version`, as the podman-docker package installs it. The container writes its
outputs as the user who runs the script. Both mounts carry `:z`, so on a host with SELinux
the host relabels the whole checkout for containers to share, and the checkout must be
one that the user lets containers read. On arm64, the host runs cargo too, and builds
each crate that holds a parity test with the system libraries that its README names. The
host also runs flock and sha256sum, which hold the run's locks and take the digests of the
checkout. With `--datasets`, it also runs curl and tar, which fetch and extract the
datasets, and cargo, which scores the runs of the local-only kinds.

On an amd64 host, `run.sh` writes `reference/`, with its `SHA256SUMS` and
`INPUTS.SHA256SUMS`, and `packages-amd64.txt`, and `run.sh --check` fails when a file
differs from what the image gives, and prints each differing line. The outputs of the
image reproduce bit for bit on every amd64 host; the statistics of the local-only kinds,
which the host computes, can change with the host's glibc, as rule 3 says. Of the
libraries that the reference program loads, libc and libm alone hold IFUNCs, the functions
that glibc resolves by CPU feature, and the selectors of glibc 2.43's math functions read
FMA, FMA4, AVX, AVX2 and SSE4_1 (libm) and SSE4_1, FMA, AVX2, AVX512F and AVX512DQ
(libmvec). `run.sh` runs the reference program with `GLIBC_TUNABLES=glibc.cpu.hwcaps=` set
to mask all of them, with SSSE3, SSE4_2, POPCNT, BMI1, BMI2, LZCNT, MOVBE and AVX512BW,
CD, VL, ER and PF, so glibc runs the SSE2 variants of the math functions, of baseline
instructions alone, on every amd64 host. glibc 2.43 also masks CMOV, CX8, SSE2, HTT, IBT,
SHSTK, RTM, ERMS, XSAVE, XSAVEC and OSXSAVE by name; no math selector reads them, and the
mask leaves them.

On an arm64 host, `run.sh` writes `packages-arm64.txt`, and `run.sh --check` fails when it
differs from what the image gives. After the write or the check, both run each parity
test, `tests/ros_reference_*.rs` of each crate, on the outputs of the arm64 image, which
the environment variable `ROS_REFERENCE_OUTPUTS` names to the test, and fail when a test
does. The committed reference outputs are those of the amd64 image, and tests compare bits
on amd64 alone, but for the occupancy test, which rule 4 describes. The planning parity
test also reads the committed outputs on arm64, and compares each simplification and each
path of RRT* with them within its bound.

## Recorded episodes

`tools/draw_arm_planning.py --episodes <directory> --launcher <fragment>` reads episodes
of OpenArm v2 recorded in simulation, one plan request of an arm each: each subdirectory
of `<directory>` that holds an `episode.json`. A stamp is in seconds on the clock of the
robot's messages, and a pose is a `position` in meters and an `orientation`, a unit
quaternion [x, y, z, w], in the robot frame unless the member says otherwise.

| Member of `episode.json` | What it holds |
|---|---|
| `index` | The episode's number; the scene's seed is it plus one. |
| `arm` | The planned arm's limb name, `left_arm` or `right_arm`. |
| `start` | The arm's measured joints at the request, in radians. |
| `goal` | The request's pose goal: `link`, the arm's grasp point; `position`; `orientation`; `tolerance_m`; `tolerance_rad`. |
| `camera` | The depth camera as the motion planner reads it: `color_in_robot`, the pose of its color optical frame; `depth_in_color`, the pose of its depth optical frame in the color one; `intrinsics`, its depth stream's `width`, `height`, `fx`, `fy`, `cx`, `cy`, `distortion_model`, `distortion`, `depth_model`, and `min_depth_m` and `max_depth_m`, the depths it reports, which the planner takes as the mesh filter's clipping planes; `depth_unit`, the meters of a sample step; and `align_mode`. |
| `limb_states` | Each limb_states message of the recording: `at`, its stamp; `joints`, each arm's joints by limb name; `openings`, each gripper's opening by gripper name. |
| `frames` | Each depth frame that the planner's map took in between the recording's clear of the map and its plan request: `at`, its stamp; `encoding`, `z16`; `width`; `height`; `align_mode`; and `samples`, the file of its samples, little-endian u16, relative to the episode's directory. |

Its other members are for the reader. `motion_planning_core`'s example
`scenes_from_episodes` turns each episode into a scene in the map of the planner's
arguments that the launcher fragment gives, and names each episode it drops and why.

## Rules

1. A reference runs in the reference program's process. A reference with a plain C++ API
   is called directly. A reference that reads its parameters from a ROS node creates that
   node in the reference program's process, sets the scenario's parameters on it, and
   calls the reference on the program's own thread. It initializes rclcpp with ROS
   logging unconfigured: configuring it creates a log directory in the home directory,
   and the container runs as the host's user, whom the image may give none. The CHOMP
   refinement reference, and the arm planning reference for the refiner `chomp`, call
   CHOMP's planner directly, each scene on a thread of its own (rule 2): MoveIt's planning
   pipeline refines no OMPL path by CHOMP in moveit2 2.15.2. With `planning_plugins:
   [ompl_interface/OMPLPlanner, chomp_interface/CHOMPPlanner]` and
   `chomp.trajectory_initialization_method: fillTrajectory`, every plan fails with "No
   input trajectory specified": `ChompPlanner::solve` reads its input path from the
   response it is given (chomp_planner.cpp:151-157), and `CHOMPPlanningContext::solve`
   gives it an empty one (chomp_planning_context.cpp:55-58). So the references call
   `ChompPlanner::solve` with a response that holds the input path, at the parameters of
   the plugin's `loadParams` (chomp_interface.cpp:55-88), on a diff of the scene in the
   hybrid collision environment, as the plugin builds it (chomp_plugin.cpp:94-95). The
   references run the packaged ROS code with one function replaced: the program carries its
   own copy of `map_update_cspace` of Nav2 1.5.2's AMCL
   (`reference_programs/amcl_map_cspace.cpp`), which sets the distance of each occupied
   cell that the packaged function queues and leaves unset. The packaged function orders
   its queue by that uninitialized memory, which is undefined behavior; the copy orders it
   by the map alone.
2. A reference gives the same output on every run: the container has no network and one
   OpenMP thread, OpenBLAS runs the kernels of the architecture's baseline CPU
   (`OPENBLAS_CORETYPE`), every random generator of a reference is seeded from its
   scenario, and a search ends on an iteration bound that the scenario gives. A reference
   whose nodes run threads of their own runs each run in a process of its own and calls
   the nodes' callbacks on its own thread, with no executor spinning a node of the
   reference, each node's clock set to each input's stamp, its transforms put in its tf
   buffer at those stamps, and its solver on one thread. MoveIt's samplers draw from
   generators of random_numbers that they construct by its default constructor, which
   random_numbers seeds from the clock; the reference program defines that constructor and
   exports it, so MoveIt's libraries construct their generators through it, and the arm
   planning reference seeds them from each scene, the Cartesian paths reference from each
   case, and std::rand, which KDL's step off a singularity draws from through Eigen.
   MoveIt samples the goal states of a pose goal on a thread of its own: the OMPL planner's
   context starts its goal sampler, a ConstrainedGoalSampler, when it is made, and the
   sampler adds goal states until it holds max_goal_samples of them, has made
   max_goal_sampling_attempts attempts, or the planner has a solution (moveit2 2.15.2
   constrained_goal_sampler.cpp:96-111), while the planner takes each new goal state as it
   runs (OMPL 2.0.2 RRTConnect.cpp:252-269). So the arm planning reference runs the plugins
   of the pipeline, its request adapters, the OMPL planner's context and its response
   adapters, in the pipeline's order (planning_pipeline.cpp:251-374), and for a pose goal it
   waits until the context's goal sampler ends before the context solves. The planner then
   starts with every goal state the sampler added, in the order it added them, as on a
   machine whose inverse kinematics answers at once, and the goal sampler's thread builds
   its generator before the planner's thread builds its own, so their seeds follow one
   order. MoveIt builds the goal sampler of a pose goal of both arms from a sampler of each
   arm, in the order of the arms' JointModelGroups' addresses
   (constraint_sampler_manager.cpp:332, joint_model_group.hpp:106), which follows the heap's
   layout, and each arm's sampler builds its generator when it is built. So the OMPL planner
   loads the reference program's constraint sampler allocator
   `ros_reference/UnionInNameOrder` through the node's `constraint_samplers` parameter
   (`reference_programs/union_in_name_order.cpp`), which builds that union of the arms'
   samplers with the arms in the order of their names. KDL's search, of a goal state or of a
   step of a Cartesian path, descends from its seed, then from configurations it draws,
   until a descent converges to a configuration its caller accepts or its timeout, a clock,
   runs out (kdl_kinematics_plugin.cpp:369-409). So the references load KDL's plugin as
   `ros_reference/PassBoundedKdl` (`reference_programs/pass_bounded_kdl.cpp`), which runs
   each descent as KDL's search of one attempt, draws each later start as KDL draws it, and
   starts no descent once the search's descents have made the scenario's `ik_search_passes`
   passes of KDL's descent loop, which load_kdl hands the plugin as each arm's kinematics
   parameter of that name: motion_planning_core's search budget, chain_kinematics'
   `SEARCH_ITERATIONS`, KDL's default timeout over the mean time of a pass in the reference
   image, which the examples `plan_arm_scenes` and `cartesian_scenes` answer into the
   scenario and the parity tests hold equal to the constant. A search of another timeout
   makes those passes for each default timeout it holds: one of a timeout of 0, KDL's search
   of one attempt, makes one descent, and one of twice the default timeout, which MoveIt's
   PoseModelStateSpace runs on a step that one attempt does not solve (moveit2 2.15.2
   pose_model_state_space.cpp:241-245), makes twice the passes. KDL reports the passes of a
   descent only in its debug line "Result <code> after <i> iterations" (:493-494), which the
   plugin reads from KDL's logger. A search then gives the same answer on every machine.
   CHOMP's stochastic descent draws from the generator rsl gives its
   thread (chomp_optimizer.cpp:568), which the thread's first call of `rsl::rng` seeds and a
   later seeded call refuses, so the CHOMP refinement reference, and the arm planning
   reference for the refiner `chomp`, run CHOMP on each scene on a new thread whose first
   call seeds it from the scene. CHOMP ends on its iterations or on its time limit, 10 s,
   a clock: on each committed scene it ends after its first iteration, whose trajectory its
   check finds clear mesh to mesh (chomp_optimizer.cpp:368-377), within 0.14 s of its
   start, and answers the trajectory of least cost it walked (chomp_optimizer.cpp:507),
   there the input path at CHOMP's waypoints.
3. A comparison that is statistical by nature, a sampling planner's against another's,
   runs over a drawn set, locally: draw the set with the `--drawn` option of the kind's
   script, run `run.sh`, and run the crate's parity test with `cargo test -- --ignored`,
   which holds the statistical test; the pull request states its tally at its head. For
   arm planning, a set of recorded episodes (see "Recorded episodes") runs the same way:
   `tools/draw_arm_planning.py --episodes <directory> --launcher <fragment>` writes their
   scenes in place of the drawn ones, each the map the motion planner of the launcher
   fragment builds of the episode's depth frames, its measured start, and a goal
   configuration drawn for its pose goal. The arm planning script's `--planner rrt_star`
   plans each scene with RRTstar, its `--refiner chomp` refines each path by CHOMP,
   MoveIt's and this crate's, and its `--planning-time <seconds>` ends MoveIt's plans
   on that time alone, their allowed planning time, and motion_planning_core's
   `rrt_connect` plans on that time or the iteration bound, whichever comes first, as the
   robot runs (its
   motion planner's launcher fragment bounds a plan by `max_iterations`); a set planned so
   gives other paths on each run, and runs locally, never committed. Its
   `--min-clearance <meters>` plans at that clearance: motion_planning_core's
   `min_clearance_m`, and the padding of each of MoveIt's links against the octomap and
   the objects, the robot meeting itself unpadded, as a collision request's defaults ask.
   The scenes of one arm plan it without its self model, and MoveIt's links may all meet
   each other, so no part of a gap at a clearance comes from this crate's clearance within
   the robot's own body. The object the hand holds keeps the clearance from the parts of
   the robot that stand still, and the arm and that object keep it from the object the
   other hand holds, which MoveIt holds as an attached body and checks against them
   unpadded. MoveIt pads no held object, which takes the padding of the grasp link, a link
   with no collision geometry, which MoveIt pads by 0 (moveit2 2.15.2
   collision_env.cpp:127-133 and :166-176, collision_env_fcl.cpp:195-196): it keeps an
   object a hand holds unpadded from the objects and the octomap, and the tally counts the
   paths of each that bring it nearer than the clearance and 1 mm. MoveIt pads a link's
   mesh by moving each vertex along its normal (geometric_shapes 2.3.4 shapes.cpp:402-404),
   so a face beside a right-angled edge moves out the padding over the square root of 2,
   and one at a box's corner the padding over the square root of 3. The scenes of every
   chain of the robot, of both arms (`--both-arms`) or of SO-101's arm (`--robot so101`),
   plan them with this crate's self model, and MoveIt's collision matrix checks the pairs
   of the robot's own links that the self model checks, every pair but those the SRDF
   disables, where the scenario's `group` holds every arm of the robot, and each object a
   hand holds against the other arm and what that arm holds. MoveIt
   checks the robot against itself unpadded, and this crate keeps the clearance between
   the robot's own bodies too, so a gap between them at a clearance above 0 comes from
   this crate's clearance. Each such drawn scene starts where the self model holds the
   robot's own bodies apart, and its goal of joints, or the configuration whose grasp
   poses a goal of both arms' poses holds in every other scene, or whose grasp point
   SO-101's goal holds, stands at least `min_clearance_m` apart, which the example
   `self_distances` measures: a nearer goal is one this crate refuses and MoveIt,
   checking them unpadded, reaches. The self model's hulls enclose the meshes MoveIt
   checks, so MoveIt holds them apart there too. The statistical
   test judges the success rate against MoveIt's 95% interval, and each statistic of a path,
   the smallest clearances and the length, per scene on the scenes both plan: the 95%
   interval of the mean of ours less MoveIt's, by Student's t, reaches 0 or the side where
   ours is better, and where fewer than two scenes both plan, the rate alone judges. A path
   holds the clearance where MoveIt's may come nearer, so length is judged on the scenes
   where MoveIt's path keeps the clearances. The test prints each side's means over every
   path it answers beside them. Each arm planning scenario has its own statistical test, of
   one arm or of both, among boxes, among objects, to poses or holding path orientations,
   which a filter runs: `cargo test --test ros_reference_arm_planning -- --ignored
   among_objects` runs the test of one arm among objects, `both_arms` the tests of both
   arms, `holding` those of path orientations, and `hand_frames` that of constraints in the
   arms' links. The statistical test refuses a set too small for its intervals. For
   Cartesian paths,
   `tools/draw_cartesian_paths.py --drawn <count>` draws the set, each case of it at the
   clearance of its `--min-clearance <meters>`, as the arm planning script's pads MoveIt's
   links, and `cargo test --test ros_reference_cartesian_paths -- --ignored` tallies, by
   group of cases, the paths with collisions unchecked whose fraction is MoveIt's and the
   paths with collisions checked that end within one step of MoveIt's, and refuses a set
   as small as the committed one. The committed cases of such
   a kind compare bit for bit, as every other output does: the arm planning scenario plans
   `rrt_connect`, refined by `none`, on its iterations. A reference whose runs are seeded
   over fixed scans, as the room dataset kind runs slam_toolbox and AMCL, runs over
   the seeds that its scenario lists, and its committed output holds the statistics of
   each seed. The crate's `statistics` program computes them on the host from the runs
   that the image gives, through the host's libm, on amd64 under the container's
   `glibc.cpu.hwcaps` mask: they change when the image's runs change, and they can change
   with the host's glibc. Each output of the room dataset kind lists among its inputs the
   kind's sources, `reference_programs/room_dataset*.cpp` and `.hpp`,
   `reference_programs/amcl_map_cspace.cpp` and `.hpp`, the shared reference programs it
   runs, `reference_programs/amcl_node.cpp`, `laser_projection.cpp`, `nav2_node.cpp` and
   `point_cloud.cpp`, each with its `.hpp`, `src/room_dataset.rs`,
   `src/metrics.rs` and `src/bin/statistics.rs`, so `INPUTS.SHA256SUMS` holds their
   digests, and a change to one fails the routine tests until `run.sh --datasets` writes
   the outputs again. The kind's sources are its own files and the shared reference
   program it runs: a change to another file that the statistics depend on, such as the
   build in `CMakeLists.txt`, the image's packages, the container's settings in `run.sh`,
   `Inputs::dataset` in `scenario.cpp` or the crate's `write_json`, passes the routine
   tests, and `run.sh --check --datasets` alone checks it.
4. A parity test states what the library guarantees, and the bound within which its
   outputs agree with the reference, or the statistic it compares, and why. A number of an
   output reads back to the bits that the reference computed, so a test compares with the
   reference's own double. A test that compares the exact bits of an output runs under
   `#[cfg(target_arch = "x86_64")]`, since the committed outputs hold amd64 bits. The
   occupancy test compares bits with the committed outputs on every architecture, since
   the map under test gives the amd64 bits on arm64 too. Against the outputs that
   `ROS_REFERENCE_OUTPUTS` names, it counts the voxels that differ, held by one map alone
   or at other log-odds, and fails when more than 1% of the reference's voxels do:
   MoveIt's arm64 build fuses multiply-adds in its point cloud callback (31 of them in
   `cloudMsgCallback`). Its map of `occupancy_room` equals the amd64 one in all 398
   voxels, and that of a drawn set of 60 points of each drawn case (rule 6) differs from
   the amd64 one in 6 of 7187 voxels (0.08%). The arm planning test plans and compares
   this crate's paths, and asks for a scene of each outcome, on amd64 alone, where the
   committed outputs hold the answers of MoveIt that the scenes were picked by. Against
   the outputs that `ROS_REFERENCE_OUTPUTS` names, it holds every probe of those paths
   free in MoveIt's check and each refusal as MoveIt's. MoveIt's arm64 build answers the
   committed scenes among boxes otherwise: it refuses the same four starts and goals, and
   of the four scenes it plans, it plans the straight path to other last bits and another
   path with corners, and its own check passes the path that fails it on amd64. The
   Cartesian paths test computes and compares this crate's paths, and asks for a case of
   each behavior, on amd64 alone, where the committed outputs hold MoveIt's answers.
5. One rule lays out every scenario and every reference output: a value goes on one line
   when it is a scalar, an array of scalars, or a record, an object whose members are
   each a scalar or an array of scalars; every other array or object spreads over lines,
   one member a line, indented by two spaces. So a forward kinematics scenario holds one
   configuration a line, and its output one link pose a line. The reference program
   writes every output by it through `write_json`, the crate's `statistics` program the
   outputs of the local-only kinds through the crate's `write_json`, and every scenario
   tool writes every scenario by it through `write` of `tools/drawing.py`. A number goes
   as the shortest decimal that reads back to its double: each `write_json` writes each
   float through its `shortest_decimal`, as `std::to_chars` writes it, and refuses a NaN
   and an infinity, which JSON has no number for; Python's `json` writes each float of a
   scenario as `repr` does. On each run, before its reference, the reference program
   checks with `check_shortest_decimals` that `shortest_decimal` writes the doubles at the
   edges of the format as the reader test of `src/lib.rs` reads them, and writes a seeded
   draw of bit patterns as JSON numbers that read back to their bits.
6. A kind commits only the few cases that exercise its behaviors: for forward kinematics,
   eight configurations a chain, all joints at zero, at their lower limits, at their upper
   limits, and five drawn inside them; for chain collision, four configurations a chain,
   all joints at zero, at their lower limits, at their upper limits, and one drawn inside
   them, with four probe points a link at each, and at the first, for each padding, the
   points 10 µm inside and outside the surface of each grown primitive, and the collision
   spheres of each carried link at no padding and at the clearance of OpenArm v2's
   launch; for self distance,
   the three configurations of OpenArm v2 and the three of SO-101, each robot's of its
   zero configuration, its lower limits, its upper limits and thirty drawn inside them,
   that put each pair of links in each state, apart and in contact, that any of them puts
   it in; for path timing, one path of
   each case of `tools/draw_path_timing.py`, a cornered path blended at each of the four
   deviations, a short-leg path, a near-reversal path, a straight run and a cruising one,
   a path that turns back, two corners either side of TOTG's turning-back threshold and
   two either side of its straight-on threshold, each sampled at its start, its end, the
   middle of each straight piece and three points along each arc; for planning, every
   planner through a wall with a block before it in two dimensions under seed 1 and in
   seven under seed 2, and to a goal walled in, where it finds no path, under seed 1, with
   RRTstar under seed 2 in two dimensions too, each plan bounded at 2000 iterations, at
   which PRM and PRM* grow their roadmap, expand it and grow it again; for occupancy, a
   sensor that reads a scene five times and then a later cloud, with the points of each
   case of `tools/draw_occupancy.py`, one of each drawn case, scattered within the range,
   inside the robot's sphere and beyond the range, a hit on the ray of another hit, a
   voxel that the later cloud crosses after the scene took it to the upper clamp, a
   cut-out voxel on the ray of another point, and a voxel that holds a cut-out point and a
   hit, and the level sensor's two points beyond the range at a voxel face; for arm
   planning, in each of its scenarios, among boxes of voxels and among collision objects,
   one drawn scene of each outcome of `tools/draw_arm_planning.py`, a straight path and a
   path with corners that MoveIt plans too, the scene whose path has the most corners
   among the first 200 drawn, which the script picks, a path of `motion_planning_core`
   where MoveIt's own path fails its check, a start and a goal in a box or an object that
   both refuse, and a start below a lower limit and one above an upper limit, the scenes
   among objects holding a box, a cylinder, a closed mesh and an object of two shapes
   among them, the hand holding a cube in one and a cylinder it sets down on a table it
   may touch in another, and the other hand holding a cube in one, and to poses, each such
   scene (`COMMITTED_POSES`); of both arms, among boxes, among objects and to a pose of
   each grasp point, each such scene, a straight joint line through the robot's own body
   that both plan around, the scenes among objects holding the left hand's object, the
   right hand's cube, both, and the left hand's object set down on a table, and the scene
   whose start, and the one whose goal, holds the robot's own bodies meeting, among
   objects each but a path of `motion_planning_core` where MoveIt's own fails its check,
   and to poses each but that path and the straight joint line, which a goal of poses has
   none of, no scene of their first 200 drawn giving that path (`COMMITTED_BOTH`,
   `COMMITTED_BOTH_OBJECTS` and `COMMITTED_BOTH_POSES`); its statistics over 200 drawn
   scenes as rule 3 says; for the planning scene, the calls of
   `tools/draw_planning_scene.py` on OpenArm v2 and eight configurations of its left arm,
   all joints at zero, at their lower limits, at their upper limits, the one an item and a
   lid are attached at, the one the lid is detached at, and three drawn inside the limits
   that each place objects around a link: a sphere that holds a link, beside a box that
   fills a link it may touch; a link wholly inside a closed box mesh; and a link in the
   open corner of an L-shaped mesh; sixteen voxels, those the table, the item and the cap
   fill, one beside a link and twelve drawn, and two the calls mark, where the sphere
   moves to and where the item is attached, before the move and the attach; twenty paths,
   each two configurations in turn, the first through a post between two clear waypoints,
   all eight in one, and twelve from the zero configuration, the lower limits or a
   configuration drawn inside the limits to one within 0.3 rad of it in each joint; and
   twelve probes about each of eleven objects at three paddings; for Cartesian paths, the
   first drawn case of each behavior of `tools/draw_cartesian_paths.py`, a free line both
   cover whole, a line past the arm's reach, collisions unchecked, a line that a box ends
   and the same line unchecked, which both cover whole, a line that a collision object
   ends, a turn in place, two lines whole, a line that stands still then a line, two lines of
   which the second ends, a line of the
   last joint's link, and a start in contact, which this crate refuses and whose fraction
   of MoveIt's, which checks no start, the parity test prints; for CHOMP refinement, among
   boxes of voxels, of the first 40 scenes that `tools/draw_chomp_refinement.py` draws,
   the first four whose input path turns at a waypoint and the first whose path is
   straight; for laser projection, one cloud of each case of
   `tools/draw_laser_projection.py`, 40 points scattered inside the height band, the range
   limits and the fan, the points of one bearing at five ranges in both orders, points at
   each end of the band and of the range limits and at the next single precision value
   beyond each, points a hair inside and outside each end of the fan and either side of
   four boundaries between bins, points behind and beside the origin, and an empty cloud;
   for map export, one grid of each case of `tools/draw_map_export.py`, one cell of each
   state, a drawn grid of odd width and height, a cell side and an origin that the
   description rounds, among them a coordinate that rounds to -0.000, an origin far from
   the map frame's, and a grid that no ray reached, each loaded back;
   for room datasets, pioneer_slam and pioneer_360, the TUM sequences of a
   Pioneer whose drives hold loops, which map, and pioneer_slam2 and pioneer_slam3, which
   share pioneer_slam's motion capture frame and localize in its maps, and the first lap
   of the lidar drive `drives/l_room.json`, which maps, and its second from its start, a
   fifth of it and two fifths of it, each of which localizes in the first lap's maps, each
   over ten seeds, a seed localizing in the map that the same seed made;
   for Smac 2D, four grids of `tools/draw_smac_2d.py`, each planned at a goal
   tolerance of 0, a free floor where every step onto a cell costs the same, a cluttered
   grid of inflated blocks and unknown patches crossed with unknown cells passable, one
   with them impassable, and a free floor of two short walls with no cost multiplier, each
   with eight starts and goals: on the free floor, four drawn on free cells, a goal on a
   cell's corner, one along a row, one along a diagonal and one in the start's cell; on
   the cluttered grid, four drawn on passable cells, a goal past an unknown patch, a goal
   a wall closes off, a goal inside a block and a start inside one; on the third grid,
   seven drawn on known passable cells and a goal a wall closes off; and on the fourth, a
   start and a goal on the grid points of each wall's axis of symmetry, both ways round,
   so the order of equal costs in Smac's heap picks the way round, and four goals on grid
   points a knight's move or more off a row or a diagonal from their starts; for path
   through poses, the two grids of `tools/draw_path_through_poses.py`, a free floor with a
   plan to one goal, a plan through three goals along a row, one through three goals with
   a turn at each, one through two goals in one cell, whose second leg is one pose, and a
   plan of no goal, the leg to the one goal and the first two legs of the plan with turns
   each of 13 poses with a corner, which Smac's smoother smooths, and a grid of two walls,
   a block and a square that a wall closes off, with a plan whose second goal lies inside
   the block, one whose second goal lies in the closed square, one whose first goal does,
   and one through three goals around the walls, and the out-and-back route's free floor
   of 5 m a side with a plan out 1.5 m and back to its start; for passed poses, the two
   scenarios of `tools/draw_passed_poses.py`, a base that drives past three goals to a
   fourth, with a tick that has no goal within the radius, one with the first goal within
   it, one with the first two goals left within it and one with the last goal within it,
   and a tick with the second goal within the radius and the first beyond it, one with the
   first goal at exactly the radius and one with the one goal left within it; for goal
   nearby, the two scenarios of `tools/draw_goal_nearby.py`, a path out 2.5 m and back
   with a base along the way there, at the turn and along the way back, and a path of
   poses a quarter meter apart with a base where the path left is the threshold, one
   equally near two poses, one past the search's reach, one that goes back, the same poses
   as a new path, and a path that holds a pose twice; for path progress, the two scenarios
   of `tools/draw_path_progress.py`, the out-and-back route's path with a base out 0.3 m
   and back, and a path of poses a quarter meter apart and its replans: the same count and
   last position, no path, another count, another last position, a path of one pose, and a
   base past the window; for
   inflation, the eight grids of `tools/draw_inflation.py` over three footprints, padded
   by 1 cm, by 2 cm with a vertex on an axis, and not at all, and parameter sets, one grid
   with no lethal cell and the others with lethal cells alone, in a block and on two
   edges, unknown patches, one beside the block, and cells of costs between; for obstacle
   projection, depth frames of 24 by 14 pixels from three camera poses of the scene of
   `tools/draw_obstacle_projection.py`, a floor, a box in the height band, a box through
   its top, a slab below it and a table top above it, with the base turned over the box
   through the top, which its padded footprint clears; for the global cost map, the room
   of `tools/draw_global_costmap.py`, its walls and a pillar, with gray pixels either side
   of each threshold of the trinary map and unknown pixels out of the camera's view, the
   base's padded footprint over the unknown pixels and a wall, and one depth frame of a
   box in the band and a box through its top, the scene's table top above the band met by
   none of its rays; for the velocity
   smoother, the setpoints and cycles of `tools/draw_velocity_smoother.py` for a
   differential base, its linear y of range 0 to 0 with 0 limits, and a holonomic one,
   cycles before the first setpoint, a start from rest, a turn, a reversal through 0, a
   setpoint past every limit, a cycle exactly the velocity timeout after the last
   setpoint, the ramp to rest after it and a setpoint in the deadband, six setpoints drawn
   on the differential base and twelve at drawn times on the holonomic one; for pure
   pursuit, the five plans of `tools/draw_pure_pursuit.py`, on a free floor a base turned
   far off the plan, steps on a straight run, on an arc, on the approach to the goal,
   within its tolerance and at its heading, and a step after a pause past the movement
   allowance; on a cluttered grid, inflated blocks beside the plan, unknown cells on it
   and a lethal wall across it; and with a lookahead scaled by the speed and a minimum
   distance to obstacles, a base slowing to rest, a base off the grid and a plan that
   leaves it, with four steps drawn on each plan; and the out-and-back route's path at the
   botshare navigator's lookahead, minimum speed and path handler settings, with a base at
   its start; and a straight run on that free floor under a speed limit below the
   controller's top speed, one above it, and no limit; for the vector object mask, the
   cases of `tools/draw_vector_object_mask.py`, a rectangle, a triangle and a concave L
   that overlap, polygons whose edges and vertices lie on cell centers, and three drawn
   polygons; for the keepout filter, the five cases of `tools/draw_keepout_filter.py`, a
   mask in the grid's frame, the base outside and inside a zone with the override on and
   off, a mask in a frame the grid's lies turned and moved in, and a mask
   of coarser cells over part of the grid, on a grid with unknown cells; for the speed
   filter, the four cases of `tools/draw_speed_filter.py`, a base through no limit, two
   zones, an unknown patch and off the mask without lookahead, and with Nav2's lookahead,
   stopping distances short of a zone ahead, reaching it and clamped, a held lookahead as
   the base slows, and a new path that restarts the search; for the controller server,
   the eight follows of `tools/draw_controller_server.py`, on the pure pursuit kind's free
   floor a follow to its goal, a base that stands through `movement_time_allowance` and
   one step more, a base that stands within the goal's tolerance at a step past that
   allowance, and one step of a base past the look-ahead point of a plan of two poses 1 m
   apart, and on its cluttered grid a base before the wall across the plan, with a failure
   tolerance of 0, at each cycle through a tolerance of 0.3 s and one step more, and
   through two waits of that tolerance with a turn in place between them, and on the
   out-and-back route's scene a base at each cell of the way there out to 0.5 m; for the
   collision monitor, the cases of `tools/draw_collision_monitor.py`, points at the centers of a
   grid's cells, which the stop reads as a source's newest points: no cloud, a stale one
   and one as old as the timeout, a wall within and beyond reach ahead, points inside the
   footprint, a turn, a turn in place and a sideways drive at a point or a wall, a short
   wall of three points, one point ahead and three drawn sets of points; and a depth frame's points from a sensor 1 m over the
   base's center, each step over the columns of the test's 5 cm voxels that the footprint
   crosses, in each a floor point before the edge, the floor the frame sees there, and the
   three lower floor points whose rays cross the floor's plane in the column past it: a
   floor that drops below the largest step down within reach, beyond it, with a wall past
   its edge, a shallow step, and a turn towards a drop; for diff drive
   odometry, the wheel positions of `tools/draw_diff_drive_odometry.py` for wheels of one
   radius and of two, a straight run, an arc, a spin in place, a turn too slight to leave
   the straight branch, a run backwards, and four drawn segments on each; for AMCL global
   localization, the two rooms of `tools/draw_amcl_global_localization.py`, an L-shaped
   room with a box searched with each motion model, the omnidirectional one resampling
   every second update, and a rectangular room with two boxes searched with 30 beams a
   scan, each drive standing still, turning in place, and driving on around a corner, and
   the L-shaped room's back again.
   A large drawn set runs
   locally and is never committed: draw it into `scenarios/` with the `--drawn` option of
   the kind's script (for forward kinematics,
   `uv run ros_reference/tools/draw_forward_kinematics.py --drawn 500`), run
   `ros_reference/run.sh` and the parity tests, and restore the committed files with
   `git restore ros_reference/scenarios ros_reference/reference`.
7. Every mode of arm planning that a caller selects, each planner and refiner that the
   contracts expose, the arms it plans, one or both as one group (`--both-arms`), the planning
   scene it plans in, among collision objects and holding an attached object
   (`--objects`), and the goal a pose of the grasp point that MoveIt reaches through KDL's
   inverse kinematics (`--poses`), the orientations a path holds, whole, free about an axis,
   on two links and on each of both arms (`--path-orientation`), the frames its constraints
   name, a link of the other arm or of the arm's own (`--hand-frame`), has its own arm
   planning scenario and tally against MoveIt at each one's production termination
   (`--planning-time`): MoveIt's plans ended
   on their allowed planning time alone, and this crate's on that time or the robot's
   iteration bound, whichever comes first, at MoveIt's default of 5 s (moveit2 2.15.2
   `MoveGroupInterfaceImpl`, `allowed_planning_time_ = 5.0`) and at the time that the
   robot's callers ask, over the drawn set, and over the recorded episodes for a mode whose
   goal they give, a configuration, as rule 3 says, at a clearance of 0 and at the
   clearance of the robot's launch (`--min-clearance`), each plan of this crate sampling the
   launch's goals (its fragment's `goal_samples`). The pull request states which modes its
   tally covers.

## Datasets

`datasets.txt` lists each archive that a local-only kind reads, by its SHA-256, its
address and its name. `run.sh --datasets` fetches each archive with curl into
`${XDG_CACHE_HOME:-$HOME/.cache}/peppy-ros-reference/<SHA-256>/`, unless the cache holds
it, and fails, naming the archive, when it does not have its SHA-256. It extracts the
files that the references read into `extracted/` beside the archive, with
`extracted.SHA256SUMS`, the digest of each file it extracted, and extracts them again when
`extracted/` holds another file or a file of another digest. It mounts the cache read-only
in the container, whose network stays off. The repository holds none of the
data; `NOTICE` gives its attribution. The four room dataset sequences take 4.9 GB of
archives and 1.2 GB extracted.

## Lidar drives

A lidar drive is a 2-D lidar on a base that drives a route through a room, whose scans the
room dataset reference casts: a file of `drives/` that `tools/draw_room_dataset.py`
writes. Its `lidar` holds `rays`, `min_angle_rad`, `angle_increment_rad`,
`time_increment_s`, `min_range_m`, `max_range_m` and `scan_period_s`, as lidar_2d names
them; `walls` holds each wall `[x0, y0, x1, y1]` (m); and `route` the base's timed poses
`[t, x, y, yaw]` (s, m, rad) where each turn in place and each straight move starts and
ends; a gap in the walls is a doorway. Scan k is stamped k scan periods into the route, and
its ray i is cast `i × time_increment_s` after the stamp from the base's pose on the route
then, interpolated between the timed poses around it, the lidar above the base frame's
origin facing the way
the base faces: the distance to the nearest wall in single precision, or lidar_2d's marks,
0 for a wall nearer than `min_range_m` and 10000 for none within `max_range_m`. The ground
truth at a scan is the route's pose at its stamp. A scenario of a drive keeps the scans
`[first, end)` of its `scans`.

## Local-only kinds

`room_dataset` is a local-only kind: its TUM sequences come from the dataset cache, and
`run.sh --datasets` runs all its scenarios, those of its lidar drives among them, on a
developer's machine alone. The reference program writes the prepared inputs of each scenario
(the kept scans with their ground truth, and each seed's odometry) and the poses of each
run under `target/results/<scenario>/` of the harness, in either mode, so each checkout
holds the runs of its own files; `run.sh` then runs the crate's `statistics`
program, which scores each run with `ros_reference::metrics`, the one implementation of
the metrics, and writes the statistics of each seed as the scenario's reference output.
It then runs the parity test of each local-only kind, `tests/ros_reference_<kind>.rs` of
the crate under test, whose tests are `#[ignore]`d and which `run.sh` runs with
`--ignored` and `ROS_REFERENCE_RESULTS` naming the results directory: the test reads the
prepared inputs there, runs the library on them, and scores its runs with the same
metrics.
The scenarios and those statistics are committed, small and digest-checked like every
output, and the routine tests read them. Without `--datasets`, `run.sh` skips the
local-only kinds and keeps their committed outputs, with the committed digests of the
repository files that each output lists under `inputs`, so a developer who checks a drawn
kind fetches nothing, and a scenario or a source of a local-only kind that differs from its
digest fails the routine tests until `run.sh --datasets` writes its output again. A room
dataset scenario that localizes names the scenario whose map it localizes in, and `run.sh`
starts it once that scenario's reference has ended.

A run with `--datasets` holds an flock on the cache's `cache.lock` until it ends: shared
while it reads the cache, and exclusive while it fetches or extracts a dataset, which it
does only when no other run holds that lock; it refuses otherwise, and a run that finds
the lock held exclusive refuses to start, each naming the command to run again.

## Pins

Every input of the image is pinned, so a rebuild gives the same packages:

- the base image `docker.io/library/ros:lyrical-ros-base`, by the digest of its index of
  amd64 and arm64;
- the ROS packages, by a dated snapshot of the ROS repository (`ROS_SNAPSHOT`), signed by
  the key in `ros-snapshots.asc`, which is valid until 2027-06-01;
- the Ubuntu packages, by a dated snapshot of the primary Ubuntu archive
  (`UBUNTU_SNAPSHOT`), which holds amd64 and arm64. The Dockerfile names the primary
  archive in place of the ports archive that the arm64 base image names.

The Ubuntu snapshot is 2026-10-27T00:00:00Z, and the base image was built at
2026-10-27T00:32:46Z for amd64 and at 2026-10-27T00:32:38Z for arm64. On both
architectures, the two snapshots hold the version of every package of the base image, and
apt keeps those versions.

`packages-amd64.txt` and `packages-arm64.txt` record the version of each package that
results. To move a pin, change the Dockerfile, run `run.sh` on an amd64 host and on an
arm64 host, and review the diff of the package lists and of `reference/` in the same pull
request: a reference output that changes is a change of the reference.

### Renewing the ROS snapshot key

`ros-snapshots.asc` is valid until 2027-06-01. To renew it, fetch the key from the
Ubuntu key server and print it:

```sh
(
  export GNUPGHOME=$(mktemp -d)
  gpg --keyserver hkps://keyserver.ubuntu.com --recv-keys 4B63CF8FDE49746E98FA01DDAD19BAB3CBF125EA
  gpg --armor --export 4B63CF8FDE49746E98FA01DDAD19BAB3CBF125EA > ros_reference/ros-snapshots.asc
  gpg --show-keys ros_reference/ros-snapshots.asc
  rm -rf "$GNUPGHOME"
)
```

The fingerprint that the last command prints must be
`4B63 CF8F DE49 746E 98FA 01DD AD19 BAB3 CBF1 25EA`, the key that
<https://wiki.ros.org/SnapshotRepository> names. Write the expiry date that it prints in
this file and in the Dockerfile, and run `run.sh --check` on an amd64 host and on an
arm64 host.

## Adding a scenario

1. Write the scenario under `scenarios/`. For forward kinematics, add the robot to
   `ROBOTS` in `tools/draw_forward_kinematics.py` and run
   `uv run ros_reference/tools/draw_forward_kinematics.py`, which writes every scenario
   of the kind, each drawn from a generator seeded by its own name, so the others come
   out unchanged.
2. Run `ros_reference/run.sh` on an amd64 host, which writes its reference output and the
   digests, and `ros_reference/run.sh --check` on an arm64 host, which runs the parity
   tests on the outputs of the arm64 image.
3. The parity test of its kind lists the scenarios of the kind from `scenarios/`, so it
   runs on the new one. The arm planning parity test plans the scenes of each scenario in
   a test of its own: add the name of a new arm planning scenario to
   `a_test_per_scenario!` in `motion_planning_core/tests/ros_reference_arm_planning.rs`,
   whose `each_scenario_has_a_test_that_plans_it` fails until each scenario is named
   there. The forward kinematics parity test poses arms of 1 to 7 joints,
   the chain collision parity test arms of 7 joints, the self distance parity test asks
   the scenarios for a robot of two arms of 7 joints, as OpenArm v2 is, and for one of one
   arm of 5, as SO-101 is, builds the self model of each scenario's robot by those counts,
   and refuses a scenario whose robot has other arms, the path timing parity test asks
   each scenario for cornered paths that TOTG blends at deviations of 0.01, 0.05, 0.1 and
   0.2, a straight run, a path that it refuses, a path with a corner that it runs straight
   on, turns that bracket its turning-back threshold within 0.02 degrees, and a path with
   corners at the deviation of execute_joint_path, the planning parity test asks each
   scenario for a plan of each planner that finds a path and one that finds none, the
   occupancy parity test asks each scenario's map for at least 199 voxels, the arm
   planning parity test asks each scenario for a scene of each outcome that it names, and
   each scenario whose plans check the robot's own pairs for a scene of each outcome of
   such a plan, and the planning scene parity test builds the self model of OpenArm v2,
   refuses a scenario that names another robot or poses another arm, and asks each
   scenario for a pair of each case that it names, and the Cartesian paths parity test
   asks each scenario for a case of each behavior that it names.

A routine test of `ros_reference` fails when a scenario has no reference output, a
reference output has no scenario or no digest, or a scenario, a URDF, an SRDF or a mesh
differs from its digest. Another fails when a field of a kind's reference outputs copies
their scenarios: each value of the field that is a list of two or more lists or objects
equals a whole list of its scenario, with each number of both in single precision
(`src/copies.rs`).

## Adding a kind of scenario

1. In `src/`, add the kind to `Kind` in `lib.rs`, and a module with a `kind` tag type of
   its own, which its scenario and its reference output hold, so each refuses another
   kind. The module lists the scenarios of the kind with `scenario_names`, reads each with
   `read_scenario` and its reference output with `read_reference`, and every other file
   of the repository that the reference reads with `read_input`, each checked against its
   digest, and pairs them for the parity test.
2. In `reference_programs/`, add the function that runs the reference on a scenario of
   the kind, reading every file of the repository through `Inputs::read`, which lists it
   for `INPUTS.SHA256SUMS`; a file that a ROS library reads, as MoveIt loads a mesh, goes
   to it by `Inputs::file_uri`, which reads it through `Inputs::read`. Its output holds
   what the reference computes and the names that pair each result with its case of the
   scenario, and the module takes each input it compares from the scenario. Add the
   function to `references` in `main.cpp` and to `CMakeLists.txt`, and install the ROS
   packages it needs in the Dockerfile.
3. In `tools/`, add a script that writes the scenarios through `write` of `drawing.py`,
   its random draws from the `generator` of each scenario, seeded by the scenario's name.
4. Run `run.sh` on an amd64 host, which writes their reference outputs and
   `packages-amd64.txt`, and on an arm64 host, which writes `packages-arm64.txt`.
5. In the crate under test, add `ros_reference` as a dev-dependency and a parity test,
   `tests/ros_reference_<kind>.rs`, that loads every scenario of the kind with its
   reference output and compares, by the rules above. Add the kind to the table at the top
   of this file.
6. A kind whose reference reads a dataset lists the dataset in `datasets.txt`, reads its
   files through `Inputs::dataset`, joins `local_only_kinds` in `run.sh`, and gives its
   output an `inputs` member that lists the repository files it depends on: those its
   reference read and the kind's sources. Its
   parity test reads the results directory that `results_directory` gives, and each of
   its tests is `#[ignore = "reads the local datasets: run.sh --datasets runs it"]`.
