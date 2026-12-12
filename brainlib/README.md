# brainlib

The library that the code a task director's model writes imports, in the worker that runs it. The node `task_director` of the [nodes hub](https://github.com/Peppy-bot/nodes-hub) (`task_director/`) runs a task given in words on one robot: its model writes short Python cells, and a confined worker process runs them on this library. Every robot call and model question of a cell is a request over the worker's pipe to the node, whose gateway validates, records and executes it. The node pins this library by commit. The evaluator, `intelligence_eval`, uses its geometry and its error convention.

The library is pure Python on numpy, SciPy, OpenCV and Pillow. It holds no credential, opens no connection and reads no simulator ground truth.

## Modules

- `protocol.py`: framing of the worker pipe (one JSON object per line) and the codec of numpy arrays and images in it. A malformed line is a `ProtocolError`.
- `api.py`: what a cell sees: `robot` (with its motion planner as `robot.planner`), `brain`, `vlm`, `show`, `progress`, and the `Frame` and `RobotError` types. Each call is one request over the pipe.
- `errors.py`: the outcomes of a failed operation (`refused`, `failed`, `cancelled`, `unavailable`, `blocked`) and `RobotError`.
- `frame.py`: a capture of one camera: colour, depth, intrinsics and the camera's pose at the capture time.
- `geometry.py`: rigid transforms, quaternions, deprojection and projection with pinhole intrinsics, plane fits, oriented extents.
- `perception.py`: table-top scene segmentation of an RGB-D frame (support plane, object instances with mask, 3D points, centroid, top and bottom heights, extents, yaw, mean colour), instance matching across frames, and Set-of-Mark annotation.
- `skills/`: versioned generic skills (observe, look from above, pick, place on an object, place at a point, release) built on the API above, with a catalogue of their applicability and evidence (`catalog.json`).
- `policies.py`: whole pick-and-place policies a cell runs by name (`policies.run("skills.pick_place" | "peppy_brain.pick_place")`).
- `worker_main.py`: the worker's entry point: it runs cells in one persistent namespace and returns structured cell results. The node confines the worker's process before it hands over to this entry.

## The worker pipe

Each line is one JSON object. Arrays travel as `{"__ndarray__": <base64 of the .npy bytes>}`.

- Host to worker: `{"type": "cell", "id": <int>, "code": <str>}`; `{"type": "reply", "id": <int>, "result": <any>}` or `{"type": "reply", "id": <int>, "error": {"kind", "message", "outcome", "failure_kind", "operation"}}`.
- Worker to host: `{"type": "request", "id": <int>, "op": <str>, "args": {..}}`; `{"type": "cell_result", "id": <int>, "ok": <bool>, "stdout", "stderr", "error": {"type", "message", "traceback"} | null, "value": <repr of the last expression> | null, "duration_s"}`.

A cell's images and progress lines are requests (`session.show`, `session.progress`), so the host owns every artifact.

## Operations

A cell may name only these operations; the task director's gateway serves them. The gateway fixes the robot: no operation takes a robot name. Positions are meters and orientations unit quaternions `[x, y, z, w]` in the robot frame (`base_link` for openarm_v2) unless a frame is named.

| Operation | Arguments | Returns |
|---|---|---|
| `robot.info` | | robot, model, robot_frame, arms (name, gripper, joint names and limits, grasp_link, approach_axis, closing_axis), cameras (name, kind, frame, carried_by, intrinsics), park pose |
| `robot.state` | | timestamp, per arm joints and grasp-point pose, per gripper opening, collision readout |
| `robot.capture` | camera, after (optional sim-clock time) | Frame: rgb (H×W×3 uint8), depth (h×w float32 meters, NaN where invalid; None for a colour camera), color and depth intrinsics, `T_base_camera` (4×4) at the capture time, timestamp, capture_index. Colour and depth come from the same capture index. |
| `robot.lookup_transform` | target_frame, source_frame, timestamp | 4×4 |
| `robot.describe_workspace` | surface_height | the robot's answer |
| `robot.check_positions` | points | the robot's answer |
| `robot.check_arm_move` | arm, position, orientation, duration_s | reachable, reason, duration_s |
| `robot.plan_arm_move` | arm, position, orientation, tolerances, free_axis, planning time | reachable, failure_kind, message, waypoints, planning_s, final_pose, final_joint_positions (a dry run of `robot.move_arm_planned`: plans, never moves, not a robot action) |
| `robot.check_line` | arm, waypoints, avoid_collisions, start_joint_positions (optional, else where the arm stands) | fraction, reachable, failure_kind, message, waypoints, final_pose (`planner.plan_cartesian_path`, never moves) |
| `robot.check_joint_path` | arm, waypoints (joint positions), start_joint_positions (optional) | clear, clear_waypoints, reason (`planner.check_joint_path`, never moves) |
| `robot.move_arm` | arm, position, orientation, duration_s, contact_gap_m, settle tolerances | final_pose, ended_on_contact (a straight line) |
| `robot.move_arm_planned` | arm, position, orientation, tolerances, planning time, duration_s | final_pose (collision-aware: `planner.plan_joint_path` then `robot.execute_joint_path`) |
| `robot.move_arm_planned_joints` | arm, joint_positions, tolerance_rad, planning time, duration_s | final_joint_positions, final_pose (collision-aware to a joint goal: `planner.plan_joint_path` with a constraint per joint, then `robot.execute_joint_path`; targets more than 0.001 rad past a limit are refused before anything moves) |
| `robot.move_arm_joints` | arm, joint_positions, duration_s | final joints |
| `robot.move_gripper` | gripper, opening (0 closed, 1 open), max_effort | final_opening, settled |
| `robot.move_to_ready`, `robot.move_to_home` | duration_s | |
| `robot.stop` | reason | stopped parts |
| `planner.*` | get_planning_scene, apply_collision_objects, apply_attached_collision_object, set_allowed_collision, clear_occupancy_map | the robot's answer |
| `brain.*` | scan_items, identify_item, grab_item, place_item, drop_item, get_state, forget, abort | the existing Peppy brain backend's answer (`success: false` is a failure) |
| `vlm.ask` | question, images | text, from the trusted host's model, counted in the model budget |
| `session.show` | image, caption | records the image for the Director's next view |
| `session.progress` | message | one user-visible progress line |

Every operation returns `{ok: true, value}` or fails with `{kind, outcome, failure_kind, message}`: `outcome` is `refused` (the robot or the stack would not start it: leased, halted, rejected), `failed` (it started and did not succeed: unreachable, timeout, a brain `success: false`), `cancelled`, `unavailable` (the robot could not answer) or `blocked` (budget spent, task stopping, motion locked). A transport success is never read as a robot success.

## Tests

```bash
uv run pytest
```

The tests run offline, on recorded RGB-D scenes under `tests/fixtures/` and on fakes of the pipe. The live behaviour of the skills on a simulated robot is checked through the task director.
