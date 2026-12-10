# intelligence_brain

The Real-time Intelligence Brain. It takes a natural-language task for one robot of a running Peppy stack, observes the robot's surroundings through the robot's own sensors, writes and runs Python code-as-policy (CaP) in an isolated worker, acts through a governed gateway, checks the result from fresh observations and reports a verified outcome. It talks to the robot only through the `robot_control:v1` MCP endpoint of the stack (default `http://127.0.0.1:8900/robot_control/v1/mcp`), so it works for any robot that endpoint lists.

## Trust zones

| Zone | Process | Holds | Reaches |
|---|---|---|---|
| Trusted host | the task runner (`intelligence_brain`): Director, gateway, sandbox host, service | the model API key, the robot endpoint URL, the run records | the model provider; `robot_control` for the task's robot only |
| Worker | one Apptainer container per task (`brainlib` + the generated cells) | its own variables, a bounded in-memory scratch | nothing but its stdin/stdout pipes to the trusted host |

The worker runs `apptainer exec --containall --no-home --cleanenv --net --network none` from the SIF of `src/intelligence_brain/sandbox/worker.def`. It has no network namespace route to the host's loopback (so no MCP endpoint, no simulation endpoint, no model provider), no host home, no environment variables of the host, no capabilities and no write access to the source tree. `brainlib` is bound read-only. Every robot action and every model question of a cell is a request over the pipe that the trusted gateway validates, records and executes. The model provider's key never leaves the trusted host.

The Brain never receives simulation privileges: no `simulation`, `framework_controls` or `workflow_controls` endpoint, no ground truth, no scene edits, no judge. The evaluator (`intelligence_eval`) is a separate trusted process.

## Packages

- `src/brainlib/`: pure Python (numpy, scipy, OpenCV, Pillow) that runs inside the worker and that the host also imports. It never imports `intelligence_brain`.
  - `protocol.py`: framing of the worker pipe (one JSON object per line) and the codec of numpy arrays and images in it.
  - `api.py`: what a cell sees: `robot`, `brain`, `vlm`, `show`, `progress`, and the `Frame`, `RobotError` types. Each call is one request over the pipe.
  - `geometry.py`: rigid transforms, quaternions, deprojection and projection with pinhole intrinsics, plane fits, oriented extents.
  - `perception.py`: table-top scene segmentation of an RGB-D frame (support plane, object instances with mask, 3D points, centroid, top and bottom heights, extents, yaw, mean colour), instance matching across frames, and Set-of-Mark annotation.
  - `skills/`: versioned generic skills (pick, place, look) built on the API above, each with a description and its applicability.
  - `worker_main.py`: the worker's entry point: runs cells in one persistent namespace and returns structured cell results.
- `src/intelligence_brain/`: the trusted host.
  - `mcp.py`: async MCP client (protocol 2026-07-28, stateless Streamable HTTP, MCP tasks with cancel).
  - `gateway.py`: `RobotGateway`, the allowlisted robot operations of one robot; one result and error convention; budgets; cancellation; the motion lock.
  - `sandbox/host.py`: `WorkerHost`, starts and stops the worker, runs cells with deadlines, serves the worker's requests through the gateway.
  - `director.py`: the Director loop on the model provider.
  - `events.py`: the task's append-only JSONL run record. The task session state is in `runner.py`.
  - `runner.py`: `TaskRunner`, one task end to end. The CLI, the service, the evaluator and Studio Chat all run tasks through it.
  - `service.py`: the local task service on `127.0.0.1` (start, events, stop, status).
  - `cli.py`: `intelligence-brain serve | run | tools`.

## The worker pipe

Each line is one JSON object. Arrays travel as `{"__ndarray__": <base64 of the .npy bytes>}`.

- Host to worker: `{"type": "cell", "id": <int>, "code": <str>}`; `{"type": "reply", "id": <int>, "result": <any>}` or `{"type": "reply", "id": <int>, "error": {"kind", "message", "outcome", "failure_kind", "operation"}}`.
- Worker to host: `{"type": "request", "id": <int>, "op": <str>, "args": {..}}`; `{"type": "cell_result", "id": <int>, "ok": <bool>, "stdout", "stderr", "error": {"type", "message", "traceback"} | null, "value": <repr of the last expression> | null, "duration_s"}`.

A cell's images and progress lines are requests (`session.show`, `session.progress`), so the host owns every artifact.

## Gateway operations

The worker may name only these operations. The gateway fixes the robot: no operation takes a robot name. Positions are meters and orientations unit quaternions `[x, y, z, w]` in the robot frame (`base_link` for openarm_v2) unless a frame is named.

| Operation | Arguments | Returns |
|---|---|---|
| `robot.info` | | robot, model, robot_frame, arms (name, gripper, joint names and limits, grasp_link, approach_axis, closing_axis), cameras (name, kind, frame, carried_by, intrinsics), park pose |
| `robot.state` | | timestamp, per arm joints and grasp-point pose, per gripper opening, collision readout |
| `robot.capture` | camera, after (optional sim-clock time) | Frame: rgb (H×W×3 uint8), depth (h×w float32 meters, NaN where invalid; None for a colour camera), color and depth intrinsics, `T_base_camera` (4×4) at the capture time, timestamp, capture_index. Colour and depth come from the same capture index. |
| `robot.lookup_transform` | target_frame, source_frame, timestamp | 4×4 |
| `robot.describe_workspace` | surface_height | the endpoint's answer |
| `robot.check_positions` | points | the endpoint's answer |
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
| `planner.*` | get_planning_scene, apply_collision_objects, apply_attached_collision_object, set_allowed_collision, clear_occupancy_map | the endpoint's answer |
| `brain.*` | scan_items, identify_item, grab_item, place_item, drop_item, get_state, forget, abort | the existing Peppy brain backend's answer (`success: false` is a failure) |
| `vlm.ask` | question, images | text, from the trusted host's model, counted in the model budget |
| `session.show` | image, caption | records the image for the Director's next view |
| `session.progress` | message | one user-visible progress line |

Every operation returns `{ok: true, value}` or fails with `{kind, outcome, failure_kind, message}`: `outcome` is `refused` (the robot or the stack would not start it: leased, halted, rejected), `failed` (it started and did not succeed: unreachable, timeout, a brain `success: false`), `cancelled`, `unavailable` (the endpoint could not answer) or `blocked` (budget spent, task stopping, motion locked). A transport success is never read as a robot success.

## The existing brain backend is optional

The `brain.*` operations and the `peppy_brain.pick_place` policy use the robot's existing Peppy brain backend (`vlm_router_brain` and brain_core), whose detection needs that backend's own model provider. A deployment withholds it when it cannot work:

- `INTELLIGENCE_BRAIN_BACKEND=off` in the environment of `intelligence-brain serve` or `intelligence-brain run` (default `on`), with the reason in `INTELLIGENCE_BRAIN_BACKEND_REASON`. A task's `brain_backend` and `brain_backend_reason` options override them.
- With `off`, the gateway refuses every `brain.*` operation before it sends anything (`refused`, failure_kind `unavailable`, the message names the reason), `policies.run("peppy_brain.pick_place")` raises the same refusal before any motion, and the Director's manual leaves out `brain` and that policy and says in one line that the backend is unavailable and why. `result.json` records the setting under `brain_backend` and `options`; the service's `/health` reports it.
- The direct-tools mode never offers the backend: its tools call `brain.*` nowhere.

## Control rules

- One task at a time per robot. A new task while one runs is refused.
- Budgets per task: wall time, robot actions, model calls; deadlines per cell and per operation.
- Stop: the runner blocks new robot operations and signals the operations in flight to cancel their MCP tasks, kills the worker (each gateway call still in flight is cancelled with it and sends `tasks/cancel` for its MCP task before it ends), calls `robot.stop`, then reconciles: it reads the measured limb state until it holds still. Until that reconciliation succeeds no motion is accepted.
- A cell that ends while one of its motions runs (the cell's deadline passed, or the cell returned with a call in flight) cancels that call the same way, and the abandoned motion locks motion. The runner then sends `robot.stop` and reconciles, so the task's later motions run once the arms hold still; the cell's notes tell the Director.
- A motion whose end the gateway cannot establish (the endpoint went away mid-move) locks motion until the same reconciliation.
- Confirmations: an action whose MCP task asks for input (`input_required`, such as a person's confirmation of a safety-gated action) is cancelled and fails refused `confirmation_required`. The Brain never confirms on anyone's behalf.
- Leases and halt: every motion goes through the endpoint's `check_move` (a robot leased by another client is refused `leased`, a halted stack `halted`); the gateway surfaces those refusals and does not retry them.

## The Director

One model, one bounded loop: the task text, the robot's capabilities, the API manual and a fresh observation (chest picture with numbered instance marks, the measured instances, the robot state) go in; the model answers with one tool call at a time:

- `python(code)`: run a cell in the worker. The result is the cell's stdout, error, last value, the robot operations it made and the images it showed.
- `finish(outcome, summary, evidence)`: end the task with `success`, `partial`, `failed`, `infeasible` or `uncertain`. The runner checks that a `success` names observed evidence from after the last motion.

## Run records

Each task writes `runs/<task_id>/events.jsonl` (append-only: task, session, step ids, timestamps, operation, arguments, outcome, duration, cell code, model usage), the images it showed, and `result.json` (terminal outcome, evidence, metrics). The Director's prompt sees a bounded view, never the full record.
