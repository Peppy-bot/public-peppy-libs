# arm_control_core

The control of a robot's two 7-joint arms with grippers, as a backbone runs
it: the admission of each `limb_motion` and `postures` goal, each arm's
planner, the self-collision governor over both arms and both grippers as one
governed configuration of sixteen degrees of freedom, the gripper moves, the
lift that carries the arms on a robot with one, the judgment of a joint path
beside the loop, and the coordination loop that governs both arms each tick
and runs the lift beside them. It holds no generated type: a node gives it the
glue its contracts generate.

## What a node supplies

| | |
|---|---|
| the parameters | `config::ArmParams`, field for field from its generated parameters, which `config::ArmLaunch::parse` parses at setup |
| the robot's model | the `robot_description::Driven` its own `NodeArms` of `robot_description::TWO_ARM_LIMBS` gives, on the bodies it runs, which `bringup::bringup` takes |
| the streams | `bringup::bringup`'s `NodeEnds`: the leader's commands, the measured arm and gripper, the queues of admitted goals and the move slots, which the node's listeners fill with what `streams`' parsers give and `streams::follow_pair` follows, and its handlers claim and send |
| the output port | `outputs::Outputs` over its publishers: each governed setpoint, each relayed measurement, the proximity readout, the limb state snapshot and its transforms, each built under the timestamp the loop gives it and published, or the `control_core::port::PortError` of why not; the node hands it to `outputs::Publishers::new` with the runtime clock, the transforms `bringup` gives, the robot's tree and its own publisher of the tree |
| the goal contexts | `planner::MoveArmJointsContext`, `planner::MoveArmContext`, `gripper_move::MoveGripperContext` and `actions::postures::PostureContext` over its generated contexts: the cancel a goal received, and its end |
| the lift | on a robot with a lift, a `lift::Lift` over its measurements, the queue of its admitted goals, its move slot and its status (`lift::LiftStatus`), which the loop writes each tick and the node's handler admits a goal on, with the run of its goals (`lift::run::LiftRun`), its sends (`port::LiftPort` over its publishers of the lift's pairing slot and of lift_states) and each goal's context (`lift::LiftContext`); the base the lift stands on as a goal of the lift reads it and holds it (`lift::LiftBase`), over the base's state and move slot; a node whose robot has none passes `None::<Lift<NoLift>>` |
| the fields of each request | `actions::*::*Fields`, field for field from the generated request; each generated member takes the kind of the same name (`Failure::for_member`, `TargetFailure::for_member`, `PathFailure::for_member`) |
| the clock | the clock peppy's runtime binds the node to, as control_core's `node_clock::RuntimeClock`, which `bringup::bringup` takes: the time of a result that has no measurement, which fails `attempt_failed` with the clock's error while it gives no time |

Every pose of an arm in the robot frame passes through its planner. What a
result gives and what a leader's pose stream steps toward stand on the base
frame the planner holds (`Planner::root_ee_pose`), which the loop moves to the
lift's measured position at the head of each tick; what the loop relays and
snapshots stands on the base frame of the lift's position at the time of the
measured joints (`Planner::root_ee_pose_on`).

## Module map

| Module | Owns | Why it lives here |
|---|---|---|
| `robot.rs` | the robot a backbone on this crate is built for (`ARMS` arms of `ARM_DOF` joints, each arm's and gripper's name from robot_description's `TWO_ARM_LIMBS`, with their lookups), a request's arm or gripper by name, the postures of a named state | a node declares the bodies it runs these arms on (robot_description's `NodeArms` of `TWO_ARM_LIMBS`), and a model of another shape or body ends it, naming the models it runs |
| `config.rs` | the arms' parameters as the launcher gives them (`ArmParams`) and parsed (`ArmLaunch`), each refusal naming its parameter | the arms' half of every backbone's launch, read once |
| `bringup.rs` | the arms' control built from the robot's description: the arm models and their bases (`Arm::base_frame_at`, at the lift's lower limit on a robot with a lift, and on fixed joints alone, as an OpenArm's, on one with none), the collision meshes on disk, the governor, the path checker, the joint limits check, the planners, the transforms and the channels between the loop and the node (`NodeEnds`) | one bringup for every backbone of these arms |
| `types.rs` | the limb tables, with the handler of `get_limb_names` a node declares by `limb_names_handler!`, every arm's joints in one vector | shared primitives; `ArmId` and `PerArm` come from `robot_description`, `ARM_DOF` and `JointVec` from `srs_model` |
| `upstream.rs` | `UpstreamMode` (which upstream slot kind is followed) + `Upstream` (the parsed joint or pose command) | one command authority per arm is unrepresentable, not checked per tick |
| `arm_order.rs` | `ArmOrder`, the arms a request names in its order, on `control_core::requested_arms` | one reading of a request's `arms` for `execute_joint_path` |
| `failure.rs` | the failure kinds of the moves and of `check_arm_move` with their names (control_core's `FailureName`), by which each generated member takes them, control_core's failure of a command the robot's tree cannot place in those kinds (`TargetFailure`), whose kind of a placement reaches the members that place a frame, the failure of a path the backbone plans or judges (`PathFailure`), whose `unreachable` reaches the members that run one, the refusals of a busy limb, and the failure of a follower that stopped reporting | one failure crosses from a posture share to its posture goal; a placement's kind reaches no member that places nothing |
| `actions/` | the admission of each goal a caller sends: its fields parsed, field for field from the node's generated request (`JointMoveFields`, `MoveArmFields`, `GripperGoalFields`, `PathGoalFields`, `LiftGoalFields`), its limbs checked and claimed, a goal of the lift holding every limb and the base, the posture and `execute_joint_path` goals run to their one result, and the plan check; the times and tolerances every move goal names by control_core's `MoveSeconds` and `PositiveFinite::parse_field` | execution belongs to the planner/coordinator that owns the state; the node's handlers hold the generated types |
| `coordinator.rs` | the tick, each gripper's target and chase, the upstream relay, sent through the output port | IO orchestration; its seam with the safety core is exactly one `govern_along` call, which is why the governor is not folded into it |
| `liveness.rs` | follower admission (`Live` / `Reanchor` / `Stale`) | delivery-cadence policy for the coordinator, independent of any message type |
| `lift.rs` | the lift that carries the arms (`Lift`): the lift of the robot's model a backbone runs on its lift's pairing slot, its group named by the slot and its step the least spacing of its named states (`LiftModel`), its measurements over lift_state's silence, whether its sensing reports, as the loop judges it each tick and a goal handler reads it (`LiftStatus`), the goals of `lift_motion` a node's handler admits (`LiftGoal`), its move slot, the run of each goal (`LiftControl`, `LiftContext`), the base the lift stands on (`LiftBase`), its sends through its port (`LiftOutputs`), and the refusal and the failure of the lift's silence | the loop runs the lift beside the arms: each arm's base stands on the lift's position, and the guard judges the lift's command with the arms where the tick governed them |
| `lift/run.rs` | the run of the lift's goals (`LiftRun`): the pre-move check, the plan on the runtime clock and its chase, the ends of a goal in `lift_motion`'s order, and the hold after an end once the lift moved | the loop drives it once a tick through `LiftControl`, and its stand-ins test the loop alone |
| `planner.rs` | per-arm mode machine (Follow / joint move / Cartesian move / share of an `execute_joint_path` path) -> one rate-limited candidate + the stream-tick Jacobian | knows one arm only, but for the path its share follows; never the collision model |
| `planner/path.rs` | the shares of an `execute_joint_path` path: its start on the arms it names (`start_path`), its judgment (`judge_path`, `resume_judged_path`), the pace a committed step plays its clock at, one pace for the two clocks of a path of both arms (`commit_both`) | reaches the collision model only through the `PathGuard` `judge_path` is handed |
| `planner/stream_smoothing.rs` | the smoothing of a streamed pose's steps: one Butterworth per joint at MoveIt Servo's default cutoff for the control period | a smoother can overshoot its input, so the planner holds its output to the velocity limit |
| `path_checks.rs` | the judgments of `execute_joint_path` paths on a blocking thread, and the resumption of their shares on the tick each judgment comes | the loop never waits on a judgment |
| `settle.rs` | `Settle`, `PoseTolerance` (the slack a Cartesian move settles within), `ContactGap` (the gap a goal names for a contact), the verdict an arm move gets on each tick, and how far a joint target or a grasp point still stands from its target | one rule for the joint move, the joint path and the Cartesian move |
| `gripper_move.rs` | gripper move execution: a `move_gripper` goal, or the close of a gripper for a `move_to_home` goal, admitted into a free gripper, the effort cap it relays, the terminal it gets once the jaws stand still, its settle timeout passes or its travel timeout runs out, and the end of its goal or the report to its posture goal | the gripper analog of `planner.rs` + `settle.rs`; the coordinator drives it each tick |
| `governor/mod.rs` | `GovState`, the pipeline, the runtime controls, disposition and readout | the only mutable resource is the collision model |
| `governor/sense.rs` | the pre-projection model read (`Sensed`) | limiters and the projection decide on one snapshot |
| `governor/model.rs` | `ConfiguredModel`, the only door to the collision model | every query takes the whole configuration; stale-placement reads are unrepresentable |
| `governor/limiters/` | the `Limiter` trait, one module per limiter, and `allowance.rs` (the `Allowance`/`Limits` currency they speak) | everything expressible as a per-DOF fraction lives together |
| `governor/path_check.rs` | `PathChecker`, a joint path walked against the step floor before the move starts on a copy of the governor's collision model, and `GuardAt`, the guard it is walked against | the floor scan's resolution and floor, over a whole path |
| `governor/barrier.rs` | the projection and the floor scan | the two stages that are not per-DOF fractions |
| `streams.rs` | what the loop's streams deliver: `JointState` of a part of any joint count (`ArmState` an arm's), `GripperState`, `GripperCommand`, `GovernorConfig`, `LeaderActivity`, when a leader last streamed a limb, and the lift's measured state; the parse of each message, a pose setpoint placed by the robot's tree, and `follow_pair`, the receive policy of a paired stream | the node's listeners hand each message over field for field at the boundary |
| `outputs.rs` | `Outputs`, the output port the loop sends through, `Publishers`, every output with its throttled failure log (control_core's `Slot`), its stamp on the runtime clock and the take of each snapshot's transforms into the robot's tree, and `LimbStateSnapshot` | the node implements the port over its publishers; one stamp and one failure log for every backbone |
| `transforms.rs` | `JointTransforms`, the message on transforms of every arm and finger joint at a snapshot's measurement | the joints the loop measures are the library's |
| `test_support.rs` | the fixtures the unit tests of this crate share beside `arm_fixtures`' robots: the planners, guards, goal contexts and goals of the tests | one set of planners and guards for every suite of the crate |
| `node_macros_tests.rs` | the tests of the macros a node expands, each against stand-ins of the generated items it names, the crate root standing in for the node's `peppygen` and `peppylib` in the unit tests' build | it takes this crate's test code (`test_support`'s `TestBase`, `arm_params`, `plan_config`, `limbs`, `lift_status` and `placer_on_a_moving_mount`), so it is a unit test |

## Testing

```sh
cargo test
```

The governor's simulation-loop tests fire thousands of distance queries, so
the dev profile builds the geometry crates (`self_collision_model`,
`collision_geometry`, `srs_model`, `chain_kinematics`, `nalgebra`) at
opt-level 3. Two hand-run reports ship with the suite:
`governor_tick_timing_report` and `control_rate_sweep`, both
`cargo test --release <name> -- --ignored --nocapture`.
