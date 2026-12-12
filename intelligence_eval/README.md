# intelligence_eval

The trusted evaluator of the robot's task director (the node `task_director`, on `robot_control:v1`). It stands seeded tabletop scenarios up in the simulation, gives each instruction to the system under test, judges the outcome from simulator ground truth with independent judges, and writes reports. It is the only one of the two that reads ground truth: the director never sees it.

## Endpoints

The evaluator is an MCP client (`mcp.py`) of these endpoints, each on the loopback interface:

| Endpoint | Default | Use |
|---|---|---|
| `simulation:v1` | `http://127.0.0.1:8902/simulation/v1/mcp` (`--sim`) | worlds, ground truth, disruptions; the evaluator alone |
| `robot_control:v1` | `http://127.0.0.1:8900/robot_control/v1/mcp` (`--robot-endpoint`) | the director's tasks (`task_director.*` of the robot), chest pictures, the cleanup before an episode, the dry-run reach probe |
| `workflow_controls:v1` | `http://127.0.0.1:8904/workflow_controls/v1/mcp` | the runs of the Studio Chat workflow baseline |

## An episode of the task director

`task_client.py` runs each task with `task_director.run` of the robot inside the call: the arguments are the robot, the instruction, the options as JSON text and `started_by` `evaluation`. The director refuses an unknown option or a value of the wrong kind; `--options key=value` gives them (for example `mode=direct_tools`, `max_wall_s=600`, `brain_backend=off`).

- Each progress event of the call is one feedback message of the task (`task`, `event`, `activity`, `details`). The evaluator stores each one as a line of `episodes/<episode>.events.jsonl`.
- The call completes only for the outcome success; every other verdict fails it with `task_partial`, `task_failed`, `task_infeasible` or `task_uncertain`, an abort with `task_stopped`. Such a failure is an ended task, judged as any other: the result of the episode is the task's result record, from the answer of a success or a cancelled task, and otherwise from the details of the last event, `task_ends`. The failure of the goal (`failure_kind` and `message`) goes to the record too.
- When the evaluator's time limit passes (the task's `max_wall_s`, else 900 s, plus a grace of 120 s), the evaluator aborts the task with `task_director.abort` and waits for the call to end. When the call breaks before `task_ends`, it reads `task_director.get_state` until the robot no longer runs the task, aborting it at the time limit; the world is then judged, and the missing result makes the episode an infrastructure failure.
- The director remembers a stopped task (an abort, a closed call, its watchdog, an internal error): the tasks after it on the robot, until one of them succeeds, keep the arms still at their first look and check the hands, and so does the director's first task since it started. The record of an episode that starts after one has `after_stopped_task` true (null for the first task of a process, whose history is unknown; when it does not succeed, the next one counts as warned), and `report` lists those episodes apart.
- A task that gives no event, a request the endpoint refuses as `rejected`, and a task that ends `task_refused` (a task runs already, or the director has no model or cannot run code in isolation) are infrastructure failures: the director never moved the robot.

The Studio Chat workflow baseline (`baseline.py`) runs the same episodes through the platform's eval program instead. It is the platform's path of item steps, so it runs on a launch of its own where robot alpha has the router brain alone, `peppy stack launch simulation_mcp --join openarm_sim:alpha --with alpha.vlm_router_brain`: a robot session gives each item stage of a robot with a task director to the director, and the baseline refuses such a robot before its first episode (`full` then records it as not run; `run --system studio_workflow` on that launch and `compare` give it). A session whose workflow still calls `task_director` is an infrastructure failure, not a baseline result.

## Commands

```bash
uv run intelligence-eval run --suite dev --families T1 --out <run dir>
uv run intelligence-eval full --batch 1 --label <label>
uv run intelligence-eval validate --suite dev
uv run intelligence-eval report --out <run dir>
uv run intelligence-eval compare <run dir> <run dir>
uv run intelligence-eval scenarios --suite dev
```

The offline analyses of run records read the episode records alone:

```bash
uv run intelligence-eval numbers <run dir> [--system brain] [--json <file>] [--markdown <file>]
uv run intelligence-eval matched-scenes <run dir> <run dir> [--group manipulation]
uv run intelligence-eval rejudge <run dir> [--out <file>]
```

- `numbers`: per system, the model use, latencies, tool failures and recovery (a task meant to succeed that the judge passed after at least one failed cell).
- `matched-scenes`: the judge successes of two runs over the episodes both have, and over those that ran the same scene (layout attempt, instruction and placements), with the exact McNemar test.
- `rejudge`: the stored episodes judged again with the current judge, and where the verdict differs.

## The simulation lock and the evaluation directory

Other clients use the same simulation. `run` and `full` hold an exclusive lock on a lock file for each episode, and `validate` for each scenario (`lock.py`). The lock file is `--sim-lock`, else `$INTELLIGENCE_EVAL_SIM_LOCK`; without either, no lock is taken. A live test locks the same file, for example `flock "$INTELLIGENCE_EVAL_SIM_LOCK" <command>`.

The evaluation directory (held-out seeds, results) is `--eval-root`, else `$INTELLIGENCE_EVAL_ROOT`, else `intelligence-workspace/evaluation` of the first parent directory that has one.

## Tests

```bash
uv run pytest -q
```

The tests run offline against in-process fakes of the simulation, the robot endpoint and the robot's task director.
