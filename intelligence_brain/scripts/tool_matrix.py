"""The tool matrix: each capability the Brain exposes, the live tests that
exercise it, and their results from JUnit reports: the live suite against
the running simulation, and the code worker's tests, which run the real
Apptainer worker on this host (they need no simulation).

    flock <sim.lock> uv run pytest -m live tests/live -v --junitxml=live.xml
    uv run pytest tests/test_sandbox.py -v --junitxml=sandbox.xml
    uv run python scripts/tool_matrix.py live.xml sandbox.xml --markdown tool_matrix.md --json tool_matrix.json

A capability is PASS only when every test listed for it passed in the
report; a test missing from the report makes it NOT RUN, a failed or
errored one FAIL, a skipped one SKIPPED. With several reports, a test's
result is its last one (pass reruns after the full suite), and every
earlier failure stays in the table: such a capability is "PASS (failed in
k of n runs)", with the failure messages in the JSON. Each run is shown
with the name of its report, so name a report after what differed in its
run (for example the backend's model).
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

G = "test_gateway_live"
T = "test_tools_live"
B = "test_brainlib_live"
J = "test_joint_goal_live"
L = "test_lease_live"
K = "test_brain_backend_live"
S = "test_sandbox"

# Operations of the existing Peppy brain backend (vlm_router_brain): optional
# (01_BRAIN_AND_TOOLS: not ready means clearly unavailable, not stubbed). A
# skip of theirs is shown as such, next to the row of the withheld backend.
OPTIONAL = {
    "brain.scan_items / brain.identify_item",
    "brain.grab_item / brain.place_item (success flag kept)",
    "brain.drop_item",
    "policies.run('peppy_brain.pick_place') (existing Peppy backend)",
}

# (capability group of handoff 01, operation or function, implementation path, tests)
MATRIX: list[tuple[str, str, str, list[str]]] = [
    ("Discovery & state", "robot.info", "gateway -> robot.get_identity/describe_sensors/limb_state", [f"{G}::test_info_and_state"]),
    ("Discovery & state", "robot.state", "gateway -> resource robot.limb_state + collision_status", [f"{G}::test_info_and_state", f"{B}::test_move_arm_joints"]),
    ("Discovery & state", "robot.describe_workspace", "gateway -> robot.describe_workspace", [f"{T}::test_workspace_and_positions"]),
    ("Discovery & state", "brain.get_state / brain.forget / brain.abort", "gateway passthrough -> brain.*", [f"{T}::test_brain_state_abort_forget"]),
    ("Camera & calibration", "robot.capture chest (synchronized RGB-D, intrinsics, extrinsics)", "gateway -> resources latest_frame + latest_depth_samples + lookup_transform", [f"{G}::test_capture_chest_synchronized", f"{B}::test_observe_measures_scene_a"]),
    ("Camera & calibration", "robot.capture wrist (after motion)", "gateway -> camera.look on wrist cameras, after=timestamp", [f"{G}::test_capture_wrist_cameras_and_after", f"{B}::test_look_from_above_and_vlm"]),
    ("Camera & calibration", "robot.lookup_transform", "gateway -> robot.lookup_transform", [f"{G}::test_lookup_transform", f"{B}::test_observe_measures_scene_a"]),
    ("Recognition & segmentation", "perception.segment_tabletop (skills.observe)", "brainlib.perception (plane RANSAC + depth instances + colour) in the worker", [f"{B}::test_observe_measures_scene_a"]),
    ("Recognition & segmentation", "brain.scan_items / brain.identify_item", "gateway passthrough -> vlm_router_brain detector (Gemini Robotics-ER by default; Claude Opus 5.5 on the opt-in route)", [f"{G}::test_brain_scan_items", f"{T}::test_brain_identify_grab_place"]),
    ("Recognition & segmentation", "vlm.ask (pictures to the VLM)", "runner session handler -> Claude (trusted process)", [f"{B}::test_look_from_above_and_vlm"]),
    ("Spatial computation", "geometry.pixel_to_base / project / plane, heights, extents", "brainlib.geometry + perception in the worker", [f"{B}::test_observe_measures_scene_a"]),
    ("Spatial computation", "robot.check_positions", "gateway -> robot.check_positions", [f"{T}::test_workspace_and_positions"]),
    ("Planning (dry run)", "robot.check_arm_move", "gateway -> robot.check_arm_move", [f"{G}::test_check_arm_move_reachable_and_unreachable"]),
    ("Planning (dry run)", "robot.plan_arm_move", "gateway -> planner.plan_joint_path (never executes)", [f"{T}::test_plan_arm_move_never_moves"]),
    ("Planning (dry run)", "robot.check_line", "gateway -> planner.plan_cartesian_path", [f"{T}::test_check_line"]),
    ("Planning (dry run)", "robot.check_line from given start joints (a plan's end configuration)", "gateway -> planner.plan_cartesian_path start_joint_positions", [f"{J}::test_check_line_from_planned_joints"]),
    ("Planning (dry run)", "robot.check_joint_path", "gateway -> planner.check_joint_path", [f"{T}::test_check_joint_path"]),
    ("Planning scene", "planner.get_planning_scene / apply_collision_objects / set_allowed_collision / apply_attached_collision_object", "gateway -> planner.*", [f"{T}::test_planner_scene_round_trip", f"{B}::test_pick_and_place_on_the_plate"]),
    ("Planning scene", "planner.clear_occupancy_map", "gateway -> planner.clear_occupancy_map", [f"{T}::test_clear_occupancy_map"]),
    ("Motion", "robot.move_arm (straight line, contact stop)", "gateway -> robot.move_arm", [f"{G}::test_move_arm_straight_line", f"{B}::test_pick_and_place_on_the_plate"]),
    ("Motion", "robot.move_arm_planned (collision-aware)", "gateway -> planner.plan_joint_path + robot.execute_joint_path", [f"{G}::test_move_arm_planned_where_no_line_reaches", f"{B}::test_pick_and_place_on_the_plate"]),
    ("Motion", "robot.move_arm_planned_joints (a chosen arm configuration)", "gateway -> planner.plan_joint_path goal_joint_constraints + robot.execute_joint_path", [f"{J}::test_move_arm_planned_joints_reaches_the_plan", f"{J}::test_joint_target_beyond_a_limit_is_rejected"]),
    ("Motion", "robot.move_arm_joints", "gateway -> robot.move_arm_joints", [f"{B}::test_move_arm_joints"]),
    ("Motion", "robot.move_to_ready / robot.move_to_home", "gateway -> postures", [f"{G}::test_move_to_ready", f"{T}::test_move_to_home_then_ready"]),
    ("Motion", "robot.stop and task cancel", "gateway -> robot.stop, MCP tasks/cancel", [f"{T}::test_robot_stop_ends_a_move", f"{G}::test_cancel_during_long_move"]),
    ("Gripper & manipulation", "robot.move_gripper", "gateway -> robot.move_gripper", [f"{G}::test_gripper_open_and_close"]),
    ("Gripper & manipulation", "brain.grab_item / brain.place_item (success flag kept)", "gateway passthrough -> brain_core scripted grasp", [f"{T}::test_brain_identify_grab_place"]),
    ("Gripper & manipulation", "brain.drop_item", "gateway passthrough -> brain_core", [f"{B}::test_brain_grab_then_drop"]),
    ("Gripper & manipulation", "skills.pick + skills.place_on (held-state coherence)", "brainlib.skills in the worker", [f"{B}::test_pick_and_place_on_the_plate", f"{B}::test_carrying_keeps_clear_of_other_objects"]),
    ("Gripper & manipulation", "skills.place_at / skills.release / skills.clear_planning_scene", "brainlib.skills in the worker", [f"{B}::test_place_at_release_and_clear"]),
    ("Active perception", "skills.look_from_above (wrist view after a planned move)", "brainlib.skills in the worker", [f"{B}::test_look_from_above_and_vlm"]),
    ("Verification", "fresh observation after an action (policy evidence)", "brainlib.policies + skills.observe", [f"{B}::test_skills_pick_place_policy"]),
    ("Policies", "policies.run('skills.pick_place')", "brainlib.policies", [f"{B}::test_skills_pick_place_policy"]),
    # Scene E, the layout of a held-out episode in which the backend completed a
    # grab and a place (the backend's place aims at the target's centre, and in
    # scenes A and D no arm that grabs the apple reaches above the plate's
    # centre: those tests measure that limit and are reported beside the table).
    ("Policies", "policies.run('peppy_brain.pick_place') (existing Peppy backend)", "brainlib.policies -> brain.*", [f"{B}::test_peppy_brain_pick_place_policy_stack"]),
    ("Code-as-Policy runtime", "cells in the worker: persistent variables, the last expression's value, tracebacks, robot errors with their Peppy fields", "sandbox.Worker (Apptainer) <-> gateway over pipes", [f"{S}::test_variables_persist_and_the_last_expression_is_the_value", f"{S}::test_an_exception_comes_back_with_the_cells_traceback", f"{S}::test_a_robot_error_surfaces_with_its_fields"]),
    ("Code-as-Policy runtime", "isolation: no route to the host's loopback (MCP, simulation), no DNS or internet, no host environment, home or source tree, read-only brainlib, no capabilities", "apptainer --containall --no-home --cleanenv --network none", [f"{S}::test_no_tcp_to_the_hosts_loopback", f"{S}::test_no_dns_no_internet_no_host_address", f"{S}::test_subprocesses_have_no_network_and_no_capabilities", f"{S}::test_host_environment_is_not_visible", f"{S}::test_no_host_home_and_no_source_tree", f"{S}::test_brainlib_is_read_only", f"{S}::test_worker_command_isolation_flags"]),
    ("Code-as-Policy runtime", "bounds: scratch space, process count, memory, cell deadline (killed, next cell in a fresh worker)", "sandbox limits", [f"{S}::test_scratch_space_is_bounded", f"{S}::test_the_process_limit_stops_a_fork_flood", f"{S}::test_the_memory_limit_stops_a_huge_allocation", f"{S}::test_a_cell_past_its_deadline_is_killed_and_the_next_cell_restarts"]),
    ("Code-as-Policy runtime", "cancellation in the worker: an interrupt or deadline cancels the in-flight robot request, stop kills every worker process", "sandbox.Worker interrupt/stop", [f"{S}::test_interrupt_cancels_the_handler_call_and_ends_the_cell", f"{S}::test_a_deadline_during_a_handler_call_cancels_it", f"{S}::test_stop_kills_every_process_of_the_worker"]),
    ("Runtime & control", "stop during a cell's motion (worker + robot goal)", "runner.TaskRun.stop -> gateway.cancel, worker interrupt, robot.stop, reconcile", [f"{B}::test_stop_during_a_cell_motion"]),
    ("Runtime & control", "halted robot refuses motion", "daemon check_move via MCP", [f"{T}::test_halted_robot_refuses_motion"]),
    ("Runtime & control", "refusals surfaced with Peppy outcome and failure kind", "gateway error convention", [f"{T}::test_halted_robot_refuses_motion", f"{J}::test_joint_target_beyond_a_limit_is_rejected", f"{L}::test_a_task_is_refused_while_another_holder_has_the_lease"]),
    ("Runtime & control", "existing brain backend withheld when not usable (brain.* and peppy_brain.pick_place refused `unavailable` before any request, left out of the Director's manual)", "TaskOptions.brain_backend -> gateway refusal + policies + manual", [f"{K}::test_a_task_with_the_backend_off_is_refused_brain_calls"]),
    ("Runtime & control", "robot lease of a task (brain_lease node: held open while the task runs, released at its end; refused while another holder has it)", "runner TaskLease -> nodes-hub brain_lease on 127.0.0.1:8911", [f"{L}::test_a_task_holds_the_lease_while_it_runs", f"{L}::test_a_task_is_refused_while_another_holder_has_the_lease"]),
]


def read_reports(paths: list[Path]) -> dict[str, dict]:
    """test key (module::name) -> {status, seconds, message} from JUnit files; later files win."""
    results: dict[str, dict] = {}
    for path in paths:
        for case in ET.parse(path).getroot().iter("testcase"):
            module = case.get("classname", "").split(".")[-1]
            key = f"{module}::{case.get('name')}"
            status, message = "passed", ""
            for child in case:
                if child.tag in ("failure", "error"):
                    status, message = "failed", (child.get("message") or "")[:300]
                elif child.tag == "skipped":
                    status, message = "skipped", (child.get("message") or "")[:300]
            history = results.get(key, {}).get("history", [])
            history = history + [{"status": status, "message": message, "report": str(path)}]
            results[key] = {"status": status, "seconds": round(float(case.get("time", 0.0)), 2), "message": message, "report": str(path), "history": history}
    return results


def failures_of(tests: list[str], results: dict[str, dict]) -> tuple[int, int]:
    """(failed runs, runs) over the listed tests' histories."""
    runs = [entry for test in tests for entry in results.get(test, {}).get("history", [])]
    return sum(1 for entry in runs if entry["status"] == "failed"), len(runs)


def verdict(tests: list[str], results: dict[str, dict]) -> str:
    statuses = [results.get(test, {}).get("status", "not run") for test in tests]
    if any(status == "failed" for status in statuses):
        return "FAIL"
    if any(status == "not run" for status in statuses):
        return "NOT RUN"
    if any(status == "skipped" for status in statuses):
        return "SKIPPED"
    return "PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    results = read_reports(args.reports)
    rows = []
    for group, operation, path, tests in MATRIX:
        result = verdict(tests, results)
        failed, runs = failures_of(tests, results)
        if result == "PASS" and failed:
            result = f"PASS (failed in {failed} of {runs} runs)"
        if result == "SKIPPED" and operation in OPTIONAL:
            result = "SKIPPED (optional backend)"
        rows.append(
            {
                "group": group,
                "operation": operation,
                "implementation": path,
                "verdict": result,
                "tests": [{"test": test, **results.get(test, {"status": "not run"})} for test in tests],
            }
        )
    lines = ["| Capability | Operation | Implementation | Live tests (s) | Result |", "|---|---|---|---|---|"]
    for row in rows:
        tests = "<br>".join(
            f"`{item['test'].split('::')[1]}` {item['status']} ({item.get('seconds', '-')})"
            + (f", runs: {', '.join(entry['status'] + ' (' + Path(entry['report']).stem + ')' for entry in item['history'])}" if len(item.get("history", [])) > 1 else "")
            for item in row["tests"]
        )
        lines.append(f"| {row['group']} | {row['operation']} | {row['implementation']} | {tests} | {row['verdict']} |")
    names = ("PASS", "FAIL", "SKIPPED", "SKIPPED (optional backend)", "NOT RUN")
    counts = {name: sum(1 for row in rows if row["verdict"].split(" (failed")[0] == name) for name in names}
    counts["PASS after a failed run"] = sum(1 for row in rows if row["verdict"].startswith("PASS (failed"))
    lines.append("")
    lines.append(", ".join(f"{name} {count}" for name, count in counts.items() if name != "PASS after a failed run") + f" of {len(rows)} capabilities; {counts['PASS after a failed run']} of the PASS rows failed in an earlier run")
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n")
    if args.json:
        args.json.write_text(json.dumps({"rows": rows, "counts": counts, "reports": [str(p) for p in args.reports]}, indent=1))
    return 0 if counts["FAIL"] == 0 and counts["NOT RUN"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
