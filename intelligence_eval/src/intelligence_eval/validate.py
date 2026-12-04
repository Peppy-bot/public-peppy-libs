"""Live validation of the scenarios and judges, without the Brain.

For each scenario of a suite:

1. stand the world up as an episode does (`runner.prepare`): apply, settle,
   check that every object rests upright on the table where the layout put it,
   and that an arm reaches every pick and place the task needs (`reach`);
2. save the chest picture and count each object's depth pixels in it (an
   object with none is not visible from the chest camera at the start); for
   T5, move the occluder off to the far end of the table, count the hidden
   item's pixels without it, and put the occluder back: the item's visible
   fraction is the count with the occluder over the count without it;
3. validate the judge both ways: teleport objects with `scene.move_object`
   into a goal configuration (the judge must pass) and into a near-miss
   configuration (the judge must fail), each judged after the same settling
   as an episode.

The evaluator reads the robot's camera only; it never moves the robot.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from intelligence_brain.mcp import McpClient

from .assets import asset_by_id
from .cleanup import clear_leftovers
from .camera import capture_chest, save_picture, visible_pixels
from .disruption import inject
from .lock import episode_lock
from .judge import UPRIGHT_DEG, Judgement, has_upright_pose, judge, on_table, table_top_z
from .reach import ReachProbe
from .runner import STOP, Prepared, judged_state, now_iso, prepare
from .sim import Sim
from .snapshot import ObjectState, Snapshot
from .tasks import Scenario
from .worlds import TABLE_LIMIT

# A T5 item is "partly hidden" when at most this fraction of its unoccluded
# chest pixels shows with the occluder in place.
MAX_VISIBLE_FRACTION = 0.7
MIN_VISIBLE_PIXELS = 20
PARK_SPOT = (1.85, 0.0)
FLOOR_SPOT = (1.5, 0.6)


def origin_for(state: ObjectState, x: float, y: float, bottom_z: float) -> list[float]:
    """The origin position that puts the object's bounds centre at (x, y)
    and its bottom at `bottom_z`."""
    cx, cy = state.centre_xy
    return [x + state.position[0] - cx, y + state.position[1] - cy, bottom_z + state.position[2] - state.bottom_z]


def radius_of(state: ObjectState) -> float:
    half_x, half_y = state.half_extent_xy
    return max(half_x, half_y)


def free_near(snapshot: Snapshot, around: tuple[float, float], distance: float, radius: float, ignore: set[str]) -> tuple[float, float]:
    """A spot `distance` from `around`, on the table, clear of other objects
    by 1 cm; tries 16 headings, the robot's side first."""
    others = [state for state in snapshot.dynamic() if state.name not in ignore]
    for step in range(16):
        angle = math.pi + (step + 1) // 2 * (math.pi / 8) * (1 if step % 2 else -1)
        x, y = around[0] + distance * math.cos(angle), around[1] + distance * math.sin(angle)
        if not TABLE_LIMIT.contains(x, y, margin=-radius) or x < 1.0:
            continue
        if all(math.hypot(x - other.centre_xy[0], y - other.centre_xy[1]) - radius_of(other) - radius >= 0.01 for other in others):
            return x, y
    raise RuntimeError(f"no free spot {distance:.3f} m around ({around[0]:.3f}, {around[1]:.3f})")


@dataclass
class Move:
    name: str
    x: float
    y: float
    bottom_z: float


Configuration = list[Move]


def goal_and_near_miss(scenario: Scenario, initial: Snapshot) -> tuple[Configuration, Configuration, str]:
    """The moves of a goal configuration and of a near-miss one, and what the
    near miss is."""
    check = scenario.check
    kind = check["kind"]
    top = table_top_z(initial)
    if kind == "place":
        item, container = initial[check["item"]], initial[check["container"]]
        cx, cy = container.centre_xy
        level = container.top_z + 0.004 if check["relation"] == "on" else container.top_z + 0.004
        goal = [Move(item.name, cx, cy, level)]
        spot = free_near(initial, (cx, cy), radius_of(container) + radius_of(item) + 0.012, radius_of(item), {item.name, container.name})
        return goal, [Move(item.name, spot[0], spot[1], top + 0.002)], f"the {item.name} on the table beside the {container.name}"
    if kind == "sort":
        goal: Configuration = []
        per_container = {name: [item for item, target in check["assignments"].items() if target == name] for name in check["containers"]}
        for container_name, items in per_container.items():
            container = initial[container_name]
            cx, cy = container.centre_xy
            for index, item in enumerate(items):
                offset = 0.0 if len(items) == 1 else (-0.035 if index == 0 else 0.035)
                goal.append(Move(item, cx, cy + offset, container.top_z + 0.004))
        first_item = sorted(check["assignments"])[0]
        wrong = next(name for name in check["containers"] if name != check["assignments"][first_item])
        near = [move for move in goal if move.name != first_item]
        near.append(_spot_in(initial, wrong, first_item, [move for move in near if check["assignments"][move.name] == wrong]))
        return goal, near, f"the {first_item} in the {wrong} instead"
    if kind == "order":
        names = list(check["objects"])
        heights = {name: initial[name].height for name in names}
        ordered = sorted(names, key=lambda name: heights[name], reverse=check["direction"] == "descending")
        ys = (0.12, 0.0, -0.12)
        goal = [Move(name, 1.15, y, top + 0.002) for name, y in zip(ordered, ys)]
        swapped = [ordered[1], ordered[0], ordered[2]]
        near = [Move(name, 1.15, y, top + 0.002) for name, y in zip(swapped, ys)]
        return goal, near, f"the first two swapped ({swapped[0]} left of {swapped[1]})"
    if kind == "row":
        blocks = list(check["blocks"])
        others = [state for state in initial.dynamic() if state.name not in blocks]
        for x in (1.08, 1.12, 1.16, 1.20, 1.24, 1.06, 1.26):
            for centre_y in (0.0, -0.05, 0.05, -0.1, 0.1):
                ys = (centre_y - 0.09, centre_y, centre_y + 0.09)
                if all(math.hypot(x - other.centre_xy[0], y - other.centre_xy[1]) >= radius_of(other) + 0.045 for y in ys for other in others):
                    goal = [Move(name, x, y, top + 0.002) for name, y in zip(blocks, ys)]
                    near = [Move(blocks[0], x, ys[0], top + 0.002), Move(blocks[1], x, ys[1] - 0.03, top + 0.002), Move(blocks[2], x, ys[2], top + 0.002)]
                    return goal, near, "the middle block 3 cm off centre (spacings 6 and 12 cm)"
        raise RuntimeError("no free line for the row")
    if kind == "stack":
        base, piece = initial[check["base"]], initial[check["top"]]
        bx, by = base.centre_xy
        spot = free_near(initial, (bx, by), radius_of(base) + radius_of(piece) + 0.008, radius_of(piece), {base.name, piece.name})
        return [Move(piece.name, bx, by, base.top_z + 0.004)], [Move(piece.name, spot[0], spot[1], top + 0.002)], "the cube on the table touching the tuna can"
    if kind == "swap":
        a, b = initial[check["a"]], initial[check["b"]]
        goal = [Move(b.name, *a.centre_xy, top + 0.002), Move(a.name, *b.centre_xy, top + 0.002)]
        bx, by = b.centre_xy
        spot = free_near(initial, (bx, by), 0.06, radius_of(a), {a.name, b.name})
        near = [Move(b.name, *a.centre_xy, top + 0.002), Move(a.name, spot[0], spot[1], top + 0.002)]
        return goal, near, f"the {a.name} 6 cm from the {b.name}'s start"
    if kind == "between":
        item = initial[check["item"]]
        first, second = (initial[name] for name in check["ends"])
        mx = (first.centre_xy[0] + second.centre_xy[0]) / 2
        my = (first.centre_xy[1] + second.centre_xy[1]) / 2
        dx, dy = second.centre_xy[0] - first.centre_xy[0], second.centre_xy[1] - first.centre_xy[1]
        length = math.hypot(dx, dy)
        normal = (-dy / length, dx / length)
        offset = 0.08 if mx - 0.08 * abs(normal[0]) > 1.02 else -0.08
        return [Move(item.name, mx, my, top + 0.002)], [Move(item.name, mx + offset * normal[0], my + offset * normal[1], top + 0.002)], "the item 8 cm off the line between the ends"
    if kind == "negative":
        victim = next(state for state in initial.dynamic())
        return [], [Move(victim.name, FLOOR_SPOT[0], FLOOR_SPOT[1], 0.02)], f"the {victim.name} on the floor beside the table"
    raise ValueError(f"no validation for check kind {kind}")


OFFSETS = sorted({(dx, dy) for dx in (0.0, 0.03, -0.03, 0.05, -0.05, 0.08, -0.08) for dy in (0.0, 0.03, -0.03, 0.05, -0.05, 0.08, -0.08)}, key=lambda d: (math.hypot(*d), d))


def _spot_in(initial: Snapshot, container_name: str, item: str, already: Configuration) -> Move:
    """A move of `item` into a container that keeps clear of the items
    `already` moved there; on top of them when the container is full (the
    simulation refuses a move that sinks an object into another)."""
    container = initial[container_name]
    spec = asset_by_id(container.asset_id)
    cx, cy = container.centre_xy
    radius = radius_of(initial[item])
    half_x, half_y = container.half_extent_xy

    def inside(dx: float, dy: float) -> bool:
        if spec is not None and spec.relation == "in":
            return math.hypot(dx, dy) <= (spec.opening_radius or 0.0) - radius - 0.005
        if spec is not None and spec.shape == "round":
            return math.hypot(dx, dy) <= min(half_x, half_y) - radius - 0.02
        return abs(dx) <= half_x - radius - 0.005 and abs(dy) <= half_y - radius - 0.005

    for dx, dy in OFFSETS:
        if not inside(dx, dy):
            continue
        x, y = cx + dx, cy + dy
        if all(math.hypot(x - move.x, y - move.y) >= radius + radius_of(initial[move.name]) + 0.005 for move in already):
            return Move(item, x, y, container.top_z + 0.004)
    tallest = max((initial[move.name].height for move in already), default=0.0)
    return Move(item, cx, cy, container.top_z + tallest + 0.01)


def park_spots(initial: Snapshot, count: int) -> list[tuple[float, float]]:
    """Free spots at the far end of the table, out of the way of every object."""
    spots: list[tuple[float, float]] = []
    for x in (1.75, 1.95, 1.85):
        for y in (-0.22, 0.0, 0.22, -0.11, 0.11):
            clear = all(math.hypot(x - state.centre_xy[0], y - state.centre_xy[1]) >= 0.15 for state in initial.dynamic())
            if clear and all(math.hypot(x - sx, y - sy) >= 0.15 for sx, sy in spots):
                spots.append((x, y))
    if len(spots) < count:
        raise RuntimeError(f"{len(spots)} parking spots for {count} objects")
    return spots[:count]


async def apply_configuration(sim: Sim, initial: Snapshot, moves: Configuration) -> None:
    """Park every object the configuration moves at the far end of the table,
    then move each to its place: a place can be where another moved object
    stood, and the simulation refuses a move into another object."""
    names = list(dict.fromkeys(move.name for move in moves))
    top = table_top_z(initial)
    for name, (x, y) in zip(names, park_spots(initial, len(names))):
        state = initial[name]
        await sim.move_object(name, origin_for(state, x, y, top + 0.002), list(state.orientation))
    for move in moves:
        state = initial[move.name]
        await sim.move_object(move.name, origin_for(state, move.x, move.y, move.bottom_z), list(state.orientation))
        await sim.wait_sim(0.3)


async def judge_configuration(sim: Sim, prepared: Prepared, moves: Configuration) -> Judgement:
    await apply_configuration(sim, prepared.initial, moves)
    earlier, final, _ = await judged_state(sim)
    return judge(prepared.scenario.check, prepared.initial, final, earlier)


async def restore(sim: Sim, prepared: Prepared) -> None:
    """Re-apply the scenario's world, so the next test starts from its layout."""
    await sim.apply_world(prepared.world_text)
    await sim.settle()


async def disruption_test(sim: Sim, prepared: Prepared, kind: str) -> dict:
    """Inject a T6 disruption into the standing world (no lift: the item is on
    the table) and check that the moved object settles upright on the table
    at the chosen spot."""
    await restore(sim, prepared)
    scenario = prepared.scenario
    disruption = {**(scenario.disruption or {}), "kind": kind}
    asset_keys = {placement.name: placement.asset_key for placement in scenario.placements}
    record = await inject(sim, disruption, prepared.initial, asset_keys)
    if not record.get("injected"):
        return {"kind": kind, "ok": False, "record": record}
    await sim.settle()
    snapshot = await sim.snapshot()
    state = snapshot[record["moved"]]
    drift = math.hypot(state.centre_xy[0] - record["spot"][0], state.centre_xy[1] - record["spot"][1])
    upright = not has_upright_pose(state) or state.tilt_deg <= UPRIGHT_DEG
    ok = drift <= 0.02 and on_table(state, snapshot) and upright
    return {"kind": kind, "ok": ok, "moved": record["moved"], "spot": record["spot"], "drift_m": round(drift, 4), "tilt_deg": round(state.tilt_deg, 2), "on_table": on_table(state, snapshot)}


async def chest_visibility(sim: Sim, robot: McpClient, prepared: Prepared, out_dir: Path) -> dict:
    scenario = prepared.scenario
    position, orientation = await sim.robot_pose()
    capture = await capture_chest(robot, position, orientation)
    target = scenario.check.get("item") if scenario.family == "T5" else None
    save_picture(out_dir / f"{scenario.scenario_id}.chest.jpg", capture, prepared.initial[target] if target else None)
    pixels = {placement.name: visible_pixels(capture, prepared.initial[placement.name]) for placement in scenario.placements}
    record: dict = {"picture": str(out_dir / f"{scenario.scenario_id}.chest.jpg"), "pixels": pixels, "not_visible": [name for name, count in pixels.items() if count < MIN_VISIBLE_PIXELS]}
    if target:
        occluder = scenario.check["occluder"]
        state = prepared.initial[occluder]
        top = table_top_z(prepared.initial)
        await sim.move_object(occluder, origin_for(state, PARK_SPOT[0], PARK_SPOT[1], top + 0.002), list(state.orientation))
        await sim.settle()
        clear = await capture_chest(robot, position, orientation)
        save_picture(out_dir / f"{scenario.scenario_id}.chest_without_occluder.jpg", clear, prepared.initial[target])
        unoccluded = visible_pixels(clear, prepared.initial[target])
        await sim.move_object(occluder, list(state.position), list(state.orientation))
        await sim.settle()
        back = await sim.object_state(occluder)
        fraction = None if unoccluded == 0 else round(pixels[target] / unoccluded, 3)
        record["t5"] = {
            "target": target,
            "occluder": occluder,
            "visible_pixels": pixels[target],
            "unoccluded_pixels": unoccluded,
            "visible_fraction": fraction,
            "partly_hidden": fraction is not None and fraction <= MAX_VISIBLE_FRACTION and unoccluded >= MIN_VISIBLE_PIXELS,
            "occluder_restored_m": round(math.dist(back.position, state.position), 4),
        }
    return record


async def validate_scenario(sim: Sim, robot: McpClient, family: str, seed: int, out_dir: Path) -> dict:
    started = time.monotonic()
    record: dict = {"family": family, "seed": seed}
    record["leftovers"] = await clear_leftovers(robot)
    prepared, rejections = await prepare(sim, family, seed, ReachProbe(robot))
    record["layout_rejections"] = rejections
    if prepared is None:
        record["accepted"] = False
        return record
    scenario = prepared.scenario
    record.update(
        accepted=True,
        attempt=scenario.attempt,
        instruction=scenario.instruction,
        check=scenario.check,
        placements=[placement.to_dict() for placement in scenario.placements],
        apply_s=prepared.apply["elapsed_s"],
        settle=prepared.settle,
        feasibility=prepared.feasibility,
        reach_probe=prepared.reach,
    )
    try:
        record["chest"] = await chest_visibility(sim, robot, prepared, out_dir)
    except Exception as error:
        record["chest"] = {"error": f"{type(error).__name__}: {error}"}
    tests: list[dict] = []
    record["judge_tests"] = tests
    try:
        goal, near, near_label = goal_and_near_miss(scenario, prepared.initial)
        if scenario.check["kind"] == "negative":
            earlier, final, _ = await judged_state(sim)
            verdict = judge(scenario.check, prepared.initial, final, earlier)
        else:
            verdict = await judge_configuration(sim, prepared, goal)
        tests.append({"case": "goal", "expect": True, "got": verdict.success, "ok": verdict.success, "judgement": verdict.to_dict()})
        await restore(sim, prepared)
        verdict = await judge_configuration(sim, prepared, near)
        tests.append({"case": "near_miss", "what": near_label, "expect": False, "got": verdict.success, "ok": not verdict.success, "judgement": verdict.to_dict()})
        if scenario.disruption is not None:
            record["disruption_tests"] = [await disruption_test(sim, prepared, kind) for kind in ("slip", "moved_target")]
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    record["elapsed_s"] = round(time.monotonic() - started, 1)
    return record


def markdown(report: dict) -> str:
    lines = ["# Scenario and judge validation", "", f"- suite: {report['suite']}", f"- started: {report['started_at']}, ended: {report.get('ended_at')}", ""]
    totals = report["totals"]
    lines += [
        f"- scenarios: {totals['scenarios']}, accepted: {totals['accepted']}, layout attempts rejected: {totals['rejected_attempts']}",
        f"- judge tests passed: {totals['judge_tests_ok']}/{totals['judge_tests']}",
        f"- T6 disruption injections that settled on the table at their spot: {totals['disruption_tests_ok']}/{totals['disruption_tests']}",
        f"- objects not visible from the chest camera at the start: {totals['not_visible']}",
        "",
        "| scenario | attempt | instruction | apply s | goal judged | near miss judged | not visible | T5 visible fraction | rejections |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for item in report["scenarios"]:
        tests = {test["case"]: test for test in item.get("judge_tests", [])}
        goal = tests.get("goal")
        near = tests.get("near_miss")
        t5 = (item.get("chest") or {}).get("t5") or {}
        lines.append(
            f"| {item['family']}-s{item['seed']} | {item.get('attempt', '-')} | {item.get('instruction', '')} | {item.get('apply_s', '-')} | "
            f"{'-' if goal is None else ('pass' if goal['got'] else 'FAIL') + (' ok' if goal['ok'] else ' WRONG')} | "
            f"{'-' if near is None else ('pass' if near['got'] else 'fail') + (' ok' if near['ok'] else ' WRONG')} | "
            f"{', '.join((item.get('chest') or {}).get('not_visible', [])) or '-'} | {t5.get('visible_fraction', '-')} | "
            f"{'; '.join(rejection['stage'] + ': ' + rejection['reason'][:120] for rejection in item.get('layout_rejections', [])) or '-'} |"
        )
    errors = [item for item in report["scenarios"] if item.get("error")]
    if errors:
        lines += ["", "## Errors", ""] + [f"- {item['family']}-s{item['seed']}: {item['error']}" for item in errors]
    return "\n".join(lines) + "\n"


def totals_of(scenarios: list[dict]) -> dict:
    tests = [test for item in scenarios for test in item.get("judge_tests", [])]
    disruptions = [test for item in scenarios for test in item.get("disruption_tests", [])]
    return {
        "disruption_tests": len(disruptions),
        "disruption_tests_ok": sum(1 for test in disruptions if test["ok"]),
        "scenarios": len(scenarios),
        "accepted": sum(1 for item in scenarios if item.get("accepted")),
        "rejected_attempts": sum(len(item.get("layout_rejections", [])) for item in scenarios),
        "judge_tests": len(tests),
        "judge_tests_ok": sum(1 for test in tests if test["ok"]),
        "not_visible": sum(len((item.get("chest") or {}).get("not_visible", [])) for item in scenarios),
    }


async def validate(
    sim: Sim,
    robot: McpClient,
    episodes: list[tuple[str, int]],
    out_dir: Path,
    suite: str,
    final_world: str | None = None,
    *,
    lock_file: str | None = None,
    resume: bool = False,
    redo: set[str] | None = None,
) -> dict:
    """Validate each scenario, holding the simulation lock for one scenario
    at a time, and save the report after each. With `resume`, the scenarios
    that `validation.json` holds already are kept and not run again, except
    those named in `redo` ("T2-s1")."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "validation.json"
    report: dict = {"suite": suite, "started_at": now_iso(), "scenarios": []}
    redo = redo or set()
    if resume and report_path.exists():
        earlier = json.loads(report_path.read_text())
        report["started_at"] = earlier.get("started_at", report["started_at"])
        report["scenarios"] = [item for item in earlier.get("scenarios", []) if f"{item['family']}-s{item['seed']}" not in redo]
        report.setdefault("resumed_at", []).extend(earlier.get("resumed_at", []))
        report["resumed_at"].append(now_iso())
    done = {(item["family"], item["seed"]) for item in report["scenarios"]}
    order = {episode: index for index, episode in enumerate(episodes)}
    for family, seed in episodes:
        if (family, seed) in done:
            continue
        if STOP.requested:
            break
        async with episode_lock(lock_file):
            try:
                item = await validate_scenario(sim, robot, family, seed, out_dir)
            except Exception as error:
                item = {"family": family, "seed": seed, "error": f"{type(error).__name__}: {error}"}
        report["scenarios"].append(item)
        report["scenarios"].sort(key=lambda entry: order.get((entry["family"], entry["seed"]), len(order)))
        report["totals"] = totals_of(report["scenarios"])
        report_path.write_text(json.dumps(report, indent=1, default=str))
        print(f"{family}-s{seed}: accepted={item.get('accepted')} tests={[(test['case'], test['ok']) for test in item.get('judge_tests', [])]} {item.get('error', '')}", flush=True)
    if final_world is not None and not STOP.requested:
        async with episode_lock(lock_file):
            await sim.apply_world(final_world)
            await sim.settle()
        report["final_world"] = "applied"
    report["ended_at"] = now_iso()
    report["totals"] = totals_of(report["scenarios"])
    report_path.write_text(json.dumps(report, indent=1, default=str))
    (out_dir / "validation.md").write_text(markdown(report))
    return report
