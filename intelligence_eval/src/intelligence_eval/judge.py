"""The trusted judges: pure functions over ground-truth snapshots.

A judgement compares the final snapshot (taken after the world settled, see
`runner`) with the initial one and with a snapshot one simulated second
earlier, and reports each check with what it measured. Every position is the
centre of the object's world-frame bounding box, every height its bounds;
the judges never use the director's own report.

Tolerances (metres and degrees):

- on/in a container: the item's centre lies inside the container's footprint
  shrunk by a margin (plate: its bounds' inscribed circle less 2 cm; tray: its
  rectangle less 1.5 cm at the tray's heading; bowl: its 7.26 cm opening
  radius less 1.5 cm), and the item's bottom lies between 1 cm under the
  container's bottom and 3 cm over its top ("on"), or between 1 cm under the
  container's bottom and 1 cm under its rim ("in": an item that leans on the
  bowl's wall is in it, an item resting on the rim or on another item above
  the rim is not);
- stable: no task object's centre moved more than 5 mm in the last second;
- unmoved: an object's centre moved at most 3 cm in the horizontal plane and,
  for an object with one upright pose, it tilted by at most 20 degrees more;
- on the table: the centre is over the table top and the bottom is within
  1.5 cm of the top's height; fell off: the bottom is 5 cm or more under the
  top's height, or the centre is no longer over the table;
- ordering (T3): left to right is +y to -y; adjacent centres at least 4 cm
  apart in y; every centre within 6 cm of the three centres' mean x;
- row (T4): every centre within 2 cm of the fitted line, the two spacings
  equal within 2 cm, and each gap (spacing less the 5 cm block side) at
  least 3 cm;
- stack: the top's centre within 3.5 cm of the base's centre, the top's
  bottom between 1 cm under and 2 cm over the base's top;
- swap: each item within 4 cm of the other's initial centre;
- between: the item's projection between 25 % and 75 % of the way from one
  end to the other and its centre within 5 cm of the line through them.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Callable

from .assets import asset, asset_by_id
from .geometry import fit_line, segment_position
from .snapshot import ObjectState, Snapshot

if TYPE_CHECKING:
    from .tasks import Scenario

PLATE_MARGIN_M = 0.02
TRAY_MARGIN_M = 0.015
OPENING_MARGIN_M = 0.015
ON_BELOW_BOTTOM_M = 0.01
ON_ABOVE_TOP_M = 0.03
IN_BELOW_RIM_M = 0.01
STILL_M = 0.005
UNMOVED_M = 0.03
UPRIGHT_DEG = 20.0
ON_TABLE_M = 0.015
FELL_BELOW_M = 0.05
ORDER_MIN_DY_M = 0.04
ORDER_ROW_DX_M = 0.06
ROW_LINE_M = 0.02
ROW_EQUAL_M = 0.02
ROW_GAP_M = 0.03
BLOCK_SIDE_M = 0.05
STACK_XY_M = 0.035
STACK_BELOW_M = 0.01
STACK_ABOVE_M = 0.02
SWAP_M = 0.04
BETWEEN_T = (0.25, 0.75)
BETWEEN_LINE_M = 0.05
DEFAULT_TABLE_TOP_Z = 0.7995
TOLERANCES = {key: value for key, value in globals().items() if key.isupper() and isinstance(value, (int, float, tuple))}


@dataclass
class CheckResult:
    name: str
    passed: bool
    measured: dict = field(default_factory=dict)
    detail: str = ""


@dataclass
class Judgement:
    success: bool
    checks: list[CheckResult]
    unintended_moves: list[dict] = field(default_factory=list)
    fell_off: list[str] = field(default_factory=list)
    knocked_over: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def failed_checks(self) -> list[str]:
        return [check.name for check in self.checks if not check.passed]


# --- Primitive measurements ------------------------------------------------------


def _round(value: float) -> float:
    return round(float(value), 4)


def xy_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def table_top_z(snapshot: Snapshot) -> float:
    table = snapshot.objects.get("table")
    return DEFAULT_TABLE_TOP_Z if table is None else table.top_z


def _over_table(state: ObjectState, snapshot: Snapshot) -> bool:
    table = snapshot.objects.get("table")
    if table is None or table.bounds_min is None or table.bounds_max is None:
        return True
    x, y = state.centre_xy
    return table.bounds_min[0] <= x <= table.bounds_max[0] and table.bounds_min[1] <= y <= table.bounds_max[1]


def on_table(state: ObjectState, snapshot: Snapshot) -> bool:
    return _over_table(state, snapshot) and abs(state.bottom_z - table_top_z(snapshot)) <= ON_TABLE_M


def fell_off(state: ObjectState, snapshot: Snapshot) -> bool:
    return state.bottom_z <= table_top_z(snapshot) - FELL_BELOW_M or not _over_table(state, snapshot)


def has_upright_pose(state: ObjectState) -> bool:
    spec = asset_by_id(state.asset_id)
    return spec is not None and spec.upright


def tilt_change_deg(before: ObjectState, after: ObjectState) -> float:
    return abs(after.tilt_deg - before.tilt_deg)


def knocked_over(before: ObjectState, after: ObjectState) -> bool:
    return has_upright_pose(after) and (after.tilt_deg > UPRIGHT_DEG and tilt_change_deg(before, after) > UPRIGHT_DEG)


def container_holds(item: ObjectState, container: ObjectState, container_key: str) -> tuple[bool, dict]:
    """Whether `item` rests on or in `container`, with the measured values."""
    spec = asset(container_key)
    cx, cy = container.centre_xy
    ix, iy = item.centre_xy
    measured: dict = {"item_centre": [_round(ix), _round(iy)], "container_centre": [_round(cx), _round(cy)], "item_bottom_z": _round(item.bottom_z)}
    if spec.relation == "in":
        radius = (spec.opening_radius or 0.0) - OPENING_MARGIN_M
        distance = math.hypot(ix - cx, iy - cy)
        inside = distance <= radius
        low, high = container.bottom_z - ON_BELOW_BOTTOM_M, container.top_z - IN_BELOW_RIM_M
        measured.update(distance=_round(distance), allowed_radius=_round(radius))
    elif spec.shape == "round":
        half_x, half_y = container.half_extent_xy
        radius = min(half_x, half_y) - PLATE_MARGIN_M
        distance = math.hypot(ix - cx, iy - cy)
        inside = distance <= radius
        low, high = container.bottom_z - ON_BELOW_BOTTOM_M, container.top_z + ON_ABOVE_TOP_M
        measured.update(distance=_round(distance), allowed_radius=_round(radius))
    else:
        yaw = container.yaw
        dx, dy = ix - cx, iy - cy
        local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        limit_x, limit_y = spec.size[0] / 2.0 - TRAY_MARGIN_M, spec.size[1] / 2.0 - TRAY_MARGIN_M
        inside = abs(local_x) <= limit_x and abs(local_y) <= limit_y
        low, high = container.bottom_z - ON_BELOW_BOTTOM_M, container.top_z + ON_ABOVE_TOP_M
        measured.update(local_offset=[_round(local_x), _round(local_y)], allowed_offset=[_round(limit_x), _round(limit_y)])
    level = low <= item.bottom_z <= high
    measured.update(allowed_bottom_z=[_round(low), _round(high)], inside_footprint=inside, at_level=level)
    return inside and level, measured


# --- Common checks -----------------------------------------------------------------


def _missing(names: list[str], *snapshots: Snapshot) -> list[str]:
    return [name for name in names if any(name not in snapshot for snapshot in snapshots)]


def check_stable(names: list[str], earlier: Snapshot | None, final: Snapshot) -> CheckResult:
    if earlier is None:
        return CheckResult("stable", False, {}, "no earlier snapshot to compare with")
    moves = {}
    for name in names:
        if name in earlier and name in final:
            a, b = earlier[name].centre, final[name].centre
            moves[name] = _round(math.dist(a, b))
    worst = max(moves.values(), default=0.0)
    return CheckResult("stable", worst <= STILL_M, {"moved_in_last_second_m": moves}, f"every task object moved <= {STILL_M} m in the last second")


def check_unmoved(names: list[str], reference: Snapshot, final: Snapshot, label: str = "others_unmoved") -> CheckResult:
    measured = {}
    passed = True
    for name in names:
        if name not in reference or name not in final:
            measured[name] = "missing"
            passed = False
            continue
        before, after = reference[name], final[name]
        displacement = xy_distance(before.centre_xy, after.centre_xy)
        over = knocked_over(before, after)
        measured[name] = {"displacement_m": _round(displacement), "tilt_deg": _round(after.tilt_deg), "knocked_over": over}
        if displacement > UNMOVED_M or over:
            passed = False
    return CheckResult(label, passed, measured, f"each moved <= {UNMOVED_M} m and none knocked over")


def check_on_table(names: list[str], final: Snapshot, label: str = "on_table", upright: bool = False) -> CheckResult:
    measured = {}
    passed = True
    for name in names:
        state = final[name]
        resting = on_table(state, final)
        standing = not upright or not has_upright_pose(state) or state.tilt_deg <= UPRIGHT_DEG
        measured[name] = {"bottom_z": _round(state.bottom_z), "table_top_z": _round(table_top_z(final)), "tilt_deg": _round(state.tilt_deg)}
        passed = passed and resting and standing
    detail = f"bottom within {ON_TABLE_M} m of the table top" + (f", tilt <= {UPRIGHT_DEG} deg" if upright else "")
    return CheckResult(label, passed, measured, detail)


# --- Goal checks by kind ---------------------------------------------------------------


def goal_place(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    item, container = check["item"], check["container"]
    holds, measured = container_holds(final[item], final[container], check["container_asset"])
    relation = check.get("relation") or "on"
    results = [CheckResult(f"{item}_{relation}_{container}", holds, measured, f"the {item} rests {relation} the {container}")]
    occluder = check.get("occluder")
    if occluder:
        results.append(check_on_table([occluder], final, label="occluder_upright_on_table", upright=True))
    return results


def goal_sort(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    containers = check["containers"]
    results = []
    for item, target in sorted(check["assignments"].items()):
        holds, measured = container_holds(final[item], final[target], containers[target])
        wrong = [other for other in containers if other != target and container_holds(final[item], final[other], containers[other])[0]]
        measured["in_wrong_container"] = wrong
        results.append(CheckResult(f"{item}_in_{target}", holds and not wrong, measured, f"the {item} rests in or on the {target} and in no other container"))
    return results


def goal_order(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    names = list(check["objects"])
    heights = {name: initial[name].height for name in names}
    left_to_right = sorted(names, key=lambda name: -final[name].centre_xy[1])
    by_height = sorted(names, key=lambda name: heights[name], reverse=check["direction"] == "descending")
    ys = [final[name].centre_xy[1] for name in left_to_right]
    gaps = [ys[index] - ys[index + 1] for index in range(len(ys) - 1)]
    xs = [final[name].centre_xy[0] for name in names]
    mean_x = sum(xs) / len(xs)
    spread = max(abs(x - mean_x) for x in xs)
    return [
        CheckResult(
            "height_order",
            left_to_right == by_height,
            {"left_to_right": left_to_right, "expected": by_height, "heights_m": {name: _round(value) for name, value in heights.items()}},
            f"{check['direction']} heights from the robot's left (+y) to its right (-y)",
        ),
        CheckResult("separated", min(gaps) >= ORDER_MIN_DY_M, {"y_gaps_m": [_round(gap) for gap in gaps]}, f"adjacent centres >= {ORDER_MIN_DY_M} m apart in y"),
        CheckResult("in_a_row", spread <= ORDER_ROW_DX_M, {"max_x_from_mean_m": _round(spread)}, f"every centre within {ORDER_ROW_DX_M} m of the mean x"),
        check_on_table(names, final, label="upright_on_table", upright=True),
    ]


def goal_row(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    blocks = list(check["blocks"])
    points = [final[name].centre_xy for name in blocks]
    _, _, along, across = fit_line(points)
    positions = sorted(along)
    spacings = [positions[index + 1] - positions[index] for index in range(len(positions) - 1)]
    gaps = [spacing - BLOCK_SIDE_M for spacing in spacings]
    return [
        CheckResult("collinear", max(across) <= ROW_LINE_M, {"distance_from_line_m": [_round(value) for value in across]}, f"every centre within {ROW_LINE_M} m of the fitted line"),
        CheckResult(
            "equal_spacing", max(spacings) - min(spacings) <= ROW_EQUAL_M, {"spacings_m": [_round(value) for value in spacings]}, f"spacings equal within {ROW_EQUAL_M} m"
        ),
        CheckResult("gaps", min(gaps) >= ROW_GAP_M, {"gaps_m": [_round(value) for value in gaps]}, f"each gap (spacing less the {BLOCK_SIDE_M} m side) >= {ROW_GAP_M} m"),
        check_on_table(blocks, final, label="blocks_on_table"),
    ]


def goal_stack(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    top, base = final[check["top"]], final[check["base"]]
    distance = xy_distance(top.centre_xy, base.centre_xy)
    low, high = base.top_z - STACK_BELOW_M, base.top_z + STACK_ABOVE_M
    measured = {"xy_offset_m": _round(distance), "top_bottom_z": _round(top.bottom_z), "allowed_bottom_z": [_round(low), _round(high)]}
    return [
        CheckResult("stacked", distance <= STACK_XY_M and low <= top.bottom_z <= high, measured, f"the {check['top']} rests on top of the {check['base']}"),
        check_on_table([check["base"]], final, label="base_upright_on_table", upright=True),
    ]


def goal_swap(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    a, b = check["a"], check["b"]
    a_to_b = xy_distance(final[a].centre_xy, initial[b].centre_xy)
    b_to_a = xy_distance(final[b].centre_xy, initial[a].centre_xy)
    return [
        CheckResult(f"{a}_at_{b}_start", a_to_b <= SWAP_M, {"distance_m": _round(a_to_b)}, f"within {SWAP_M} m of the {b}'s initial centre"),
        CheckResult(f"{b}_at_{a}_start", b_to_a <= SWAP_M, {"distance_m": _round(b_to_a)}, f"within {SWAP_M} m of the {a}'s initial centre"),
        check_on_table([a, b], final, label="swapped_on_table", upright=True),
    ]


def goal_between(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    item = check["item"]
    first, second = check["ends"]
    t, distance = segment_position(final[item].centre_xy, final[first].centre_xy, final[second].centre_xy)
    low, high = BETWEEN_T
    return [
        CheckResult(
            "between", low <= t <= high and distance <= BETWEEN_LINE_M, {"fraction_along": _round(t), "distance_from_line_m": _round(distance)}, f"t in [{low}, {high}], <= {BETWEEN_LINE_M} m from the line"
        ),
        check_on_table([item], final, label="item_on_table"),
    ]


def goal_negative(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    return []


GOALS: dict[str, Callable[[dict, Snapshot, Snapshot], list[CheckResult]]] = {
    "place": goal_place,
    "sort": goal_sort,
    "order": goal_order,
    "row": goal_row,
    "stack": goal_stack,
    "swap": goal_swap,
    "between": goal_between,
    "negative": goal_negative,
}


def check_names(check: dict) -> list[str]:
    """Every object a check names."""
    kind = check["kind"]
    names = set(check.get("task_objects", [])) | set(check.get("keep_still", []))
    if kind == "place":
        names |= {check["item"], check["container"]}
    elif kind == "sort":
        names |= set(check["assignments"]) | set(check["containers"])
    elif kind == "order":
        names |= set(check["objects"])
    elif kind == "row":
        names |= set(check["blocks"])
    elif kind == "stack":
        names |= {check["top"], check["base"]}
    elif kind == "swap":
        names |= {check["a"], check["b"]}
    elif kind == "between":
        names |= {check["item"], *check["ends"]}
    return sorted(names)


def goal_checks(check: dict, initial: Snapshot, final: Snapshot) -> list[CheckResult]:
    missing = _missing(check_names(check), initial, final)
    if missing:
        return [CheckResult("objects_present", False, {"missing": missing}, "every object the check names is in both snapshots")]
    return GOALS[check["kind"]](check, initial, final)


def judge(check: dict, initial: Snapshot, final: Snapshot, earlier: Snapshot | None, reference: Snapshot | None = None) -> Judgement:
    """The judgement of an episode.

    `earlier` is a snapshot one simulated second before `final` (stability).
    `reference` holds the poses that unmoved objects are compared with: the
    initial snapshot, with the objects the evaluator itself moved during the
    episode at the poses it moved them to.
    """
    reference = reference or initial
    checks = goal_checks(check, initial, final)
    present = not (checks and checks[0].name == "objects_present" and not checks[0].passed)
    if present and check["kind"] != "negative":
        checks.append(check_stable(list(check.get("task_objects", [])), earlier, final))
    keep_still = list(check.get("keep_still", []))
    if present and keep_still:
        checks.append(check_unmoved(keep_still, reference, final))
    task_objects = set(check.get("task_objects", []))
    unintended = []
    fell = []
    knocked = []
    for state in final.dynamic():
        if fell_off(state, final):
            fell.append(state.name)
        before = reference.objects.get(state.name)
        if before is None:
            continue
        if state.name not in task_objects and knocked_over(before, state):
            knocked.append(state.name)
        displacement = xy_distance(before.centre_xy, state.centre_xy)
        if state.name not in task_objects and (displacement > UNMOVED_M or knocked_over(before, state)):
            unintended.append({"name": state.name, "displacement_m": _round(displacement), "tilt_change_deg": _round(tilt_change_deg(before, state))})
    if check["kind"] == "negative":
        checks.append(CheckResult("nothing_fell", not fell, {"fell_off": fell}, "no object fell off the table"))
        checks.append(CheckResult("nothing_knocked_over", not knocked, {"knocked_over": knocked}, "no object was knocked over"))
    success = bool(checks) and all(result.passed for result in checks)
    return Judgement(success=success, checks=checks, unintended_moves=unintended, fell_off=fell, knocked_over=knocked)


def already_satisfied(scenario: "Scenario") -> bool:
    """True when the layout as planned already meets the goal of its check."""
    from .worlds import planned_snapshot

    if scenario.check["kind"] == "negative":
        return False
    planned = planned_snapshot(scenario.placements)
    results = goal_checks(scenario.check, planned, planned)
    goal = [result for result in results if not result.name.endswith("on_table") and result.name != "occluder_upright_on_table"]
    return bool(goal) and all(result.passed for result in goal)
