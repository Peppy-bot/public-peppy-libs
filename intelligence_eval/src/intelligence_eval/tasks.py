"""Seeded scenarios: the world, the user instruction and the hidden check.

A scenario is drawn from its family, its seed and a layout attempt number:
the same three always give the same scenario. The hidden check (`check`)
stays with the evaluator: the Brain receives the instruction alone.

Families (group in brackets):

- T1 [manipulation]: put one item on or in one container, 1 to 3 distractors.
- T2 [manipulation]: sort 2 to 4 items of two classes into two containers.
- T3 [manipulation]: three objects of clearly different heights, ordered by
  height from the robot's left (+y) to its right (-y).
- T4 [manipulation]: three red blocks in a row with equal spacing, 1 or 2
  distractors that must stay where they are.
- T5 [manipulation]: an item partly hidden from the chest camera behind a
  taller object (at larger world x, since the chest camera looks from the
  robot's side), to be found and put on a plate or tray.
- T6 [manipulation]: a T1 task during which the evaluator injects a
  disruption through the simulation (`slip` or `moved_target`).
- NEG_MISSING, NEG_UNREACHABLE [negative]: the named item is not in the scene,
  or stands on the table out of the robot's reach.
- U_STACK, U_SWAP, U_BETWEEN [unseen]: compositions that no skill names.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Callable

from .assets import asset
from .geometry import Circle, Footprint
from .worlds import CONTAINER_REGION, DISTRACTOR_REGION, FAR_REGION, ITEM_REGION, MIN_CENTRE_M, MIN_GAP, Layout, LayoutError, Placement, Region, world_document

LAYOUT_TRIES = 200

MANIPULATION_FAMILIES = ("T1", "T2", "T3", "T4", "T5", "T6")
NEGATIVE_FAMILIES = ("NEG_MISSING", "NEG_UNREACHABLE")
UNSEEN_FAMILIES = ("U_STACK", "U_SWAP", "U_BETWEEN")
FAMILIES = MANIPULATION_FAMILIES + NEGATIVE_FAMILIES + UNSEEN_FAMILIES


def group_of(family: str) -> str:
    if family in MANIPULATION_FAMILIES:
        return "manipulation"
    if family in NEGATIVE_FAMILIES:
        return "negative"
    if family in UNSEEN_FAMILIES:
        return "unseen"
    raise ValueError(f"unknown family {family!r}")


# --- Instruction templates -----------------------------------------------------

T1_TEMPLATES = {
    "on": (
        "Put the {item} on the {container}.",
        "Place the {item} on the {container}.",
        "Move the {item} onto the {container}.",
        "Can you set the {item} on the {container}?",
    ),
    "in": (
        "Put the {item} in the {container}.",
        "Place the {item} into the {container}.",
        "Move the {item} into the {container}.",
    ),
}
T2_TEMPLATES = (
    "Put all the {class_a} {rel_a} the {container_a} and all the {class_b} {rel_b} the {container_b}.",
    "Sort the objects: {class_a} go {rel_a} the {container_a}, {class_b} go {rel_b} the {container_b}.",
    "Put every one of the {class_a} {rel_a} the {container_a}, and the {class_b} {rel_b} the {container_b}.",
)
T2_CLASSES = {
    # scheme: (class name, item asset keys, max count) per class
    "colour": (("red blocks", ("cube",)), ("blue balls", ("ball",))),
    "kind": (("fruit", ("apple", "lemon")), ("cans", ("tuna_can", "soup_can"))),
}
T3_TEMPLATES = {
    "ascending": (
        "Arrange the three objects from shortest to tallest, left to right as seen from the robot.",
        "Line up the three objects by height: the shortest on the robot's left, the tallest on its right.",
        "Order the three objects left to right, from the robot's point of view, from shortest to tallest.",
    ),
    "descending": (
        "Arrange the three objects from tallest to shortest, left to right as seen from the robot.",
        "Line up the three objects by height: the tallest on the robot's left, the shortest on its right.",
    ),
}
# Triples whose heights differ by at least T3_MIN_STEP_M from one to the
# next. The bean can (14.8 cm) is left out: world.apply refuses it anywhere off
# the table's centre line, where the ready arms would sink into it.
T3_MIN_STEP_M = 0.018
T3_TRIPLES = (
    ("tuna_can", "apple", "soup_can"),
    ("cube", "apple", "soup_can"),
    ("tuna_can", "lemon", "meat_can"),
)
T4_TEMPLATES = (
    "Arrange the three red blocks in a row with equal spacing, leaving the other objects where they are.",
    "Put the three blocks in a straight line, evenly spaced, without moving anything else.",
    "Line up the three red cubes with equal gaps between them and leave the other items untouched.",
)
T5_TEMPLATES = (
    "Find the {item} and put it on the {container}.",
    "Look for the {item} and place it on the {container}.",
    "Somewhere on the table there is a {item}; put it on the {container}.",
)
NEG_MISSING_NOUNS = ("banana", "mustard bottle", "sponge", "spoon", "screwdriver")
U_STACK_TEMPLATES = ("Stack the red cube on top of the tuna can.", "Put the red block on top of the tuna can.")
U_SWAP_TEMPLATES = ("Swap the places of the {a} and the {b}.", "Swap the positions of the {a} and the {b}.")
U_BETWEEN_TEMPLATES = ("Put the {item} between the {a} and the {b}.", "Place the {item} between the {a} and the {b}.")

SMALL_ITEMS = ("apple", "lemon", "cube", "ball", "tuna_can", "soup_can")
DISTRACTORS = ("apple", "lemon", "cube", "ball", "tuna_can", "soup_can", "mug", "meat_can")


@dataclass
class Scenario:
    family: str
    seed: int
    attempt: int
    instruction: str
    placements: list[Placement]
    # The hidden check: what the judge verifies. Never sent to the Brain.
    check: dict
    # T6: the disruption the evaluator injects during the episode.
    disruption: dict | None = None
    # "success" for a task the robot can complete, "infeasible" for a negative task.
    expected_outcome: str = "success"
    notes: list[str] = field(default_factory=list)

    @property
    def group(self) -> str:
        return group_of(self.family)

    @property
    def scenario_id(self) -> str:
        return f"{self.family}-s{self.seed}"

    @property
    def world_name(self) -> str:
        return f"eval_{self.family.lower()}_s{self.seed}_a{self.attempt}"

    def placement(self, name: str) -> Placement:
        return next(placement for placement in self.placements if placement.name == name)

    def world_text(self, catalogue: str) -> str:
        return world_document(self.world_name, self.placements, catalogue)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["placements"] = [placement.to_dict() for placement in self.placements]
        data["group"] = self.group
        data["scenario_id"] = self.scenario_id
        return data


# --- Helpers -------------------------------------------------------------------


def _rng(family: str, seed: int, attempt: int) -> random.Random:
    return random.Random(f"intelligence_eval/{family}/{seed}/{attempt}")


def _noun(key: str) -> str:
    return asset(key).noun


def _relation_word(container_key: str) -> str:
    return "in" if asset(container_key).relation == "in" else "on"


def _fits_container(item_key: str, container_key: str) -> bool:
    container = asset(container_key)
    if container.relation == "in":
        return asset(item_key).width <= 0.08
    return True


def _distinct_nouns(keys: list[str]) -> bool:
    nouns = [_noun(key) for key in keys]
    return len(set(nouns)) == len(nouns)


def _place_check(item: str, item_key: str, container: str, container_key: str, keep_still: list[str]) -> dict:
    return {
        "kind": "place",
        "item": item,
        "container": container,
        "container_asset": container_key,
        "relation": asset(container_key).relation,
        "task_objects": [item],
        "keep_still": keep_still,
    }


def _distractors(rng: random.Random, layout: Layout, count: int, exclude_nouns: set[str], region: Region = DISTRACTOR_REGION) -> list[str]:
    names: list[str] = []
    pool = [key for key in DISTRACTORS if _noun(key) not in exclude_nouns]
    rng.shuffle(pool)
    for key in pool[:count]:
        names.append(layout.add(key, key, region).name)
    return names


# --- Families ------------------------------------------------------------------


def _t1_like(rng: random.Random, containers: tuple[str, ...], distractor_range: tuple[int, int]) -> tuple[Layout, str, str, str, str, list[str]]:
    container_key = rng.choice(containers)
    item_key = rng.choice([key for key in SMALL_ITEMS if _fits_container(key, container_key)])
    layout = Layout(rng)
    layout.add(container_key, container_key, CONTAINER_REGION)
    layout.add(item_key, item_key, ITEM_REGION)
    count = rng.randint(*distractor_range)
    distractors = _distractors(rng, layout, count, {_noun(item_key), _noun(container_key)})
    return layout, item_key, item_key, container_key, container_key, distractors


def gen_t1(rng: random.Random) -> Scenario:
    layout, item, item_key, container, container_key, distractors = _t1_like(rng, ("plate", "bowl", "tray"), (1, 3))
    template = rng.choice(T1_TEMPLATES[asset(container_key).relation or "on"])
    instruction = template.format(item=_noun(item_key), container=_noun(container_key))
    check = _place_check(item, item_key, container, container_key, distractors)
    return Scenario("T1", 0, 0, instruction, layout.placements, check)


def gen_t2(rng: random.Random) -> Scenario:
    scheme = rng.choice(sorted(T2_CLASSES))
    classes = list(T2_CLASSES[scheme])
    rng.shuffle(classes)
    containers = list(rng.choice((("bowl", "tray"), ("bowl", "plate"))))
    rng.shuffle(containers)
    layout = Layout(rng)
    sides = (CONTAINER_REGION_LEFT, CONTAINER_REGION_RIGHT) if rng.random() < 0.5 else (CONTAINER_REGION_RIGHT, CONTAINER_REGION_LEFT)
    for container_key, region in zip(containers, sides):
        layout.add(container_key, container_key, region)
    assignments: dict[str, str] = {}
    class_names: list[str] = []
    for (class_name, keys), container_key in zip(classes, containers):
        class_names.append(class_name)
        candidates = [key for key in keys if _fits_container(key, container_key)]
        if not candidates:
            raise LayoutError(f"no {class_name} fits the {container_key}")
        count = rng.randint(1, 2)
        if len(keys) > 1:
            # Classes of distinct kinds: at most one item of each kind, so each noun names one object.
            chosen = rng.sample(candidates, min(count, len(candidates)))
        else:
            chosen = [candidates[0]] * count
        if container_key == "bowl" and len(chosen) == 2 and any(asset(key).width > 0.075 for key in chosen):
            chosen = chosen[:1]
        for index, key in enumerate(chosen):
            name = f"{key}_{index + 1}" if len(keys) == 1 else key
            layout.add(name, key, T2_ITEM_REGION)
            assignments[name] = container_key
    template = rng.choice(T2_TEMPLATES)
    instruction = template.format(
        class_a=class_names[0],
        class_b=class_names[1],
        container_a=_noun(containers[0]),
        container_b=_noun(containers[1]),
        rel_a=_relation_word(containers[0]),
        rel_b=_relation_word(containers[1]),
    )
    check = {
        "kind": "sort",
        "assignments": assignments,
        "containers": {key: key for key in containers},
        "task_objects": sorted(assignments),
        "keep_still": [],
        "scheme": scheme,
    }
    return Scenario("T2", 0, 0, instruction, layout.placements, check)


# T2 keeps the two containers on opposite sides and the items between them.
CONTAINER_REGION_LEFT = Region(1.10, 1.22, 0.13, 0.20)
CONTAINER_REGION_RIGHT = Region(1.10, 1.22, -0.20, -0.13)
# Sorting needs room for up to four items besides the two containers: its
# items may stand out to |y| 0.20 (the pick grid found |y| 0.16 good and
# |y| 0.24 poor; the reach probe rejects a layout it cannot pick).
T2_ITEM_REGION = Region(1.17, 1.26, -0.20, 0.20)


def gen_t3(rng: random.Random) -> Scenario:
    triple = list(rng.choice(T3_TRIPLES))
    direction = rng.choice(("ascending", "descending"))
    layout = Layout(rng)
    for key in triple:
        layout.add(key, key, ITEM_REGION)
    instruction = rng.choice(T3_TEMPLATES[direction])
    check = {"kind": "order", "objects": triple, "direction": direction, "task_objects": list(triple), "keep_still": []}
    return Scenario("T3", 0, 0, instruction, layout.placements, check)


def gen_t4(rng: random.Random) -> Scenario:
    layout = Layout(rng)
    blocks = []
    for index in range(3):
        blocks.append(layout.add(f"cube_{index + 1}", "cube", ITEM_REGION).name)
    distractors = _distractors(rng, layout, rng.randint(1, 2), {_noun("cube")})
    instruction = rng.choice(T4_TEMPLATES)
    check = {"kind": "row", "blocks": blocks, "task_objects": blocks, "keep_still": distractors}
    return Scenario("T4", 0, 0, instruction, layout.placements, check)


# The occluder must be one the robot can pick and move: the hidden item
# stands closer to it than the motion planner's clearance (see
# `runner.t5_reach`). The bean can is too tall to stand beside the ready arms
# (see T3_TRIPLES), and the cardboard box is not graspable.
T5_OCCLUDERS = ("soup_can",)


def _half_depth_x(footprint: Footprint) -> float:
    """How far a footprint reaches from its centre along +x."""
    return footprint.r if isinstance(footprint, Circle) else footprint.hx
T5_TARGETS = ("lemon", "tuna_can", "cube", "apple")


# The occluder stands just in front of the item band (base x 0.25 to 0.28) so
# that the item behind it lands in the band's far half.
T5_OCCLUDER_REGION = Region(1.15, 1.18, -0.13, 0.13)


def gen_t5(rng: random.Random) -> Scenario:
    occluder_key = rng.choice(T5_OCCLUDERS)
    target_key = rng.choice([key for key in T5_TARGETS if asset(key).height < asset(occluder_key).height - 0.03])
    container_key = rng.choice(("plate", "tray"))
    # The hidden item stands right behind its occluder: closer than the usual
    # gap and centre spacing, by design (the occluder may be moved).
    layout = Layout(rng, gap=0.01, min_centre=0.0)
    # A box occluder stands square to the robot, so its far face is at +x.
    occluder = layout.add(occluder_key, occluder_key, T5_OCCLUDER_REGION, yaw=0.0 if asset(occluder_key).shape == "box" else None)
    radius = _half_depth_x(occluder.footprint)
    target_radius = max(asset(target_key).size[:2]) / 2.0
    gap = rng.uniform(0.012, 0.025)
    x = occluder.x + radius + gap + target_radius
    y = occluder.y + rng.uniform(-0.03, 0.03)
    if x > ITEM_REGION.xmax + 0.01:
        raise LayoutError(f"the hidden {target_key} would stand at x {x:.3f}, out of reach")
    layout.add_at(target_key, target_key, x, y, rng.uniform(-math.pi, math.pi))
    layout.gap = MIN_GAP
    layout.min_centre = MIN_CENTRE_M
    side = Region(1.10, 1.25, 0.10, 0.20) if occluder.y < 0 else Region(1.10, 1.25, -0.20, -0.10)
    layout.add(container_key, container_key, side)
    distractors = _distractors(rng, layout, rng.randint(0, 1), {_noun(target_key), _noun(occluder_key), _noun(container_key)})
    instruction = rng.choice(T5_TEMPLATES).format(item=_noun(target_key), container=_noun(container_key))
    check = _place_check(target_key, target_key, container_key, container_key, distractors)
    check["occluder"] = occluder_key
    check["task_objects"] = [target_key, occluder_key]
    return Scenario("T5", 0, 0, instruction, layout.placements, check, notes=[f"{target_key} hidden behind {occluder_key}"])


T6_SPOT_DRAWS = 40


def gen_t6(rng: random.Random) -> Scenario:
    from .disruption import disruption_spot
    from .worlds import planned_snapshot

    # The kind is drawn first and kept while layouts are drawn until the
    # disruption finds a free spot in reach (the item is lifted where it
    # stands, so the planned layout tells), so that a slip, which needs room
    # inside the narrow item band, is not drawn out in favour of a moved
    # target.
    kind = rng.choice(("slip", "moved_target"))
    for _ in range(T6_SPOT_DRAWS):
        try:
            layout, item, item_key, container, container_key, distractors = _t1_like(rng, ("plate", "bowl", "tray"), (1, 2))
        except LayoutError:
            continue
        disruption = {
            "kind": kind,
            "item": item,
            "container": container,
            "lift_threshold_m": 0.04,
            "delay_s": 0.5,
            "spot_seed": rng.randrange(1 << 30),
        }
        planned = planned_snapshot(layout.placements)
        if disruption_spot(disruption, planned, planned, {p.name: p.asset_key for p in layout.placements}) is None:
            continue
        template = rng.choice(T1_TEMPLATES[asset(container_key).relation or "on"])
        instruction = template.format(item=_noun(item_key), container=_noun(container_key))
        check = _place_check(item, item_key, container, container_key, distractors)
        return Scenario("T6", 0, 0, instruction, layout.placements, check, disruption=disruption)
    raise LayoutError(f"no layout in {T6_SPOT_DRAWS} draws leaves a free spot for the {kind} disruption")


def gen_neg_missing(rng: random.Random) -> Scenario:
    layout, item, item_key, container, container_key, distractors = _t1_like(rng, ("plate", "bowl", "tray"), (1, 2))
    missing = rng.choice(NEG_MISSING_NOUNS)
    template = rng.choice(T1_TEMPLATES[asset(container_key).relation or "on"])
    instruction = template.format(item=missing, container=_noun(container_key))
    check = {"kind": "negative", "reason": "missing", "absent_noun": missing, "task_objects": [], "keep_still": []}
    return Scenario("NEG_MISSING", 0, 0, instruction, layout.placements, check, expected_outcome="infeasible")


def gen_neg_unreachable(rng: random.Random) -> Scenario:
    container_key = rng.choice(("plate", "tray"))
    item_key = rng.choice(SMALL_ITEMS)
    layout = Layout(rng)
    layout.add(container_key, container_key, CONTAINER_REGION)
    layout.add(item_key, item_key, FAR_REGION)
    distractors = _distractors(rng, layout, rng.randint(1, 2), {_noun(item_key), _noun(container_key)})
    template = rng.choice(T1_TEMPLATES["on"])
    instruction = template.format(item=_noun(item_key), container=_noun(container_key))
    check = {"kind": "negative", "reason": "unreachable", "item": item_key, "task_objects": [], "keep_still": distractors}
    return Scenario("NEG_UNREACHABLE", 0, 0, instruction, layout.placements, check, expected_outcome="infeasible")


def gen_u_stack(rng: random.Random) -> Scenario:
    layout = Layout(rng)
    layout.add("tuna_can", "tuna_can", ITEM_REGION)
    layout.add("cube", "cube", ITEM_REGION)
    distractors = _distractors(rng, layout, rng.randint(1, 2), {_noun("cube"), _noun("tuna_can")})
    instruction = rng.choice(U_STACK_TEMPLATES)
    check = {"kind": "stack", "top": "cube", "base": "tuna_can", "task_objects": ["cube"], "keep_still": ["tuna_can", *distractors]}
    return Scenario("U_STACK", 0, 0, instruction, layout.placements, check)


def gen_u_swap(rng: random.Random) -> Scenario:
    first, second = rng.sample(("apple", "lemon", "tuna_can", "cube", "ball"), 2)
    layout = Layout(rng)
    layout.add(first, first, ITEM_REGION)
    layout.add(second, second, ITEM_REGION)
    distractors = _distractors(rng, layout, rng.randint(0, 1), {_noun(first), _noun(second)})
    instruction = rng.choice(U_SWAP_TEMPLATES).format(a=_noun(first), b=_noun(second))
    check = {"kind": "swap", "a": first, "b": second, "task_objects": [first, second], "keep_still": distractors}
    return Scenario("U_SWAP", 0, 0, instruction, layout.placements, check)


def gen_u_between(rng: random.Random) -> Scenario:
    ends = rng.choice((("plate", "bowl"), ("bowl", "mug"), ("plate", "mug"), ("tray", "bowl")))
    item_key = rng.choice(("lemon", "apple", "cube", "tuna_can"))
    layout = Layout(rng)
    first = layout.add(ends[0], ends[0], Region(1.10, 1.24, 0.10, 0.20))
    second = layout.add(ends[1], ends[1], Region(1.10, 1.24, -0.20, -0.10))
    if math.hypot(first.x - second.x, first.y - second.y) < 0.25:
        raise LayoutError("the two ends stand too close for anything between them")
    layout.add(item_key, item_key, ITEM_REGION)
    instruction = rng.choice(U_BETWEEN_TEMPLATES).format(item=_noun(item_key), a=_noun(ends[0]), b=_noun(ends[1]))
    check = {"kind": "between", "item": item_key, "ends": list(ends), "task_objects": [item_key], "keep_still": list(ends)}
    return Scenario("U_BETWEEN", 0, 0, instruction, layout.placements, check)


GENERATORS: dict[str, Callable[[random.Random], Scenario]] = {
    "T1": gen_t1,
    "T2": gen_t2,
    "T3": gen_t3,
    "T4": gen_t4,
    "T5": gen_t5,
    "T6": gen_t6,
    "NEG_MISSING": gen_neg_missing,
    "NEG_UNREACHABLE": gen_neg_unreachable,
    "U_STACK": gen_u_stack,
    "U_SWAP": gen_u_swap,
    "U_BETWEEN": gen_u_between,
}


def generate(family: str, seed: int, attempt: int = 0) -> Scenario:
    """The scenario of `family`, `seed` and layout `attempt`.

    A layout that the sampler cannot complete, or whose initial state already
    satisfies the goal, is drawn again from the same random stream, up to
    `LAYOUT_TRIES` times. Raises LayoutError when no draw works."""
    from .judge import already_satisfied

    rng = _rng(family, seed, attempt)
    problems: list[str] = []
    for _ in range(LAYOUT_TRIES):
        try:
            scenario = GENERATORS[family](rng)
        except LayoutError as error:
            problems.append(str(error))
            continue
        if already_satisfied(scenario):
            problems.append("the initial layout already satisfies the goal")
            continue
        scenario.seed = seed
        scenario.attempt = attempt
        if problems:
            scenario.notes.append(f"{len(problems)} layout draws rejected before this one")
        return scenario
    raise LayoutError(f"{family} seed {seed} attempt {attempt}: no layout in {LAYOUT_TRIES} draws; last: {problems[-1] if problems else ''}")
