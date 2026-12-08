"""The brain's memory and the contract rules about names: the grippers,
the known items, and how a goal's names resolve or get refused. Plain
data and pure functions, no robot calls, so every rule has a fast test.

Rules written down here because the code depends on them:

- Item ids. An id is `<label>_<n>-<run token>`. The run token is drawn
  once per brain process, so after a restart an id from the earlier run is
  refused as unknown instead of naming whatever item this run numbered the
  same. `n` counts per label stem and only grows, so a dropped id never
  comes back.
- An item is the thing at its place, under a name alike to its own. A
  detection keeps the id of a known item at its place in two passes over
  the look. First, an item whose label shares a content word with the
  detection's label, or that no look named yet: one with the detection's
  label first, then the nearest. In this pass the place of a known item
  with a box is the footprint of the box, the box seen from above and
  turned by its yaw, so the detection's box centre, or its seen point when
  it has no box, must lie inside it: the seen point of a bowl rises from
  its floor to the top of each fruit put in it and moves aside with them,
  while the bowl stays where it is. The place of a known item with no box
  is `MATCH_RADIUS_M` around its position. One object gets
  different labels from different looks (the vocabulary's name in a scan,
  the caller's words in an identify search), and a shared word ties them.
  Items that stand one in the other, such as a mug in a bowl, lie within
  the radius of each other, so the place alone does not tell them apart:
  the words do, in whatever order the look gives them. Then a detection
  that took no item takes the nearest item left by its place alone, but
  only when the look covers the labels of both: such a look would drop
  the item unseen, so the item it sees there under a new name is the same
  item, renamed; this pass measures the place by `MATCH_RADIUS_M` alone.
  A look that does not cover them, such as an identify search, mints a
  new id instead, so it never hands the id of the bowl to
  the mug in it. Any other detection mints a new id. An item a gripper
  holds is in the gripper, not where it was grabbed, so no detection
  matches it. The cost: an item swapped within the radius for another
  under an alike name, or under any name before a covering look, hands
  its id to the new one, and an identify search under words that share
  none with the known item at that place gives a second id to it.
- What a look drops and renames is its `Coverage`. A scan drops a known
  item it did not see when it could have named it, unless a gripper holds
  it, so grab_item cannot be sent to an item that left the table; an item
  only a description finds survives it. An identify search covers nothing:
  it refreshes what it found and drops nothing. An item that moved further
  than the radius gets a new id, and a covering scan drops the old one.
- Released items. A place_item moves the item to the pose it was put at,
  so the next scan keeps its id, and a grab by that id reaches it with no
  look between, at that pose. A drop_item forgets the item: nothing measured where it
  landed, so the brain no longer accounts for it, its id is refused from
  then on, and the next look that sees the item gives it a new one. A grab
  by the old id is refused rather than sent to where the item was.
- Forgetting. `forget` (forget of brain_model) drops every known item
  and every hold at once, for a world that changed while the brain did
  not look. The run token and the counts stay, so an id from before is
  refused as unknown and never comes back for another item.
- Regions. An item carries the region of the look that last saw it, in
  that look's picture. A look that did not see a known item it keeps
  clears the region: the picture has moved on, and a region of an older
  picture would be reported against the new one.
- Shapes. An item carries the shape the look that last saw it fitted
  around its depth points, for the motion planner. A look whose new box
  lies inside the footprint of the known box leaves the known box, its top
  raised to the higher of the two tops: the depth step fits the box of a
  container around an item in it once one lies there, and the container
  has not shrunk. Any other new box, or a look with none, replaces it. A
  place_item clears it with the top: the item moved, and no look measured
  it where it stands.
- Points. An item carries the depth points of the look that last saw it,
  robot frame, for a grasp model (GraspGenX). They follow the shape's rule:
  a look that leaves the known box leaves the known points, since the new
  points can be those of an item in the container; any other new box
  gives the new look's points, and a look with no points clears them. A
  place_item clears them with the shape.
- Grasp points. An item's position is a grasp point, where the gripper
  closes, when a grab_item goal addressed it by pose or a place_item put
  it down (`Item.position_is_grasp_point`); a look that sees it again
  makes its position the seen point again.
- Targets. A place or a drop names the item to put the held item in or
  on by its id (`target_item`): a known item, not the item the gripper
  holds, and none that another gripper holds. The target value is what
  the brain knew of the item when the goal started (`TargetItem.of`).
- Holding follows results, not jaws. A gripper holds an item after a
  successful grab and stops holding after a successful drop or place.
  Refusals, failures, cancels and aborts leave the flag as it was. A grab
  of an item a gripper holds is refused naming that gripper: the item is
  in its jaws, not at the position it was grabbed at.
- Gripper to arm. Each gripper carries the arm the `limbs` parameter
  pairs it with (`limbs.parse_limbs`), so a backend drives `gripper.arm`
  and no rule is read into the names.
- A free gripper by side. A grab that names no gripper takes a free one on
  the item's side when the gripper names say a side ("left" or "right");
  any other name takes the first free gripper, in the `limbs` order.
- Refusals. Each names its kind: `rejected` for a name the brain does not
  know, or a goal that must name its gripper; `precondition_failed` for a
  gripper or an item whose state does not allow the goal now.
  item_manipulation reports a refusal in its result, by its message alone.
"""

from __future__ import annotations

import math
import secrets
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from .limbs import Limb
from .ports import Coverage, Detection, FailureKind, Gripper, Item, ItemShape, Quat, Refusal, TargetItem, Vec3
from .words import content_words, named_by

if TYPE_CHECKING:
    import numpy as np

MATCH_RADIUS_M = 0.05
# How far outside a footprint a point may lie and still count as inside it:
# a point on an edge, less the rounding of the arithmetic.
FOOTPRINT_EDGE_M = 1e-9
# The label of an item that a goal addressed by pose: no look named it yet.
UNNAMED_LABEL = "item"


def new_run_token() -> str:
    """The token every id of one brain process carries: six hex digits, so
    two runs share one with a chance of 1 in 16.7 million."""
    return secrets.token_hex(3)


def distance(a: Vec3, b: Vec3) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def inside_footprint(x: float, y: float, shape: ItemShape) -> bool:
    """Whether the point (x, y) lies inside the footprint of `shape`: the
    box seen from above, turned by its yaw, its edges included."""
    dx, dy = x - shape.centre[0], y - shape.centre[1]
    cos, sin = math.cos(shape.yaw_rad), math.sin(shape.yaw_rad)
    along, across = cos * dx + sin * dy, -sin * dx + cos * dy
    return abs(along) <= shape.sides[0] / 2 + FOOTPRINT_EDGE_M and abs(across) <= shape.sides[1] / 2 + FOOTPRINT_EDGE_M


def footprint_corners(shape: ItemShape) -> list[tuple[float, float]]:
    """The four corners of the footprint of `shape`, x and y."""
    cos, sin = math.cos(shape.yaw_rad), math.sin(shape.yaw_rad)
    half_x, half_y = shape.sides[0] / 2, shape.sides[1] / 2
    return [
        (shape.centre[0] + cos * ax - sin * ay, shape.centre[1] + sin * ax + cos * ay)
        for ax, ay in ((half_x, half_y), (half_x, -half_y), (-half_x, half_y), (-half_x, -half_y))
    ]


def box_inside_footprint(inner: ItemShape, outer: ItemShape) -> bool:
    """Whether the footprint of `inner` lies inside the footprint of
    `outer`: each of its corners does."""
    return all(inside_footprint(x, y, outer) for x, y in footprint_corners(inner))


def top_of(shape: ItemShape) -> float:
    return shape.centre[2] + shape.sides[2] / 2


def raised_to(shape: ItemShape, top_z: float) -> ItemShape:
    """`shape` with its top at `top_z` when that is higher than its own,
    its bottom where it was; `shape` itself otherwise."""
    if top_z <= top_of(shape):
        return shape
    bottom = shape.centre[2] - shape.sides[2] / 2
    centre = (shape.centre[0], shape.centre[1], (bottom + top_z) / 2)
    return ItemShape(centre, (shape.sides[0], shape.sides[1], top_z - bottom), shape.yaw_rad)


def best_match(detections: Sequence[Detection], description: str) -> Optional[Detection]:
    """The one detection a description names, the rule identify_item uses.
    With a description, the highest confidence among the detections whose
    label it names (`words.named_by`: the label is the description, else
    holds every word of it, stopwords aside); without one, the highest
    confidence of all, the item the detector judged most prominent."""
    if not detections:
        return None
    if not description.strip():
        return max(detections, key=lambda d: d.confidence)
    named = named_by(description, [d.label for d in detections])
    if not named:
        return None
    return max((detections[i] for i in named), key=lambda d: d.confidence)


class State:
    def __init__(self, limbs: Sequence[Limb], run_token: str, match_radius_m: float = MATCH_RADIUS_M) -> None:
        """`limbs` as `limbs.parse_limbs` gives them: at least one, each arm
        and each gripper named once."""
        if not run_token.isalnum():
            raise ValueError(f"run_token must be letters and digits, got {run_token!r}")
        self.grippers: dict[str, Gripper] = {limb.gripper: Gripper(name=limb.gripper, arm=limb.arm) for limb in limbs}
        self.items: dict[str, Item] = {}
        self.run_token = run_token
        self.match_radius_m = match_radius_m
        self._counts: dict[str, int] = {}

    # Grippers

    def gripper_names(self) -> list[str]:
        return list(self.grippers)

    def gripper_for_grab(self, name: str, near: Optional[Vec3]) -> Gripper:
        """The gripper grab_item closes: the named one, which must exist and
        be free, or a free one suited to the item's position when the name
        is empty. Suited means on the item's side: world +Y is the robot's
        left, so a `left` gripper takes items with y >= 0 and a `right` one
        the rest; with one free gripper, that one."""
        if name:
            gripper = self.grippers.get(name)
            if gripper is None:
                raise Refusal(FailureKind.REJECTED, f"unknown gripper '{name}'")
            if gripper.holding:
                raise Refusal(FailureKind.PRECONDITION_FAILED, f"gripper '{name}' already holds item '{gripper.held_item_id}'")
            return gripper
        free = [gripper for gripper in self.grippers.values() if not gripper.holding]
        if not free:
            raise Refusal(FailureKind.PRECONDITION_FAILED, "no gripper is free")
        if near is None or len(free) == 1:
            return free[0]
        return min(free, key=lambda gripper: _side_cost(gripper.name, near))

    def holder(self, name: str) -> Gripper:
        """The gripper drop_item or place_item releases: the named one,
        which must hold something, or the one gripper holding an item when
        the name is empty."""
        if name:
            gripper = self.grippers.get(name)
            if gripper is None:
                raise Refusal(FailureKind.REJECTED, f"unknown gripper '{name}'")
            if not gripper.holding:
                raise Refusal(FailureKind.PRECONDITION_FAILED, f"gripper '{name}' holds nothing")
            return gripper
        holders = [gripper for gripper in self.grippers.values() if gripper.holding]
        if len(holders) == 1:
            return holders[0]
        if not holders:
            raise Refusal(FailureKind.PRECONDITION_FAILED, "no gripper holds an item")
        raise Refusal(FailureKind.REJECTED, "more than one gripper holds an item; name the gripper")

    def set_held(self, gripper: Gripper, item_id: str) -> None:
        gripper.held_item_id = item_id

    def forget_dropped(self, gripper: Gripper, item_id: str) -> None:
        """Releases the gripper after a drop_item of `item_id`, the item it
        held when the drop started. Nothing measured where the item landed,
        so the item is forgotten: its id is refused from then on. A forget
        that ran during the drop already released the gripper and forgot
        the item."""
        self._release(gripper)
        self.items.pop(item_id, None)

    def clear_held_placed(self, gripper: Gripper, item_id: str, position: Vec3, orientation: Optional[Quat]) -> None:
        """Releases the gripper after a place_item of `item_id`, the item it
        held when the place started, at the pose the place put it at. The
        item takes that pose, so the next scan finds it where it stands and
        keeps its id. A forget that ran during the place already released
        the gripper and forgot the item, which the next scan gives a new
        id."""
        self._release(gripper)
        item = self.items.get(item_id)
        if item is not None:
            item.position = position
            item.orientation = orientation
            item.position_is_grasp_point = True
            item.top_z = None
            item.shape = None
            item.points = None

    def forget(self) -> list[str]:
        """Forgets every known item and every hold, and returns the ids of
        the forgotten items: the known ones, then each held one that is not
        known, such as the item of a grab that ended after an earlier
        forget. The counts stay, so no id comes back."""
        forgotten = list(self.items)
        forgotten.extend(item_id for item_id in sorted(self._held_ids()) if item_id not in self.items)
        self.items.clear()
        for gripper in self.grippers.values():
            self._release(gripper)
        return forgotten

    def snapshot(self) -> tuple[list[str], list[bool], list[str]]:
        """The three index-aligned arrays get_state reports."""
        grippers = list(self.grippers.values())
        return (
            [gripper.name for gripper in grippers],
            [gripper.holding for gripper in grippers],
            [gripper.held_item_id or "" for gripper in grippers],
        )

    # Items

    def label_of(self, item_id: str) -> str:
        """The label of the known item `item_id`, or "" for an item the
        brain no longer knows, such as the item of a grab that ended after a
        forget."""
        item = self.items.get(item_id)
        return item.label if item is not None else ""

    def item(self, item_id: str) -> Item:
        item = self.items.get(item_id)
        if item is None:
            raise Refusal(FailureKind.REJECTED, f"unknown item '{item_id}': scan or identify it again")
        return item

    def item_to_grab(self, item_id: str) -> Item:
        """The known item grab_item closes on: it must exist, and no gripper
        may hold it already."""
        item = self.item(item_id)
        holder = self.holder_of(item_id)
        if holder is not None:
            raise Refusal(FailureKind.PRECONDITION_FAILED, f"item '{item_id}' is held by gripper '{holder.name}'")
        return item

    def target_item(self, target_item_id: str, gripper: Gripper) -> TargetItem:
        """The target value of the known item that a place or a drop with
        `gripper` puts the held item in or on (`TargetItem.of`). Refused when
        the id names no known item, when it names the item `gripper` holds,
        and when another gripper holds it."""
        holder = self.holder_of(target_item_id)
        if holder is gripper:
            raise Refusal(
                FailureKind.REJECTED,
                f"item '{target_item_id}' is the item that gripper '{gripper.name}' holds: it cannot be its own target",
            )
        if holder is not None:
            raise Refusal(FailureKind.PRECONDITION_FAILED, f"target item '{target_item_id}' is held by gripper '{holder.name}'")
        return TargetItem.of(self.item(target_item_id))

    def holder_of(self, item_id: str) -> Optional[Gripper]:
        return next((gripper for gripper in self.grippers.values() if gripper.held_item_id == item_id), None)

    def remember(self, detections: Sequence[Detection], now_ns: int, *, coverage: Coverage) -> list[Item]:
        """Folds one look's detections into the known items and returns
        them in the detections' order. `coverage` is what the look names
        with authority: the unseen items it drops, except held ones, the
        seen items whose label it replaces, and the items a detection takes
        by its place alone."""
        held = self._held_ids()
        claimed: set[str] = set()
        matches: list[Optional[Item]] = []
        for detection in detections:
            item = self._match(
                detection, claimed, held, lambda item, label=detection.label: _named_alike(item.label, label), by_footprint=True,
            )
            if item is not None:
                claimed.add(item.item_id)
            matches.append(item)
        seen: list[Item] = []
        for detection, item in zip(detections, matches):
            if item is None and coverage.covers(detection.label):
                item = self._match(detection, claimed, held, lambda item: coverage.covers(item.label), by_footprint=False)
            if item is None:
                item = self._mint(detection.label, detection.position, detection.orientation, detection.confidence, now_ns)
                item.region = detection.region
                item.width_m = detection.width_m
                item.top_z = detection.top_z
                item.shape = detection.shape
                item.points = detection.points
            else:
                _refresh(item, detection, now_ns, coverage)
            claimed.add(item.item_id)
            seen.append(item)
        for item_id, item in list(self.items.items()):
            if item_id in claimed:
                continue
            if item_id not in held and coverage.covers(item.label):
                del self.items[item_id]
            else:
                item.region = None
        return seen

    def mint_from_pose(self, position: Vec3, orientation: Optional[Quat], now_ns: int) -> Item:
        """An id for an item a goal addressed by pose rather than by id:
        the pose is a grasp point, where the gripper closes."""
        item = self._mint(UNNAMED_LABEL, position, orientation, 0.0, now_ns)
        item.position_is_grasp_point = True
        return item

    def _release(self, gripper: Gripper) -> None:
        gripper.held_item_id = None

    def _held_ids(self) -> set[str]:
        return {gripper.held_item_id for gripper in self.grippers.values() if gripper.held_item_id is not None}

    def _match(
        self, detection: Detection, claimed: set[str], held: set[str], takes: Callable[[Item], bool], *, by_footprint: bool
    ) -> Optional[Item]:
        """The known item at the detection's place that `takes` accepts:
        among the items at its place that no earlier detection of this look
        claimed and no gripper holds, one with the detection's label first,
        then the nearest. `by_footprint` measures the place of a known item
        with a box by its footprint (`_at_place`)."""
        near = [
            item
            for item in self.items.values()
            if item.item_id not in claimed
            and item.item_id not in held
            and self._at_place(item, detection, by_footprint)
            and takes(item)
        ]
        if not near:
            return None
        return min(near, key=lambda item: (item.label != detection.label, distance(item.position, detection.position)))

    def _at_place(self, item: Item, detection: Detection, by_footprint: bool) -> bool:
        """Whether `detection` lies at the place of the known `item`: with
        `by_footprint` and a box of the item, its box centre, or its seen
        point when it has no box, inside the footprint of that box; else its
        seen point within the match radius of the item's position."""
        if by_footprint and item.shape is not None:
            x, y, _ = detection.shape.centre if detection.shape is not None else detection.position
            return inside_footprint(x, y, item.shape)
        return distance(item.position, detection.position) <= self.match_radius_m

    def _mint(self, label: str, position: Vec3, orientation: Optional[Quat], confidence: float, now_ns: int) -> Item:
        stem = _stem(label)
        count = self._counts.get(stem, 0) + 1
        self._counts[stem] = count
        item = Item(
            item_id=f"{stem}_{count}-{self.run_token}",
            label=label,
            position=position,
            orientation=orientation,
            confidence=confidence,
            seen_at_ns=now_ns,
        )
        self.items[item.item_id] = item
        return item


def _refresh(item: Item, detection: Detection, now_ns: int, coverage: Coverage) -> None:
    """A known item as a look saw it again: where it is now, and the look's
    label when the look names that label with authority."""
    item.position = detection.position
    item.orientation = detection.orientation
    item.position_is_grasp_point = False
    item.confidence = detection.confidence
    item.seen_at_ns = now_ns
    item.region = detection.region
    item.width_m = detection.width_m
    item.top_z = detection.top_z
    item.shape, item.points = _kept_shape_and_points(item, detection)
    if coverage.covers(detection.label):
        item.label = detection.label


def _kept_shape_and_points(item: Item, detection: Detection) -> tuple[Optional[ItemShape], Optional[np.ndarray]]:
    """The shape and the depth points a look leaves on a known item: the
    known box, its top raised to the higher of the two tops, and the known
    points, when the new box lies inside the known box's footprint; else
    the new box and the new points, none of each when the look gave none."""
    known, seen = item.shape, detection.shape
    if known is None or seen is None or not box_inside_footprint(seen, known):
        return seen, detection.points
    return raised_to(known, top_of(seen)), item.points


def _named_alike(item_label: str, detection_label: str) -> bool:
    """Whether a detection under `detection_label` names the known item
    under `item_label`: the labels share a content word, or no look named
    the item yet."""
    return item_label == UNNAMED_LABEL or not content_words(item_label).isdisjoint(content_words(detection_label))


def _stem(label: str) -> str:
    """A label as an id stem: lower case, spaces and punctuation as one
    underscore, `item` when nothing is left."""
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in label.strip().lower())
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_")
    return cleaned or UNNAMED_LABEL


def _side_cost(gripper_name: str, near: Vec3) -> int:
    name = gripper_name.lower()
    y = near[1]
    if "left" in name:
        return 0 if y >= 0.0 else 1
    if "right" in name:
        return 0 if y < 0.0 else 1
    return 1
