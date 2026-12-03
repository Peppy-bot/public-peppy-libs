import random

from helpers import obj, snap

from intelligence_eval.disruption import free_spot
from intelligence_eval.worlds import ITEM_REGION


def test_free_spot_keeps_clear_of_objects_and_avoided_points():
    snapshot = snap(obj("plate", "plate", 1.18, 0.15), obj("apple", "apple", 1.12, -0.05), obj("mug", "mug", 1.20, -0.18))
    spots = set()
    for seed in range(20):
        spot = free_spot(snapshot, 0.04, ITEM_REGION, random.Random(seed), ignore={"apple"}, avoid=[(1.12, -0.05, 0.12)])
        assert spot is not None
        x, y = spot
        assert ITEM_REGION.contains(x, y)
        assert ((x - 1.12) ** 2 + (y + 0.05) ** 2) ** 0.5 >= 0.12
        assert ((x - 1.18) ** 2 + (y - 0.15) ** 2) ** 0.5 >= 0.04 + 0.03 + 0.1305 - 1e-9
        spots.add(spot)
    assert free_spot(snapshot, 0.04, ITEM_REGION, random.Random(3), ignore={"apple"}, avoid=[]) == free_spot(
        snapshot, 0.04, ITEM_REGION, random.Random(3), ignore={"apple"}, avoid=[]
    )
    assert len(spots) > 1


def test_no_free_spot():
    snapshot = snap(obj("plate", "plate", 1.18, 0.0))
    assert free_spot(snapshot, 0.2, ITEM_REGION, random.Random(0), ignore=set(), avoid=[]) is None
