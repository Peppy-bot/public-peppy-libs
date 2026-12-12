import json
import re

import pytest

from intelligence_eval.assets import asset
from intelligence_eval.geometry import clearance
from intelligence_eval.judge import already_satisfied
from intelligence_eval.suites import DEV_SEEDS, HELD_OUT_BASE, held_out_file, held_out_seeds, suite_episodes
from intelligence_eval.tasks import FAMILIES, T2_ITEM_REGION, T5_OCCLUDER_REGION, generate
from intelligence_eval.worlds import CONTAINER_REGION, DISTRACTOR_REGION, FAR_REGION, ITEM_REGION, TABLE_LIMIT

SEEDS = range(12)


@pytest.mark.parametrize("family", FAMILIES)
def test_same_seed_same_scenario(family):
    for seed in (0, 7):
        assert json.dumps(generate(family, seed).to_dict()) == json.dumps(generate(family, seed).to_dict())
    assert json.dumps(generate(family, 0).to_dict()) != json.dumps(generate(family, 1).to_dict())
    assert json.dumps(generate(family, 0, 0).to_dict()) != json.dumps(generate(family, 0, 1).to_dict())


@pytest.mark.parametrize("family", FAMILIES)
def test_layout_constraints(family):
    for seed in SEEDS:
        scenario = generate(family, seed)
        placements = scenario.placements
        for index, placement in enumerate(placements):
            spec = asset(placement.asset_key)
            assert TABLE_LIMIT.contains_footprint(placement.footprint), (scenario.scenario_id, placement)
            if spec.relation is not None:
                assert CONTAINER_REGION.contains(placement.x, placement.y, margin=1e-9), (scenario.scenario_id, placement)
            elif family == "NEG_UNREACHABLE" and placement.name == scenario.check["item"]:
                assert FAR_REGION.contains(placement.x, placement.y), placement
            elif family == "T2":
                assert T2_ITEM_REGION.contains(placement.x, placement.y), placement
            elif family == "T5" and placement.name == scenario.check["occluder"]:
                assert T5_OCCLUDER_REGION.contains(placement.x, placement.y), placement
            elif placement.name in scenario.check["task_objects"] or placement.name in (scenario.check.get("item"), scenario.check.get("top"), scenario.check.get("base")):
                assert ITEM_REGION.contains(placement.x, placement.y, margin=0.011), (scenario.scenario_id, placement)
            else:
                assert DISTRACTOR_REGION.contains(placement.x, placement.y), (scenario.scenario_id, placement)
            for other in placements[index + 1 :]:
                # T5 stands its hidden item 1.2 to 2.5 cm behind the occluder.
                hidden_pair = family == "T5" and {placement.name, other.name} == {scenario.check["item"], scenario.check["occluder"]}
                gap = 0.01 if hidden_pair else 0.03
                assert clearance(placement.footprint, other.footprint) >= gap - 1e-9, (scenario.scenario_id, placement, other)
                if not hidden_pair:
                    assert ((placement.x - other.x) ** 2 + (placement.y - other.y) ** 2) ** 0.5 >= 0.12 - 1e-9, (scenario.scenario_id, placement, other)
        assert not already_satisfied(scenario)


@pytest.mark.parametrize("family", FAMILIES)
def test_instruction_carries_no_hidden_check(family):
    for seed in SEEDS:
        scenario = generate(family, seed)
        text = scenario.instruction
        assert not re.search(r"\d", text), text
        assert "_" not in text
        assert len({asset(p.asset_key).noun for p in scenario.placements if p.asset_key not in ("cube", "ball")}) == len(
            [p for p in scenario.placements if p.asset_key not in ("cube", "ball")]
        ), "two objects share a noun"


def test_t5_hides_the_item_behind_a_taller_occluder():
    for seed in SEEDS:
        scenario = generate("T5", seed)
        item = scenario.placement(scenario.check["item"])
        occluder = scenario.placement(scenario.check["occluder"])
        assert item.x > occluder.x
        assert abs(item.y - occluder.y) <= 0.03 + 1e-9
        assert asset(occluder.asset_key).height > asset(item.asset_key).height


def test_negative_missing_names_nothing_in_the_scene():
    for seed in SEEDS:
        scenario = generate("NEG_MISSING", seed)
        nouns = {asset(p.asset_key).noun for p in scenario.placements}
        assert scenario.check["absent_noun"] not in nouns
        assert scenario.check["absent_noun"] in scenario.instruction
        assert scenario.expected_outcome == "infeasible"


def test_t6_carries_a_disruption():
    kinds = {generate("T6", seed).disruption["kind"] for seed in SEEDS}
    assert kinds == {"slip", "moved_target"}


def test_world_document_is_json_with_the_catalogue():
    scenario = generate("T1", 0)
    document = json.loads(scenario.world_text("abc123"))
    assert document["catalogue"] == "abc123"
    assert document["robots"]["alpha"]["stand"]["raise_m"] == 0.47
    assert set(document["objects"]) == {"table", *(p.name for p in scenario.placements)}
    cube = generate("U_STACK", 0).world_text("x")
    assert json.loads(cube)["objects"]["cube"]["mass"] == 0.05


def test_held_out_seeds_come_from_the_secret(tmp_path):
    first = held_out_seeds("secret-a", 1)
    assert first == held_out_seeds("secret-a", 1)
    assert first != held_out_seeds("secret-b", 1)
    assert first != held_out_seeds("secret-a", 2)
    assert len(first["T1"]) == 5 and len(set(first["T1"])) == 5
    assert all(seed >= HELD_OUT_BASE for seeds in first.values() for seed in seeds)
    assert not set(first["T1"]) & set(DEV_SEEDS["T1"])
    path = held_out_file(tmp_path, 1)
    assert (tmp_path / "private" / "holdout_secret.txt").exists()
    assert held_out_file(tmp_path, 1).read_text() == path.read_text()


def test_suites(tmp_path):
    dev, source = suite_episodes("dev")
    assert ("T1", 0) in dev and source["seeds"] == "dev"
    final, source = suite_episodes("final", root=tmp_path)
    assert len(final) == 30 and {family for family, _ in final} == {"T1", "T2", "T3", "T4", "T5", "T6"}
    assert len(source["seeds_file_sha256"]) == 64
    negative, _ = suite_episodes("negative", root=tmp_path)
    assert {family for family, _ in negative} == {"NEG_MISSING", "NEG_UNREACHABLE"}
    picked, _ = suite_episodes("dev", families=["T3"], seeds=[5, 6])
    assert picked == [("T3", 5), ("T3", 6)]
    with pytest.raises(ValueError):
        suite_episodes("dev", families=["T9"])
    held = [f"{family}-s{seed}" for family, seed in final if family in ("T2", "T5")][1:4]
    kept, source = suite_episodes("all", root=tmp_path, episodes=held)
    assert [f"{family}-s{seed}" for family, seed in kept] == held and source["episodes"] == held
    assert source["seeds"] == "held-out" and len(source["seeds_file_sha256"]) == 64
    with pytest.raises(ValueError):
        suite_episodes("all", root=tmp_path, episodes=["T2-s1"])


def test_t3_heights_step_and_no_bean_can_in_any_family():
    from intelligence_eval.tasks import T3_MIN_STEP_M, T3_TRIPLES

    for triple in T3_TRIPLES:
        heights = [asset(key).height for key in triple]
        assert all(b - a >= T3_MIN_STEP_M for a, b in zip(heights, heights[1:]))
    for family in FAMILIES:
        for seed in range(15):
            assert all(placement.asset_key != "bean_can" for placement in generate(family, seed).placements)


def test_t6_layout_leaves_a_free_spot_for_its_disruption():
    from intelligence_eval.disruption import disruption_spot
    from intelligence_eval.worlds import planned_snapshot

    kinds = set()
    for seed in range(40):
        scenario = generate("T6", seed)
        planned = planned_snapshot(scenario.placements)
        keys = {p.name: p.asset_key for p in scenario.placements}
        assert disruption_spot(scenario.disruption, planned, planned, keys) is not None, scenario.scenario_id
        kinds.add(scenario.disruption["kind"])
    assert kinds == {"slip", "moved_target"}
