"""The three slots, and what each pair names: its robot, and its limb or its
base."""

from __future__ import annotations

import pytest
from members import member, table

from sim_robot_core.pairs import (
    ARMS,
    BASE_NAME,
    BASES,
    GRIPPERS,
    SLOTS,
    Held,
    PairTable,
    part_of,
)


class TestWhatAPairNames:
    def test_a_limb_is_the_link_the_pair_comes_from_on_the_robots_side(self):
        assert part_of(member("alpha_backbone_inst", "left_arm")) == "left_arm"

    def test_a_base_is_the_link_its_base_node_pairs_it_from(self):
        pairs = table(bases=[member("alpha_base_inst", BASE_NAME)])
        assert pairs.held_by("alpha") == Held(bases=frozenset({"base"}))
        assert pairs.pair_of(BASES, member("alpha_base_inst", "base").info) == ("alpha", "base")


class TestPairTable:
    def test_one_slot_holds_both_arms_of_one_backbone(self):
        pairs = table(
            arms=[member("alpha_backbone_inst", "left_arm"), member("alpha_backbone_inst", "right_arm")]
        )
        assert pairs.held_by("alpha").arms == frozenset({"left_arm", "right_arm"})

    def test_robots_are_told_apart_by_their_copy(self):
        pairs = table(
            arms=[member("alpha_backbone_inst", "left_arm"), member("charlo_backbone_inst", "arm", "charlo")],
            grippers=[member("charlo_backbone_inst", "gripper", "charlo")],
        )
        assert pairs.held() == {
            "alpha": Held(arms=frozenset({"left_arm"})),
            "charlo": Held(arms=frozenset({"arm"}), grippers=frozenset({"gripper"})),
        }

    def test_a_pair_with_no_copy_belongs_to_the_only_robot_in_the_scene(self):
        pairs = table(sole="backbone_inst", arms=[member("backbone_inst", "arm", copy=None)])
        assert pairs.held_by("backbone_inst").arms == frozenset({"arm"})

    def test_a_pair_with_no_copy_names_no_robot_in_a_fleet(self):
        pairs = table(sole=None, arms=[member("backbone_inst", "arm", copy=None)])
        assert pairs.held() == {}
        assert pairs.pair_of(ARMS, member("backbone_inst", "arm", copy=None).info) is None

    def test_a_setpoint_is_read_for_the_pair_it_came_on(self):
        left = member("alpha_backbone_inst", "left_arm")
        right = member("alpha_backbone_inst", "right_arm")
        pairs = table(arms=[left, right])
        assert pairs.pair_of(ARMS, left.info) == ("alpha", "left_arm")
        assert pairs.pair_of(ARMS, right.info) == ("alpha", "right_arm")

    def test_a_pair_the_slot_let_go_of_names_nothing(self):
        gone = member("alpha_backbone_inst", "left_arm")
        assert table().pair_of(ARMS, gone.info) is None

    def test_a_state_goes_back_on_the_pair_of_its_own_limb(self):
        left = member("alpha_backbone_inst", "left_gripper")
        right = member("alpha_backbone_inst", "right_gripper")
        pairs = table(grippers=[left, right])
        assert pairs.peer_of(GRIPPERS, "alpha", "right_gripper") == right.info
        assert pairs.peer_of(GRIPPERS, "alpha", "gripper") is None
        assert pairs.peer_of(GRIPPERS, "bravo", "right_gripper") is None

    def test_a_robot_with_no_pair_holds_nothing(self):
        assert table().held_by("alpha") == Held()
        assert Held().is_empty()

    @pytest.mark.parametrize(
        "held",
        [
            Held(arms=frozenset({"arm"})),
            Held(grippers=frozenset({"gripper"})),
            Held(bases=frozenset({"base"})),
        ],
    )
    def test_a_pair_of_any_slot_is_held(self, held):
        assert not held.is_empty()

    def test_a_table_missing_a_slot_is_refused(self):
        with pytest.raises(ValueError, match="lacks \\['bases'\\]"):
            PairTable({slot: tuple for slot in SLOTS if slot != BASES}, lambda: None)
