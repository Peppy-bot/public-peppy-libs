"""The seven slots, and what each pair names: its robot, its limb, its base,
its camera, its lidar or its lift."""

from __future__ import annotations

import pytest
from members import member, table

from sim_robot_core.pairs import (
    ARMS,
    BASE_NAME,
    BASES,
    GRIPPERS,
    LIDARS,
    LIFTS,
    RGB_CAMERAS,
    RGBD_CAMERAS,
    SLOTS,
    Held,
    PairTable,
    limb_of,
    relay_of,
)


class TestWhatAPairNames:
    def test_a_limb_is_the_link_the_pair_comes_from_on_the_robots_side(self):
        assert limb_of(member("alpha_backbone_inst", "left_arm")) == "left_arm"

    def test_a_base_is_the_link_its_base_node_pairs_it_from(self):
        pairs = table(bases=[member("alpha_base_inst", BASE_NAME)])
        assert pairs.held_by("alpha") == Held(bases=frozenset({"base"}))
        assert pairs.pair_of(BASES, member("alpha_base_inst", "base").info) == ("alpha", "base")

    def test_a_lift_is_the_link_its_backbone_pairs_it_from(self):
        """The name of the lift group of the robot's description, as a limb
        is the name of its group."""
        lift = member("alpha_backbone_inst", "lift")
        pairs = table(lifts=[lift])
        assert pairs.held_by("alpha") == Held(lifts=frozenset({"lift"}))
        assert pairs.pair_of(LIFTS, lift.info) == ("alpha", "lift")
        assert pairs.peer_of(LIFTS, "alpha", "lift") == lift.info
        assert pairs.peer_of(ARMS, "alpha", "lift") is None

    def test_a_camera_is_its_relays_name_in_the_copy(self):
        assert relay_of(member("alpha_wrist_left", "simulation")) == "wrist_left"

    def test_a_relay_outside_a_copy_runs_under_the_name_the_launcher_wrote(self):
        assert relay_of(member("wrist", "simulation", copy=None)) == "wrist"

    def test_a_relay_that_does_not_carry_its_copys_prefix_keeps_its_whole_id(self):
        """Such an id names no camera of any model, so the match refuses it."""
        assert relay_of(member("bravo_wrist", "simulation", copy="alpha")) == "bravo_wrist"
        assert relay_of(member("alpha_", "simulation", copy="alpha")) == "alpha_"

    def test_one_misnamed_relay_does_not_stop_the_reading_of_the_other_pairs(self):
        pairs = table(
            arms=[member("alpha_backbone_inst", "left_arm")],
            rgb_cameras=[member("stray", "simulation", copy="alpha")],
        )
        assert pairs.held_by("alpha") == Held(
            arms=frozenset({"left_arm"}), rgb_cameras=frozenset({"stray"})
        )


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
            rgb_cameras=[member("charlo_wrist", "simulation", "charlo")],
            rgbd_cameras=[member("alpha_chest", "simulation")],
        )
        assert pairs.held() == {
            "alpha": Held(arms=frozenset({"left_arm"}), rgbd_cameras=frozenset({"chest"})),
            "charlo": Held(
                arms=frozenset({"arm"}),
                grippers=frozenset({"gripper"}),
                rgb_cameras=frozenset({"wrist"}),
            ),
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

    def test_a_frame_goes_to_the_relay_of_its_own_camera(self):
        wrist = member("charlo_wrist", "simulation", "charlo")
        pairs = table(rgb_cameras=[wrist])
        assert pairs.peer_of(RGB_CAMERAS, "charlo", "wrist") == wrist.info
        assert pairs.peer_of(RGBD_CAMERAS, "charlo", "wrist") is None

    def test_a_scan_goes_to_the_relay_of_its_own_lidar(self):
        lidar = member("alpha_lidar", "simulation")
        pairs = table(lidars=[lidar])
        assert pairs.held_by("alpha") == Held(lidars=frozenset({"lidar"}))
        assert pairs.peer_of(LIDARS, "alpha", "lidar") == lidar.info
        assert pairs.peer_of(RGBD_CAMERAS, "alpha", "lidar") is None

    def test_a_robot_with_no_pair_holds_nothing(self):
        assert table().held_by("alpha") == Held()
        assert Held().is_empty() and not Held().holds_a_driven_part()

    @pytest.mark.parametrize(
        "held",
        [
            Held(arms=frozenset({"arm"})),
            Held(grippers=frozenset({"gripper"})),
            Held(bases=frozenset({"base"})),
            Held(lifts=frozenset({"lift"})),
        ],
    )
    def test_an_arm_a_gripper_a_base_and_a_lift_each_drive(self, held):
        assert held.holds_a_driven_part()

    def test_a_refusal_lists_the_slots_from_the_arms_to_the_lifts(self):
        assert Held(lifts=frozenset({"lift"})).describe() == (
            "arms [], grippers [], bases [], rgb_cameras [], rgbd_cameras [], lidars [], "
            "lifts ['lift']"
        )

    def test_a_camera_and_a_lidar_drive_nothing(self):
        assert not Held(rgbd_cameras=frozenset({"base_camera"})).holds_a_driven_part()
        assert not Held(lidars=frozenset({"lidar"})).holds_a_driven_part()

    def test_a_table_missing_a_slot_is_refused(self):
        with pytest.raises(ValueError, match="lacks \\['rgbd_cameras'\\]"):
            PairTable({slot: tuple for slot in SLOTS if slot != RGBD_CAMERAS}, lambda: None)
