"""The robots in the scene: who may join, and when a robot's pair grace time
runs out."""

from __future__ import annotations

import pytest
from robot_description_py import model

from sim_robot_core.models import shipped_entry
from sim_robot_core.registry import Caller, Registry, StillJoining

V1 = shipped_entry("openarm_v1", model("openarm_v1").description())
V2 = shipped_entry("openarm_v2", model("openarm_v2").description())


def caller(instance: str = "alpha_init_inst", core_node: str = "sim16") -> Caller:
    return Caller(core_node=core_node, instance_id=instance)


def standing(name: str = "alpha") -> tuple[Registry, Caller]:
    """A registry holding one robot that is in the scene."""
    robots = Registry()
    held = caller()
    robots.admit(name, V2, held)
    robots.stand(name)
    return robots, held


class TestJoining:
    def test_a_robot_reserves_its_name_and_stands_as_its_model(self):
        robots, held = standing()
        robot = robots.of_name("alpha")
        assert (robot.model, robot.caller) == ("openarm_v2", held)
        assert robot.entry == V2
        assert list(robots.standing()) == ["alpha"]

    def test_a_name_another_robot_stands_under_is_refused(self):
        robots, _ = standing()
        with pytest.raises(ValueError, match="already stands as 'alpha'"):
            robots.admit("alpha", V2, caller("bravo_init_inst"))

    def test_a_copy_re_registering_its_own_robot_takes_it_over(self):
        """The same instance attaching the robot it already stands is the
        same live copy registering again: the robot stays exactly as it is."""
        robots, held = standing()
        assert robots.admit("alpha", V2, held) is True
        assert robots.of_name("alpha").standing()
        assert list(robots.standing()) == ["alpha"], "one entity, not two"

    def test_a_re_registration_naming_another_model_is_refused(self):
        robots, held = standing()
        with pytest.raises(ValueError, match="stands 'alpha' as openarm_v2"):
            robots.admit("alpha", V1, held)
        assert robots.of_name("alpha").model == "openarm_v2"

    def test_a_robot_attached_under_its_initializers_id_runs_outside_a_copy(self):
        robots, _ = standing()
        robots.admit("init_inst", V2, caller("init_inst"))
        assert robots.of_name("alpha").copy == "alpha"
        assert robots.of_name("init_inst").copy is None

    def test_a_second_robot_outside_a_copy_is_refused(self):
        robots = Registry()
        robots.admit("init_inst", V2, caller("init_inst"))
        with pytest.raises(ValueError, match="'init_inst' stands outside a robot copy"):
            robots.admit("other_init_inst", V1, caller("other_init_inst"))
        assert robots.admit("alpha", V1, caller()) is False, "a copy has a name of its own"
        robots.stand("init_inst")
        assert robots.admit("init_inst", V2, caller("init_inst")) is True

    def test_a_robot_still_joining_is_not_taken_over_until_it_stands(self):
        robots = Registry()
        held = caller()
        robots.admit("alpha", V2, held)
        with pytest.raises(StillJoining, match="already joining 'alpha'; it stands in a moment"):
            robots.admit("alpha", V2, held)
        robots.stand("alpha")
        assert robots.admit("alpha", V2, held) is True, "the same attach takes it over now"

    def test_a_refusal_that_stays_is_no_robot_still_joining(self):
        """Only the caller's own robot that still joins is a refusal that
        time ends: each other one holds until the scene changes."""
        robots, held = standing()
        robots.admit("bravo", V2, caller("bravo_init_inst"))
        for name, entry, attaching in [
            ("alpha", V2, caller("charlie_init_inst")),
            ("bravo", V2, held),
            ("alpha", V1, held),
            ("charlie", V2, held),
            ("", V2, caller("delta_init_inst")),
        ]:
            with pytest.raises(ValueError) as refused:
                robots.admit(name, entry, attaching)
            assert not isinstance(refused.value, StillJoining), refused.value

    def test_a_caller_stands_one_robot(self):
        robots, held = standing()
        with pytest.raises(ValueError, match="already stands a robot"):
            robots.admit("bravo", V2, held)

    def test_a_robot_with_no_name_is_refused(self):
        robots = Registry()
        with pytest.raises(ValueError, match="the copy it runs as"):
            robots.admit("", V2, caller())

    def test_a_reserved_robot_is_not_standing_until_the_engine_stands_it(self):
        robots = Registry()
        robots.admit("alpha", V2, caller())
        assert robots.standing() == {}
        assert robots.of_name("alpha").standing() is False

    def test_the_name_of_the_only_robot_is_what_an_uncopied_pair_belongs_to(self):
        robots, _ = standing()
        assert robots.sole_name() == "alpha"
        robots.admit("bravo", V2, caller("bravo_init_inst"))
        assert robots.sole_name() is None, "a pair with no copy names no robot in a fleet"

    def test_a_released_name_is_free_again(self):
        robots, _ = standing()
        assert robots.release("alpha").name == "alpha"
        assert robots.of_name("alpha") is None
        robots.admit("alpha", V1, caller("bravo_init_inst"))
        assert robots.of_name("alpha").model == "openarm_v1"

    def test_a_robot_is_found_by_the_instance_that_attached_it(self):
        robots, held = standing()
        assert robots.of_caller(held).name == "alpha"
        assert robots.of_caller(caller("nobody")) is None


class TestPairGrace:
    """The pair grace stamp each robot holds, which its stay reads to see whether
    the robot still holds the pairs its model asks for. It is set the first
    time a limb or its base reaches the robot: until then the robot's stay is its
    goal's."""

    def test_a_robot_holding_its_pairs_marks_its_pair_grace_stamp(self):
        robots, _ = standing()
        robots.note_paired({"alpha"}, now_s=10.0)
        assert robots.of_name("alpha").last_paired_s == 10.0

    def test_a_pair_of_a_robot_the_scene_does_not_hold_marks_nothing(self):
        robots, _ = standing()
        robots.note_paired({"nobody"}, now_s=10.0)
        assert robots.of_name("alpha").last_paired_s is None

    def test_a_robot_no_limb_or_base_reached_has_no_pair_grace_time_to_run_out(self):
        robots, _ = standing()
        robot = robots.of_name("alpha")
        assert not robot.pair_grace_ran_out(now_s=1_000_000.0, pair_grace_s=2.0)

    def test_a_limb_or_a_base_reaching_a_robot_starts_its_pair_grace_time_once(self):
        robots, _ = standing()
        robots.note_driven_part_reached("alpha", now_s=10.0)
        robots.note_driven_part_reached("alpha", now_s=11.0)
        robot = robots.of_name("alpha")
        assert robot.last_paired_s == 10.0
        assert not robot.pair_grace_ran_out(now_s=12.0, pair_grace_s=2.0)
        assert robot.pair_grace_ran_out(now_s=12.5, pair_grace_s=2.0)

    def test_a_part_reaching_a_robot_the_scene_does_not_hold_starts_nothing(self):
        robots, _ = standing()
        robots.note_driven_part_reached("nobody", now_s=10.0)
        assert robots.of_name("alpha").last_paired_s is None

    def test_the_pair_grace_time_runs_out_once_the_pairs_have_been_gone_for_it(self):
        robots, _ = standing()
        robots.note_paired({"alpha"}, now_s=10.0)
        robot = robots.of_name("alpha")
        assert not robot.pair_grace_ran_out(now_s=12.0, pair_grace_s=2.0)
        assert robot.pair_grace_ran_out(now_s=12.5, pair_grace_s=2.0)

    def test_a_scene_that_changed_starts_every_running_pair_grace_time_again(self):
        robots, _ = standing()
        robots.admit("bravo", V2, caller("bravo_init_inst"))
        robots.note_paired({"alpha"}, now_s=10.0)
        robots.renew(now_s=100.0)
        assert robots.of_name("alpha").last_paired_s == 100.0
        assert robots.of_name("bravo").last_paired_s is None
