"""The robots in the scene: who may join, and who holds which robot."""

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
