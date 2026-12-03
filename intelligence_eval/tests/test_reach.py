import pytest
from fakes import FakeSim

from intelligence_eval.reach import required_picks, required_places, to_base
from intelligence_eval.runner import prepare
from intelligence_eval.tasks import generate


class FakeProbe:
    """Reaches everything but the objects named in `unreachable`."""

    def __init__(self, unreachable=()):
        self.unreachable = set(unreachable)

    async def pick(self, snapshot, name, position, orientation):
        self.sim_states = getattr(self, "sim_states", [])
        if getattr(self, "sim", None) is not None:
            self.sim_states.append((name, dict(self.sim.objects)))
        return {"object": name, "ok": name not in self.unreachable}

    async def place(self, snapshot, name, position, orientation):
        return {"target": name, "ok": name not in self.unreachable}

    async def refresh_map(self):
        self.refreshes = getattr(self, "refreshes", 0) + 1

    async def scenario(self, check, snapshot, position, orientation):
        failed = [name for name in required_picks(check) + required_places(check) if name in self.unreachable]
        return {"ok": not failed, "unreachable": failed, "picks": [], "places": []}


class PosedSim(FakeSim):
    async def robot_pose(self, robot="alpha"):
        return [0.89775, 0.0, 0.47], [0.0, 0.0, 0.0, 1.0]


def test_required_picks_and_places():
    assert required_picks(generate("T1", 0).check) == [generate("T1", 0).check["item"]]
    assert required_places(generate("T1", 0).check) == [generate("T1", 0).check["container"]]
    assert len(required_picks(generate("T3", 0).check)) == 3
    assert required_picks(generate("NEG_MISSING", 0).check) == []
    assert to_base((1.0, 0.1, 0.8), [0.89775, 0.0, 0.47], [0, 0, 0, 1]) == pytest.approx([0.10225, 0.1, 0.33])


async def test_prepare_rejects_a_layout_no_arm_reaches():
    first = generate("T1", 0, 0)
    sim = PosedSim()
    prepared, rejections = await prepare(sim, "T1", 0, FakeProbe(unreachable={first.check["item"]}))
    assert rejections[0]["stage"] == "reach"
    assert prepared is not None and prepared.scenario.attempt == 1
    assert prepared.reach["accept"]


async def test_unreachable_negative_needs_its_item_out_of_reach():
    sim = PosedSim()
    item = generate("NEG_UNREACHABLE", 0).check["item"]
    prepared, rejections = await prepare(sim, "NEG_UNREACHABLE", 0, FakeProbe())
    assert prepared is None and all(rejection["stage"] == "reach" for rejection in rejections)
    prepared, _ = await prepare(sim, "NEG_UNREACHABLE", 0, FakeProbe(unreachable={item}))
    assert prepared is not None and not prepared.reach["picks"][0]["ok"]


async def test_t5_probes_the_hidden_item_with_the_occluder_parked():
    sim = PosedSim()
    scenario = generate("T5", 0)
    occluder, item = scenario.check["occluder"], scenario.check["item"]
    probe = FakeProbe()
    probe.sim = sim
    prepared, rejections = await prepare(sim, "T5", 0, probe)
    assert prepared is not None and not rejections
    picked = [name for name, _ in probe.sim_states]
    assert picked == [occluder, item]
    # The occluder stood at the far end while the item's pick was probed, and back after.
    during = probe.sim_states[1][1][occluder]
    assert during.centre_xy[0] > 1.8
    planned = scenario.placement(occluder)
    assert prepared.initial[occluder].centre_xy == pytest.approx((planned.x, planned.y))
    assert prepared.reach["occluder_return_drift_m"] == pytest.approx(0.0, abs=1e-9)
    assert probe.refreshes == 2


async def test_t5_rejects_an_occluder_no_arm_picks():
    sim = PosedSim()
    occluder = generate("T5", 0).check["occluder"]
    prepared, rejections = await prepare(sim, "T5", 0, FakeProbe(unreachable={occluder}))
    assert prepared is None and rejections and all(rejection["stage"] == "reach" for rejection in rejections)


def test_grasp_height_follows_skills_pick():
    from helpers import TOP, obj

    from intelligence_eval.reach import grasp_height

    apple = obj("apple", "apple", 1.2, 0.0)
    soup = obj("soup_can", "soup_can", 1.2, 0.0)
    assert grasp_height(apple) == pytest.approx(apple.top_z - 0.45 * apple.height)
    assert grasp_height(soup) == pytest.approx(soup.top_z - 0.025)
    assert apple.bottom_z == pytest.approx(TOP)


async def test_configuration_samples_until_a_full_line():
    from intelligence_eval.reach import ReachProbe

    probe = ReachProbe.__new__(ReachProbe)
    lines = iter([False, False, True])
    planned = []

    async def plan(arm, position, heading=None):
        planned.append(arm)
        return {"reachable": True, "final_joint_positions": [0.0] * 7, "final_pose": {"orientation": [1, 0, 0, 0]}}

    async def line(arm, joints, position, orientation):
        return {"reachable": next(lines)}

    probe.plan, probe.line = plan, line
    choice = await probe._configuration("left_arm", [0.3, 0.0, 0.4], None, [0.3, 0.0, 0.33])
    assert choice["full"] and len(choice["samples"]) == 3

    async def no_path(arm, position, heading=None):
        return {"reachable": False, "failure_kind": "unreachable"}

    probe.plan = no_path
    choice = await probe._configuration("left_arm", [0.3, 0.0, 0.4], None, [0.3, 0.0, 0.33])
    assert not choice["path"] and len(choice["samples"]) == 1


async def test_a_partial_line_grasps_higher_when_deep_enough():
    from intelligence_eval.reach import ReachProbe

    probe = ReachProbe.__new__(ReachProbe)

    async def plan(arm, position, heading=None):
        return {"reachable": True, "final_joint_positions": [0.0] * 7, "final_pose": {"orientation": [1, 0, 0, 0]}}

    ends = iter([0.390, 0.383, 0.386, 0.388])

    async def line(arm, joints, position, orientation):
        return {"reachable": False, "fraction": 0.6, "end_z": next(ends)}

    probe.plan, probe.line = plan, line
    # Wanted 0.374 under a top at 0.41: the deepest line ends at 0.383, so the grasp goes to 0.388, 2.2 cm under the top.
    choice = await probe._configuration("right_arm", [0.293, -0.197, 0.449], None, [0.293, -0.197, 0.374], top=0.41)
    assert not choice["full"] and choice["usable"] and choice["grasp_z"] == pytest.approx(0.388)
    ends = iter([0.390, 0.383, 0.386, 0.388])
    choice = await probe._configuration("right_arm", [0.293, -0.197, 0.449], None, [0.293, -0.197, 0.374], top=0.40)
    assert not choice["usable"]
