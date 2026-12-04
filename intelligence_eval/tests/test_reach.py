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

    async def clear_leftovers(self):
        return []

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

    from intelligence_eval.reach import footprint_numbers, grasp_height, grasp_heights

    apple = obj("apple", "apple", 1.2, 0.0)
    soup = obj("soup_can", "soup_can", 1.2, 0.0)
    tuna = obj("tuna_can", "tuna_can", 1.2, 0.0)
    # A round object about as tall as it is wide: 8 mm under its middle, at most 5 cm under its top, closing no higher.
    middle = apple.bottom_z + 0.5 * apple.height
    assert grasp_heights(footprint_numbers(apple)) == pytest.approx((middle - 0.008, middle - 0.008))
    # Tall and round (soup can is 1.5 times as tall as wide): 2.5 cm under its top.
    assert grasp_height(soup) == pytest.approx(soup.top_z - 0.025)
    assert grasp_heights(footprint_numbers(soup))[1] == pytest.approx(soup.top_z - 0.02)
    # A squat round object: its middle.
    assert grasp_height(tuna) == pytest.approx(tuna.bottom_z + 0.5 * tuna.height)
    assert apple.bottom_z == pytest.approx(TOP)


def test_an_elongated_object_is_grasped_across_its_narrow_side():
    import math

    from intelligence_eval.reach import pick_headings

    numbers = {"top": 0.9, "bottom": 0.8, "width": 0.06, "length": 0.10, "yaw": 0.0}
    headings = pick_headings("left_arm", numbers)
    assert sorted(round(math.degrees(h)) for h in headings) == [-90, 90]
    assert pick_headings("left_arm", {**numbers, "length": 0.062}) == [None, 0.0, pytest.approx(math.radians(315))]


def _probe(plan, line):
    from intelligence_eval.reach import ReachProbe

    probe = ReachProbe.__new__(ReachProbe)
    probe.plan, probe.line = plan, line
    return probe


async def test_configuration_samples_turned_headings_until_a_full_line():
    import math

    lines = iter([False, False, True])
    planned = []

    async def plan(arm, position, heading=None, planning_time_s=3.0):
        planned.append((None if heading is None else round(math.degrees(heading)), planning_time_s))
        # Pointing down with the jaws closing along -y: heading -90 degrees.
        return {"reachable": True, "final_joint_positions": [0.0] * 7, "final_pose": {"orientation": [1, 0, 0, 0]}}

    async def line(arm, joints, position, orientation):
        return {"reachable": next(lines), "fraction": 0.5, "end_z": 0.36}

    choice = await _probe(plan, line)._configuration("left_arm", [0.3, 0.0, 0.4], None, [0.3, 0.0, 0.33])
    assert choice["full"] and choice["line_z"] == pytest.approx(0.33) and len(choice["samples"]) == 3
    assert planned == [(None, 3.0), (0, 1.5), (180, 1.5)]

    planned.clear()
    lines = iter([False, False])
    choice = await _probe(plan, line)._configuration("left_arm", [0.3, 0.0, 0.4], math.radians(30), [0.3, 0.0, 0.33])
    # A fixed heading gets the half turn only.
    assert planned == [(30, 3.0), (-150, 1.5)] and not choice["full"] and choice["line_z"] == pytest.approx(0.36)

    async def no_path(arm, position, heading=None, planning_time_s=3.0):
        return {"reachable": False, "failure_kind": "unreachable"}

    choice = await _probe(no_path, line)._configuration("left_arm", [0.3, 0.0, 0.4], None, [0.3, 0.0, 0.33])
    assert not choice["path"] and len(choice["samples"]) == 1


async def test_a_partial_line_grasps_higher_when_the_object_allows():
    async def plan(arm, position, heading=None, planning_time_s=3.0):
        return {"reachable": True, "final_joint_positions": [0.0] * 7, "final_pose": {"orientation": [1, 0, 0, 0]}}

    async def line(arm, joints, position, orientation):
        return {"reachable": False, "fraction": 0.6, "end_z": 0.383}

    grasp, pre = [0.293, -0.197, 0.374], [0.293, -0.197, 0.449]
    # Not round: closes 5 mm above the deepest line's end, 2.2 cm under the top.
    result = await _probe(plan, line)._pick_tries("box", grasp, pre, {"top": 0.41, "highest": 0.39}, True)
    assert result["ok"] and not result["last_resort"] and result["grasp_z"] == pytest.approx(0.388)
    # Too shallow under a top at 0.40.
    result = await _probe(plan, line)._pick_tries("box", grasp, pre, {"top": 0.40, "highest": 0.38}, True)
    assert not result["ok"]
    # A round object closes no higher than its grasp point, except as the last resort.
    result = await _probe(plan, line)._pick_tries("apple", grasp, pre, {"top": 0.41, "highest": 0.374}, True)
    assert result["ok"] and result["last_resort"] and result["grasp_z"] == pytest.approx(0.388)
    assert len(result["tries"]) == 6


async def test_leftover_brain_objects_are_detached_and_removed():
    from intelligence_eval.reach import ReachProbe

    class Gateway:
        def __init__(self):
            self.attached = [{"id": "brainlib/3fc9fb64-11", "frame": "openarm_right_tcp"}]
            self.objects = [{"id": "brainlib/3fc9fb64-obstacle-12"}, {"id": "intelligence_eval/x-ball"}, {"id": "someone_else"}]
            self.calls = []

        async def get_planning_scene(self):
            return {"objects": list(self.objects), "attached_objects": list(self.attached)}

        async def apply_attached_collision_object(self, **args):
            self.calls.append(("detach", args["object_id"], args["link_name"]))
            self.attached = [a for a in self.attached if a["id"] != args["object_id"]]
            self.objects.append({"id": args["object_id"]})
            return {}

        async def apply_collision_objects(self, objects):
            for entry in objects:
                self.calls.append(("remove", entry["id"]))
                self.objects = [o for o in self.objects if o["id"] != entry["id"]]
            return {}

    probe = ReachProbe.__new__(ReachProbe)
    probe.gateway = Gateway()
    cleared = await probe.clear_leftovers()
    assert cleared == ["brainlib/3fc9fb64-11", "brainlib/3fc9fb64-obstacle-12", "intelligence_eval/x-ball"]
    assert probe.gateway.calls[0] == ("detach", "brainlib/3fc9fb64-11", "openarm_right_tcp")
    assert probe.gateway.objects == [{"id": "someone_else"}] and probe.gateway.attached == []
