"""The reach probe's planner boxes (objects' ground-truth centres and sizes)
never stay in the scene the system under test reads: a refused removal is
recorded, and a box that stays ends the episode before the task starts."""

from fakes import FakeBrain, FakeRobot, FakeSim

from brainlib.errors import FAILED, RobotError
from intelligence_eval import runner
from intelligence_eval.brain_client import BrainClient
from intelligence_eval.reach import SCENE_PREFIX, ReachProbe
from intelligence_eval.runner import EpisodeConfig, run_episode


class PlannerGateway:
    """The planner scene of the robot; the first `fail_removals` removals
    fail as an endpoint that does not answer them."""

    def __init__(self, objects=(), fail_removals=0):
        self.objects = list(objects)
        self.fail_removals = fail_removals

    async def info(self):
        return {"arms": [{"name": "left_arm", "gripper_links": ["left_finger"]}, {"name": "right_arm", "gripper_links": ["right_finger"]}]}

    async def get_planning_scene(self):
        return {"objects": [{"id": object_id} for object_id in self.objects], "attached_objects": []}

    async def apply_collision_objects(self, objects):
        for entry in objects:
            if entry["operation"] == "add":
                self.objects.append(entry["id"])
            elif self.fail_removals > 0:
                self.fail_removals -= 1
                raise RobotError("planner.apply_collision_objects", FAILED, "endpoint_error", "the planner did not answer")
            else:
                self.objects.remove(entry["id"])
        return {}

    async def set_allowed_collision(self, name, other_names, allowed):
        return {}


def probe_with(gateway):
    """A real ReachProbe on the fake planner, whose plans all reach."""

    class Probe(ReachProbe):
        def __init__(self, robot, robot_name="alpha"):
            super().__init__(robot, robot_name)
            self.gateway = gateway

        async def plan(self, arm, position, heading=None, planning_time_s=3.0):
            return {"reachable": True}

        async def _pick_tries(self, name, grasp, pre, heights, boxed, numbers=None, base_yaw=0.0):
            return {"object": name, "scene_box": boxed, "ok": True, "arm": "left_arm"}

    return Probe


class PosedSim(FakeSim):
    async def robot_pose(self, robot="alpha"):
        return [0.89775, 0.0, 0.47], [0.0, 0.0, 0.0, 1.0]


def probe_ids(objects):
    return [object_id for object_id in objects if object_id.startswith(SCENE_PREFIX)]


async def test_clear_scene_removes_probe_boxes_only_and_reports_one_that_stays():
    box = f"{SCENE_PREFIX}0a1b2c3d-apple"
    gateway = PlannerGateway(objects=[box, "brainlib/obstacle-1", "someone_else"], fail_removals=5)
    probe = probe_with(gateway)(FakeRobot())
    scene = await probe.clear_scene()
    assert not scene["clean"] and scene["remaining"] == [box] and scene["removed"] == []
    assert scene["failed_removals"] == [{"id": box, "failure_kind": "endpoint_error", "message": "the planner did not answer"}]

    gateway.fail_removals = 0
    scene = await probe.clear_scene()
    assert scene["clean"] and scene["removed"] == [box]
    assert gateway.objects == ["brainlib/obstacle-1", "someone_else"]


async def test_a_probe_box_that_stays_ends_the_episode_before_the_task(tmp_path, monkeypatch):
    gateway = PlannerGateway(fail_removals=1000)
    monkeypatch.setattr(runner, "ReachProbe", probe_with(gateway))
    brain = FakeBrain()
    config = EpisodeConfig(out=tmp_path, options={}, label="test", grace_s=0.0)
    async with BrainClient("http://brain", transport=brain.transport()) as client:
        record = await run_episode(PosedSim(), FakeRobot(), client, "T1", 0, config)
    assert record["status"] == "infrastructure_failure"
    assert record["infrastructure_failure"]["stage"] == "reach_probe_scene"
    assert brain.started == []
    (pick,) = record["reach_probe"]["picks"]
    left = pick["scene_box_removal_failed"]["id"]
    assert left.startswith(SCENE_PREFIX) and probe_ids(gateway.objects) == [left]
    assert record["reach_probe_scene"]["remaining"] == [left]
    assert [failure["id"] for failure in record["reach_probe"]["failed_removals"]] == [left, left]


async def test_a_probe_box_removed_before_the_task_lets_the_episode_run(tmp_path, monkeypatch):
    gateway = PlannerGateway(fail_removals=1)
    monkeypatch.setattr(runner, "ReachProbe", probe_with(gateway))
    seen_at_start = []
    brain = FakeBrain(on_start=lambda _body: seen_at_start.append(list(gateway.objects)))
    config = EpisodeConfig(out=tmp_path, options={}, label="test", grace_s=0.0)
    async with BrainClient("http://brain", transport=brain.transport()) as client:
        record = await run_episode(PosedSim(), FakeRobot(), client, "T1", 0, config)
    assert record["status"] == "completed", record["infrastructure_failure"]
    assert seen_at_start == [[]]
    (failure,) = record["reach_probe"]["failed_removals"]
    assert record["reach_probe_scene"]["removed"] == [failure["id"]] and record["reach_probe_scene"]["clean"]
