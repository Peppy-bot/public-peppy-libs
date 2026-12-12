from fakes import FakeRobot, FakeSim

from intelligence_eval import runner
from intelligence_eval.cleanup import READY_OPENING, clear_leftovers
from intelligence_eval.runner import EpisodeConfig, run_episode


class LeftoverRobot:
    """The planner scene, the robot brain backend and the grippers as a
    backend workflow that ended mid-hold leaves them."""

    def __init__(self, current_action="", holding_after_forget=(False, False)):
        self.attached = [{"id": "brain/soup_can_3-55d22a", "frame": "openarm_left_tcp"}]
        self.objects = [{"id": "brain/blue_ball_2-55d22a"}, {"id": "brainlib/3fc9fb64-obstacle-12"}, {"id": "intelligence_eval/x-ball"}, {"id": "someone_else"}]
        self.brain = {"current_action": current_action, "gripper_names": ["left_gripper", "right_gripper"], "holding": [True, False], "held_item_ids": ["soup_can_3-55d22a", ""], "gripper_openings": [0.0, 0.61]}
        self.holding_after_forget = list(holding_after_forget)
        self.calls = []

    async def run_tool(self, name, args, deadline_s=None):
        self.calls.append((name, {key: value for key, value in args.items() if key != "robot"}))
        assert args["robot"] == "alpha"
        if name == "planner.get_planning_scene":
            return {"objects": list(self.objects), "attached_objects": list(self.attached)}
        if name == "planner.apply_attached_collision_object":
            self.attached = [entry for entry in self.attached if entry["id"] != args["object_id"]]
            self.objects.append({"id": args["object_id"]})
            return {}
        if name == "planner.apply_collision_objects":
            gone = {entry["id"] for entry in args["objects"]}
            self.objects = [entry for entry in self.objects if entry["id"] not in gone]
            return {}
        if name == "brain.get_state":
            return dict(self.brain)
        if name == "brain.abort":
            self.brain["current_action"] = ""
            return {}
        if name == "brain.forget":
            self.brain.update(holding=list(self.holding_after_forget), held_item_ids=["", ""])
            return {}
        if name == "robot.move_gripper":
            index = self.brain["gripper_names"].index(args["gripper_name"])
            self.brain["gripper_openings"][index] = args["opening"]
            return {}
        raise AssertionError(name)


async def test_backend_and_brain_leftovers_are_cleared():
    robot = LeftoverRobot()
    record = await clear_leftovers(robot)
    assert record["detached"] == ["brain/soup_can_3-55d22a"]
    assert record["removed"] == ["brain/blue_ball_2-55d22a", "brainlib/3fc9fb64-obstacle-12", "intelligence_eval/x-ball", "brain/soup_can_3-55d22a"]
    assert robot.objects == [{"id": "someone_else"}] and robot.attached == []
    assert record["brain_forgot"] and not record["brain_aborted"]
    # The left jaws were closed on nothing once the backend forgot its item: opened to the ready opening.
    assert record["grippers_opened"] == ["left_gripper"]
    assert ("robot.move_gripper", {"gripper_name": "left_gripper", "opening": READY_OPENING, "max_effort": 0.0, "settle_timeout_s": 2.0}) in robot.calls
    assert record["cleared"] and not record["errors"]


async def test_a_running_goal_is_aborted_and_a_held_gripper_stays_closed():
    robot = LeftoverRobot(current_action="grab_item", holding_after_forget=(True, False))
    record = await clear_leftovers(robot)
    assert record["brain_aborted"] and [name for name, _ in robot.calls].index("brain.abort") < [name for name, _ in robot.calls].index("brain.forget")
    assert record["grippers_opened"] == []


async def test_a_clean_start_changes_nothing():
    robot = LeftoverRobot()
    robot.attached, robot.objects = [], [{"id": "someone_else"}]
    robot.brain.update(holding=[False, False], held_item_ids=["", ""], gripper_openings=[0.61, 0.61])
    record = await clear_leftovers(robot)
    assert not record["cleared"] and record["brain_forgot"]
    assert [name for name, _ in robot.calls if name.startswith(("planner.apply", "robot.move"))] == []


async def test_an_unreachable_robot_endpoint_is_recorded_not_fatal():
    record = await clear_leftovers(FakeRobot())
    assert record["errors"] and not record["cleared"]


async def test_every_episode_records_its_cleanup(tmp_path, monkeypatch):
    robot = LeftoverRobot()
    seen = []

    async def prepare(sim, family, seed, reach=None, attempt=None):
        seen.append(list(robot.objects))
        return None, []

    monkeypatch.setattr(runner, "prepare", prepare)
    config = EpisodeConfig(out=tmp_path, options={}, label="t", grace_s=0.0, reach_probe=False)
    record = await run_episode(FakeSim(), robot, None, "T1", 0, config)
    assert record["leftovers"]["detached"] == ["brain/soup_can_3-55d22a"]
    # Setup starts after the cleanup.
    assert seen == [[{"id": "someone_else"}]]
