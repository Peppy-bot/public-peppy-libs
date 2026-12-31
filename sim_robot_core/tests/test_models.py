"""One entry per model: the limbs, cameras and start posture a robot's
description gives it, what the entry checks, and how an engine's own entries
pair with the ones this package ships."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import pytest
from robot_description_py import HOME, NoDifferentialBase, RobotDescription, model

from sim_robot_core import models as models_module
from sim_robot_core.endpoints import parts_of
from sim_robot_core.errors import ModelEntryError
from sim_robot_core.models import Base, Models, hold_to_bundled, shipped_entry


def bundled(name: str):
    """The entry of a robot of the bundled model `name`."""
    return shipped_entry(name, model(name).description())


def _rewritten(text: str, edit: tuple[str, str] | None) -> str:
    """`text` with its one `old` written as `new`, for the edit (old, new)."""
    if edit is None:
        return text
    old, new = edit
    assert text.count(old) == 1, old
    return text.replace(old, new)


def so101_with(*, urdf: tuple[str, str] | None = None, srdf: tuple[str, str] | None = None) -> RobotDescription:
    """The SO-101's description, its URDF and its SRDF each rewritten by the
    edit (old, new) given for it."""
    so101 = model("so101")
    return RobotDescription.parse(_rewritten(so101.urdf, urdf), _rewritten(so101.srdf, srdf))


def _wheel(joint: str, y: float, axis: str = "0 1 0") -> str:
    """A wheel on the continuous joint `joint` on the SO-101's base link, `y`
    m along its y, turning about `axis`."""
    return (
        f'<link name="{joint}_link"/><joint name="{joint}" type="continuous">'
        f'<origin rpy="0 0 0" xyz="0 {y} 0"/><parent link="base_link"/>'
        f'<child link="{joint}_link"/><axis xyz="{axis}"/></joint>'
    )


@pytest.fixture(name="shipped")
def shipped_fixture(tmp_path, monkeypatch):
    """A directory that stands in for the entries this package ships."""
    directory = tmp_path / "shipped"
    directory.mkdir()
    monkeypatch.setattr(models_module, "_ENTRIES_DIR", directory)
    return directory


@pytest.fixture(name="engine")
def engine_fixture(tmp_path):
    """An engine's directory of entries."""
    directory = tmp_path / "engine"
    directory.mkdir()
    return directory


class TestShippedEntries:
    @pytest.mark.parametrize("name", ["openarm_v1", "openarm_v2"])
    def test_an_openarm_names_its_limbs_as_the_robot_answers_to_them(self, name):
        openarm = bundled(name)
        assert openarm.arm_names() == ["left_arm", "right_arm"]
        assert openarm.arm_joint_counts() == [7, 7]
        assert openarm.gripper_names() == ["left_gripper", "right_gripper"]

    def test_only_the_v2_carries_the_camera_rig(self):
        assert bundled("openarm_v1").cameras == ()
        assert parts_of(bundled("openarm_v2"), renders=True) == {
            "arms": ["left_arm", "right_arm"],
            "grippers": ["left_gripper", "right_gripper"],
            "bases": [],
            "rgb_cameras": ["wrist_left", "wrist_right"],
            "rgbd_cameras": ["chest"],
            "lidars": [],
        }

    def test_the_so101_is_one_arm_one_jaw_and_a_wrist_camera(self):
        so101 = bundled("so101")
        assert (so101.arm_names(), so101.arm_joint_counts()) == (["arm"], [5])
        assert so101.gripper_names() == ["gripper"]
        assert parts_of(so101, renders=True) == {
            "arms": ["arm"],
            "grippers": ["gripper"],
            "bases": [],
            "rgb_cameras": ["wrist"],
            "rgbd_cameras": [],
            "lidars": [],
        }

    def test_the_botshare_base_is_a_base_on_two_wheels_and_a_depth_camera(self):
        base = bundled("botshare_base")
        assert (base.arms, base.grippers) == ((), ())
        assert base.base == Base(name="base", wheels=("left_wheel_joint", "right_wheel_joint"))
        assert parts_of(base, renders=True) == {
            "arms": [],
            "grippers": [],
            "bases": ["base"],
            "rgb_cameras": [],
            "rgbd_cameras": ["base_camera"],
            "lidars": ["lidar"],
        }
        (camera,) = base.cameras
        assert (camera.frame, camera.width, camera.height, camera.fps) == (
            "base_camera_optical_frame",
            640,
            400,
            15,
        )
        assert (camera.depth.min_depth_m, camera.depth.max_range_m) == (0.17, 20.0)

    def test_the_mobile_openarm_combines_the_base_and_arm_sensors(self):
        robot = bundled("botshare_openarm_v2")
        base = bundled("botshare_base")
        openarm = bundled("openarm_v2")
        assert robot.lidars == base.lidars
        cameras = {camera.name: camera for camera in robot.cameras}
        assert cameras.pop("base_camera") == base.cameras[0]
        head = cameras.pop("head_camera")
        rig = {camera.name: camera for camera in openarm.cameras}
        chest = rig.pop("chest")
        assert cameras == rig
        assert (head.width, head.height, head.fps, head.fovy_deg, head.depth) == (
            chest.width, chest.height, chest.fps, chest.fovy_deg, chest.depth,
        )

    def test_a_model_with_no_shipped_entry_renders_no_camera(self):
        assert shipped_entry("aloha", model("openarm_v1").description()).cameras == ()

    def test_a_described_camera_with_no_shipped_entry_names_the_file_to_create(self):
        path = models_module._ENTRIES_DIR / "aloha.json5"
        with pytest.raises(
            ModelEntryError,
            match=re.escape(
                "the cameras of the description are ['wrist'], and no entry renders them: "
                f"create {path} with one render per camera"
            ),
        ):
            shipped_entry("aloha", model("so101").description())


class TestFromTheDescription:
    @pytest.mark.parametrize("name", ["openarm_v1", "openarm_v2", "so101"])
    def test_the_arms_and_grippers_are_the_descriptions(self, name):
        description = model(name).description()
        entry = bundled(name)
        assert [(arm.name, arm.joints) for arm in entry.arms] == [
            (arm.name, arm.joints) for arm in description.arms
        ]
        for gripper, arm in zip(entry.grippers, description.arms, strict=True):
            assert gripper.name == arm.gripper.name
            fingers = arm.gripper.fingers
            assert gripper.joints == tuple(finger.joint for finger in fingers)
            assert gripper.spans == tuple(finger.span for finger in fingers)
            assert gripper.mimics == tuple(finger.mimic for finger in fingers)

    @pytest.mark.parametrize(
        ("name", "driven", "followers"),
        [
            ("openarm_v1", ["openarm_left_finger_joint1"], ["openarm_left_finger_joint2"]),
            ("openarm_v2", ["openarm_left_finger_joint1"], ["openarm_left_finger_joint2"]),
            ("so101", ["gripper"], []),
        ],
    )
    def test_a_motor_drives_each_finger_of_its_own_and_every_other_finger_follows_one(
        self, name, driven, followers
    ):
        gripper = bundled(name).grippers[0]
        assert [joint for joint, _ in gripper.driven()] == driven
        assert list(gripper.driven_joints()) == driven
        assert [joint for joint, _ in gripper.followers()] == followers
        spans = dict(zip(gripper.joints, gripper.spans, strict=True))
        assert [span for _, span in gripper.driven()] == [spans[joint] for joint in driven]
        for _, mimic in gripper.followers():
            assert mimic.joint in driven

    @pytest.mark.parametrize("name", ["openarm_v1", "openarm_v2", "so101"])
    def test_a_robot_starts_at_its_home_state_with_its_grippers_closed(self, name):
        description = model(name).description()
        expected = {}
        for arm in description.arms:
            expected.update(zip(arm.joints, description.state(arm.name, HOME), strict=True))
            expected.update((finger.joint, finger.span.closed) for finger in arm.gripper.fingers)
        posture = bundled(name).start_posture
        assert posture == expected
        assert set(posture) == set(bundled(name).joints())

    @pytest.mark.parametrize("name", ["openarm_v1", "openarm_v2", "so101"])
    def test_an_arm_on_a_stand_has_no_base(self, name):
        entry = bundled(name)
        assert entry.base is None and not entry.rolls
        assert entry.wheel_joints() == [] and entry.base_names() == []

    def test_the_base_moves_its_wheels_left_then_right_and_starts_where_they_stand(self):
        base = bundled("botshare_base")
        assert base.rolls
        assert base.joints() == ["left_wheel_joint", "right_wheel_joint"]
        assert base.start_posture == {}

    def test_the_mobile_openarm_starts_with_its_arms_home_and_lift_and_wheels_in_place(self):
        robot = bundled("botshare_openarm_v2")
        arms = bundled("openarm_v2")
        base = bundled("botshare_base")
        assert robot.base == base.base
        assert robot.lift == model(robot.model).description().lift()
        assert robot.joints() == [*arms.joints(), *base.joints(), robot.lift.joint]
        assert robot.start_posture == arms.start_posture

    def test_an_invalid_lift_names_the_model_and_joint(self):
        robot = model("botshare_openarm_v2")
        urdf = ET.fromstring(robot.urdf)
        urdf.find("joint[@name='lift_joint']/limit").set("velocity", "0")
        description = RobotDescription.parse(ET.tostring(urdf, encoding="unicode"), robot.srdf)
        with pytest.raises(ModelEntryError, match="model botshare_openarm_v2: lift lift: its joint lift_joint"):
            shipped_entry(robot.id, description)

    def test_each_driven_part_is_moved_by_its_joints_in_the_order_its_setpoints_carry_them(self):
        so101, base = bundled("so101"), bundled("botshare_base")
        assert so101.driven_parts("arms") == {"arm": so101.arms[0].joints}
        assert so101.driven_parts("grippers") == {"gripper": so101.grippers[0].joints}
        assert so101.driven_parts("bases") == {}
        assert base.driven_parts("arms") == {}
        assert base.driven_parts("bases") == {"base": ("left_wheel_joint", "right_wheel_joint")}

    def test_a_description_with_no_arm_and_no_base_is_refused_naming_why_its_wheels_make_none(self):
        bare = RobotDescription.parse('<robot name="r"><link name="base_link"/></robot>', '<robot name="r"/>')
        with pytest.raises(
            ModelEntryError,
            match=re.escape(
                "model r: the description names no arm and gives no differential base (wheel_count): "
            ),
        ):
            shipped_entry("r", bare)

    def test_an_arm_whose_base_body_carries_a_joint_of_its_arm_has_no_base(self):
        description = so101_with(
            urdf=('<joint name="shoulder_pan" type="revolute">', '<joint name="shoulder_pan" type="continuous">')
        )
        with pytest.raises(NoDifferentialBase) as refusal:
            description.differential_base()
        assert (refusal.value.found, refusal.value.grouped) == ((), ("shoulder_pan",))
        entry = shipped_entry("so101", description)
        assert entry.base is None and not entry.rolls

    @pytest.mark.parametrize(
        ("wheels", "groups", "kind", "joints"),
        [
            (
                _wheel("left_wheel_joint", 0.1),
                "",
                NoDifferentialBase.WHEEL_COUNT,
                'on such links, the continuous joints in no group are ["left_wheel_joint"] and those in a group are []',
            ),
            (
                _wheel("left_wheel_joint", 0.1) + _wheel("right_wheel_joint", -0.1),
                '<group name="wheels"><joint name="left_wheel_joint"/><joint name="right_wheel_joint"/></group>',
                NoDifferentialBase.WHEEL_COUNT,
                (
                    "on such links, the continuous joints in no group are [] and those in a group are "
                    '["left_wheel_joint", "right_wheel_joint"]'
                ),
            ),
            (
                _wheel("left_wheel_joint", 0.1) + _wheel("right_wheel_joint", -0.1, axis="0 0 1"),
                "",
                NoDifferentialBase.WHEEL_AXIS,
                "wheel joint right_wheel_joint turns about",
            ),
        ],
        ids=["one_wheel", "grouped_wheels", "wheel_axis"],
    )
    def test_a_robot_with_arms_whose_wheels_make_no_base_is_refused_naming_the_kind_and_the_joints(
        self, wheels, groups, kind, joints
    ):
        description = so101_with(urdf=("</robot>", f"{wheels}</robot>"), srdf=("</robot>", f"{groups}</robot>"))
        stated = re.escape(f"model so101: the description's wheels make no differential base ({kind}): ")
        with pytest.raises(ModelEntryError, match=f"^{stated}.*{re.escape(joints)}") as refused:
            shipped_entry("so101", description)
        assert isinstance(refused.value.__cause__, NoDifferentialBase)
        assert refused.value.__cause__.kind == kind

    def test_an_arm_with_no_home_state_is_refused(self):
        description = so101_with(srdf=('<group_state name="home" group="arm">', '<group_state name="rest" group="arm">'))
        with pytest.raises(ModelEntryError, match="^model so101: the description gives the arm 'arm' no home state$"):
            shipped_entry("so101", description)


class TestAnEnginesModels:
    def test_an_engine_stands_the_models_it_has_an_entry_for(self, engine):
        (engine / "so101.json5").write_text("{ scene: 'so101/scene.xml' }")
        (engine / "openarm_v2.json5").write_text("{ scene: 'v2.xml', head_camera: true }")
        models = Models.read(engine)
        assert models.names() == ["openarm_v2", "so101"]
        assert models.of("so101").engine == {"scene": "so101/scene.xml"}
        description = model("so101").description()
        assert models.of("so101").entry(description) == shipped_entry("so101", description)

    def test_a_model_the_engine_has_no_entry_for_names_the_ones_it_stands(self, engine):
        (engine / "so101.json5").write_text("{}")
        with pytest.raises(ModelEntryError, match="unknown model 'openarm_v2': this engine stands so101"):
            Models.read(engine).of("openarm_v2")

    def test_a_model_this_package_ships_no_entry_for_has_no_renders(self, engine):
        (engine / "aloha.json5").write_text("{}")
        assert Models.read(engine).of("aloha").renders is None

    def test_an_engine_with_no_entry_is_refused_saying_what_to_write(self, engine):
        with pytest.raises(ModelEntryError, match="holds no model entry: write one <model>.json5 per model"):
            Models.read(engine)

    def test_an_engine_entry_is_an_object(self, engine):
        (engine / "so101.json5").write_text("[]")
        with pytest.raises(ModelEntryError, match="must be an object"):
            Models.read(engine)

    def test_an_engine_entry_that_does_not_read_names_its_file(self, engine):
        (engine / "so101.json5").write_text("{ scene: ")
        with pytest.raises(ModelEntryError, match=r"engine/so101\.json5: does not read as JSON5"):
            Models.read(engine)


class TestTheShippedEntryReadsAtTheEnginesStart:
    """A shipped entry is read once, as the engine reads its models, so a
    typo in it stops the engine before any robot attaches."""

    def test_the_renders_are_read_once_into_typed_values(self, shipped, engine):
        (shipped / "so101.json5").write_text(
            "{ cameras: { wrist: { fovy_deg: 60, color: { width: 8, height: 4 }, fps: 15 } } }"
        )
        (engine / "so101.json5").write_text("{}")
        known = Models.read(engine).of("so101")
        (shipped / "so101.json5").unlink()
        (camera,) = known.entry(model("so101").description()).cameras
        assert (camera.name, camera.fovy_deg, camera.width, camera.height, camera.fps, camera.depth) == (
            "wrist",
            60.0,
            8,
            4,
            15,
            None,
        )

    def test_a_bad_render_is_refused_as_the_engine_reads_its_models(self, shipped, engine):
        (shipped / "so101.json5").write_text(
            "{ cameras: { wrist: { fovy_deg: 60, color: { width: 8, height: 4 }, fps: 0 } } }"
        )
        (engine / "so101.json5").write_text("{}")
        with pytest.raises(ModelEntryError, match=r"so101\.json5: camera 'wrist': fps must be a positive integer"):
            Models.read(engine)

    def test_an_unknown_key_is_refused(self, shipped, engine):
        (shipped / "so101.json5").write_text("{ cameras: {}, arm_gains: {} }")
        (engine / "so101.json5").write_text("{}")
        with pytest.raises(ModelEntryError, match=r"unknown key\(s\) \['arm_gains'\]"):
            Models.read(engine)

    def test_an_entry_with_no_camera_and_no_lidar_is_refused(self, shipped, engine):
        (shipped / "so101.json5").write_text("{}")
        (engine / "so101.json5").write_text("{}")
        with pytest.raises(
            ModelEntryError, match=r"so101\.json5: model entry renders no camera and sweeps no lidar"
        ):
            Models.read(engine)

    def test_an_entry_of_lidars_alone_renders_no_camera(self, shipped, engine):
        (shipped / "so101.json5").write_text("{ lidars: {} }")
        (engine / "so101.json5").write_text("{}")
        with pytest.raises(ModelEntryError, match=r"the cameras of the description are \['wrist'\], and the entry renders \[\]"):
            Models.read(engine).of("so101").entry(model("so101").description())

    def test_an_entry_that_does_not_read_names_its_file(self, shipped, engine):
        (shipped / "so101.json5").write_text("{ cameras: ")
        (engine / "so101.json5").write_text("{}")
        with pytest.raises(ModelEntryError, match=r"shipped/so101\.json5: does not read as JSON5"):
            Models.read(engine)


class TestHeldToTheBundledDescription:
    @pytest.mark.parametrize("name", ["openarm_v1", "openarm_v2", "so101", "botshare_base"])
    def test_the_bundled_description_of_its_model_is_held(self, name):
        hold_to_bundled(name, model(name).description())

    def test_another_description_of_the_model_is_refused_naming_both_digests(self):
        bundled = model("so101").description()
        changed = RobotDescription.parse(bundled.urdf, bundled.srdf.replace("<robot", "<robot ", 1))
        with pytest.raises(ModelEntryError) as refusal:
            hold_to_bundled("so101", changed)
        message = str(refusal.value)
        assert message.startswith("model so101: the robot attaches with another description")
        assert re.search(r"its URDF has SHA-256 ([0-9a-f]{64}) and its SRDF ([0-9a-f]{64}), "
                         r"this simulation's URDF \1 and SRDF (?!\2)[0-9a-f]{64}", message), message
        assert message.endswith("from one public-peppy-libs commit")

    def test_the_description_of_another_model_is_refused(self):
        with pytest.raises(ModelEntryError, match="model openarm_v2: the robot attaches with another description"):
            hold_to_bundled("openarm_v2", model("so101").description())

    def test_a_model_robot_description_bundles_none_of_is_refused(self):
        with pytest.raises(ValueError, match="no_such_robot"):
            hold_to_bundled("no_such_robot", model("so101").description())
