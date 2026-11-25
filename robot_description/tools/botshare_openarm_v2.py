# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pyyaml>=6",
#     "xacro @ git+https://github.com/ros/xacro.git@390772abfe1e068f54aed674ce43873229a7db4e",
# ]
# ///
"""Writes the model botshare_openarm_v2 of robot_description, its URDF and its SRDF,
under robot_description/models/botshare_openarm_v2/, from botshare.ai's OpenArm-ready
platform with two OpenArm 2.0 arms: combined_robot.xacro of
openAMRobot/openamr-upperbody-sw (MIT) at UPPERBODY_COMMIT, which takes the base of
openAMRobot/openamr-platform-sw (MIT) at botshare_base.py's COMMIT and the arms of
enactic/openarm_description (Apache-2.0) at OPENARM_COMMIT, expanded by xacro 2.1.1 at
its defaults: arm_package openarm, base plate bp000 and head pitch hp30.

The URDF is upstream's expansion with botshare_base.py's changes to the base and the
changes URDF_HEADER lists, and the licences of botshare's two repositories after that
header. The SRDF holds the lift group of botshare's openamrobot.srdf with its states, the
arm and gripper groups, the end effectors and the states of openarm_v2.srdf, and the
disabled pairs SRDF_HEADER names, after the notice of Enactic's licence that
openarm_v2.srdf carries. self_collision_model's test of the bundled models holds each
pair the SRDF disables as never touching apart.

Run it from any directory:

    uv run robot_description/tools/botshare_openarm_v2.py          # writes the model
    uv run robot_description/tools/botshare_openarm_v2.py --check  # fails unless the model is what it writes
"""

import argparse
import copy
import itertools
import math
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import xacro.substitution_args

import botshare_base

UPPERBODY_COMMIT = "d351fe1e3e95c695bf817eaeebef8d83a8711318"
UPPERBODY = f"https://raw.githubusercontent.com/openAMRobot/openamr-upperbody-sw/{UPPERBODY_COMMIT}"
UPPERBODY_DESCRIPTION = "openamrobot_upperbody_description"
# The files of the upper body's package the expansion reads, by their paths in it.
UPPERBODY_FILES = [
    "config/datums.yaml",
    "config/openarm_preset_left.yaml",
    "config/openarm_preset_right.yaml",
    "config/roadmap_mass_export.yaml",
    "config/upperbody_configuration.yaml",
    "urdf/combined_robot.xacro",
    "urdf/openamrobot_upperbody.xacro",
    "urdf/roadmap_inertial.xacro",
    "urdf/ros2_control.xacro",
    "urdf/upper_body_equipment.xacro",
    "urdf/upper_sensors.xacro",
]
TOP = "urdf/combined_robot.xacro"
# botshare's MoveIt description of the platform, which holds the lift group and its states.
UPPERBODY_SRDF = "ros2/src/openamrobot_upperbody_moveit/config/openamrobot.srdf"

OPENARM_COMMIT = "14ff67b638ff1c738a1b9a6be8aaa5ce5ed2c831"
OPENARM = f"https://raw.githubusercontent.com/enactic/openarm_description/{OPENARM_COMMIT}"
OPENARM_DESCRIPTION = "openarm_description"
# The files of Enactic's package the expansion reads, by their paths in it.
OPENARM_FILES = [
    *(
        f"assets/end_effector/pinch_gripper/config/{path}"
        for path in [
            "inertials/nominal.yaml",
            "joint/joint_axes.yaml",
            "joint/joint_limits.yaml",
            "joint/joint_mimics.yaml",
            "joint/joint_origins.yaml",
            "link/collisions.yaml",
            "link/visuals.yaml",
            "struct/reference_points.yaml",
            "struct/topology.yaml",
        ]
    ),
    *(
        f"assets/robot/openarm_v2.0/config/arm/{path}"
        for path in [
            "control/control_gains.yaml",
            "inertials/nominal.yaml",
            "joint/joint_axes.yaml",
            "joint/joint_limits.yaml",
            "joint/joint_origins.yaml",
            "link/collisions.yaml",
            "link/visuals.yaml",
            "struct/reference_points.yaml",
            "struct/topology.yaml",
        ]
    ),
    "assets/robot/openarm_v2.0/urdf/ros2_control/openarm.bimanual.ros2_control.xacro",
    *(
        f"assets/robot/openarm_v2.0/urdf/utils/openarm_v20_{part}.xacro"
        for part in ["arm", "ee", "robot", "sensor", "utils"]
    ),
    "assets/sensor/zed/urdf_wrapper/openarm_zed_wrapper.xacro",
]

MODEL = "botshare_openarm_v2"
MODELS = Path(__file__).resolve().parent.parent / "models"
MODEL_DIR = MODELS / MODEL
OPENARM_MODEL = "openarm_v2"

LIFT_JOINT = "lift_joint"
LIFT_GROUP = "lift"
SIDES = ["left", "right"]
# botshare's wrist cameras, which stand at placeholder poses (its config/datums.yaml,
# left_wrist_camera_pose and right_wrist_camera_pose, source placeholder).
BOTSHARE_WRIST_CAMERAS = [f"{side}_wrist_camera" for side in SIDES]
# What the model takes from openarm_v2: each arm's grasp point and the optical frame of
# each wrist camera, the frames peppy adds to Enactic's arms.
OPENARM_FRAMES = [*(f"openarm_{side}_tcp" for side in SIDES), *(f"wrist_{side}_optical_frame" for side in SIDES)]
OPENARM_FINGER_JOINTS = [f"openarm_{side}_finger_joint{n}" for side in SIDES for n in (1, 2)]
# The ZED Mini: botshare's head camera on the lift's carriage, openarm_v2's chest camera.
HEAD_CAMERA = ("head_camera", "head_camera_optical_frame")
OPENARM_CHEST_FRAME = "chest_optical_frame"

URDF_HEADER = f"""<!--
  botshare.ai's OpenArm-ready platform: the OpenAMRobot 2.0 base of {botshare_base.MODEL},
  a DOLD Hexalift V4 lift on it, and two OpenArm 2.0 arms with their grippers on the
  lift's carriage, with a ZED Mini on the carriage and a camera on each wrist.
  robot_description/tools/botshare_openarm_v2.py writes this file from combined_robot.xacro
  of openAMRobot/openamr-upperbody-sw at commit {UPPERBODY_COMMIT},
  with the base of openamr-platform-sw at commit {botshare_base.COMMIT}
  and the arms of enactic/openarm_description at commit {OPENARM_COMMIT},
  expanded by xacro at its defaults. Those commits' files and {OPENARM_MODEL}.urdf give the
  source of every value.

  What it changes in upstream's expansion, beyond what {botshare_base.MODEL}'s tool
  changes in the base:
  - the robot's name, {MODEL};
  - upstream's <ros2_control> elements are left out;
  - botshare's wrist cameras, {" and ".join(BOTSHARE_WRIST_CAMERAS)}, are left out: their
    poses are placeholders in botshare's config/datums.yaml. The wrist cameras are those
    of {OPENARM_MODEL}, {OPENARM_FRAMES[2]} and {OPENARM_FRAMES[3]}, where Enactic's
    openarm_mujoco puts them;
  - each arm's grasp point, {OPENARM_FRAMES[0]} and {OPENARM_FRAMES[1]}, is taken from
    {OPENARM_MODEL}.urdf;
  - the limits of the finger joints are {OPENARM_MODEL}'s, the travel of the real
    gripper: each finger opens 90 degrees;
  - the head camera, the ZED Mini, measures depth as {OPENARM_MODEL}'s chest camera, the
    same ZED Mini, does: the clip of its depth sensor on {HEAD_CAMERA[1]} is that of
    {OPENARM_CHEST_FRAME}.
-->"""

SRDF_HEADER = f"""<!--
  robot_description/tools/botshare_openarm_v2.py writes this file. The lift is the group
  {LIFT_GROUP} of botshare's openamrobot.srdf with its states, the stops of its calibration.
  The arms, the grippers, their end effectors and their states are those of
  {OPENARM_MODEL}.srdf. The disabled pairs: those of {OPENARM_MODEL}.srdf between links of
  the arms and the grippers, with their reasons; Adjacent for two links that one joint
  joins, or that links with no collision geometry alone join between them; and between
  two links that no arm or gripper joint moves, Never for two whose bounds in the robot
  frame stand apart wherever the lift stands, and Always for two whose bounds meet
  wherever it stands. Each other pair is checked.
-->"""

# Two bounds closer than this meet: two faces that touch.
BOUNDS_CONTACT_M = 1e-9


def packages(scratch: Path) -> dict[str, Path]:
    """Fetches the three packages the expansion reads under `scratch`, by their names."""
    dirs = {
        "openamrobot_description": scratch / "openamrobot_description",
        UPPERBODY_DESCRIPTION: scratch / UPPERBODY_DESCRIPTION,
        OPENARM_DESCRIPTION: scratch / OPENARM_DESCRIPTION,
    }
    botshare_base.fetch(botshare_base.SOURCE, botshare_base.PACKAGE_FILES, dirs["openamrobot_description"])
    botshare_base.fetch(f"{UPPERBODY}/ros2/src/{UPPERBODY_DESCRIPTION}", UPPERBODY_FILES, dirs[UPPERBODY_DESCRIPTION])
    botshare_base.fetch(OPENARM, OPENARM_FILES, dirs[OPENARM_DESCRIPTION])
    return dirs


def expanded(dirs: dict[str, Path]) -> ET.Element:
    """Upstream's URDF: TOP expanded by xacro at its defaults, without comments, each
    `$(find <package>)` the directory `dirs` gives the package. xacro finds a package
    through its function `_eval_find`, which the tool points at `dirs`: ROS's package index,
    which it reads by default, is not on this machine."""
    xacro.substitution_args._eval_find = lambda package: str(dirs[package])
    document = xacro.process_file(str(dirs[UPPERBODY_DESCRIPTION] / TOP), mappings={})
    return ET.fromstring(document.toxml())


def joint_to(root: ET.Element, link: str) -> ET.Element:
    """The one joint whose child is `link`; stops the tool unless upstream has it."""
    found = [joint for joint in root.findall("joint") if joint.find("child").get("link") == link]
    if len(found) != 1:
        sys.exit(f"{len(found)} joints of upstream's URDF carry the link {link}, where the tool expects one")
    return found[0]


def remove_frame(root: ET.Element, link: str) -> None:
    """Removes `link` and the joint that carries it."""
    root.remove(joint_to(root, link))
    botshare_base.remove(root, "link", link)


def adapted(root: ET.Element, base: Path, openarm: ET.Element) -> ET.Element:
    """Upstream's URDF with botshare_base.py's changes to the base and the changes
    URDF_HEADER lists, the frames and limits it names read from `openarm`, openarm_v2's
    URDF."""
    botshare_base.adapted(root, *botshare_base.sensor_ranges(base))
    root.set("name", MODEL)
    for control in root.findall("ros2_control"):
        root.remove(control)
    for camera in BOTSHARE_WRIST_CAMERAS:
        remove_frame(root, f"{camera}_optical_frame")
        remove_frame(root, f"{camera}_link")
    for frame in OPENARM_FRAMES:
        joint = joint_to(openarm, frame)
        botshare_base.one(root, "link", joint.find("parent").get("link"))
        root.append(copy.deepcopy(botshare_base.one(openarm, "link", frame)))
        root.append(copy.deepcopy(joint))
    for name in OPENARM_FINGER_JOINTS:
        joint, theirs = botshare_base.one(root, "joint", name), botshare_base.one(openarm, "joint", name)
        if botshare_base.placement(joint) != botshare_base.placement(theirs):
            sys.exit(f"upstream's {name} stands apart from {OPENARM_MODEL}'s")
        joint.remove(joint.find("limit"))
        joint.append(copy.deepcopy(theirs.find("limit")))
    botshare_base.one(root, "link", HEAD_CAMERA[1])
    chest = next(g for g in openarm.findall("gazebo") if g.get("reference") == OPENARM_CHEST_FRAME)
    gazebo = ET.SubElement(root, "gazebo", reference=HEAD_CAMERA[1])
    sensor = ET.SubElement(gazebo, "sensor", name=HEAD_CAMERA[0], type="depth")
    sensor.append(copy.deepcopy(chest.find("sensor/camera")))
    return root


def rotation(rpy: list[float]) -> list[list[float]]:
    """The rotation of a URDF origin's roll, pitch and yaw, as URDF composes them."""
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a), math.sin(a)) for a in rpy)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def origin_of(element: ET.Element) -> tuple[list[list[float]], list[float]]:
    """The pose of `element`'s origin, a rotation and a translation; identity without one."""
    origin = element.find("origin")
    rpy = origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
    xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
    return rotation([float(v) for v in rpy.split()]), [float(v) for v in xyz.split()]


def placed(pose: tuple, point: list[float]) -> list[float]:
    rotation_, translation = pose
    return [sum(rotation_[i][k] * point[k] for k in range(3)) + translation[i] for i in range(3)]


def compose(a: tuple, b: tuple) -> tuple:
    """The pose `b` placed in the frame of the pose `a`."""
    (ra, _), (rb, tb) = a, b
    return [[sum(ra[i][k] * rb[k][j] for k in range(3)) for j in range(3)] for i in range(3)], placed(a, tb)


def link_poses(root: ET.Element, lift: float) -> dict[str, tuple]:
    """Each link's pose in the robot frame with the lift at `lift` and every other joint at zero."""
    children: dict[str, list[ET.Element]] = {}
    for joint in root.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    carried = {joint.find("child").get("link") for joint in root.findall("joint")}
    (top,) = [link.get("name") for link in root.findall("link") if link.get("name") not in carried]
    identity = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0])
    poses, through = {top: identity}, [top]
    while through:
        parent = through.pop()
        for joint in children.get(parent, []):
            pose = compose(poses[parent], origin_of(joint))
            if joint.get("name") == LIFT_JOINT:
                axis = [float(v) for v in joint.find("axis").get("xyz").split()]
                pose = compose(pose, (identity[0], [lift * a for a in axis]))
            poses[joint.find("child").get("link")] = pose
            through.append(joint.find("child").get("link"))
    return poses


def mesh_box(filename: str, scale: list[float]) -> tuple[list[float], list[float]]:
    """The box along a mesh's own axes that holds its scaled vertices, read from the copy of
    the binary STL that openarm_v2 bundles under the file's name."""
    data = (MODELS / OPENARM_MODEL / "meshes" / filename.rsplit("/", 1)[-1]).read_bytes()
    (count,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * count:
        sys.exit(f"{filename} is no binary STL of {count} triangles")
    vertices = [
        [c * s for c, s in zip(struct.unpack_from("<3f", data, 96 + 50 * triangle + 12 * corner), scale)]
        for triangle in range(count)
        for corner in range(3)
    ]
    return [min(v[i] for v in vertices) for i in range(3)], [max(v[i] for v in vertices) for i in range(3)]


def local_box(collision: ET.Element) -> tuple[list[float], list[float]]:
    """The box along a collision element's own axes that holds its geometry."""
    shape = collision.find("geometry")[0]
    match shape.tag:
        case "box":
            half = [float(v) / 2 for v in shape.get("size").split()]
        case "cylinder":
            radius, length = float(shape.get("radius")), float(shape.get("length"))
            half = [radius, radius, length / 2]
        case "sphere":
            half = [float(shape.get("radius"))] * 3
        case "mesh":
            return mesh_box(shape.get("filename"), [float(v) for v in shape.get("scale", "1 1 1").split()])
        case other:
            sys.exit(f"a collision element of the shape {other}, which the tool does not bound")
    return [-h for h in half], half


def bounds(link: ET.Element, pose: tuple) -> tuple[list[float], list[float]]:
    """The box along the robot frame's axes that holds `link`'s collision geometry at `pose`."""
    corners = [
        placed(compose(pose, origin_of(collision)), list(corner))
        for collision in link.findall("collision")
        for corner in itertools.product(*zip(*local_box(collision)))
    ]
    return [min(c[i] for c in corners) for i in range(3)], [max(c[i] for c in corners) for i in range(3)]


def bounds_meet(a: tuple, b: tuple) -> bool:
    return all(a[0][i] - BOUNDS_CONTACT_M <= b[1][i] and b[0][i] - BOUNDS_CONTACT_M <= a[1][i] for i in range(3))


def swept(boxes: list[tuple]) -> tuple[list[float], list[float]]:
    """The box that holds `boxes`: a link's bounds over the lift's stroke, from its two ends,
    since the lift moves what it carries along one axis."""
    return [min(b[0][i] for b in boxes) for i in range(3)], [max(b[1][i] for b in boxes) for i in range(3)]


def below(root: ET.Element, ancestors: set[str], through_motion: bool) -> set[str]:
    """The links below a link of `ancestors`; with `through_motion`, those alone that a
    joint that moves carries below it."""
    by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    found = set()
    for link in by_child:
        walk, moved = link, False
        while walk in by_child and walk not in ancestors:
            moved = moved or by_child[walk].get("type") != "fixed"
            walk = by_child[walk].find("parent").get("link")
        if walk in ancestors and walk != link and (moved or not through_motion):
            found.add(link)
    return found


def disabled_pairs(root: ET.Element, openarm_srdf: ET.Element) -> list[tuple[str, str, str]]:
    """Each pair SRDF_HEADER names, (link1, link2, reason), link1 before link2."""
    links = {link.get("name"): link for link in root.findall("link") if link.findall("collision")}
    arm_bases = {chain.get("base_link") for chain in openarm_srdf.iter("chain")}
    moved = below(root, arm_bases, through_motion=True)
    lift = botshare_base.one(root, "joint", LIFT_JOINT)
    carried = below(root, {lift.find("parent").get("link")}, through_motion=True)
    adjacent = botshare_base.adjacent_pairs(root)
    theirs = {
        frozenset((pair.get("link1"), pair.get("link2"))): pair.get("reason")
        for pair in openarm_srdf.findall("disable_collisions")
    }
    stroke = [link_poses(root, float(lift.find("limit").get(end))) for end in ("lower", "upper")]
    ends = {name: [bounds(link, poses[name]) for poses in stroke] for name, link in links.items() if name not in moved}
    pairs = []
    for first, second in itertools.combinations(sorted(links), 2):
        pair = frozenset((first, second))
        if pair in adjacent:
            pairs.append((first, second, "Adjacent"))
        elif pair & moved:
            if pair in theirs:
                pairs.append((first, second, theirs[pair]))
        else:
            meets = [bounds_meet(a, b) for a, b in zip(ends[first], ends[second])]
            sliding = (first in carried) != (second in carried)
            apart = not bounds_meet(swept(ends[first]), swept(ends[second])) if sliding else not meets[0]
            if all(meets):
                pairs.append((first, second, "Always"))
            elif apart:
                pairs.append((first, second, "Never"))
    return pairs


def srdf_body(upperbody_srdf: ET.Element, openarm_srdf: ET.Element, pairs: list) -> list[str]:
    """The SRDF's elements as lines: the lift group and its states, openarm_v2's groups,
    states and end effectors, and the disabled pairs."""
    lift = [botshare_base.one(upperbody_srdf, "group", LIFT_GROUP)]
    lift += [state for state in upperbody_srdf.findall("group_state") if state.get("group") == LIFT_GROUP]
    arms = [*openarm_srdf.findall("group"), *openarm_srdf.findall("group_state"), *openarm_srdf.findall("end_effector")]
    elements = []
    for element in [*lift, *arms]:
        ET.indent(element, space="    ", level=1)
        elements.append("    " + ET.tostring(element, encoding="unicode").strip().replace(" />", "/>"))
    return elements + botshare_base.pair_lines(pairs)


def enactic_notice() -> str:
    """The notice of Enactic's licence that openarm_v2.srdf carries, its first comment, which
    covers the groups, states and end effectors the SRDF takes from it."""
    text = (MODELS / OPENARM_MODEL / f"{OPENARM_MODEL}.srdf").read_text()
    start = text.index("<!--")
    notice = text[start : text.index("-->", start) + len("-->")]
    if "Apache License" not in notice:
        sys.exit(f"the first comment of {OPENARM_MODEL}.srdf is no notice of Enactic's licence")
    return notice


def model_files() -> dict[str, str]:
    openarm = ET.parse(MODELS / OPENARM_MODEL / f"{OPENARM_MODEL}.urdf").getroot()
    openarm_srdf = ET.parse(MODELS / OPENARM_MODEL / f"{OPENARM_MODEL}.srdf").getroot()
    with tempfile.TemporaryDirectory() as scratch:
        dirs = packages(Path(scratch))
        root = adapted(expanded(dirs), dirs["openamrobot_description"], openarm)
        botshare_base.fetch(UPPERBODY, [UPPERBODY_SRDF], Path(scratch))
        upperbody_srdf = ET.parse(Path(scratch) / UPPERBODY_SRDF).getroot()
    licences = [
        botshare_base.license_comment("openamr-upperbody-sw", botshare_base.license_of(UPPERBODY)),
        botshare_base.license_comment("openamr-platform-sw", botshare_base.license_of(botshare_base.REPOSITORY)),
    ]
    body = srdf_body(upperbody_srdf, openarm_srdf, disabled_pairs(root, openarm_srdf))
    return {
        f"{MODEL}.urdf": botshare_base.urdf_text(URDF_HEADER, licences, root),
        f"{MODEL}.srdf": botshare_base.srdf_text(f"{SRDF_HEADER}\n{enactic_notice()}", MODEL, body),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail unless the model's files are what the tool writes")
    check = parser.parse_args().check
    files = model_files()
    if check:
        stale = [name for name, text in files.items() if (MODEL_DIR / name).read_text() != text]
        if stale:
            sys.exit(f"{', '.join(stale)} under {MODEL_DIR} differ from what the tool writes: run it without --check")
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (MODEL_DIR / name).write_text(text)


if __name__ == "__main__":
    main()
