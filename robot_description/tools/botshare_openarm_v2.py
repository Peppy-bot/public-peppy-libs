# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2",
#     "python-fcl>=0.7",
#     "pyyaml>=6",
#     "scipy>=1.13",
#     "xacro @ git+https://github.com/ros/xacro.git@390772abfe1e068f54aed674ce43873229a7db4e",
# ]
# ///
"""Writes the model botshare_openarm_v2 of robot_description, its URDF and its SRDF,
under robot_description/models/botshare_openarm_v2/, from botshare.ai's OpenArm-ready
platform with two OpenArm 2.0 arms: combined_robot.xacro of
openAMRobot/openamr-upperbody-sw at UPPERBODY_COMMIT, which takes the base of
openAMRobot/openamr-platform-sw at botshare_base.py's COMMIT and the arms of
enactic/openarm_description (Apache-2.0) at OPENARM_COMMIT, expanded by xacro 2.1.1 at
its defaults: arm_package openarm, base plate bp000 and head pitch hp30.

The URDF is upstream's expansion with botshare_base.py's changes to the base and the
changes and source licenses URDF_HEADER lists. The SRDF holds the lift group of
botshare's openamrobot.srdf with its states, the
arm and gripper groups, the end effectors and the states of openarm_v2.srdf, and the
disabled pairs SRDF_HEADER names, after the notice of Enactic's license that
openarm_v2.srdf carries. self_collision_model's test of the bundled models holds each
pair the SRDF disables as never touching apart.

Run it from any directory:

    uv run robot_description/tools/botshare_openarm_v2.py          # writes the model
    uv run robot_description/tools/botshare_openarm_v2.py --check  # fails unless the model is what it writes
    uv run robot_description/tools/botshare_openarm_v2.py --diff   # prints the URDF's differences from upstream's
"""

import argparse
import copy
import difflib
import functools
import itertools
import math
import struct
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import fcl
import numpy as np
import xacro.substitution_args
from scipy.spatial import ConvexHull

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
  expanded with arm_package=openarm, base_plate=bp000 and head_pitch=hp30.
  Botshare software and configuration use MIT. Its CAD-derived URDF, xacro and meshes
  use CERN-OHL-P-2.0 (openamr-platform-sw/NOTICE.md). Enactic's arms use Apache-2.0.

  What it changes in upstream's expansion, beyond what {botshare_base.MODEL}'s tool
  changes in the base:
  - the robot's name, {MODEL};
  - upstream's <ros2_control> elements are left out;
  - upstream's <gazebo> elements of the upper body, the Gazebo materials of its links, are
    left out, as {botshare_base.MODEL}'s tool leaves out the base's;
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
  {LIFT_GROUP} of botshare's openamrobot.srdf of openAMRobot/openamr-upperbody-sw at commit
  {UPPERBODY_COMMIT}, with its states, the stops of its calibration.
  The arms, the grippers, their end effectors and their states are those of
  {OPENARM_MODEL}.srdf. The disabled pairs: those of {OPENARM_MODEL}.srdf between links of
  the arms and the grippers, with their reasons; Adjacent for two links that one joint
  joins, or that links with no collision geometry alone join between them; between two
  links that no arm or gripper joint moves, Never for two whose bounds in the robot frame
  stand apart wherever the lift stands, and Always for two whose bounds meet wherever it
  stands; and Never for two links that one revolute joint alone turns against each other,
  such as an arm's link1 and the tablet, whose collision elements, each as its convex
  hull, stand apart over a sweep of the joint's range at a step that moves no point of the
  turning link as far as the least distance the sweep finds. Each other pair is checked.
-->"""

# Two bounds closer than this meet: two faces that touch.
BOUNDS_CONTACT_M = 1e-9
# The parts of a revolute joint's range that its first sweep steps through; each next
# sweep halves the step, until the step moves no point of the turning link as far as the
# least distance the sweep finds.
FIRST_SWEEP_PARTS = 16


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


def joint_axis(joint: ET.Element) -> list[float]:
    """The unit vector of a joint's axis in the joint's frame."""
    axis = [float(v) for v in joint.find("axis").get("xyz").split()]
    length = math.sqrt(sum(a * a for a in axis))
    return [a / length for a in axis]


def turned(axis: list[float], angle: float) -> list[list[float]]:
    """The rotation by `angle` about the unit vector `axis`, Rodrigues' formula."""
    x, y, z = axis
    c, s, t = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]


IDENTITY = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0])


def joint_motion(joint: ET.Element, position: float) -> tuple:
    """The pose a prismatic or a revolute joint at `position` adds to its origin."""
    axis = joint_axis(joint)
    match joint.get("type"):
        case "prismatic":
            return IDENTITY[0], [position * a for a in axis]
        case "revolute":
            return turned(axis, position), [0.0, 0.0, 0.0]
        case other:
            sys.exit(f"the joint {joint.get('name')} of the type {other}, which the tool does not move")


def placed(pose: tuple, point: list[float]) -> list[float]:
    rotation_, translation = pose
    return [sum(rotation_[i][k] * point[k] for k in range(3)) + translation[i] for i in range(3)]


def compose(a: tuple, b: tuple) -> tuple:
    """The pose `b` placed in the frame of the pose `a`."""
    (ra, _), (rb, tb) = a, b
    return [[sum(ra[i][k] * rb[k][j] for k in range(3)) for j in range(3)] for i in range(3)], placed(a, tb)


def link_poses(root: ET.Element, positions: dict[str, float]) -> dict[str, tuple]:
    """Each link's pose in the robot frame with each joint `positions` names at its position
    and every other joint at zero."""
    children: dict[str, list[ET.Element]] = {}
    for joint in root.findall("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)
    carried = {joint.find("child").get("link") for joint in root.findall("joint")}
    (top,) = [link.get("name") for link in root.findall("link") if link.get("name") not in carried]
    poses, through = {top: IDENTITY}, [top]
    while through:
        parent = through.pop()
        for joint in children.get(parent, []):
            pose = compose(poses[parent], origin_of(joint))
            if joint.get("name") in positions:
                pose = compose(pose, joint_motion(joint, positions[joint.get("name")]))
            poses[joint.find("child").get("link")] = pose
            through.append(joint.find("child").get("link"))
    return poses


def mesh_vertices(shape: ET.Element) -> list[list[float]]:
    """The scaled vertices of a collision mesh, read from the copy of the binary STL that
    openarm_v2 bundles under the file's name."""
    filename = shape.get("filename")
    scale = [float(v) for v in shape.get("scale", "1 1 1").split()]
    data = (MODELS / OPENARM_MODEL / "meshes" / filename.rsplit("/", 1)[-1]).read_bytes()
    (count,) = struct.unpack_from("<I", data, 80)
    if len(data) != 84 + 50 * count:
        sys.exit(f"{filename} is no binary STL of {count} triangles")
    return [
        [c * s for c, s in zip(struct.unpack_from("<3f", data, 96 + 50 * triangle + 12 * corner), scale)]
        for triangle in range(count)
        for corner in range(3)
    ]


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
            vertices = mesh_vertices(shape)
            return [min(v[i] for v in vertices) for i in range(3)], [max(v[i] for v in vertices) for i in range(3)]
        case other:
            sys.exit(f"a collision element of the shape {other}, which the tool does not bound")
    return [-h for h in half], half


def box_corners(link: ET.Element, pose: tuple) -> list[list[float]]:
    """The corners in the robot frame of the box of each of `link`'s collision elements at
    `pose`, which together hold its collision geometry."""
    return [
        placed(compose(pose, origin_of(collision)), list(corner))
        for collision in link.findall("collision")
        for corner in itertools.product(*zip(*local_box(collision)))
    ]


def bounds(link: ET.Element, pose: tuple) -> tuple[list[float], list[float]]:
    """The box along the robot frame's axes that holds `link`'s collision geometry at `pose`."""
    corners = box_corners(link, pose)
    return [min(c[i] for c in corners) for i in range(3)], [max(c[i] for c in corners) for i in range(3)]


@functools.cache
def convex_body(collision: ET.Element) -> fcl.CollisionGeometry:
    """A collision element's geometry as collision_geometry fits one convex body to it: a
    box, a cylinder and a sphere as itself, a mesh as the convex hull of its vertices."""
    shape = collision.find("geometry")[0]
    match shape.tag:
        case "box":
            return fcl.Box(*(float(v) for v in shape.get("size").split()))
        case "cylinder":
            return fcl.Cylinder(float(shape.get("radius")), float(shape.get("length")))
        case "sphere":
            return fcl.Sphere(float(shape.get("radius")))
        case "mesh":
            vertices = np.array(mesh_vertices(shape))
            hull = ConvexHull(vertices)
            index = {vertex: at for at, vertex in enumerate(hull.vertices)}
            faces = np.array([[3, *(index[vertex] for vertex in face)] for face in hull.simplices]).ravel()
            return fcl.Convex(vertices[hull.vertices], len(hull.simplices), faces)
        case other:
            sys.exit(f"a collision element of the shape {other}, which the tool does not measure")


def placed_bodies(link: ET.Element, pose: tuple) -> list[fcl.CollisionObject]:
    """The convex body of each of `link`'s collision elements, placed with the link at `pose`."""
    return [
        fcl.CollisionObject(
            convex_body(collision),
            fcl.Transform(*(np.array(part) for part in compose(pose, origin_of(collision)))),
        )
        for collision in link.findall("collision")
    ]


def link_distance(first: ET.Element, first_pose: tuple, second: ET.Element, second_pose: tuple) -> float:
    """The least distance between the convex bodies of two links' collision elements at
    their poses, at most 0 where two of them meet."""
    return min(
        fcl.distance(a, b, fcl.DistanceRequest(), fcl.DistanceResult())
        for a in placed_bodies(first, first_pose)
        for b in placed_bodies(second, second_pose)
    )


def joints_above(root: ET.Element, link: str) -> list[ET.Element]:
    """The joints from `link` up to the root link."""
    by_child = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    above = []
    while link in by_child:
        above.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    return above


def turning_joint(root: ET.Element, first: str, second: str) -> ET.Element | None:
    """The joint that turns `first` and `second` against each other: the one joint that moves
    on the tree's path between them, when that joint is revolute; none otherwise."""
    above_first, above_second = joints_above(root, first), joints_above(root, second)
    names_first = {joint.get("name") for joint in above_first}
    names_second = {joint.get("name") for joint in above_second}
    between = [
        joint
        for joint in above_first + above_second
        if (joint.get("name") in names_first) != (joint.get("name") in names_second) and joint.get("type") != "fixed"
    ]
    return between[0] if len(between) == 1 and between[0].get("type") == "revolute" else None


def distance_to_line(point: list[float], through: list[float], direction: list[float]) -> float:
    offset = [p - t for p, t in zip(point, through)]
    along = sum(o * d for o, d in zip(offset, direction))
    return math.sqrt(max(sum(o * o for o in offset) - along * along, 0.0))


def apart_over_its_range(
    root: ET.Element, links: dict[str, ET.Element], joint: ET.Element, pair: tuple[str, str]
) -> bool:
    """Whether the two links of `pair`, which `joint` alone turns against each other, stand
    apart wherever the joint stands within its limit: their least distance over a sweep of
    the joint's range stays above 0 at a step that moves no point of the turning link as
    far as that least distance, so no position between two samples brings them together."""
    (turning,) = [name for name in pair if joint in joints_above(root, name)]
    other = pair[1] if turning == pair[0] else pair[0]
    at_zero = link_poses(root, {})
    rotation_, through = compose(at_zero[joint.find("parent").get("link")], origin_of(joint))
    axis = joint_axis(joint)
    direction = [sum(rotation_[i][k] * axis[k] for k in range(3)) for i in range(3)]
    corners = box_corners(links[turning], at_zero[turning])
    reach = max(distance_to_line(corner, through, direction) for corner in corners)
    lower, upper = float(joint.find("limit").get("lower")), float(joint.find("limit").get("upper"))
    parts = FIRST_SWEEP_PARTS
    while True:
        sweep = [link_poses(root, {joint.get("name"): lower + (upper - lower) * k / parts}) for k in range(parts + 1)]
        least = min(link_distance(links[turning], poses[turning], links[other], poses[other]) for poses in sweep)
        if least <= 0:
            return False
        if reach * (upper - lower) / parts < least:
            return True
        parts *= 2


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
    stroke = [link_poses(root, {LIFT_JOINT: float(lift.find("limit").get(end))}) for end in ("lower", "upper")]
    ends = {
        name: [bounds(link, poses[name]) for poses in stroke] for name, link in links.items() if name not in moved
    }
    pairs = []
    for first, second in itertools.combinations(sorted(links), 2):
        pair = frozenset((first, second))
        if pair in adjacent:
            pairs.append((first, second, "Adjacent"))
        elif pair & moved:
            joint = turning_joint(root, first, second)
            if pair in theirs:
                pairs.append((first, second, theirs[pair]))
            elif joint is not None and apart_over_its_range(root, links, joint, (first, second)):
                pairs.append((first, second, "Never"))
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
    arms = [
        *openarm_srdf.findall("group"),
        *openarm_srdf.findall("group_state"),
        *openarm_srdf.findall("end_effector"),
    ]
    elements = []
    for element in [*lift, *arms]:
        ET.indent(element, space="    ", level=1)
        elements.append("    " + ET.tostring(element, encoding="unicode").strip().replace(" />", "/>"))
    return elements + botshare_base.pair_lines(pairs)


def enactic_notice() -> str:
    """The notice of Enactic's license that openarm_v2.srdf carries, its first comment, which
    covers the groups, states and end effectors the SRDF takes from it."""
    text = (MODELS / OPENARM_MODEL / f"{OPENARM_MODEL}.srdf").read_text()
    start = text.index("<!--")
    notice = text[start : text.index("-->", start) + len("-->")]
    if "Apache License" not in notice:
        sys.exit(f"the first comment of {OPENARM_MODEL}.srdf is no notice of Enactic's license")
    return notice


def upstream(openarm: ET.Element) -> tuple[ET.Element, ET.Element, ET.Element]:
    """Upstream's URDF as xacro expands it, the model's URDF adapted from it with the frames
    and limits of `openarm`, openarm_v2's URDF, and botshare's openamrobot.srdf."""
    with tempfile.TemporaryDirectory() as scratch:
        dirs = packages(Path(scratch))
        expansion = expanded(dirs)
        root = adapted(copy.deepcopy(expansion), dirs["openamrobot_description"], openarm)
        botshare_base.fetch(UPPERBODY, [UPPERBODY_SRDF], Path(scratch))
        upperbody_srdf = ET.parse(Path(scratch) / UPPERBODY_SRDF).getroot()
    return expansion, root, upperbody_srdf


def urdf_diff(expansion: ET.Element, root: ET.Element) -> str:
    """The lines of the model's URDF that differ from upstream's expansion, each element on
    lines of its own as the URDF writes it, in the unified format."""
    def lines(element: ET.Element) -> list[str]:
        ET.indent(element, space="  ")
        return ET.tostring(element, encoding="unicode").splitlines(keepends=True)
    return "".join(difflib.unified_diff(lines(expansion), lines(root), "upstream's expansion", f"{MODEL}.urdf"))


def model_files(root: ET.Element, upperbody_srdf: ET.Element, openarm_srdf: ET.Element) -> dict[str, str]:
    """The model's URDF of `root` and its SRDF."""
    software = dict.fromkeys(botshare_base.license_of(repo) for repo in (UPPERBODY, botshare_base.REPOSITORY))
    licenses = [
        botshare_base.license_comment("Botshare", text, scope="its software and configuration") for text in software
    ]
    body = srdf_body(upperbody_srdf, openarm_srdf, disabled_pairs(root, openarm_srdf))
    return {
        f"{MODEL}.urdf": botshare_base.urdf_text(URDF_HEADER, licenses, root),
        f"{MODEL}.srdf": botshare_base.srdf_text(
            f"{SRDF_HEADER}\n{licenses[0]}\n{enactic_notice()}", MODEL, body
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="fail unless the model's files are what the tool writes")
    modes.add_argument("--diff", action="store_true", help="print the URDF's differences from upstream's expansion")
    arguments = parser.parse_args()
    openarm = ET.parse(MODELS / OPENARM_MODEL / f"{OPENARM_MODEL}.urdf").getroot()
    openarm_srdf = ET.parse(MODELS / OPENARM_MODEL / f"{OPENARM_MODEL}.srdf").getroot()
    expansion, root, upperbody_srdf = upstream(openarm)
    if arguments.diff:
        print(urdf_diff(expansion, root), end="")
        return
    files = model_files(root, upperbody_srdf, openarm_srdf)
    if arguments.check:
        stale = [name for name, text in files.items() if (MODEL_DIR / name).read_text() != text]
        if stale:
            sys.exit(f"{', '.join(stale)} under {MODEL_DIR} differ from what the tool writes: run it without --check")
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (MODEL_DIR / name).write_text(text)


if __name__ == "__main__":
    main()
