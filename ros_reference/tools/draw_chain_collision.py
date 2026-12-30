# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["robot_description_py"]
#
# [tool.uv.sources]
# robot_description_py = { path = "../../robot_description_py" }
# ///
"""Writes the chain collision scenarios of the ROS reference harness, and the model
directory of the robot dressed in primitives that one of them names: its URDF, its SRDF and
the mesh of its wedge.

Each arm of OpenArm v2, dressed in its collision meshes, and the arm of PRIMITIVE_ARM,
dressed in boxes, cylinders and spheres drawn about any origin and in a wedge mesh
turned about its origin, is posed at its zero configuration, its lower limits, its
upper limits, and configurations drawn uniformly inside its limits, one by default.
CHOMP's collision checker places each carried link's collision spheres at each of
SPHERE_PADDINGS: none, and the clearance of OpenArm v2's launch. Run it from any
directory:

    uv run ros_reference/tools/draw_chain_collision.py
    uv run ros_reference/tools/draw_chain_collision.py --drawn 50

The second draws a large set for a local run, which the README describes.
"""

import math
import struct

from robot_description_py import CLOSED, OPEN

from drawing import (
    CONFIGURATIONS_DRAWN,
    OPENARM_V2,
    REPOSITORY,
    arms,
    configurations,
    generator,
    joint_limits,
    meshes,
    model_file,
    options,
    write,
)

DRAWN_CONFIGURATIONS = 1
# The paddings of the collision spheres, in meters: none, and the world_clearance_m of
# OpenArm v2's motion planner (launchers-hub openarm/fragments/motion_planner.json5).
SPHERE_PADDINGS = [0.0, 0.04]

OPENARM = "chain_collision_openarm_v2"

PRIMITIVES = "chain_collision_primitive_arm"
# The robot dressed in primitives, by its name, its model directory, and the joints of its
# arm.
PRIMITIVE_ROBOT = "primitive_arm"
PRIMITIVE_ARM = f"ros_reference/robots/{PRIMITIVE_ROBOT}"
PRIMITIVE_JOINTS = 7
# Its arm, by its group, the chain from BASE_LINK to TOOL_LINK, its grasp point, and its
# gripper, by its group, the finger that slides off the arm's last link on FINGER_JOINT,
# closed at the start of FINGER_TRAVEL and open at its end.
ARM_GROUP = "arm"
BASE_LINK = "base"
TOOL_LINK = "tool"
GRIPPER_GROUP = "gripper"
FINGER_JOINT = "finger_joint"
FINGER_TRAVEL = (0.0, 0.05)
# The link of PRIMITIVE_ARM that carries the wedge mesh, and the mesh: a square of side
# 0.1 at x = 0 and a point at x = 1, which the URDF scales by WEDGE_SCALE.
WEDGE_LINK = "link_4"
WEDGE = "wedge.stl"
WEDGE_SCALE = 0.1
# The least and the largest size of a drawn primitive, and the reach of its origin from
# its link's frame, in meters.
SIZES = (0.02, 0.15)
REACH = 0.08


def posed_arm(rng, description, arm, drawn):
    """`arm`, an arm of the model directory `description`, as a scenario poses it, with its
    configurations."""
    limits = [joint_limits(description, joint) for joint in arm.joints]
    return {
        "name": arm.name,
        "configurations": [
            {"positions": positions} for positions in configurations(rng, limits, drawn)
        ],
    }


def draw_primitive(rng):
    """The <collision> element of a drawn primitive: a box, a cylinder or a sphere, about
    any origin within REACH of its link's frame, in any orientation."""
    def size():
        return rng.uniform(*SIZES)

    shape = rng.choice(["box", "cylinder", "sphere"])
    if shape == "box":
        geometry = f'<box size="{size()!r} {size()!r} {size()!r}"/>'
    elif shape == "cylinder":
        geometry = f'<cylinder radius="{size() / 2!r}" length="{size()!r}"/>'
    else:
        geometry = f'<sphere radius="{size() / 2!r}"/>'
    xyz = " ".join(repr(rng.uniform(-REACH, REACH)) for _ in range(3))
    rpy = " ".join(repr(rng.uniform(-math.pi, math.pi)) for _ in range(3))
    return (
        f'    <collision><origin xyz="{xyz}" rpy="{rpy}"/>'
        f"<geometry>{geometry}</geometry></collision>\n"
    )


def draw_link(rng, name):
    """A link dressed in one or two drawn primitives, and WEDGE_LINK in the wedge too,
    turned anyhow about its origin."""
    elements = "".join(draw_primitive(rng) for _ in range(rng.choice([1, 2])))
    if name == WEDGE_LINK:
        rpy = " ".join(repr(rng.uniform(-math.pi, math.pi)) for _ in range(3))
        elements += (
            f'    <collision><origin xyz="0 0 0" rpy="{rpy}"/><geometry>'
            f'<mesh filename="package://{meshes(PRIMITIVE_ARM)}/{WEDGE}" '
            f'scale="{WEDGE_SCALE} {WEDGE_SCALE} {WEDGE_SCALE}"/></geometry></collision>\n'
        )
    return f'  <link name="{name}">\n{elements}  </link>\n'


def draw_joint(rng, name, kind, parent, child, limits):
    """A joint whose origin lies 0.2 m along z from its parent's frame, give or take
    REACH on each axis, turned anyhow, about or along a drawn unit axis."""
    xyz = " ".join(
        repr(rng.uniform(-REACH, REACH) + (0.2 if axis == 2 else 0.0)) for axis in range(3)
    )
    rpy = " ".join(repr(rng.uniform(-math.pi, math.pi)) for _ in range(3))
    axis = [rng.gauss(0, 1) for _ in range(3)]
    norm = math.sqrt(sum(a * a for a in axis))
    axis_text = " ".join(repr(a / norm) for a in axis)
    limit = (
        f'<limit lower="{limits[0]!r}" upper="{limits[1]!r}" effort="1" velocity="1"/>'
        if limits
        else ""
    )
    return (
        f'  <joint name="{name}" type="{kind}">'
        f'<parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="{xyz}" rpy="{rpy}"/><axis xyz="{axis_text}"/>{limit}</joint>\n'
    )


def draw_primitive_arm(rng):
    """Writes the URDF of an arm of PRIMITIVE_JOINTS revolute joints from BASE_LINK, its
    links dressed in drawn primitives: `link_1` to `link_7`, TOOL_LINK fixed to `link_7`,
    a `finger` on the prismatic FINGER_JOINT off `link_7`, and a `stand` fixed to
    BASE_LINK; and its SRDF and the mesh of its wedge."""
    links = [BASE_LINK] + [f"link_{i}" for i in range(1, PRIMITIVE_JOINTS + 1)]
    text = (
        f'<?xml version="1.0"?>\n<robot name="{PRIMITIVE_ROBOT}">\n'
        f'  <link name="{BASE_LINK}"/>\n'
    )
    text += "".join(
        draw_link(rng, link) for link in links[1:] + [TOOL_LINK, "finger", "stand"]
    )
    for i in range(1, PRIMITIVE_JOINTS + 1):
        reach = rng.uniform(0.5, math.pi)
        text += draw_joint(rng, f"joint_{i}", "revolute", links[i - 1], links[i], (-reach, reach))
    text += draw_joint(rng, "tool_joint", "fixed", links[-1], TOOL_LINK, None)
    text += draw_joint(rng, FINGER_JOINT, "prismatic", links[-1], "finger", FINGER_TRAVEL)
    text += draw_joint(rng, "stand_joint", "fixed", BASE_LINK, "stand", None)
    text += "</robot>\n"
    write_model_file("urdf", text)
    write_srdf()
    write_wedge()


def write_model_file(extension, text):
    """Writes `text` into PRIMITIVE_ARM's file of `extension`."""
    path = REPOSITORY / model_file(PRIMITIVE_ARM, extension)
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    print(f"wrote {model_file(PRIMITIVE_ARM, extension)}")


def srdf_number(value):
    """`value` as an SRDF of the repository writes a number: the shortest text that reads
    back as it, a whole number with no fraction."""
    return repr(value).removesuffix(".0")


def write_srdf():
    """Writes the SRDF of PRIMITIVE_ARM: its one arm, the chain from BASE_LINK to TOOL_LINK,
    and its gripper, FINGER_JOINT, closed and open at the ends of FINGER_TRAVEL."""
    closed, opened = (srdf_number(value) for value in FINGER_TRAVEL)
    write_model_file(
        "srdf",
        f"""<?xml version="1.0" encoding="UTF-8"?>
<!--
  The arm of primitives and a turned wedge that the chain collision scenarios dress: its one
  arm, the chain from the base to the tool, and its gripper, the one sliding finger, shut and
  open at the ends of its travel.
-->
<robot name="{PRIMITIVE_ROBOT}">
    <group name="{ARM_GROUP}">
        <chain base_link="{BASE_LINK}" tip_link="{TOOL_LINK}"/>
    </group>
    <group name="{GRIPPER_GROUP}">
        <joint name="{FINGER_JOINT}"/>
    </group>
    <group_state name="{CLOSED}" group="{GRIPPER_GROUP}">
        <joint name="{FINGER_JOINT}" value="{closed}"/>
    </group_state>
    <group_state name="{OPEN}" group="{GRIPPER_GROUP}">
        <joint name="{FINGER_JOINT}" value="{opened}"/>
    </group_state>
    <end_effector name="hand" parent_link="{TOOL_LINK}" group="{GRIPPER_GROUP}" parent_group="{ARM_GROUP}"/>
</robot>
""",
    )


def write_wedge():
    """Writes the binary STL of the wedge: its square base, two triangles, and four
    triangles to its point."""
    base = [(0.0, -0.05, -0.05), (0.0, 0.05, -0.05), (0.0, 0.05, 0.05), (0.0, -0.05, 0.05)]
    point = (1.0, 0.0, 0.0)
    triangles = [(base[0], base[2], base[1]), (base[0], base[3], base[2])] + [
        (base[i], base[(i + 1) % 4], point) for i in range(4)
    ]
    data = bytes(80) + struct.pack("<I", len(triangles))
    for triangle in triangles:
        data += struct.pack("<3f", 0.0, 0.0, 0.0)
        for corner in triangle:
            data += struct.pack("<3f", *corner)
        data += bytes(2)
    path = REPOSITORY / meshes(PRIMITIVE_ARM) / WEDGE
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    print(f"wrote {meshes(PRIMITIVE_ARM)}/{WEDGE}")


def main():
    drawn = options(__doc__, DRAWN_CONFIGURATIONS, CONFIGURATIONS_DRAWN).parse_args().drawn
    rng = generator(OPENARM)
    write(
        OPENARM,
        {
            "kind": "chain_collision",
            "description": OPENARM_V2,
            "sphere_paddings": SPHERE_PADDINGS,
            "arms": [posed_arm(rng, OPENARM_V2, arm, drawn) for arm in arms(OPENARM_V2)],
        },
    )

    rng = generator(PRIMITIVES)
    draw_primitive_arm(rng)
    write(
        PRIMITIVES,
        {
            "kind": "chain_collision",
            "description": PRIMITIVE_ARM,
            "sphere_paddings": SPHERE_PADDINGS,
            "arms": [posed_arm(rng, PRIMITIVE_ARM, arm, drawn) for arm in arms(PRIMITIVE_ARM)],
        },
    )


if __name__ == "__main__":
    main()
