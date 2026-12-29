"""The slots at which a simulation engine offers the parts of its robots.

An engine declares one slot per kind of part, each offering any number of
named endpoints: `arms` and `grippers` for the limbs it follows and `bases`
for the wheels it follows, each taking the commands of one writer at a time,
and `rgb_cameras`, `rgbd_cameras` and `lidars` for the sensors it measures. A
new robot, limb, base or sensor therefore changes no engine's interface.
"""

from __future__ import annotations

ARMS = "arms"
GRIPPERS = "grippers"
BASES = "bases"
DRIVEN_SLOTS = (ARMS, GRIPPERS, BASES)

RGB_CAMERAS = "rgb_cameras"
RGBD_CAMERAS = "rgbd_cameras"
LIDARS = "lidars"

# The name a robot answers to for its base, in base_state and at its endpoint.
BASE_NAME = "base"
