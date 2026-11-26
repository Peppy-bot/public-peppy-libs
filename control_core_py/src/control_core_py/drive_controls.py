"""How far a stick lies from its center while it rests, as a page applies it
before it reports: control_core::drive_controls::STICK_REST_BAND in Python."""

# A fraction of the stick's travel: joy's `deadzone` of 0.05, the default of
# ROS's joy_node.
STICK_REST_BAND = 0.05
