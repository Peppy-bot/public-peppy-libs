"""The settings every property test of control_core_py runs under."""

from hypothesis import settings

# Every property test runs the same examples on every host: no deadline,
# which would judge the host's speed, a seed fixed per test, and no example
# database carried from one run to the next.
settings.register_profile("control_core_py", deadline=None, derandomize=True, database=None)
settings.load_profile("control_core_py")
