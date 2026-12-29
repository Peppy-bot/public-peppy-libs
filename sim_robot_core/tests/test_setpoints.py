"""The setpoints an engine takes on its driven slots: one position per joint, no velocities or one
per joint, every value a number the simulation holds; a gripper's opening and max effort; the
base's setpoint, which drives its wheels while the turn of its writer runs and for the window of
that writer's stream; and the intake that takes each setpoint of the writer of a part."""

from __future__ import annotations

import asyncio
import math
import re
from types import SimpleNamespace

import pytest
from control_core_py import runtime
from turns import Turn

from sim_robot_core.setpoints import (
    MAX_VALUE,
    WRITER_STREAMING_WINDOW_S,
    GripperSetpoint,
    JointSetpoint,
    Setpoints,
    _BaseSetpoints,
)
from sim_robot_core.slots import ARMS, BASE_NAME, BASES, GRIPPERS


class TestTheParse:
    def test_a_setpoint_carries_its_positions_and_its_velocities(self):
        setpoint = JointSetpoint.parse([0.5, -0.5], [1.0, 1.5], 2, "wheels")
        assert (setpoint.positions, setpoint.velocities) == ((0.5, -0.5), (1.0, 1.5))

    def test_an_arms_setpoint_may_carry_no_velocities(self):
        assert JointSetpoint.parse([0.5, -0.5], [], 2, "joints").velocities == ()

    def test_a_bases_setpoint_carries_one_velocity_per_wheel(self):
        setpoint = JointSetpoint.parse_wheels([0.5, -0.5], [1.0, 1.5], 2)
        assert (setpoint.positions, setpoint.velocities) == ((0.5, -0.5), (1.0, 1.5))

    def test_a_bases_setpoint_with_no_velocities_is_refused_saying_to_send_them(self):
        """joint_link's writer of a device in velocity mode always sends the
        velocities."""
        refusal = (
            "has 2 wheels run in velocity mode, and the command carries no velocities: "
            "send one velocity per wheel"
        )
        with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
            JointSetpoint.parse_wheels([0.5, -0.5], [], 2)

    @pytest.mark.parametrize(
        ("positions", "velocities", "refusal"),
        [
            ([0.0], [], "has 2 wheels, and the command carries 1 positions"),
            ([0.0, 0.0], [1.0], "has 2 wheels, and the command carries 1 velocities"),
            ([math.nan, 0.0], [], "was commanded a position that is not a number"),
            (
                [0.0, 0.0],
                [math.inf, 0.0],
                "was commanded a velocity of inf, and a velocity is a number from -1e+10 to 1e+10",
            ),
            (
                [10 * MAX_VALUE, 0.0],
                [],
                "was commanded a position of 1e+11, and a position is a number from -1e+10 to 1e+10",
            ),
            (
                [0.0, 0.0],
                [0.0, -10 * MAX_VALUE],
                "was commanded a velocity of -1e+11, and a velocity is a number from -1e+10 to 1e+10",
            ),
        ],
    )
    def test_a_setpoint_the_simulation_cannot_hold_is_refused_saying_why(self, positions, velocities, refusal):
        with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
            JointSetpoint.parse(positions, velocities, 2, "wheels")

    def test_a_setpoint_at_the_bound_either_way_is_taken(self):
        JointSetpoint.parse([MAX_VALUE, -MAX_VALUE], [-MAX_VALUE, MAX_VALUE], 2, "joints")

    def test_a_gripper_setpoint_carries_its_opening_and_its_max_effort(self):
        assert GripperSetpoint.parse(0.25, 4.0) == GripperSetpoint(opening=0.25, max_effort=4.0)

    @pytest.mark.parametrize(
        ("opening", "max_effort", "refusal"),
        [
            (math.nan, 0.0, "was commanded an opening that is not a number"),
            (
                0.5,
                math.inf,
                "was commanded a max effort of inf, and a max effort is a number from -1e+10 to 1e+10",
            ),
            (0.5, -1.0, "was commanded a max effort of -1, and a max effort is at least 0"),
        ],
    )
    def test_a_gripper_setpoint_the_simulation_cannot_hold_is_refused_saying_why(
        self, opening, max_effort, refusal
    ):
        with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
            GripperSetpoint.parse(opening, max_effort)


FIRST_READ_S = 10.0
DRIVE = JointSetpoint.parse_wheels([0.0, 0.0], [1.0, 1.5], 2)


def _clocks(now_s: float) -> tuple[int, int]:
    now_ns = round(now_s * 1_000_000_000)
    return now_ns, now_ns


class TestTheBasesSetpoint:
    def test_the_wheels_follow_the_latest_setpoint_of_their_writer(self):
        setpoints, turn = _BaseSetpoints(_clocks), Turn()
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)
        assert setpoints.put("alpha", turn, DRIVE, FIRST_READ_S), "its first setpoint"
        assert not setpoints.put("alpha", turn, DRIVE, FIRST_READ_S)
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)

    @pytest.mark.parametrize("stopped", [False, True], ids=["driving", "stopped"])
    def test_the_end_of_the_turn_holds_the_wheels_at_rate_0_from_the_next_step_on(self, stopped, caplog):
        setpoints, turn = _BaseSetpoints(_clocks), Turn("alpha_base_inst")
        rates = [0.0, 0.0] if stopped else [1.0, 1.5]
        command = JointSetpoint.parse_wheels([0.0, 0.0], rates, 2)
        setpoints.put("alpha", turn, command, FIRST_READ_S)
        assert setpoints.latest("alpha", FIRST_READ_S) == (command, False)

        turn.end()
        with caplog.at_level("INFO", logger="sim_robot_core.setpoints"):
            assert setpoints.latest("alpha", FIRST_READ_S) == (None, True)
            assert setpoints.latest("alpha", FIRST_READ_S) == (None, False), "once"
        assert [record.getMessage() for record in caplog.records] == [
            "the base of 'alpha': its writer alpha_base_inst is gone: its wheels hold where they stand"
        ]

    def test_a_turn_that_ends_after_its_setpoint_expired_releases_nothing(self):
        setpoints, turn = _BaseSetpoints(_clocks), Turn()
        setpoints.put("alpha", turn, DRIVE, FIRST_READ_S)
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)
        expired_s = FIRST_READ_S + WRITER_STREAMING_WINDOW_S + 1e-3
        assert setpoints.latest("alpha", expired_s) == (None, True)

        turn.end()
        assert setpoints.latest("alpha", expired_s) == (None, False)

    def test_a_base_set_down_drives_nothing_and_releases_nothing(self):
        setpoints, turn = _BaseSetpoints(_clocks), Turn()
        setpoints.put("alpha", turn, DRIVE, FIRST_READ_S)
        setpoints.set_down("alpha")
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)

        turn.end()
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)

    @pytest.mark.parametrize("read_between", [True, False])
    def test_the_next_writer_drives_from_its_own_first_setpoint(self, read_between):
        setpoints, first, second = _BaseSetpoints(_clocks), Turn(), Turn()
        setpoints.put("alpha", first, DRIVE, FIRST_READ_S)
        first.end()
        if read_between:
            assert setpoints.latest("alpha", FIRST_READ_S) == (None, True)
        reverse = JointSetpoint.parse_wheels([0.0, 0.0], [-1.0, -1.0], 2)
        assert setpoints.put("alpha", second, reverse, FIRST_READ_S) is read_between
        assert setpoints.latest("alpha", FIRST_READ_S) == (reverse, False)

    def test_a_robot_that_left_drives_nothing(self):
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", Turn(), DRIVE, FIRST_READ_S)
        setpoints.forget("alpha")
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)


class _Subscription:
    """The subscription to one endpoint's setpoints: hands over each arrival,
    in order, then ends."""

    def __init__(self, arrivals) -> None:
        self._arrivals = list(arrivals)

    async def next(self):
        return self._arrivals.pop(0) if self._arrivals else None


class _Token:
    """The node's cancellation token, which no test cancels."""

    def is_cancelled(self) -> bool:
        return False

    async def cancelled(self) -> None:
        await asyncio.Event().wait()


# An arm, a gripper and a base, each with the count of its joints.
ALPHA_ARM = (ARMS, "alpha", "arm", 5)
ALPHA_GRIPPER = (GRIPPERS, "alpha", "gripper", 1)
INDIA_BASE = (BASES, "india", BASE_NAME, 2)


@pytest.fixture(name="intake")
def intake_fixture():
    return Setpoints(_clocks)


@pytest.fixture(name="turn")
def turn_fixture():
    """The turn of the writer of the part under test."""
    return Turn()


def _joints(turn, positions, velocities=(), timestamp=FIRST_READ_S):
    return turn, SimpleNamespace(
        positions=list(positions), velocities=list(velocities), timestamp=timestamp
    )


def _opening(turn, opening, max_effort=0.0):
    return turn, SimpleNamespace(opening=opening, max_effort=max_effort)


def _follow(intake: Setpoints, part: tuple[str, str, str, int], *arrivals) -> None:
    """Hands `part` the commands `arrivals`, each with its turn, as they reach
    its endpoint."""
    asyncio.run(intake.follow(*part, _Subscription(arrivals), _Token()))


class TestTheIntake:
    def test_each_part_takes_the_latest_setpoint_of_its_own_endpoint(self, intake, turn):
        _follow(intake, ALPHA_ARM, _joints(turn, [0.1] * 5), _joints(turn, [0.2] * 5, [1.0] * 5))
        _follow(intake, (ARMS, "bravo", "arm", 5), _joints(turn, [0.3] * 5))
        _follow(intake, ALPHA_GRIPPER, _opening(turn, 0.75, 2.0))
        _follow(intake, INDIA_BASE, _joints(turn, [0.0, 0.0], [1.0, 1.5]))

        assert intake.arm("alpha", "arm") == JointSetpoint((0.2,) * 5, (1.0,) * 5)
        assert intake.arm("bravo", "arm") == JointSetpoint((0.3,) * 5, ())
        assert intake.gripper("alpha", "gripper") == GripperSetpoint(0.75, 2.0)
        assert intake.gripper("bravo", "gripper") is None
        assert intake.base("india", FIRST_READ_S) == (JointSetpoint((0.0, 0.0), (1.0, 1.5)), False)

    def test_an_arm_and_a_gripper_hold_their_last_setpoint_once_their_writer_is_gone(self, intake, turn):
        _follow(intake, ALPHA_ARM, _joints(turn, [0.1] * 5))
        _follow(intake, ALPHA_GRIPPER, _opening(turn, 0.25, 2.0))

        turn.end()

        assert intake.arm("alpha", "arm") == JointSetpoint((0.1,) * 5, ())
        assert intake.gripper("alpha", "gripper") == GripperSetpoint(0.25, 2.0)

    @pytest.mark.parametrize("next_writer", [False, True], ids=["nobody", "the next writer"])
    def test_a_setpoint_taken_after_its_turn_ended_changes_nothing(self, intake, next_writer):
        """A command waited in the engine while its writer went: what the part
        holds by then stays, the next writer's first setpoint included."""
        first, second = Turn("first"), Turn("second")
        _follow(intake, ALPHA_ARM, _joints(first, [0.1] * 5))
        _follow(intake, ALPHA_GRIPPER, _opening(first, 0.25))
        _follow(intake, INDIA_BASE, _joints(first, [0.0, 0.0], [1.0, 1.0]))
        first.end()
        assert intake.base("india", FIRST_READ_S) == (None, True)
        held = 0.1
        if next_writer:
            held = 0.2
            _follow(intake, ALPHA_ARM, _joints(second, [held] * 5))
            _follow(intake, ALPHA_GRIPPER, _opening(second, held))
            _follow(intake, INDIA_BASE, _joints(second, [0.0, 0.0], [held, held]))

        _follow(intake, ALPHA_ARM, _joints(first, [0.9] * 5))
        _follow(intake, ALPHA_GRIPPER, _opening(first, 0.9))
        _follow(intake, INDIA_BASE, _joints(first, [0.0, 0.0], [9.0, 9.0]))

        assert intake.arm("alpha", "arm") == JointSetpoint((held,) * 5, ())
        assert intake.gripper("alpha", "gripper") == GripperSetpoint(held if next_writer else 0.25, 0.0)
        driving = JointSetpoint((0.0, 0.0), (held, held)) if next_writer else None
        assert intake.base("india", FIRST_READ_S) == (driving, False)

    def test_a_part_whose_setpoints_do_not_fit_is_logged_once_until_one_fits(self, intake, turn, caplog):
        unfit = _joints(turn, [0.0], [1.0])
        with caplog.at_level("WARNING"):
            _follow(intake, INDIA_BASE, unfit, unfit, _joints(turn, [0.0, 0.0], [1.0, 1.0]), unfit)

        dropped = [record.getMessage() for record in caplog.records if "dropping" in record.getMessage()]
        assert dropped == [
            "dropping the setpoints for 'india' base until one fits: it has 2 wheels, and the command "
            "carries 1 positions"
        ] * 2
        assert intake.base("india", FIRST_READ_S) == (JointSetpoint((0.0, 0.0), (1.0, 1.0)), False)

    def test_a_gripper_setpoint_the_parse_refuses_is_logged_as_a_joint_one_is(self, intake, turn, caplog):
        with caplog.at_level("WARNING"):
            _follow(intake, ALPHA_GRIPPER, _opening(turn, math.nan), _opening(turn, math.nan))

        assert intake.gripper("alpha", "gripper") is None
        assert [record.getMessage() for record in caplog.records] == [
            "dropping the setpoints for 'alpha' gripper until one fits: it was commanded an opening "
            "that is not a number"
        ]

    def test_a_frame_that_does_not_read_is_logged_in_the_engines_log_once_a_run(
        self, intake, caplog, monkeypatch
    ):
        monkeypatch.setattr(runtime, "_RECEIVE_RETRY_S", 0.0)

        class FailingTwiceThenClosed:
            def __init__(self) -> None:
                self.failures = 2

            async def next(self):
                if self.failures:
                    self.failures -= 1
                    raise RuntimeError("a frame that does not read")
                return None

        with caplog.at_level("WARNING", logger="sim_robot_core.setpoints"):
            asyncio.run(intake.follow(*INDIA_BASE, FailingTwiceThenClosed(), _Token()))

        assert [record.getMessage() for record in caplog.records] == [
            "'india' base setpoints receive error: RuntimeError('a frame that does not read'); suppressing repeats"
        ]

    def test_a_base_set_down_drives_nothing_until_its_writer_sends(self, intake, turn):
        _follow(intake, INDIA_BASE, _joints(turn, [0.0, 0.0], [1.0, 1.0]))

        intake.drop_base("india")
        assert intake.base("india", FIRST_READ_S) == (None, False)
        _follow(intake, INDIA_BASE, _joints(turn, [0.0, 0.0], [0.5, 0.5]))
        assert intake.base("india", FIRST_READ_S) == (JointSetpoint((0.0, 0.0), (0.5, 0.5)), False)

    def test_a_robot_that_joins_again_under_a_name_is_told_of_its_own_refusals(self, intake, turn, caplog):
        """The log names a part once until one of its setpoints fits, for the
        robot that sent them: one that left takes its refusals with it."""
        unfit = _joints(turn, [0.0], [1.0])
        with caplog.at_level("WARNING"):
            _follow(intake, INDIA_BASE, unfit)
            intake.forget("india")
            _follow(intake, INDIA_BASE, unfit)

        dropped = [record.getMessage() for record in caplog.records if "dropping" in record.getMessage()]
        assert len(dropped) == 2

    def test_a_robot_that_left_takes_every_setpoint_with_it(self, intake, turn):
        _follow(intake, ALPHA_ARM, _joints(turn, [0.1] * 5))
        _follow(intake, ALPHA_GRIPPER, _opening(turn, 0.5))
        _follow(intake, INDIA_BASE, _joints(turn, [0.0, 0.0], [1.0, 1.0]))

        intake.forget("alpha")
        intake.forget("india")

        assert (intake.arm("alpha", "arm"), intake.gripper("alpha", "gripper")) == (None, None)
        assert intake.base("india", FIRST_READ_S) == (None, False)


def _drive(intake: Setpoints, stamp: float = FIRST_READ_S, rates=(1.0, 1.0)) -> None:
    """Hands india's base one setpoint of its writer."""
    _follow(intake, INDIA_BASE, _joints(Turn(), [0.0, 0.0], rates, stamp))


class TestTheWritersWindow:
    """joint_link's age and silence limits at each engine step."""

    def test_an_undelayed_setpoint_remains_valid_through_the_full_window(self, intake):
        _drive(intake)

        assert intake.base("india", FIRST_READ_S)[0] is not None
        assert intake.base("india", FIRST_READ_S + WRITER_STREAMING_WINDOW_S) == (
            JointSetpoint((0.0, 0.0), (1.0, 1.0)), False
        )

    def test_past_the_window_with_no_newer_setpoint_the_wheels_are_released(self, intake):
        _drive(intake)
        intake.base("india", FIRST_READ_S)

        assert intake.base("india", FIRST_READ_S + WRITER_STREAMING_WINDOW_S + 1e-3) == (None, True)
        assert intake.base("india", FIRST_READ_S + 1.0) == (None, False)

    def test_each_newer_setpoint_starts_the_window_again(self, intake):
        _drive(intake)
        intake.base("india", FIRST_READ_S)
        _drive(intake, FIRST_READ_S + 0.4)

        assert intake.base("india", FIRST_READ_S + 0.4)[0] is not None
        assert intake.base("india", FIRST_READ_S + 0.4 + WRITER_STREAMING_WINDOW_S)[0] is not None

    def test_delayed_motion_keeps_only_the_time_left_at_its_first_step(self, intake):
        _drive(intake, 0.0)
        assert intake.base("india", 0.4)[0] is not None
        assert intake.base("india", 0.5)[0] is not None
        _drive(intake, 0.0)
        assert intake.base("india", 0.500000001) == (None, True)

    @pytest.mark.parametrize(
        "stamp, now_s", [(0.0, 1.0), (1.1, 1.0), (-0.1, 0.0), (math.nan, 0.0)]
    )
    def test_an_invalid_age_at_the_first_step_drops_motion_permanently(
        self, intake, stamp, now_s
    ):
        _drive(intake, now_s)
        assert intake.base("india", now_s)[0] is not None
        _drive(intake, stamp, (0.0, 1.0))
        assert intake.base("india", now_s) == (None, True)
        assert intake.base("india", now_s + 0.1) == (None, False)

    @pytest.mark.parametrize("stamp", [0.0, 1.1])
    def test_a_late_or_future_stop_overrides_motion(self, intake, stamp):
        _drive(intake, 1.0)
        assert intake.base("india", 1.0)[0] is not None
        _drive(intake, stamp, (0.0, 0.0))
        assert intake.base("india", 1.0)[0].velocities == (0.0, 0.0)
        assert intake.base("india", 1.501) == (None, True)

    @pytest.mark.parametrize("rewind_engine", [True, False])
    @pytest.mark.parametrize("pending", [True, False])
    def test_either_clock_going_back_cancels_motion_until_a_fresh_write(
        self, rewind_engine, pending
    ):
        now_ns = 400_000_000
        intake = Setpoints(lambda s: (round(s * 1e9), now_ns))
        _drive(intake, 0.0)
        assert intake.base("india", 0.4)[0] is not None
        if pending:
            _drive(intake, 0.1)
        if not rewind_engine:
            now_ns = 300_000_000
        assert intake.base("india", 0.3 if rewind_engine else 0.4) == (None, True)
        now_ns = 400_000_000
        assert intake.base("india", 0.4) == (None, False)
        _drive(intake, 0.4)
        assert intake.base("india", 0.4)[0] is not None

    def test_engine_silence_expires_rates_on_a_paused_state_clock(self):
        intake = Setpoints(lambda s: (round(s * 1e9), 0))
        _drive(intake, 0.0)
        assert intake.base("india", 0.0)[0] is not None
        _drive(intake, 0.0, (-1.0, -1.0))
        assert intake.base("india", 0.1)[0].velocities == (-1.0, -1.0)
        assert intake.base("india", 0.6)[0] is not None
        assert intake.base("india", 0.600000001) == (None, True)

    def test_a_stop_needs_no_clock_and_new_motion_can_start_on_the_first_tick(self):
        now_ns = None
        intake = Setpoints(lambda s: (round(s * 1e9), now_ns))
        _drive(intake, 0.0, (0.0, 0.0))
        assert intake.base("india", 0.0)[0].velocities == (0.0, 0.0)
        now_ns = 1
        _drive(intake, 0.0)
        assert intake.base("india", 0.1)[0].velocities == (1.0, 1.0)

    def test_a_refresh_after_the_step_read_keeps_the_expiry_hold(self, intake):
        _drive(intake, 0.0)
        assert intake.base("india", 0.0)[0] is not None
        command, released = intake.base("india", 0.6)

        _drive(intake, 0.6, (-1.0, -1.0))
        assert command is None and released
        assert intake.base("india", 0.6) == (JointSetpoint((0.0, 0.0), (-1.0, -1.0)), False)
