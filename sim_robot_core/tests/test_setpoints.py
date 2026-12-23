"""The setpoints an engine takes on its driven slots: one position per joint, no velocities or one
per joint, every value a number the simulation holds; a gripper's opening and max effort; the
base's setpoint, which belongs to the pair it came on and drives its wheels for the window of its
leader's stream; and the intake that takes each setpoint a pair carries for its robot's part."""

from __future__ import annotations

import asyncio
import math
import re
from types import SimpleNamespace

import pytest
from control_core_py import runtime
from members import member, table
from robot_description_py import model

from sim_robot_core.models import shipped_entry
from sim_robot_core.pairs import ARMS, BASE_NAME, BASES, GRIPPERS, SLOTS, PairTable
from sim_robot_core.registry import Caller, Registry
from sim_robot_core.setpoints import (
    LEADER_STREAMING_WINDOW_S,
    MAX_VALUE,
    GripperSetpoint,
    JointSetpoint,
    Setpoints,
    _BaseSetpoints,
)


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
        """joint_link's leader of a velocity-mode follower always sends the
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
BASE_NODE = member("alpha_base_inst", BASE_NAME)


def _clocks(now_s: float) -> tuple[int, int]:
    now_ns = round(now_s * 1_000_000_000)
    return now_ns, now_ns


@pytest.fixture(name="bases")
def bases_fixture():
    """The members of the bases slot, which a test changes between two
    readings."""
    return [BASE_NODE]


@pytest.fixture(name="pairs")
def pairs_fixture(bases):
    return table(bases=bases)


class TestTheBasesSetpoint:
    def test_the_wheels_follow_the_latest_setpoint_of_their_pair(self, pairs):
        setpoints = _BaseSetpoints(_clocks)
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)
        assert setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S), "its first setpoint"
        assert not setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        assert setpoints.keep_paired(pairs) == []
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)

    def test_a_reading_that_finds_the_pair_gone_holds_the_wheels_at_rate_0(self, pairs, bases):
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        bases.clear()
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)
        assert setpoints.keep_paired(pairs) == [("alpha", BASE_NODE.info)]
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, True)
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)
        assert setpoints.keep_paired(pairs) == [], "a pair is named once"

    def test_a_pair_that_ends_after_its_setpoint_was_dropped_is_named_and_releases_nothing(
        self, pairs, bases
    ):
        """The leader's window released the wheels, and later its pair ends:
        the reading names the pair, and the wheels, held already, are not
        released again."""
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)
        expired_s = FIRST_READ_S + LEADER_STREAMING_WINDOW_S + 1e-3
        assert setpoints.latest("alpha", expired_s) == (None, True)
        assert setpoints.keep_paired(pairs) == [], "the pair still stands"

        bases.clear()
        assert setpoints.keep_paired(pairs) == [("alpha", BASE_NODE.info)]
        assert setpoints.latest("alpha", expired_s) == (None, False)
        assert setpoints.keep_paired(pairs) == [], "once"

    def test_a_base_set_down_keeps_its_leader_until_its_pair_ends(self, pairs, bases):
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        setpoints.set_down("alpha")
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)

        bases.clear()
        assert setpoints.keep_paired(pairs) == [("alpha", BASE_NODE.info)]
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)

    def test_a_pair_whose_leader_never_sent_is_not_named(self, pairs, bases):
        """Two pairs end in one reading: the one whose leader sent is named,
        and the one whose leader never sent is not."""
        bases.append(member("bravo_base_inst", BASE_NAME, copy="bravo"))
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        assert setpoints.keep_paired(pairs) == [], "both pairs stand"

        bases.clear()
        assert setpoints.keep_paired(pairs) == [("alpha", BASE_NODE.info)]

    @pytest.mark.parametrize("read_while_gone", [True, False])
    def test_a_pair_that_comes_back_drives_nothing_until_its_leader_sends(
        self, pairs, bases, read_while_gone
    ):
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        # The base node came back on another core node between two readings,
        # on a pair of its own.
        again = member("alpha_base_inst", BASE_NAME, core_node="sim17")
        bases[:] = [again]
        assert setpoints.keep_paired(pairs) == [("alpha", BASE_NODE.info)]
        if read_while_gone:
            assert setpoints.latest("alpha", FIRST_READ_S) == (None, True)
        assert setpoints.put("alpha", again.info, DRIVE, FIRST_READ_S), "its first setpoint"
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)
        assert setpoints.keep_paired(pairs) == []
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)

    def test_a_robot_that_left_drives_nothing(self):
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        setpoints.keep_paired(table())
        setpoints.forget("alpha")
        assert setpoints.latest("alpha", FIRST_READ_S) == (None, False)

    def test_a_setpoint_put_while_the_pairs_are_read_is_kept(self):
        """A new leader pairs and sends while a reading finds the old pair
        gone: its setpoint came on the pair the slot holds, so it drives."""
        setpoints = _BaseSetpoints(_clocks)
        setpoints.put("alpha", BASE_NODE.info, DRIVE, FIRST_READ_S)
        leader = member("alpha_base_inst", BASE_NAME, core_node="sim17")

        def bases_while_the_leader_sends():
            setpoints.put("alpha", leader.info, DRIVE, FIRST_READ_S)
            return ()

        pairs = PairTable(
            {slot: bases_while_the_leader_sends if slot == BASES else tuple for slot in SLOTS},
            lambda: None,
        )
        assert setpoints.keep_paired(pairs) == []
        assert setpoints.latest("alpha", FIRST_READ_S) == (DRIVE, False)


class _Subscription:
    """A slot's setpoint subscription: hands over each arrival, in order,
    then ends."""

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


ARM_NODE = member("alpha_backbone_inst", "arm")
GRIPPER_NODE = member("alpha_backbone_inst", "gripper")
INDIA_BASE = member("india_base_inst", BASE_NAME, copy="india")


def _intake(clocks=_clocks, **members) -> Setpoints:
    """The setpoints of an SO-101 standing as alpha and a botshare base as
    india, the slots holding `members`, by slot, as `table` reads them."""
    robots = Registry()
    for name, robot_model in (("alpha", "so101"), ("india", "botshare_base")):
        entry = shipped_entry(robot_model, model(robot_model).description())
        robots.admit(name, entry, Caller("sim16", f"{name}_init"))
    return Setpoints(table(**members), robots, clocks)


@pytest.fixture(name="intake")
def intake_fixture():
    return _intake(arms=[ARM_NODE], grippers=[GRIPPER_NODE], bases=[INDIA_BASE])


def _joints(sender, positions, velocities=(), timestamp=FIRST_READ_S):
    return sender.info, SimpleNamespace(
        positions=list(positions), velocities=list(velocities), timestamp=timestamp
    )


def _opening(sender, opening, max_effort=0.0):
    return sender.info, SimpleNamespace(opening=opening, max_effort=max_effort)


def _consume(intake: Setpoints, slot: str, *arrivals) -> None:
    async def subscribe():
        return _Subscription(arrivals)

    asyncio.run(intake.consume(slot, subscribe, _Token()))


class TestTheIntake:
    def test_each_part_takes_the_latest_setpoint_of_its_own_pair(self, intake):
        _consume(intake, ARMS, _joints(ARM_NODE, [0.1] * 5), _joints(ARM_NODE, [0.2] * 5, [1.0] * 5))
        _consume(intake, GRIPPERS, _opening(GRIPPER_NODE, 0.75, 2.0))
        _consume(intake, BASES, _joints(INDIA_BASE, [0.0, 0.0], [1.0, 1.5]))

        assert intake.arm("alpha", "arm") == JointSetpoint((0.2,) * 5, (1.0,) * 5)
        assert intake.gripper("alpha", "gripper") == GripperSetpoint(0.75, 2.0)
        assert intake.base("india", FIRST_READ_S) == (JointSetpoint((0.0, 0.0), (1.0, 1.5)), False)

    def test_a_part_the_model_lacks_a_robot_the_scene_lacks_and_a_peer_no_slot_holds_drive_nothing(self):
        alpha_base = member("alpha_base_inst", BASE_NAME)
        india_gripper = member("india_backbone_inst", "gripper", copy="india")
        bravo_arm = member("bravo_backbone_inst", "arm", copy="bravo")
        intake = _intake(arms=[bravo_arm], grippers=[india_gripper], bases=[alpha_base])

        _consume(intake, BASES, _joints(alpha_base, [0.0, 0.0], [1.0, 1.0]))
        _consume(intake, GRIPPERS, _opening(india_gripper, 0.5))
        _consume(intake, ARMS, _joints(bravo_arm, [0.1] * 5), _joints(ARM_NODE, [0.1] * 5))

        assert intake.base("alpha", FIRST_READ_S) == (None, False)
        assert intake.gripper("india", "gripper") is None
        assert intake.arm("bravo", "arm") is None
        assert intake.arm("alpha", "arm") is None

    def test_a_part_whose_setpoints_do_not_fit_is_logged_once_until_one_fits(self, intake, caplog):
        unfit = _joints(INDIA_BASE, [0.0], [1.0])
        with caplog.at_level("WARNING"):
            _consume(intake, BASES, unfit, unfit, _joints(INDIA_BASE, [0.0, 0.0], [1.0, 1.0]), unfit)

        dropped = [record.getMessage() for record in caplog.records if "dropping" in record.getMessage()]
        assert dropped == [
            "dropping the setpoints for 'india' base until one fits: it has 2 wheels, and the command "
            "carries 1 positions"
        ] * 2
        assert intake.base("india", FIRST_READ_S) == (JointSetpoint((0.0, 0.0), (1.0, 1.0)), False)

    def test_a_gripper_setpoint_the_parse_refuses_is_logged_as_a_joint_one_is(self, intake, caplog):
        with caplog.at_level("WARNING"):
            _consume(intake, GRIPPERS, _opening(GRIPPER_NODE, math.nan), _opening(GRIPPER_NODE, math.nan))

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

        async def subscribe():
            return FailingTwiceThenClosed()

        with caplog.at_level("WARNING", logger="sim_robot_core.setpoints"):
            asyncio.run(intake.consume(BASES, subscribe, _Token()))

        assert [record.getMessage() for record in caplog.records] == [
            "bases setpoints receive error: RuntimeError('a frame that does not read'); suppressing repeats"
        ]

    def test_a_base_whose_pair_is_gone_holds_where_it_stands(self):
        bases = [INDIA_BASE]
        intake = _intake(bases=bases)
        _consume(intake, BASES, _joints(INDIA_BASE, [0.0, 0.0], [1.0, 1.0]))

        bases.clear()
        intake.keep_paired_bases()

        assert intake.base("india", FIRST_READ_S) == (None, True)

    @pytest.mark.parametrize("released_first", [False, True], ids=["driving", "released"])
    def test_the_end_of_a_base_pair_is_logged_once_naming_its_leader(self, caplog, released_first):
        """In Waldo's words, whether the wheels still followed the leader or
        its window had released them."""
        bases = [INDIA_BASE]
        intake = _intake(bases=bases)
        _drive(intake)
        if released_first:
            intake.base("india", FIRST_READ_S)
            intake.base("india", FIRST_READ_S + LEADER_STREAMING_WINDOW_S + 1e-3)

        bases.clear()
        with caplog.at_level("INFO", logger="sim_robot_core.setpoints"):
            intake.keep_paired_bases()
            intake.keep_paired_bases()

        assert [record.getMessage() for record in caplog.records] == [
            "the base pair of robot 'india' with 'india_base_inst' on core node 'sim16' is gone: "
            "its wheels hold where they stand"
        ]

    def test_a_base_set_down_drives_nothing_until_its_leader_sends(self, intake):
        _consume(intake, BASES, _joints(INDIA_BASE, [0.0, 0.0], [1.0, 1.0]))

        intake.drop_base("india")
        assert intake.base("india", FIRST_READ_S) == (None, False)
        _consume(intake, BASES, _joints(INDIA_BASE, [0.0, 0.0], [0.5, 0.5]))
        assert intake.base("india", FIRST_READ_S) == (JointSetpoint((0.0, 0.0), (0.5, 0.5)), False)

    def test_a_robot_that_joins_again_under_a_name_is_told_of_its_own_refusals(self, intake, caplog):
        """The log names a part once until one of its setpoints fits, for the
        robot that sent them: one that left takes its refusals with it."""
        unfit = _joints(INDIA_BASE, [0.0], [1.0])
        with caplog.at_level("WARNING"):
            _consume(intake, BASES, unfit)
            intake.forget("india")
            _consume(intake, BASES, unfit)

        dropped = [record.getMessage() for record in caplog.records if "dropping" in record.getMessage()]
        assert len(dropped) == 2

    def test_a_robot_that_left_takes_every_setpoint_with_it(self, intake):
        _consume(intake, ARMS, _joints(ARM_NODE, [0.1] * 5))
        _consume(intake, GRIPPERS, _opening(GRIPPER_NODE, 0.5))
        _consume(intake, BASES, _joints(INDIA_BASE, [0.0, 0.0], [1.0, 1.0]))

        intake.forget("alpha")
        intake.forget("india")

        assert (intake.arm("alpha", "arm"), intake.gripper("alpha", "gripper")) == (None, None)
        assert intake.base("india", FIRST_READ_S) == (None, False)


def _drive(intake: Setpoints, stamp: float = FIRST_READ_S, rates=(1.0, 1.0)) -> None:
    """Hands india's base one setpoint on its pair."""
    _consume(intake, BASES, _joints(INDIA_BASE, [0.0, 0.0], rates, stamp))


class TestTheLeadersWindow:
    """joint_link's age and silence limits at each engine step."""

    def test_an_undelayed_setpoint_remains_valid_through_the_full_window(self, intake):
        _drive(intake)

        assert intake.base("india", FIRST_READ_S)[0] is not None
        assert intake.base("india", FIRST_READ_S + LEADER_STREAMING_WINDOW_S) == (
            JointSetpoint((0.0, 0.0), (1.0, 1.0)), False
        )

    def test_past_the_window_with_no_newer_setpoint_the_wheels_are_released(self, intake):
        _drive(intake)
        intake.base("india", FIRST_READ_S)

        assert intake.base("india", FIRST_READ_S + LEADER_STREAMING_WINDOW_S + 1e-3) == (None, True)
        assert intake.base("india", FIRST_READ_S + 1.0) == (None, False)

    def test_each_newer_setpoint_starts_the_window_again(self, intake):
        _drive(intake)
        intake.base("india", FIRST_READ_S)
        _drive(intake, FIRST_READ_S + 0.4)

        assert intake.base("india", FIRST_READ_S + 0.4)[0] is not None
        assert intake.base("india", FIRST_READ_S + 0.4 + LEADER_STREAMING_WINDOW_S)[0] is not None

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
        intake = _intake(clocks=lambda s: (round(s * 1e9), now_ns), bases=[INDIA_BASE])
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
        intake = _intake(clocks=lambda s: (round(s * 1e9), 0), bases=[INDIA_BASE])
        _drive(intake, 0.0)
        assert intake.base("india", 0.0)[0] is not None
        _drive(intake, 0.0, (-1.0, -1.0))
        assert intake.base("india", 0.1)[0].velocities == (-1.0, -1.0)
        assert intake.base("india", 0.6)[0] is not None
        assert intake.base("india", 0.600000001) == (None, True)

    def test_a_stop_needs_no_clock_and_new_motion_can_start_on_the_first_tick(self):
        now_ns = None
        intake = _intake(clocks=lambda s: (round(s * 1e9), now_ns), bases=[INDIA_BASE])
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
