"""The lerobot device boundary: calibrated connect, the flat read and its
stamped sample, the hand-over of a sample to the event loop, and the
channel-name convention on either side of it."""

import asyncio
import time

import pytest

from so101 import device
from so101.units import GRIPPER_NAME, MOTOR_NAMES, NUM_JOINTS


# Bounds every wait for a capture: a hang guard.
TIMEOUT_S = 10.0


class FakeHardware:
    def __init__(self):
        self.positions = {name: float(i) for i, name in enumerate(MOTOR_NAMES)}

    def read_positions(self):
        return dict(self.positions)


def test_read_positions_validated_orders_and_splits():
    joints, gripper = device.read_positions_validated(FakeHardware())
    assert joints == tuple(float(i) for i in range(NUM_JOINTS))
    assert gripper == float(NUM_JOINTS)


def test_read_positions_validated_rejects_non_finite():
    hardware = FakeHardware()
    hardware.positions["elbow_flex"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        device.read_positions_validated(hardware)


def test_read_positions_validated_rejects_missing_motor():
    hardware = FakeHardware()
    del hardware.positions["gripper"]
    with pytest.raises(KeyError):
        device.read_positions_validated(hardware)


def test_read_position_sample_stamps_the_split_read_when_it_returns():
    before = time.monotonic()
    sample = device.read_position_sample(FakeHardware())
    after = time.monotonic()
    assert sample.positions_deg == tuple(float(i) for i in range(NUM_JOINTS))
    assert sample.gripper_percent == float(NUM_JOINTS)
    assert before <= sample.captured_monotonic <= after


def test_read_position_sample_raises_as_the_validated_read_does():
    hardware = FakeHardware()
    hardware.positions["elbow_flex"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        device.read_position_sample(hardware)


def test_a_capture_reaches_every_queue_stamped_with_the_time_at_the_capture():
    sample = device.read_position_sample(FakeHardware())
    times = iter((12.5, 13.5))

    async def scenario():
        queues = (asyncio.Queue(maxsize=2), asyncio.Queue(maxsize=2))
        hand_over = device.captures_into(
            asyncio.get_running_loop(), queues, lambda: next(times)
        )
        for _ in range(2):
            await asyncio.to_thread(hand_over, sample)
        return [
            [await asyncio.wait_for(queue.get(), TIMEOUT_S) for _ in range(2)] for queue in queues
        ]

    assert asyncio.run(scenario()) == [[(12.5, sample), (13.5, sample)]] * 2


def test_a_queue_with_no_room_keeps_its_newest_captures():
    sample = device.read_position_sample(FakeHardware())
    times = iter((1.0, 2.0, 3.0))

    async def scenario():
        queues = (asyncio.Queue(maxsize=1), asyncio.Queue(maxsize=2))
        hand_over = device.captures_into(
            asyncio.get_running_loop(), queues, lambda: next(times)
        )
        for _ in range(3):
            await asyncio.to_thread(hand_over, sample)
        # One turn of the loop runs every hand-over the thread left it.
        await asyncio.sleep(0)
        return [[queue.get_nowait()[0] for _ in range(queue.qsize())] for queue in queues]

    assert asyncio.run(scenario()) == [[3.0], [2.0, 3.0]]


def test_a_capture_before_the_clocks_first_tick_reaches_no_queue():
    def now():
        raise RuntimeError("the domain has not ticked")

    async def scenario():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue(maxsize=1)
        hand_over = device.captures_into(loop, (queue,), now)
        await asyncio.to_thread(hand_over, device.read_position_sample(FakeHardware()))
        # One turn of the loop runs every hand-over the thread left it.
        await asyncio.sleep(0)
        return queue.empty()

    assert asyncio.run(scenario())


def test_a_queue_of_no_maxsize_is_refused():
    with pytest.raises(ValueError, match="needs a maxsize"):
        device.captures_into(None, (asyncio.Queue(),), time.monotonic)


def test_a_capture_after_the_loop_closed_is_dropped():
    loop = asyncio.new_event_loop()
    loop.close()
    hand_over = device.captures_into(loop, (asyncio.Queue(maxsize=1),), time.monotonic)
    hand_over(device.read_position_sample(FakeHardware()))


class FakeRobot:
    def __init__(self, calibrated):
        self.is_calibrated = calibrated
        self.connect_calls = []
        self.disconnected = False

    def connect(self, calibrate):
        self.connect_calls.append(calibrate)

    def disconnect(self):
        self.disconnected = True


def test_connect_calibrated_never_enters_the_interactive_flow():
    robot = FakeRobot(calibrated=True)
    device.connect_calibrated(robot, "arm")
    assert robot.connect_calls == [False]


def test_uncalibrated_device_disconnects_and_fails_the_launch():
    robot = FakeRobot(calibrated=False)
    with pytest.raises(RuntimeError, match="calibration is missing"):
        device.connect_calibrated(robot, "arm")
    assert robot.disconnected


def test_lerobot_channel_names_round_trip_to_bare_motor_names():
    # lerobot keys position channels `<motor>.pos`; the wire and every
    # node-side map use the bare name, and this is the only place that knows.
    goals = {"shoulder_pan": 1.0, "gripper": 2.0}
    channels = device.position_channels(goals)
    assert channels == {"shoulder_pan.pos": 1.0, "gripper.pos": 2.0}
    assert device.motor_positions(channels) == goals


def test_a_channel_without_the_suffix_is_left_alone():
    # removesuffix is not a strip: a name lerobot did not decorate must not
    # lose characters that happen to match.
    assert device.motor_positions({"gripper": 1.0}) == {"gripper": 1.0}
    assert device.motor_positions({"pos": 1.0}) == {"pos": 1.0}


@pytest.mark.parametrize(
    "channels",
    [
        {"wrist_flex.pos": 1.0, "wrist_flex": 2.0},
        # Either order collides; neither may depend on which the dict visits
        # first.
        {"wrist_flex": 1.0, "wrist_flex.pos": 2.0},
        {GRIPPER_NAME: 1.0, f"{GRIPPER_NAME}.pos": 2.0},
    ],
)
def test_two_channels_naming_one_motor_are_refused(channels):
    # `.pos` stripping can collide; two readings for one joint cannot be
    # silently reduced to whichever the dict happened to visit last.
    with pytest.raises(ValueError):
        device.motor_positions(channels)
