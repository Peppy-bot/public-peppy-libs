"""DeviceThread lifecycle and the two latest-wins holders."""

import threading
import time

import pytest

from control_core_py import device


class FakeHardware:
    def __init__(self):
        self.connected = False
        self.disconnected = False
        self.fail_connect: Exception | None = None

    def connect(self):
        if self.fail_connect is not None:
            raise self.fail_connect
        self.connected = True

    def disconnect(self):
        self.disconnected = True


class GivenSteps:
    """A blocking step source whose steps the test gives; `asked` counts the steps the thread
    asked for."""

    def __init__(self):
        self._given = threading.Semaphore(0)
        self._asking = threading.Condition()
        self._closed = False
        self.asked = 0

    def give(self, count=1):
        self._given.release(count)

    def close(self):
        """Give every step from now on at once, as a stopping thread's next step comes within
        its period."""
        self._closed = True
        self._given.release()

    def wait_asked(self, count):
        with self._asking:
            assert self._asking.wait_for(lambda: self.asked >= count, timeout=1.0)

    def next_step(self):
        with self._asking:
            self.asked += 1
            self._asking.notify_all()
        self._given.acquire()
        if self._closed:
            self._given.release()


class TickingLoop(device.DeviceThread):
    def __init__(self, hardware, first_read_error: Exception | None = None):
        self.steps = GivenSteps()
        super().__init__(hardware, next_step=self.steps.next_step, thread_name="test-device")
        self.first_read_error = first_read_error
        self.ticked = 0

    def _verify_first_read(self):
        if self.first_read_error is not None:
            raise self.first_read_error

    def _tick(self):
        self.ticked += 1

    def stop(self):
        self.steps.close()
        super().stop()


def test_start_runs_ticks_and_stop_disconnects():
    hardware = FakeHardware()
    loop = TickingLoop(hardware)
    loop.start()
    assert loop.ready()
    loop.steps.wait_asked(1)
    assert loop.ticked == 1
    loop.stop()
    assert hardware.disconnected
    assert not loop.ready()


def test_each_step_of_the_source_gives_one_tick():
    loop = TickingLoop(FakeHardware())
    loop.start()
    # The first tick comes at bringup; each later one comes at a step.
    loop.steps.wait_asked(1)
    assert loop.ticked == 1
    loop.steps.give(2)
    loop.steps.wait_asked(3)
    assert loop.ticked == 3
    loop.stop()


def test_failed_connect_raises_and_never_reports_ready():
    hardware = FakeHardware()
    hardware.fail_connect = OSError("no port")
    loop = TickingLoop(hardware)
    with pytest.raises(IOError):
        loop.start()
    assert not loop.ready()


def test_failed_first_read_disconnects_before_raising():
    hardware = FakeHardware()
    loop = TickingLoop(hardware, first_read_error=ValueError("short read"))
    with pytest.raises(ValueError):
        loop.start()
    # The port (and any torque enabled during connect) is released.
    assert hardware.disconnected


def test_latest_slot_freshness():
    slot = device.LatestSlot()
    assert slot.fresh(10.0) is None
    slot.put(41)
    assert slot.fresh(10.0) == 41
    assert slot.get() == 41
    time.sleep(0.02)
    assert slot.fresh(0.01) is None
