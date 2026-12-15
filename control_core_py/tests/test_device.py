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


# The period of the device loops in the tests (s).
PERIOD_S = 0.01


class GivenSteps:
    """Blocking steps whose steps the test gives; `asked` counts the steps the thread asked
    for."""

    def __init__(self):
        self._given = threading.Semaphore(0)
        self._asking = threading.Condition()
        self._closed = False
        self.asked = 0
        # What the next step the test gives raises, when set.
        self.failure: Exception | None = None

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

    def next_step_blocking(self):
        with self._asking:
            self.asked += 1
            self._asking.notify_all()
        self._given.acquire()
        if self.failure is not None:
            raise self.failure
        if self._closed:
            self._given.release()


class FakeClock:
    """The machine's clock, or a simulated domain's with `domain`: the steps it makes are
    `given`, and `events` keeps when it made them. It refuses a period that is not above zero,
    as `PeppyClock.steps` does."""

    def __init__(self, events, domain=False):
        self.given = GivenSteps()
        self._events = events
        self._domain = domain

    def origin(self):
        return 0.0 if self._domain else None

    def steps(self, period_s):
        if not period_s > 0.0:
            raise ValueError(f"period_s must be above zero, got {period_s}")
        self._events.append(("steps", period_s))
        return self.given


class TickingLoop(device.DeviceThread):
    def __init__(
        self, hardware, first_read_error: Exception | None = None, period_s=PERIOD_S, domain=False
    ):
        self.events = []
        self.clock = FakeClock(self.events, domain)
        super().__init__(hardware, self.clock, period_s, thread_name="test-device")
        self.first_read_error = first_read_error
        self.ticked = 0

    def _verify_first_read(self):
        self.events.append("first read")
        if self.first_read_error is not None:
            raise self.first_read_error

    def _tick(self):
        self.ticked += 1

    def stop(self):
        self.clock.given.close()
        super().stop()


def test_start_runs_ticks_and_stop_disconnects():
    hardware = FakeHardware()
    loop = TickingLoop(hardware)
    loop.start()
    assert loop.ready()
    loop.clock.given.wait_asked(1)
    assert loop.ticked == 1
    loop.stop()
    assert hardware.disconnected
    assert not loop.ready()


def test_the_steps_start_after_the_first_read():
    loop = TickingLoop(FakeHardware())
    loop.start()
    assert loop.events == ["first read", ("steps", PERIOD_S)]
    loop.stop()


def test_each_step_gives_one_tick():
    loop = TickingLoop(FakeHardware())
    loop.start()
    # The first tick comes at bringup; each later one comes at a step.
    loop.clock.given.wait_asked(1)
    assert loop.ticked == 1
    loop.clock.given.give(2)
    loop.clock.given.wait_asked(3)
    assert loop.ticked == 3
    loop.stop()


def test_a_loop_ticks_at_the_wait_it_overrides():
    received = GivenSteps()

    class ReceivingLoop(TickingLoop):
        def _wait_for_next_tick(self):
            received.next_step_blocking()

    loop = ReceivingLoop(FakeHardware())
    loop.start()
    received.wait_asked(1)
    received.give(2)
    received.wait_asked(3)
    assert loop.ticked == 3
    assert loop.clock.given.asked == 0
    received.close()
    loop.stop()


def test_a_step_that_raises_ends_the_thread_and_releases_the_hardware(monkeypatch):
    raised = []
    monkeypatch.setattr(threading, "excepthook", lambda args: raised.append(args.exc_value))
    hardware = FakeHardware()
    loop = TickingLoop(hardware)
    loop.start()
    loop.clock.given.wait_asked(1)
    failure = RuntimeError("the steps of a simulated domain come at its ticks")
    loop.clock.given.failure = failure
    loop.clock.given.give()
    loop._thread.join(timeout=1.0)
    assert raised == [failure], "the step's error ends the thread"
    assert not loop.ready()
    assert hardware.disconnected


def test_a_clock_of_a_simulated_domain_fails_the_launch_and_releases_the_port():
    hardware = FakeHardware()
    loop = TickingLoop(hardware, domain=True)
    with pytest.raises(ValueError, match=r"PeppyClock\.wall\(\)"):
        loop.start()
    assert hardware.disconnected
    assert not loop.ready()
    assert ("steps", PERIOD_S) not in loop.events


def test_a_period_the_clock_refuses_fails_the_launch_and_releases_the_port():
    hardware = FakeHardware()
    loop = TickingLoop(hardware, period_s=0.0)
    with pytest.raises(ValueError, match="period_s"):
        loop.start()
    assert hardware.disconnected
    assert not loop.ready()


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
