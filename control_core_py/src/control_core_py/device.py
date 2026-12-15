"""The hardware device-thread skeleton shared by serial-device nodes: the
thread lifecycle and latest-wins slots only; what a device reads and how it
calibrates belongs to its robot's description.

Serial I/O blocks, so one OS thread owns the bus for the process lifetime:
connect, the tick loop, and the shutdown release all run on it. The asyncio
side exchanges data through latest-wins slots under a lock, and never waits on
the thread.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod

from control_core_py.runtime import log

# Bringup budget: connect plus calibration verification plus the first read.
CONNECT_TIMEOUT_S = 15.0
# Shutdown budget for the device thread to finish its tick and disconnect.
JOIN_TIMEOUT_S = 5.0


class LatestSlot:
    """One latest-wins value with its arrival stamp, lock-guarded."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value = None
        self._stamp = 0.0

    def put(self, value) -> None:
        with self._lock:
            self._value = value
            self._stamp = time.monotonic()

    def fresh(self, timeout_s: float):
        with self._lock:
            if self._value is None or time.monotonic() - self._stamp > timeout_s:
                return None
            return self._value

    def get(self):
        with self._lock:
            return self._value


class DeviceThread(ABC):
    """Owns the hardware thread. Start blocks until bringup succeeds or
    raises, so a node that cannot serve never reports as launched. Bringup
    ends by making `clock.steps(period_s)` on the machine's clock,
    `PeppyClock.wall()`, so the steps start with the tick loop; a clock bound
    to a simulated domain, or a period the clock refuses, fails the launch.
    Between ticks the thread is in `_wait_for_next_tick()`, and it sees a stop
    once that returns."""

    stop_warning = "device thread did not stop cleanly"

    def __init__(self, hardware, clock, period_s: float, thread_name: str):
        self._hardware = hardware
        self._clock = clock
        self._period_s = period_s
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._bringup_error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name=thread_name, daemon=True)

    def start(self) -> None:
        self._thread.start()
        if not self._ready.wait(CONNECT_TIMEOUT_S):
            self.stop()
            raise RuntimeError(f"device bringup did not complete within {CONNECT_TIMEOUT_S}s")
        if self._bringup_error is not None:
            raise self._bringup_error

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=JOIN_TIMEOUT_S)
        if self._thread.is_alive():
            log(self.stop_warning)

    def ready(self) -> bool:
        return self._ready.is_set() and self._bringup_error is None and self._thread.is_alive()

    @abstractmethod
    def _verify_first_read(self) -> None:
        """One full read that raises on failure: a bus that cannot serve it
        must fail the launch, not report ready and stream nothing."""

    @abstractmethod
    def _tick(self) -> None:
        """One period of hardware work; must not raise."""

    def _wait_for_next_tick(self) -> None:
        """Wait for the next step of the machine's clock, within one period. A
        loop that ticks at what it receives overrides this."""
        self._steps.next_step_blocking()

    def _run(self) -> None:
        try:
            self._hardware.connect()
            self._verify_first_read()
            self._steps = self._wall_steps()
        except Exception as e:
            self._bringup_error = e
            # Connect may have claimed the port or enabled torque before the
            # failure; a failed launch must leave neither behind.
            self._disconnect("bringup cleanup failed")
            self._ready.set()
            return
        self._ready.set()

        try:
            while not self._stop.is_set():
                self._tick()
                self._wait_for_next_tick()
        finally:
            # A step that raises ends the thread, and the release runs on
            # that exit too.
            self._disconnect("disconnect failed")

    def _wall_steps(self):
        """The steps of `clock`, which reads the machine's clock: a domain's
        steps come at its ticks in the node's event loop, and a thread cannot
        block on them."""
        if self._clock.origin() is not None:
            raise ValueError(
                "a device thread steps on the machine's clock: pass PeppyClock.wall(), "
                "and keep the instance's clock for the node's event loop"
            )
        return self._clock.steps(self._period_s)

    def _disconnect(self, failure: str) -> None:
        """Release the hardware; a release that raises logs `failure` with
        its error."""
        try:
            self._hardware.disconnect()
        except Exception as e:
            log(f"{failure}: {e!r}")
