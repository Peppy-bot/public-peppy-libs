"""An exclusive lock on the shared simulation.

Other clients (live robot tests, other evaluators) use the same Waldo
simulation. `run` and `full` hold an exclusive `flock` on a lock file for
each episode (`episode_lock`), from the world's apply to the judge's last
snapshot, and `validate` for each scenario, so other clients can work between
episodes but never inside one. `sim_lock` holds it around a block of
synchronous code (one-off scripts). The path comes
from `--sim-lock` or `$INTELLIGENCE_EVAL_SIM_LOCK`; without either, no lock is
taken.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import logging
import os
from pathlib import Path
from typing import AsyncIterator, Iterator

log = logging.getLogger(__name__)
LOCK_ENV = "INTELLIGENCE_EVAL_SIM_LOCK"
HANDOVER_S = 3.0


def lock_path(explicit: str | None) -> str | None:
    return explicit or os.environ.get(LOCK_ENV) or None


@contextlib.contextmanager
def sim_lock(path: str | None) -> Iterator[str | None]:
    if not path:
        yield None
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.warning("waiting for the simulation lock %s", path)
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield path
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextlib.asynccontextmanager
async def episode_lock(path: str | None) -> AsyncIterator[str | None]:
    """`sim_lock` for async code: waits for the lock in a thread."""
    if not path:
        yield None
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.warning("waiting for the simulation lock %s", path)
            await asyncio.to_thread(fcntl.flock, handle, fcntl.LOCK_EX)
        try:
            yield path
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    # Give a client that waits for the lock the time to take it before this
    # process asks for it again.
    await asyncio.sleep(HANDOVER_S)
