"""An exclusive lock on the shared simulation.

Other clients (live robot tests, other evaluators) use the same Waldo
simulation. A live run of the evaluator holds an exclusive `flock` on a lock
file for its whole duration, so no other cooperating client applies worlds or
moves objects while it runs. The path comes from `--sim-lock` or
`$INTELLIGENCE_EVAL_SIM_LOCK`; without either, no lock is taken.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)
LOCK_ENV = "INTELLIGENCE_EVAL_SIM_LOCK"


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
