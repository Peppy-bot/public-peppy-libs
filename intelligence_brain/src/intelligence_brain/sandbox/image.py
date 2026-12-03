"""The worker's Apptainer image: where Apptainer is, and the SIF built from
`worker.def` on first use.

The SIF is cached as `worker-<sha256 of worker.def>.sif` in the cache directory
(`INTELLIGENCE_BRAIN_CACHE`, default `~/.cache/intelligence_brain`), so a
changed definition gets a new image. A file lock next to it keeps concurrent
builds from colliding: the first process builds, the others wait and reuse its
image. A build writes a temporary file and renames it into place, so a SIF in
the cache is always complete.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

WORKER_DEF = Path(__file__).with_name("worker.def")
DEFAULT_APPTAINER = Path.home() / ".peppy/tmp/apptainer-1.5.5-x86_64-nosuid/bin/apptainer"
BUILD_TIMEOUT_S = 1800.0


class SandboxUnavailable(RuntimeError):
    """The worker cannot run here: no Apptainer, or its image does not build."""


def find_apptainer(explicit: str | os.PathLike | None = None) -> str:
    """The Apptainer binary: `explicit`, else `INTELLIGENCE_BRAIN_APPTAINER`,
    else Peppy's Apptainer build (whose AppArmor profile allows the user
    namespaces the worker needs), else `apptainer` on PATH."""
    for candidate in (explicit, os.environ.get("INTELLIGENCE_BRAIN_APPTAINER")):
        if candidate:
            if not os.access(candidate, os.X_OK):
                raise SandboxUnavailable(f"Apptainer at {candidate} is not executable")
            return str(candidate)
    if os.access(DEFAULT_APPTAINER, os.X_OK):
        return str(DEFAULT_APPTAINER)
    found = shutil.which("apptainer")
    if found:
        return found
    raise SandboxUnavailable(
        f"no Apptainer: set INTELLIGENCE_BRAIN_APPTAINER, install Peppy's Apptainer at {DEFAULT_APPTAINER} "
        "or put apptainer on PATH"
    )


def minimal_env() -> dict[str, str]:
    """The environment Apptainer itself runs with: enough to find its own
    files, nothing of the host's secrets. (`--cleanenv` keeps the host's
    variables out of the container, but Apptainer still injects
    APPTAINERENV_* and SINGULARITYENV_* variables of its own environment.)"""
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": str(Path.home()),
        "LANG": "C.UTF-8",
    }
    for name in ("USER", "LOGNAME"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def cache_dir() -> Path:
    return Path(os.environ.get("INTELLIGENCE_BRAIN_CACHE") or Path.home() / ".cache/intelligence_brain")


def definition_digest(definition: Path = WORKER_DEF) -> str:
    return hashlib.sha256(definition.read_bytes()).hexdigest()


def worker_image_path(directory: Path | None = None, definition: Path = WORKER_DEF) -> Path:
    return (directory or cache_dir()) / f"worker-{definition_digest(definition)}.sif"


def ensure_worker_image(
    apptainer: str | os.PathLike | None = None,
    directory: Path | None = None,
    definition: Path = WORKER_DEF,
) -> Path:
    """The cached SIF of `definition`, built first when it is missing.

    Blocks while another process builds it. Raises `SandboxUnavailable` when
    the build fails, with the tail of Apptainer's output.
    """
    sif = worker_image_path(directory, definition)
    if sif.exists():
        return sif
    binary = find_apptainer(apptainer)
    sif.parent.mkdir(parents=True, exist_ok=True)
    lock_path = sif.with_suffix(".lock")
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if sif.exists():
            return sif
        partial = sif.with_suffix(f".{os.getpid()}.partial")
        log_path = sif.with_suffix(".build.log")
        try:
            with open(log_path, "wb") as log:
                completed = subprocess.run(
                    [binary, "build", "--fakeroot", "--force", str(partial), str(definition)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=minimal_env(),
                    timeout=BUILD_TIMEOUT_S,
                    check=False,
                )
            if completed.returncode != 0:
                tail = log_path.read_text(errors="replace")[-2000:]
                raise SandboxUnavailable(
                    f"building the worker image failed (exit {completed.returncode}); log {log_path}:\n{tail}"
                )
            os.replace(partial, sif)
        except subprocess.TimeoutExpired as error:
            raise SandboxUnavailable(f"building the worker image took longer than {BUILD_TIMEOUT_S} s") from error
        finally:
            if partial.exists():
                partial.unlink()
    return sif
