"""Suites and their seeds.

- `dev`: the development seeds of every family (`DEV_SEEDS`), open for
  debugging.
- `final`: the held-out seeds of T1 to T6, 5 per family (30 episodes).
- `negative`: the held-out seeds of the negative families, 2 per family.
- `unseen`: the held-out seeds of the unseen compositions, 2 per family.
- `all`: final, negative and unseen together.

Held-out seeds are drawn from a secret kept in the evaluator's private
directory (`<evaluation root>/private/holdout_secret.txt`, written once with
random bytes on first use) and a batch number: a fresh batch gives fresh
seeds and keeps the earlier batches' results meaningful. The seeds of a
batch are written to `private/holdout_batch<N>.json`; its SHA-256 goes into
each report's frozen configuration.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from pathlib import Path

from .tasks import FAMILIES, MANIPULATION_FAMILIES, NEGATIVE_FAMILIES, UNSEEN_FAMILIES

DEV_SEEDS: dict[str, list[int]] = {family: [0, 1, 2] for family in MANIPULATION_FAMILIES} | {family: [0, 1] for family in NEGATIVE_FAMILIES + UNSEEN_FAMILIES}
HELD_OUT_COUNT: dict[str, int] = {family: 5 for family in MANIPULATION_FAMILIES} | {family: 2 for family in NEGATIVE_FAMILIES + UNSEEN_FAMILIES}
SUITES = ("dev", "final", "negative", "unseen", "all")
SUITE_FAMILIES = {
    "dev": FAMILIES,
    "final": MANIPULATION_FAMILIES,
    "negative": NEGATIVE_FAMILIES,
    "unseen": UNSEEN_FAMILIES,
    "all": FAMILIES,
}
# Held-out seeds start here, so no held-out seed is a development seed.
HELD_OUT_BASE = 1_000_000


def default_eval_root() -> Path:
    """`$INTELLIGENCE_EVAL_ROOT`, else `intelligence-workspace/evaluation` of
    the first parent of this package or of the working directory that has one."""
    explicit = os.environ.get("INTELLIGENCE_EVAL_ROOT")
    if explicit:
        return Path(explicit)
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in start.parents:
            candidate = parent / "intelligence-workspace"
            if candidate.is_dir():
                return candidate / "evaluation"
    raise FileNotFoundError("no intelligence-workspace directory above this package or the working directory; set INTELLIGENCE_EVAL_ROOT")


def secret_path(root: Path) -> Path:
    return root / "private" / "holdout_secret.txt"


def load_secret(root: Path) -> str:
    path = secret_path(root)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_hex(32) + "\n")
        path.chmod(0o600)
    return path.read_text().strip()


def held_out_seed(secret: str, batch: int, family: str, index: int) -> int:
    digest = hashlib.sha256(f"{secret}:{batch}:{family}:{index}".encode()).digest()
    return HELD_OUT_BASE + int.from_bytes(digest[:4], "big") % 1_000_000_000


def held_out_seeds(secret: str, batch: int) -> dict[str, list[int]]:
    return {family: [held_out_seed(secret, batch, family, index) for index in range(HELD_OUT_COUNT[family])] for family in FAMILIES}


def held_out_file(root: Path, batch: int) -> Path:
    """The seeds file of a batch, written from the secret when missing."""
    path = root / "private" / f"holdout_batch{batch}.json"
    if not path.exists():
        seeds = held_out_seeds(load_secret(root), batch)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"batch": batch, "seeds": seeds}, indent=1) + "\n")
    return path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def suite_episodes(
    suite: str, *, root: Path | None = None, batch: int = 1, families: list[str] | None = None, seeds: list[int] | None = None, episodes: list[str] | None = None
) -> tuple[list[tuple[str, int]], dict]:
    """The (family, seed) episodes of a suite, and what the report needs to
    name them: the seeds file and its hash for held-out suites.

    `families` narrows the suite; `seeds` replaces the suite's seeds for
    every family it runs (for debugging); `episodes` keeps only those
    episode ids (`T2-s783084801`), each of which must be in the suite (for
    rerunning some episodes of a held-out batch)."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; one of {', '.join(SUITES)}")
    chosen = list(SUITE_FAMILIES[suite])
    if families:
        unknown = [family for family in families if family not in FAMILIES]
        if unknown:
            raise ValueError(f"unknown families {unknown}; known: {', '.join(FAMILIES)}")
        chosen = [family for family in chosen if family in families]
    source: dict = {"suite": suite}
    if seeds is not None:
        table = {family: list(seeds) for family in chosen}
        source["seeds"] = "explicit"
    elif suite == "dev":
        table = {family: DEV_SEEDS[family] for family in chosen}
        source["seeds"] = "dev"
    else:
        path = held_out_file(root or default_eval_root(), batch)
        all_seeds = json.loads(path.read_text())["seeds"]
        table = {family: all_seeds[family] for family in chosen}
        source.update(seeds="held-out", batch=batch, seeds_file=str(path), seeds_file_sha256=file_sha256(path))
    selected = [(family, seed) for family in chosen for seed in table[family]]
    if episodes is not None:
        known = {f"{family}-s{seed}" for family, seed in selected}
        missing = [episode for episode in episodes if episode not in known]
        if missing:
            raise ValueError(f"episodes not in the suite: {', '.join(missing)}")
        wanted = set(episodes)
        selected = [(family, seed) for family, seed in selected if f"{family}-s{seed}" in wanted]
        source["episodes"] = [f"{family}-s{seed}" for family, seed in selected]
    return selected, source
