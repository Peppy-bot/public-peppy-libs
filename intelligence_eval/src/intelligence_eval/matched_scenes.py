"""Which episodes of two runs ran the same scene, and how their judge
successes compare.

`intelligence-eval matched-scenes RUN_A RUN_B [--group manipulation]`

One episode id can get another layout (and instruction) in another run,
because the evaluator draws a new layout when the reach probe rejects one.
Two episodes match when their accepted layout attempt, instruction and
object placements are the same. Episodes with an infrastructure failure in
either run are left out. The comparison gives the judge successes of each
run, over all the episodes both runs have and over the matched ones, with
the exact McNemar test on the discordant pairs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .report import load_records


@dataclass(frozen=True)
class Pair:
    episode: str
    same_scene: bool
    success_a: bool
    success_b: bool
    attempt_a: int | None
    attempt_b: int | None
    same_instruction: bool


def scene_key(episode: dict) -> tuple:
    scenario = episode.get("scenario") or {}
    placements = scenario.get("placements") or scenario.get("objects") or {}
    return (scenario.get("attempt"), episode.get("instruction"), json.dumps(placements, sort_keys=True, default=str))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """The two-sided exact McNemar p-value of `only_a` and `only_b`
    discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def pairs(run_a: Path, run_b: Path, group: str | None = "manipulation") -> list[Pair]:
    """The episodes both runs have, of `group` (every group when empty),
    with no infrastructure failure in either run."""
    a = {record["episode_id"]: record for record in load_records(run_a)}
    b = {record["episode_id"]: record for record in load_records(run_b)}
    found = []
    for episode_id in sorted(set(a) & set(b)):
        ea, eb = a[episode_id], b[episode_id]
        if group and (ea.get("group") or "") != group:
            continue
        if ea.get("infrastructure_failure") or eb.get("infrastructure_failure"):
            continue
        found.append(
            Pair(
                episode=episode_id,
                same_scene=scene_key(ea) == scene_key(eb),
                success_a=bool((ea.get("judgement") or {}).get("success")),
                success_b=bool((eb.get("judgement") or {}).get("success")),
                attempt_a=(ea.get("scenario") or {}).get("attempt"),
                attempt_b=(eb.get("scenario") or {}).get("attempt"),
                same_instruction=ea.get("instruction") == eb.get("instruction"),
            )
        )
    return found


def comparison_lines(name_a: str, name_b: str, found: list[Pair]) -> list[str]:
    lines = []
    for name, subset in (("all", found), ("matched scenes", [pair for pair in found if pair.same_scene])):
        only_a = sum(1 for pair in subset if pair.success_a and not pair.success_b)
        only_b = sum(1 for pair in subset if pair.success_b and not pair.success_a)
        lines.append(
            f"{name}: n={len(subset)}; {name_a} {sum(pair.success_a for pair in subset)}, {name_b} {sum(pair.success_b for pair in subset)}; "
            f"only {name_a} {only_a}, only {name_b} {only_b}; exact McNemar p={mcnemar_exact(only_a, only_b):.3f}"
        )
    differing = [f"{pair.episode} (attempt {pair.attempt_a} vs {pair.attempt_b}{'' if pair.same_instruction else ', other instruction'})" for pair in found if not pair.same_scene]
    lines.append("differing scenes: " + (", ".join(differing) or "none"))
    return lines
