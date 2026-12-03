"""`intelligence-eval`: run, validate and report the Brain's evaluation.

    intelligence-eval run --suite dev|final|negative|unseen|all [--families T1,T2] [--seeds 0,1]
        --out DIR [--system brain|studio_workflow] [--brain URL] [--options key=value ...]
        [--label NAME] [--batch N] [--studio-eval-bin PATH] [--studio-config PATH]
    intelligence-eval validate --suite dev [--families ...] [--seeds ...] [--out DIR]
    intelligence-eval report --out DIR
    intelligence-eval compare RUN_DIR RUN_DIR ... [--out FILE.md]
    intelligence-eval scenarios --suite dev [--families ...] [--seeds ...]

`run --system brain` (the default) gives each instruction to the Brain's task
service; `--options` go to the task (for example `mode=direct_tools` for the
direct-tools ablation, `max_wall_s=600`). `run --system studio_workflow` runs
each episode through the Studio Chat workflow baseline (`baseline`) with the
same world, instruction and `max_wall_s` budget, and never calls the Brain.

`run` and `validate` hold the simulation lock (`--sim-lock` or
`$INTELLIGENCE_EVAL_SIM_LOCK`) for their whole duration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import hashlib
from contextlib import AsyncExitStack

from .baseline import StudioConfig
from .brain_client import BRAIN_URL, BrainClient, BrainError
from .camera import ROBOT_ENDPOINT
from .lock import lock_path, sim_lock
from .report import compare_markdown, git_commit, write_summary
from .runner import EpisodeConfig, now_iso, open_clients, run_suite
from .sim import SIM_ENDPOINT
from .suites import SUITES, default_eval_root, suite_episodes
from .tasks import generate

REPOSITORY = Path(__file__).resolve().parents[3]


def parse_options(pairs: list[str]) -> dict:
    """`key=value` pairs; a value that parses as JSON is that value, any other is a string."""
    options = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key:
            raise argparse.ArgumentTypeError(f"--options takes key=value, not {pair!r}")
        try:
            options[key] = json.loads(value)
        except ValueError:
            options[key] = value
    return options


def _list(text: str | None) -> list[str] | None:
    return None if not text else [item.strip() for item in text.split(",") if item.strip()]


def _seeds(text: str | None) -> list[int] | None:
    items = _list(text)
    return None if items is None else [int(item) for item in items]


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", choices=SUITES, default="dev")
    parser.add_argument("--families", help="comma-separated families, e.g. T1,T2")
    parser.add_argument("--seeds", help="comma-separated seeds that replace the suite's seeds")
    parser.add_argument("--batch", type=int, default=1, help="held-out batch (final, negative, unseen, all)")
    parser.add_argument("--eval-root", type=Path, help="evaluation directory (default: intelligence-workspace/evaluation)")


def _live(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sim", default=SIM_ENDPOINT, help="simulation MCP endpoint (privileged, evaluator only)")
    parser.add_argument("--robot-endpoint", default=ROBOT_ENDPOINT, help="robot_control MCP endpoint (read only)")
    parser.add_argument("--sim-lock", help="lock file held for the whole run (default $INTELLIGENCE_EVAL_SIM_LOCK)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="intelligence-eval", description="Trusted evaluation of the Real-time Intelligence Brain.")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run episodes through the Brain's task service and judge them")
    _common(run)
    _live(run)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--brain", default=BRAIN_URL)
    run.add_argument("--options", nargs="*", default=[], help="Brain task options, key=value")
    run.add_argument("--label", default="")
    run.add_argument("--system", choices=("brain", "studio_workflow"), default="brain", help="the system under test")
    run.add_argument("--studio-eval-bin", type=Path, help="the studio-chat eval program (default: <workspace>/baseline/platform/target/debug/eval)")
    run.add_argument("--studio-config", type=Path, help="its configuration (default: <workspace>/baseline/studio-chat.eval.json5)")

    validate = commands.add_parser("validate", help="validate scenarios and judges in the simulation (no Brain)")
    _common(validate)
    _live(validate)
    validate.add_argument("--out", type=Path, help="report directory (default: <eval root>/validation/<suite>)")

    report = commands.add_parser("report", help="re-aggregate a run's episodes into summary.json and summary.md")
    report.add_argument("--out", type=Path, required=True)

    compare = commands.add_parser("compare", help="put the summaries of runs side by side (for example Brain and baseline)")
    compare.add_argument("runs", nargs="+", type=Path, help="run directories, each with summary.json")
    compare.add_argument("--out", type=Path, help="markdown file to write (default: print)")

    scenarios = commands.add_parser("scenarios", help="print the scenarios of a suite (instruction and layout)")
    _common(scenarios)
    return parser


async def _run(args: argparse.Namespace) -> int:
    root = args.eval_root or default_eval_root()
    episodes, source = suite_episodes(args.suite, root=root, batch=args.batch, families=_list(args.families), seeds=_seeds(args.seeds))
    options = parse_options(args.options)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    frozen = {
        "label": args.label or out.name,
        **source,
        "episodes": [f"{family}-s{seed}" for family, seed in episodes],
        "brain_url": args.brain,
        "options": options,
        "brain_commit": git_commit(REPOSITORY),
        "started_at": now_iso(),
    }
    studio = None
    if args.system == "studio_workflow":
        workspace = root.parent
        studio = StudioConfig(
            eval_bin=args.studio_eval_bin or workspace / "baseline" / "platform" / "target" / "debug" / "eval",
            config=args.studio_config or workspace / "baseline" / "studio-chat.eval.json5",
        )
        for path in (studio.eval_bin, studio.config):
            if not path.exists():
                print(f"the studio baseline needs {path}", file=sys.stderr)
                return 2
        if "intelligence_brain" in studio.config.read_text():
            # A config that names the Brain lets the robot session hand tasks to it.
            print(f"{studio.config} names the intelligence Brain; the baseline must not use it", file=sys.stderr)
            return 2
        commit_file = studio.eval_bin.parents[2] / "COMMIT"
        frozen.update(
            system="studio_workflow",
            brain_url=None,
            studio=studio.describe(),
            studio_config_sha256=hashlib.sha256(studio.config.read_bytes()).hexdigest(),
            platform_commit=commit_file.read_text().strip() if commit_file.exists() else None,
        )
    else:
        frozen["system"] = "brain"
    token = os.environ.get("BRAIN_SERVICE_TOKEN") or None
    async with AsyncExitStack() as stack:
        brain = None
        if studio is None:
            brain = await stack.enter_async_context(BrainClient(args.brain, token=token))
            try:
                frozen["brain_health"] = await brain.health()
            except BrainError as error:
                print(f"the Brain service does not answer: {error}", file=sys.stderr)
                return 2
        (out / "frozen_config.json").write_text(json.dumps(frozen, indent=1, default=str))
        sim, robot = open_clients(args.sim, args.robot_endpoint)
        try:
            config = EpisodeConfig(out=out, options=options, label=frozen["label"], system=args.system, studio=studio)

            def progress(record: dict) -> None:
                judgement = record.get("judgement") or {}
                result = ((record.get("brain") or {}).get("result")) or {}
                print(f"{record['episode_id']}: status={record['status']} agent={result.get('outcome')} judged={judgement.get('success')}", flush=True)

            await run_suite(episodes, config, sim=sim, robot=robot, brain=brain, on_episode=progress)
        finally:
            await sim.aclose()
            await robot.aclose()
    frozen["ended_at"] = now_iso()
    (out / "frozen_config.json").write_text(json.dumps(frozen, indent=1, default=str))
    write_summary(out, frozen)
    print(f"summary: {out / 'summary.md'}")
    return 0


async def _validate(args: argparse.Namespace) -> int:
    from .validate import validate

    root = args.eval_root or default_eval_root()
    episodes, _ = suite_episodes(args.suite, root=root, batch=args.batch, families=_list(args.families), seeds=_seeds(args.seeds))
    out = args.out or root / "validation" / args.suite
    sim, robot = open_clients(args.sim, args.robot_endpoint)
    try:
        catalogue = await sim.catalogue()
        final_world = generate("T1", 0).world_text(catalogue)
        report = await validate(sim, robot, episodes, out, args.suite, final_world=final_world)
    finally:
        await sim.aclose()
        await robot.aclose()
    print(json.dumps(report["totals"]))
    print(f"report: {out / 'validation.md'}")
    return 0


def _scenarios(args: argparse.Namespace) -> int:
    if args.suite != "dev" and args.seeds is None:
        print("scenarios prints development scenarios only; held-out scenarios stay in the evaluator's records", file=sys.stderr)
        return 2
    episodes, _ = suite_episodes(args.suite, families=_list(args.families), seeds=_seeds(args.seeds))
    for family, seed in episodes:
        scenario = generate(family, seed)
        print(json.dumps({"id": scenario.scenario_id, "instruction": scenario.instruction, "placements": [p.to_dict() for p in scenario.placements], "check": scenario.check, "disruption": scenario.disruption}))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    if args.command == "report":
        frozen_path = args.out / "frozen_config.json"
        frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else {"label": args.out.name}
        write_summary(args.out, frozen)
        print(f"summary: {args.out / 'summary.md'}")
        return 0
    if args.command == "scenarios":
        return _scenarios(args)
    if args.command == "compare":
        text = compare_markdown([(run.name, json.loads((run / "summary.json").read_text())) for run in args.runs])
        if args.out:
            args.out.write_text(text)
            print(f"comparison: {args.out}")
        else:
            print(text)
        return 0
    with sim_lock(lock_path(args.sim_lock)):
        if args.command == "run":
            return asyncio.run(_run(args))
        return asyncio.run(_validate(args))


if __name__ == "__main__":
    sys.exit(main())
