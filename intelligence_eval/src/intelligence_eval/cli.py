"""`intelligence-eval`: run, validate and report the evaluation of the robot's task director.

    intelligence-eval run --suite dev|final|negative|unseen|all [--families T1,T2] [--seeds 0,1]
        --out DIR [--system brain|studio_workflow] [--robot-endpoint URL] [--options key=value ...]
        [--label NAME] [--batch N] [--studio-eval-bin PATH] [--studio-config PATH]
    intelligence-eval validate --suite dev [--families ...] [--seeds ...] [--out DIR] [--resume [--redo T2-s1,...]]
    intelligence-eval report --out DIR
    intelligence-eval compare RUN_DIR RUN_DIR ... [--out FILE.md]
    intelligence-eval full --batch N [--suite all] [--label L] [--families ...] [--seeds ...]
        [--options key=value ...] [--skip-baseline] [--skip-ablation] [--ablation-families T1,T2]
    intelligence-eval scenarios --suite dev [--families ...] [--seeds ...]
    intelligence-eval numbers RUN_DIR [--system NAME] [--json FILE] [--markdown FILE]
    intelligence-eval matched-scenes RUN_DIR RUN_DIR [--group NAME]
    intelligence-eval rejudge RUN_DIR [--out FILE.json]

`run --system brain` (the default) gives each instruction to the robot's
task director with `task_director.run` of the robots' MCP endpoint
robot_control (`--robot-endpoint`); `--options`
go to the task as its options (for example `mode=direct_tools` for the
direct-tools ablation, `max_wall_s=600`); the director refuses an unknown option
or a value of the wrong kind. `run --system studio_workflow` runs
each episode through the Studio Chat workflow baseline (`baseline`) with the
same world, instruction and `max_wall_s` budget, and never calls the director:
it runs on a launch of its own where robot alpha has no task director, and
refuses a robot that has one (`baseline.BASELINE_LAUNCH`).

`full` runs, on the episodes of one suite (`all` by default: the held-out
T1-T6 with T6's disruptions, the negatives and the unseen compositions): the
task director, the Studio Chat workflow baseline, and the direct-tools ablation
(`mode=direct_tools`) on the T1-T6 episodes, the baseline only where alpha has
no task director (else `full` records it as not run, and `run --system
studio_workflow` on the baseline's own launch and `compare` give it); then it
writes one summary.json
and summary.md under `<eval root>/<label>/`, each run in its own directory.

`numbers`, `matched-scenes` and `rejudge` analyse the records of runs
offline (see `run_numbers`, `matched_scenes` and `rejudge`).

`run` and `full` hold the simulation lock (`--sim-lock` or
`$INTELLIGENCE_EVAL_SIM_LOCK`) for each episode, `validate` for each scenario
(it saves its report after each; `--resume` runs only what is missing).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

import hashlib
from contextlib import AsyncExitStack

from .baseline import StudioConfig, director_refusal
from .camera import ROBOT_ENDPOINT
from .lock import lock_path
from .matched_scenes import comparison_lines, pairs
from .rejudge import rejudge_lines, rejudge_run
from .report import compare_markdown, full_markdown, full_summary, git_commit, write_summary
from .run_numbers import markdown as numbers_markdown
from .run_numbers import run_numbers
from .runner import DEFAULT_MAX_WALL_S, STOP, EpisodeConfig, now_iso, open_clients, run_suite
from .sim import SIM_ENDPOINT
from .suites import SUITES, default_eval_root, suite_episodes
from .task_client import TaskClient, TaskError
from .tasks import MANIPULATION_FAMILIES, generate

REPOSITORY = Path(__file__).resolve().parents[3]
# The robot of the scenarios.
ROBOT = EpisodeConfig.robot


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
    parser.add_argument("--episodes", help="comma-separated episode ids of the suite to keep, e.g. T2-s783084801 (the others are skipped)")
    parser.add_argument("--batch", type=int, default=1, help="held-out batch (final, negative, unseen, all)")
    parser.add_argument("--eval-root", type=Path, help="evaluation directory (default: intelligence-workspace/evaluation)")


def _live(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sim", default=SIM_ENDPOINT, help="simulation MCP endpoint (privileged, evaluator only)")
    parser.add_argument("--robot-endpoint", default=ROBOT_ENDPOINT, help="robot_control MCP endpoint: the robot's reads and its task director")
    parser.add_argument("--sim-lock", help="lock file held per scenario or episode (default $INTELLIGENCE_EVAL_SIM_LOCK)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="intelligence-eval", description="Trusted evaluation of the robot's task director (task_director on robot_control:v1).")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run episodes through the robot's task director and judge them")
    _common(run)
    _live(run)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--options", nargs="*", default=[], help="the director's task options, key=value")
    run.add_argument("--label", default="")
    run.add_argument("--system", choices=("brain", "studio_workflow"), default="brain", help="the system under test")
    run.add_argument("--studio-eval-bin", type=Path, help="the studio-chat eval program (default: <workspace>/baseline/platform/target/debug/eval)")
    run.add_argument("--studio-config", type=Path, help="its configuration (default: <workspace>/baseline/studio-chat.eval.json5)")
    run.add_argument("--layout-from", type=Path, help="a run directory: each episode uses the layout attempt that run accepted for it (same scene and instruction); the reach probe runs but does not reject")

    validate = commands.add_parser("validate", help="validate scenarios and judges in the simulation (no director)")
    _common(validate)
    _live(validate)
    validate.add_argument("--out", type=Path, help="report directory (default: <eval root>/validation/<suite>)")
    validate.add_argument("--resume", action="store_true", help="keep the scenarios that validation.json holds and run the rest")
    validate.add_argument("--redo", help="with --resume, scenarios to run again, e.g. T2-s1,T2-s2")

    report = commands.add_parser("report", help="re-aggregate a run's episodes into summary.json and summary.md")
    report.add_argument("--out", type=Path, required=True)

    compare = commands.add_parser("compare", help="put the summaries of runs side by side (for example the director and the baseline)")
    compare.add_argument("runs", nargs="+", type=Path, help="run directories, each with summary.json")
    compare.add_argument("--out", type=Path, help="markdown file to write (default: print)")

    full = commands.add_parser("full", help="the whole evaluation: the task director, the Studio Chat workflow baseline and direct-tools ablation, compared")
    _common(full)
    _live(full)
    full.set_defaults(suite="all")
    full.add_argument("--label", help="results go to <eval root>/<label>/ (default: full-<suite>-batch<N>-<time>)")
    full.add_argument("--options", nargs="*", default=[], help="the director's task options, key=value (the baseline takes max_wall_s alone)")
    full.add_argument("--skip-baseline", action="store_true", help="leave the Studio Chat workflow baseline out")
    full.add_argument("--skip-ablation", action="store_true", help="leave the direct-tools ablation out")
    full.add_argument("--ablation-families", help="families of the ablation (default: T1-T6 of the suite)")
    full.add_argument("--studio-eval-bin", type=Path)
    full.add_argument("--studio-config", type=Path)
    full.add_argument("--layout-from", type=Path, help="a run directory whose accepted layout attempts every system uses (see run --layout-from)")

    scenarios = commands.add_parser("scenarios", help="print the scenarios of a suite (instruction and layout)")
    _common(scenarios)

    numbers = commands.add_parser("numbers", help="model use, latencies, tool failures and recovery of each system of a run")
    numbers.add_argument("run", type=Path, help="a run directory of full (one directory per system) or of run (episodes/)")
    numbers.add_argument("--system", help="the system of a run directory that holds episodes/ itself (default: run)")
    numbers.add_argument("--json", type=Path, help="write the numbers as JSON")
    numbers.add_argument("--markdown", type=Path, help="write the markdown")

    matched = commands.add_parser("matched-scenes", help="compare the judge successes of two runs on the episodes that ran the same scene")
    matched.add_argument("runs", nargs=2, type=Path, help="two run directories, each with episodes/")
    matched.add_argument("--group", default="manipulation", help="the group of the episodes (empty: every group)")

    rejudge = commands.add_parser("rejudge", help="judge the stored episodes of a run again with the current judge")
    rejudge.add_argument("run", type=Path, help="a run directory with episodes/")
    rejudge.add_argument("--out", type=Path, help="write the rows as JSON")
    return parser


def no_model_refusal(state: dict, robot: str) -> str | None:
    """Why a run cannot start on a director whose `get_state` names no model
    provider: it refuses each task, so each episode would end an
    infrastructure failure. None when it has one."""
    if state.get("model_provider"):
        return None
    return (
        f"the task director of robot {robot} has no model provider and refuses each task: launch the stack with "
        "ANTHROPIC_API_KEY, or OPENAI_COMPATIBLE_API_BASE and OPENAI_COMPATIBLE_API_KEY"
    )


async def run_system(
    *,
    out: Path,
    episodes: list[tuple[str, int]],
    source: dict,
    system: str,
    options: dict,
    label: str,
    root: Path,
    brain_url: str,
    sim_endpoint: str,
    robot_endpoint: str,
    lock_file: str | None,
    studio_bin: Path | None = None,
    studio_config: Path | None = None,
    layout_from: Path | None = None,
) -> dict | None:
    """Run `episodes` through one system, write the run's frozen config and
    summary under `out`; the summary, or None when the system is not there."""
    out.mkdir(parents=True, exist_ok=True)
    frozen = {
        "label": label,
        **source,
        "episodes": [f"{family}-s{seed}" for family, seed in episodes],
        "system": system,
        "brain_url": brain_url,
        "options": options,
        "brain_commit": git_commit(REPOSITORY),
        "layout_from": str(layout_from) if layout_from else None,
        "started_at": now_iso(),
    }
    studio = None
    if system == "studio_workflow":
        workspace = root.parent
        studio = StudioConfig(
            eval_bin=studio_bin or workspace / "baseline" / "platform" / "target" / "debug" / "eval",
            config=studio_config or workspace / "baseline" / "studio-chat.eval.json5",
        )
        for path in (studio.eval_bin, studio.config):
            if not path.exists():
                print(f"the studio baseline needs {path}", file=sys.stderr)
                return None
        commit_file = studio.eval_bin.parents[2] / "COMMIT"
        frozen.update(
            brain_url=None,
            studio=studio.describe(),
            studio_config_sha256=hashlib.sha256(studio.config.read_bytes()).hexdigest(),
            platform_commit=commit_file.read_text().strip() if commit_file.exists() else None,
        )
    async with AsyncExitStack() as stack:
        brain = None
        if studio is None:
            brain = await stack.enter_async_context(TaskClient(brain_url))
            try:
                state = await brain.get_state(ROBOT)
            except TaskError as error:
                print(f"the task director of robot {ROBOT} does not answer: {error}", file=sys.stderr)
                return None
            refusal = no_model_refusal(state, ROBOT)
            if refusal is not None:
                print(refusal, file=sys.stderr)
                return None
            frozen["brain_health"] = {"endpoint": brain_url, "robot": ROBOT, **state}
        (out / "frozen_config.json").write_text(json.dumps(frozen, indent=1, default=str))
        sim, robot = open_clients(sim_endpoint, robot_endpoint)
        try:
            if studio is not None:
                try:
                    refusal = director_refusal(await robot.run_tool("robot.list", {}, deadline_s=30.0), ROBOT)
                except Exception as error:  # the stack does not answer: the episodes say so
                    refusal = None
                    print(f"the robots could not be listed before the baseline: {type(error).__name__}: {str(error)[:200]}", file=sys.stderr)
                if refusal is not None:
                    print(f"the studio baseline does not run: {refusal}", file=sys.stderr)
                    return None
            # The robot brain backend's models (vlm_router_brain), which the
            # Studio Chat workflows and the director's backend option call.
            try:
                frozen["robot_brain_model"] = await robot.run_tool("brain.get_model", {"robot": ROBOT}, deadline_s=30.0)
            except Exception as error:  # recorded, not fatal
                frozen["robot_brain_model"] = {"error": f"{type(error).__name__}: {str(error)[:200]}"}
            (out / "frozen_config.json").write_text(json.dumps(frozen, indent=1, default=str))
            config = EpisodeConfig(out=out, options=options, label=label, system=system, studio=studio, lock_file=lock_file, layout_from=layout_from)

            def progress(record: dict) -> None:
                judgement = record.get("judgement") or {}
                result = ((record.get("brain") or {}).get("result")) or {}
                print(f"[{label}] {record['episode_id']}: status={record['status']} agent={result.get('outcome')} judged={judgement.get('success')}", flush=True)

            await run_suite(episodes, config, sim=sim, robot=robot, brain=brain, on_episode=progress)
        finally:
            await sim.aclose()
            await robot.aclose()
    frozen["ended_at"] = now_iso()
    (out / "frozen_config.json").write_text(json.dumps(frozen, indent=1, default=str))
    summary = write_summary(out, frozen)
    print(f"summary: {out / 'summary.md'}")
    return summary


async def _run(args: argparse.Namespace) -> int:
    root = args.eval_root or default_eval_root()
    episodes, source = suite_episodes(args.suite, root=root, batch=args.batch, families=_list(args.families), seeds=_seeds(args.seeds), episodes=_list(args.episodes))
    summary = await run_system(
        out=args.out,
        episodes=episodes,
        source=source,
        system=args.system,
        options=parse_options(args.options),
        label=args.label or args.out.name,
        root=root,
        brain_url=args.robot_endpoint,
        sim_endpoint=args.sim,
        robot_endpoint=args.robot_endpoint,
        lock_file=lock_path(args.sim_lock),
        studio_bin=args.studio_eval_bin,
        studio_config=args.studio_config,
        layout_from=args.layout_from,
    )
    return 0 if summary is not None else 2


async def _full(args: argparse.Namespace) -> int:
    root = args.eval_root or default_eval_root()
    episodes, source = suite_episodes(args.suite, root=root, batch=args.batch, families=_list(args.families), seeds=_seeds(args.seeds), episodes=_list(args.episodes))
    label = args.label or f"full-{args.suite}-batch{args.batch}-{now_iso().replace(':', '').replace('+0000', 'Z')}"
    base = root / label
    if base.exists() and any(base.iterdir()):
        print(f"{base} holds results already; give another --label", file=sys.stderr)
        return 2
    base.mkdir(parents=True)
    options = parse_options(args.options)
    common = dict(source=source, root=root, brain_url=args.robot_endpoint, sim_endpoint=args.sim, robot_endpoint=args.robot_endpoint, lock_file=lock_path(args.sim_lock), layout_from=args.layout_from)
    plan = [("brain", "brain", episodes, options)]
    if not args.skip_baseline:
        plan.append(("studio_workflow", "studio_workflow", episodes, {"max_wall_s": options.get("max_wall_s", DEFAULT_MAX_WALL_S)}))
    if not args.skip_ablation:
        ablation_families = set(_list(args.ablation_families) or MANIPULATION_FAMILIES)
        plan.append(("direct_tools", "brain", [episode for episode in episodes if episode[0] in ablation_families], {**options, "mode": "direct_tools"}))
    summaries: list[tuple[str, dict]] = []
    skipped: dict[str, str] = {}
    for name, system, run_episodes, run_options in plan:
        if not run_episodes:
            skipped[name] = "no episodes"
            continue
        summary = await run_system(
            out=base / name,
            episodes=run_episodes,
            system=system,
            options=run_options,
            label=f"{label}/{name}",
            studio_bin=args.studio_eval_bin,
            studio_config=args.studio_config,
            **common,
        )
        if summary is None:
            skipped[name] = "the system was not there (see the log)"
            continue
        summaries.append((name, summary))
    combined = full_summary(label, source, summaries, skipped)
    (base / "summary.json").write_text(json.dumps(combined, indent=1, default=str))
    (base / "summary.md").write_text(full_markdown(combined, summaries))
    print(f"summary: {base / 'summary.md'}")
    return 0 if summaries else 2


async def _validate(args: argparse.Namespace) -> int:
    from .validate import validate

    root = args.eval_root or default_eval_root()
    episodes, _ = suite_episodes(args.suite, root=root, batch=args.batch, families=_list(args.families), seeds=_seeds(args.seeds), episodes=_list(args.episodes))
    out = args.out or root / "validation" / args.suite
    sim, robot = open_clients(args.sim, args.robot_endpoint)
    try:
        catalogue = await sim.catalogue()
        final_world = generate("T1", 0).world_text(catalogue)
        report = await validate(
            sim, robot, episodes, out, args.suite, final_world=final_world, lock_file=lock_path(args.sim_lock), resume=args.resume, redo=set(_list(args.redo) or [])
        )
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
    episodes, _ = suite_episodes(args.suite, families=_list(args.families), seeds=_seeds(args.seeds), episodes=_list(args.episodes))
    for family, seed in episodes:
        scenario = generate(family, seed)
        print(json.dumps({"id": scenario.scenario_id, "instruction": scenario.instruction, "placements": [p.to_dict() for p in scenario.placements], "check": scenario.check, "disruption": scenario.disruption}))
    return 0


def _numbers(args: argparse.Namespace) -> int:
    try:
        numbers = run_numbers(args.run, args.system)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    text = numbers_markdown(args.run.name, numbers)
    print(text)
    if args.markdown:
        args.markdown.write_text(text)
    if args.json:
        args.json.write_text(json.dumps(numbers, indent=1, default=str))
    return 0


def _matched_scenes(args: argparse.Namespace) -> int:
    run_a, run_b = args.runs
    print("\n".join(comparison_lines(run_a.name, run_b.name, pairs(run_a, run_b, args.group or None))))
    return 0


def _rejudge(args: argparse.Namespace) -> int:
    rows = rejudge_run(args.run)
    print("\n".join(rejudge_lines(rows)))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    return 0


OFFLINE_COMMANDS = {"numbers": _numbers, "matched-scenes": _matched_scenes, "rejudge": _rejudge}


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
    if args.command in OFFLINE_COMMANDS:
        return OFFLINE_COMMANDS[args.command](args)
    if args.command == "compare":
        text = compare_markdown([(run.name, json.loads((run / "summary.json").read_text())) for run in args.runs])
        if args.out:
            args.out.write_text(text)
            print(f"comparison: {args.out}")
        else:
            print(text)
        return 0
    # The first SIGTERM or SIGINT stops a live command after the episode in progress.
    STOP.install()
    if args.command == "run":
        return asyncio.run(_run(args))
    if args.command == "full":
        return asyncio.run(_full(args))
    return asyncio.run(_validate(args))


if __name__ == "__main__":
    sys.exit(main())
