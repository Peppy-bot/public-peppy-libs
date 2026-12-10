"""`intelligence-brain`: run the Brain service, run one task, list the operations.

    intelligence-brain serve [--port 8910] [--runs DIR]
    intelligence-brain run "put the apple on the plate" [--robot alpha] [--option key=value ...]
    intelligence-brain ops

Every command first fills the environment of this process (only) from the
`KEY=value` lines of every `~/.config/peppy/*.env` file: each variable those
files name that is not set already, the model key and every other one. The
model key is then read from the environment (`STUDIO_CHAT_ANTHROPIC_API_KEY` or
`ANTHROPIC_API_KEY`). No value of those files is printed or written.

`INTELLIGENCE_BRAIN_BACKEND=off` (with `INTELLIGENCE_BRAIN_BACKEND_REASON`)
withholds the robot's existing Peppy brain backend from every task of `serve`
and `run`; a task's `brain_backend` option overrides it.

With `--lease-url` or `BRAIN_LEASE_URL` (the stack's `brain_lease` node, for
example `http://127.0.0.1:8911`), each task holds the robot's lease for its
whole run; `--no-lease` runs without it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from pathlib import Path

DEFAULT_RUNS = Path(os.environ.get("BRAIN_RUNS_DIR", str(Path.home() / "workspace/peppy/intelligence-workspace/runs")))
ENV_DIR = Path.home() / ".config/peppy"


def load_env_files(directory: Path = ENV_DIR) -> list[str]:
    """Fill unset variables from `directory/*.env`; returns the variable names set."""
    names: list[str] = []
    if not directory.is_dir():
        return names
    for path in sorted(directory.glob("*.env")):
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key.replace("_", "").isalnum() and key not in os.environ:
                os.environ[key] = value
                names.append(key)
    return names


def parse_options(pairs: list[str]) -> dict:
    options: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--option takes key=value, not {pair!r}")
        key, value = pair.split("=", 1)
        try:
            options[key] = json.loads(value)
        except json.JSONDecodeError:
            options[key] = value
    return options


def lease_url_of(args: argparse.Namespace) -> str | None:
    """The URL of the lease node: `--lease-url`, else BRAIN_LEASE_URL, none
    with `--no-lease`."""
    if args.no_lease:
        return None
    return args.lease_url or os.environ.get("BRAIN_LEASE_URL") or None


async def run_one(args: argparse.Namespace) -> int:
    from .runner import TaskOptions, TaskRun, TaskSpec, options_from_env

    options = TaskOptions.from_dict({**options_from_env(), **parse_options(args.option)})
    spec = TaskSpec(task=args.task, robot=args.robot, context=args.context or [], options=options, origin="cli")
    run = TaskRun(spec, runs_root=args.runs, robot_endpoint=args.endpoint, lease_url=lease_url_of(args), lease_token=os.environ.get("BRAIN_LEASE_TOKEN"))
    loop = asyncio.get_running_loop()
    stopping: list[asyncio.Task] = []
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, lambda: stopping.append(asyncio.create_task(run.stop("interrupted from the command line"))))

    def echo(event: dict) -> None:
        kind = event["kind"]
        if kind == "progress":
            print(f"[{event['t_rel_s']:7.1f}s] {event.get('message')}", flush=True)
        elif kind == "model_round":
            print(f"[{event['t_rel_s']:7.1f}s] round {event.get('round')}: {', '.join(call['name'] for call in event.get('tool_calls', []))}", flush=True)
        elif kind == "cell_end":
            print(f"[{event['t_rel_s']:7.1f}s]   cell {'ok' if event.get('ok') else 'FAILED'} ({event.get('duration_s')} s, {len(event.get('operations', []))} ops)", flush=True)

    run.events.subscribe(echo)
    print(f"task {run.task_id}: {args.task}\nrecord: {run.run_dir}", flush=True)
    result = await run.run()
    print(json.dumps({key: result[key] for key in ("outcome", "reason", "summary", "evidence", "wall_s", "rounds")}, indent=2))
    print(json.dumps(result["model"], indent=2))
    return 0 if result["outcome"] in ("success", "infeasible") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="intelligence-brain", description=__doc__.split("\n\n")[0])
    parser.add_argument("--endpoint", default=os.environ.get("BRAIN_ROBOT_ENDPOINT", "http://127.0.0.1:8900/robot_control/v1/mcp"))
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--lease-url", default=None, help="the stack's brain_lease node (default: BRAIN_LEASE_URL)")
    parser.add_argument("--no-lease", action="store_true", help="hold no robot lease, even with BRAIN_LEASE_URL set")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    serve_parser = sub.add_parser("serve", help="run the local Brain service on 127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=int(os.environ.get("BRAIN_SERVICE_PORT", "8910")))
    serve_parser.add_argument("--option", action="append", default=[], help="a default task option key=value")
    run_parser = sub.add_parser("run", help="run one task and print its outcome")
    run_parser.add_argument("task")
    run_parser.add_argument("--robot", default="alpha")
    run_parser.add_argument("--context", action="append", help="an earlier turn of the conversation")
    run_parser.add_argument("--option", action="append", default=[], help="a task option key=value (model, effort, max_wall_s, ...)")
    sub.add_parser("ops", help="list the operations a cell can ask for")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not args.verbose:
        # One line per MCP request drowns the task's own progress.
        for name in ("httpx", "httpx2"):
            logging.getLogger(name).setLevel(logging.WARNING)
    load_env_files()
    if args.command == "ops":
        from .gateway import OPERATIONS

        for name, spec in sorted(OPERATIONS.items()):
            print(f"{name:40s} {spec.kind}")
        for name in ("vlm.ask", "session.show", "session.progress"):
            print(f"{name:40s} session")
        return 0
    if args.command == "serve":
        from .service import serve

        serve(port=args.port, runs_root=args.runs, robot_endpoint=args.endpoint, default_options=parse_options(args.option), lease_url=lease_url_of(args))
        return 0
    return asyncio.run(run_one(args))


if __name__ == "__main__":
    sys.exit(main())
