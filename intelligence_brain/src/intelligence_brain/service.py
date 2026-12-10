"""The Brain's local HTTP service: the product entry point.

It listens on 127.0.0.1 only. Studio Chat (and the evaluator) start a task
with a user sentence, follow its events, stop it and read its result:

- `POST /v1/tasks` with `{"robot", "task", "context"?, "options"?, "origin"?}`:
  202 `{"task_id", "status"}`, or 409 `{"error", "running_task_id"}` while a
  task of the same robot runs (one task per robot).
- `GET /v1/tasks/{id}`: status, progress lines and, once finished, the result.
- `GET /v1/tasks/{id}/events`: the task's events as server-sent events
  (`event: <kind>`, `data: <json>`), the earlier ones first; the stream ends
  after `task_end`.
- `POST /v1/tasks/{id}/stop` `{"reason"?}`: stop the task; answers once the
  robot is stopped and the arms hold still.
- `GET /v1/tasks`: the recent tasks. `GET /v1/health`: the service is up.

Every request must name the loopback interface in its `Host` header
(`127.0.0.1`, another loopback address, `[::1]` or `localhost`, with or
without a port) and carry no `Origin` header (403 otherwise), and every POST
must be `Content-Type: application/json` (415 otherwise). A web page in a
browser on this machine therefore cannot start or stop a task, not even with
a CORS "simple" request, and a DNS-rebound name cannot read the service.
When `BRAIN_SERVICE_TOKEN` is set in the service's environment, every request
but health also needs `Authorization: Bearer <token>`.

When `BRAIN_LEASE_URL` is set (the stack's `brain_lease` node, for example
`http://127.0.0.1:8911`), each task holds the robot's lease from before its
first motion to its end, and a task whose robot another client leases ends
with the outcome `refused`, naming the holder. `BRAIN_LEASE_TOKEN` is the
node's bearer token, when it has one.
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import os
from pathlib import Path
from typing import Any

from aiohttp import web

from .runner import (
    DEFAULT_ROBOT_ENDPOINT,
    TaskOptions,
    TaskRun,
    TaskSpec,
    options_from_env,
)

log = logging.getLogger(__name__)

TERMINAL_KIND = "task_end"
MAX_TASK_CHARS = 4000
MAX_CONTEXT_LINES = 20
# How long a shutdown waits for its stopped tasks to end (lease released,
# result.json and task_end written) before aiohttp cancels what is left.
SHUTDOWN_WAIT_S = 30.0


def is_loopback_host(value: str) -> bool:
    """Whether a `Host` header names the loopback interface: a loopback IP
    address (IPv6 in brackets) or `localhost`, with or without a port."""
    host = value.strip()
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return False
        name, rest = host[1:end], host[end + 1 :]
    else:
        name, colon, port = host.partition(":")
        rest = colon + port
    if rest and not (rest[0] == ":" and rest[1:].isdigit()):
        return False
    if name.lower().rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


class BrainService:
    def __init__(self, *, runs_root: str | Path, robot_endpoint: str = DEFAULT_ROBOT_ENDPOINT, token: str | None = None, default_options: dict | None = None, sif: str | None = None, lease_url: str | None = None, lease_token: str | None = None):
        self.runs_root = Path(runs_root)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.robot_endpoint = robot_endpoint
        self.token = token
        self.default_options = dict(default_options or {})
        self.sif = sif
        self.lease_url = lease_url or None
        self.lease_token = lease_token or None
        self.tasks: dict[str, TaskRun] = {}
        self.order: list[str] = []
        self.running: dict[str, str] = {}
        self._background: set[asyncio.Task] = set()

    # --- app -----------------------------------------------------------------

    def app(self) -> web.Application:
        app = web.Application(middlewares=[self._local_only, self._auth], client_max_size=1 << 20)
        app.add_routes(
            [
                web.get("/v1/health", self.health),
                web.get("/v1/tasks", self.list_tasks),
                web.post("/v1/tasks", self.start_task),
                web.get("/v1/tasks/{task_id}", self.get_task),
                web.get("/v1/tasks/{task_id}/events", self.task_events),
                web.post("/v1/tasks/{task_id}/stop", self.stop_task),
            ]
        )
        app.on_shutdown.append(self._shutdown)
        return app

    @web.middleware
    async def _local_only(self, request: web.Request, handler):
        """Refuse what a web page could send: a request with an `Origin`, a
        `Host` that is not the loopback interface (DNS rebinding), a POST that
        is not JSON (a CORS "simple" request)."""
        if not is_loopback_host(request.headers.get("Host", "")):
            return web.json_response({"error": "the Host header must name the loopback interface"}, status=403)
        if "Origin" in request.headers:
            return web.json_response({"error": "requests from a web page (with an Origin header) are refused"}, status=403)
        if request.method == "POST" and request.content_type != "application/json":
            return web.json_response({"error": "a POST must be Content-Type application/json"}, status=415)
        return await handler(request)

    @web.middleware
    async def _auth(self, request: web.Request, handler):
        if self.token and request.path != "/v1/health":
            header = request.headers.get("Authorization", "")
            expected = f"Bearer {self.token}"
            if not hmac.compare_digest(header.encode(), expected.encode()):
                return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)

    async def _shutdown(self, app: web.Application) -> None:
        """Stop every running task, then wait for the tasks to end, at most
        SHUTDOWN_WAIT_S: aiohttp cancels the tasks still running after the
        shutdown, which would cut short a task's lease release and record."""
        for task_id in list(self.running.values()):
            await self.tasks[task_id].stop("the Brain service is shutting down")
        pending = [task for task in self._background if not task.done()]
        if pending:
            _, still = await asyncio.wait(pending, timeout=SHUTDOWN_WAIT_S)
            if still:
                log.warning("%d task(s) did not end within %.0f s of the shutdown", len(still), SHUTDOWN_WAIT_S)

    def _spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    # --- routes ----------------------------------------------------------------

    async def health(self, request: web.Request) -> web.Response:
        defaults = TaskOptions.from_dict(self.default_options)
        return web.json_response(
            {
                "ok": True,
                "running": dict(self.running),
                "robot_endpoint": self.robot_endpoint,
                "lease_url": self.lease_url,
                "brain_backend": defaults.brain_backend,
                "brain_backend_reason": defaults.brain_backend_withheld() or "",
            }
        )

    async def list_tasks(self, request: web.Request) -> web.Response:
        return web.json_response({"tasks": [self._summary(self.tasks[task_id]) for task_id in reversed(self.order[-50:])]})

    async def start_task(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return web.json_response({"error": "the body must be JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "the body must be an object"}, status=400)
        task = body.get("task")
        robot = body.get("robot", "alpha")
        if not isinstance(task, str) or not task.strip() or len(task) > MAX_TASK_CHARS:
            return web.json_response({"error": f"task must be a non-empty string of at most {MAX_TASK_CHARS} characters"}, status=400)
        if not isinstance(robot, str) or not robot or not robot.replace("_", "").replace("-", "").isalnum():
            return web.json_response({"error": "robot must be a robot name"}, status=400)
        context = body.get("context") or []
        if not isinstance(context, list) or not all(isinstance(line, str) for line in context):
            return web.json_response({"error": "context must be a list of strings"}, status=400)
        try:
            options = TaskOptions.from_dict({**self.default_options, **(body.get("options") or {})})
        except (ValueError, TypeError) as error:
            return web.json_response({"error": str(error)}, status=400)
        if robot in self.running:
            return web.json_response({"error": f"robot {robot} already runs a task", "running_task_id": self.running[robot]}, status=409)
        spec = TaskSpec(task=task.strip(), robot=robot, context=[line[:1000] for line in context[-MAX_CONTEXT_LINES:]], options=options, origin=str(body.get("origin", "api"))[:40])
        run = TaskRun(spec, runs_root=self.runs_root, robot_endpoint=self.robot_endpoint, sif=self.sif, lease_url=self.lease_url, lease_token=self.lease_token)
        self.tasks[run.task_id] = run
        self.order.append(run.task_id)
        self.running[robot] = run.task_id
        self._spawn(self._run(run))
        return web.json_response({"task_id": run.task_id, "status": run.status, "run_dir": str(run.run_dir)}, status=202)

    async def _run(self, run: TaskRun) -> None:
        try:
            await run.run()
        except Exception:
            log.exception("task %s ended with an internal error", run.task_id)
        finally:
            if self.running.get(run.spec.robot) == run.task_id:
                del self.running[run.spec.robot]

    def _task(self, request: web.Request) -> TaskRun:
        run = self.tasks.get(request.match_info["task_id"])
        if run is None:
            raise web.HTTPNotFound(text=json.dumps({"error": "no such task"}), content_type="application/json")
        return run

    def _summary(self, run: TaskRun) -> dict:
        summary: dict[str, Any] = {
            "task_id": run.task_id,
            "task": run.spec.task,
            "robot": run.spec.robot,
            "status": run.status,
            "progress": run.progress_messages[-20:],
            "run_dir": str(run.run_dir),
        }
        if run.result is not None:
            summary["result"] = run.result
        return summary

    async def get_task(self, request: web.Request) -> web.Response:
        return web.json_response(self._summary(self._task(request)))

    async def stop_task(self, request: web.Request) -> web.Response:
        run = self._task(request)
        reason = "stopped by the user"
        if request.can_read_body:
            try:
                body = await request.json()
                if isinstance(body, dict) and isinstance(body.get("reason"), str) and body["reason"].strip():
                    reason = body["reason"].strip()[:300]
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        if run.status == "finished":
            return web.json_response({"task_id": run.task_id, "status": run.status, "stopped": False})
        # Its own task, so a client that goes away cannot cut the stop short.
        await asyncio.shield(self._spawn(run.stop(reason)))
        return web.json_response({"task_id": run.task_id, "status": run.status, "stopped": True})

    async def task_events(self, request: web.Request) -> web.StreamResponse:
        run = self._task(request)
        queue: asyncio.Queue[dict] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def deliver(event: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        unsubscribe = run.events.subscribe(deliver)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await response.prepare(request)
        try:
            # The log hands subscribers the same event objects it keeps, so
            # an event replayed here and queued as well is known by identity.
            replayed = run.events.recent()
            sent = {id(event) for event in replayed}
            for event in replayed:
                await self._send(response, event)
                if event["kind"] == TERMINAL_KIND:
                    return response
            if run.status == "finished":
                return response
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    await response.write(b": keepalive\n\n")
                    continue
                if id(event) in sent:
                    continue
                await self._send(response, event)
                if event["kind"] == TERMINAL_KIND:
                    break
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            unsubscribe()
        return response

    @staticmethod
    async def _send(response: web.StreamResponse, event: dict) -> None:
        data = json.dumps(event, ensure_ascii=False, default=str)
        await response.write(f"event: {event['kind']}\ndata: {data}\n\n".encode())


def service_default_options(cli_options: dict | None = None, environ=None) -> dict:
    """The service's default task options: the deployment's environment
    (INTELLIGENCE_BRAIN_BACKEND, INTELLIGENCE_BRAIN_BACKEND_REASON), then the
    `--option` values of the command line. A bad value stops the start."""
    options = {**options_from_env(environ), **(cli_options or {})}
    TaskOptions.from_dict(options)
    return options


def serve(*, host: str = "127.0.0.1", port: int = 8910, runs_root: str | Path, robot_endpoint: str = DEFAULT_ROBOT_ENDPOINT, default_options: dict | None = None, sif: str | None = None, lease_url: str | None = None) -> None:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the Brain service listens on the loopback interface only")
    token = os.environ.get("BRAIN_SERVICE_TOKEN") or None
    lease_url = lease_url or os.environ.get("BRAIN_LEASE_URL") or None
    lease_token = os.environ.get("BRAIN_LEASE_TOKEN") or None
    if lease_url is None:
        log.warning("BRAIN_LEASE_URL is not set: tasks hold no robot lease, so another lease holder can move the robot during a task")
    else:
        log.info("tasks hold the robot lease through %s", lease_url)
    default_options = service_default_options(default_options)
    withheld = TaskOptions.from_dict(default_options).brain_backend_withheld()
    if withheld is not None:
        log.warning("the existing Peppy brain backend is withheld from every task: %s", withheld)
    service = BrainService(runs_root=runs_root, robot_endpoint=robot_endpoint, token=token, default_options=default_options, sif=sif, lease_url=lease_url, lease_token=lease_token)
    web.run_app(service.app(), host=host, port=port, access_log=None, print=lambda *_: log.info("Brain service on http://%s:%d", host, port))
