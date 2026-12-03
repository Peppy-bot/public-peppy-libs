"""The robot lease of a task, held through the stack's `brain_lease` node.

MCP servers hold no robot lease: the robots' endpoint asks the daemon before
each call that moves a robot, and the daemon allows it while nobody holds the
lease of the robot or while the lease is open. So that no other lease holder
(a workflow run, the applier of worlds) drives the robot during a task, the
task asks the `brain_lease` node of the stack (nodes-hub/brain_lease, on
127.0.0.1:8911 in `simulation_mcp`) to take the lease of the robot under the
name of the task and to open it. The task renews the lease while it runs, and
the node releases a lease whose task stopped renewing it.

`TaskLease` is the lease of one task: `acquire` before the first motion,
`watch` while the task runs (it calls `on_lost` once when the lease ends under
the task, by a halt or a lost node), `release` on every terminal path.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable

import httpx

log = logging.getLogger(__name__)

LEASE_NAME_PREFIX = "intelligence brain task "
# The time to live of the lease without a renewal, and how often a running
# task renews it.
DEFAULT_TTL_S = 15.0
DEFAULT_RENEW_PERIOD_S = 2.0
# Renewals in a row that get no answer before the task counts the lease lost:
# a node that does not answer cannot show that the lease still holds.
MAX_SILENT_RENEWALS = 3


class LeaseError(Exception):
    """The lease of the task could not be held: `code` is `refused` (the
    daemon or the node refused it, `kind` says why: `leased`, `halted`,
    `held_by_another_task`, ...) or `unavailable` (the node does not answer
    or is not ready)."""

    def __init__(self, code: str, message: str, kind: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.kind = kind
        self.status = status


class LeaseClient:
    """The HTTP API of the `brain_lease` node."""

    def __init__(self, url: str, *, token: str | None = None, timeout_s: float = 10.0, transport: httpx.AsyncBaseTransport | None = None) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.url = url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.url, headers=headers, timeout=timeout_s, transport=transport)

    async def _post(self, path: str, body: dict) -> tuple[int, dict]:
        try:
            response = await self._http.post(path, json=body)
        except httpx.HTTPError as error:
            raise LeaseError("unavailable", f"the lease holder at {self.url} does not answer: {type(error).__name__}: {error}") from None
        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        return response.status_code, data

    @staticmethod
    def _error(status: int, data: dict, what: str) -> LeaseError:
        message = str(data.get("message") or data.get("error") or f"HTTP {status}")
        code = "unavailable" if status >= 500 or status == 401 else "refused"
        kind = data.get("kind") or data.get("error")
        return LeaseError(code, f"{what}: {message}", kind=None if kind is None else str(kind), status=status)

    async def hold(self, robot: str, name: str, ttl_s: float | None) -> dict:
        body = {"robot": robot, "name": name}
        if ttl_s is not None:
            body["ttl_s"] = ttl_s
        status, data = await self._post("/hold", body)
        if status != 200:
            raise self._error(status, data, f"the lease of robot {robot} was refused")
        return data

    async def renew(self, robot: str, name: str) -> dict:
        status, data = await self._post("/renew", {"robot": robot, "name": name})
        if status != 200:
            raise self._error(status, data, f"the lease of robot {robot} is not renewed")
        return data

    async def release(self, robot: str, name: str) -> dict:
        status, data = await self._post("/release", {"robot": robot, "name": name})
        if status != 200:
            raise self._error(status, data, f"the release of robot {robot} was refused")
        return data

    async def aclose(self) -> None:
        await self._http.aclose()


@dataclass
class TaskLease:
    """The lease of one task on one robot."""

    client: LeaseClient
    robot: str
    name: str
    ttl_s: float = DEFAULT_TTL_S
    renew_period_s: float = DEFAULT_RENEW_PERIOD_S
    held: bool = False
    lost: str | None = None
    lease: dict = field(default_factory=dict)
    _watch: asyncio.Task | None = None

    @classmethod
    def for_task(cls, client: LeaseClient, robot: str, task_id: str, **timing) -> "TaskLease":
        return cls(client, robot, LEASE_NAME_PREFIX + task_id, **timing)

    async def acquire(self) -> dict:
        self.lease = await self.client.hold(self.robot, self.name, self.ttl_s)
        self.held = True
        return self.lease

    def watch(self, on_lost: Callable[[str], Awaitable[None]], sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        """Renew the lease every `renew_period_s` until `release`; when the
        lease ends under the task, call `on_lost(reason)` once."""
        self._watch = asyncio.create_task(self._renew_until_lost(on_lost, sleep))

    async def _renew_until_lost(self, on_lost, sleep) -> None:
        silent = 0
        while self.held:
            await sleep(self.renew_period_s)
            if not self.held:
                return
            try:
                await self.client.renew(self.robot, self.name)
                silent = 0
                continue
            except LeaseError as error:
                if error.code == "unavailable":
                    silent += 1
                    if silent < MAX_SILENT_RENEWALS:
                        continue
                reason = error.message
            self.lost = reason
            self.held = False
            await on_lost(reason)
            return

    async def release(self) -> dict:
        """End the watch and release the lease; a lease that ended already is
        reported, not raised."""
        watch, self._watch = self._watch, None
        was_held, self.held = self.held, False
        if watch is not None and watch is not asyncio.current_task():
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
        if not was_held:
            return {"robot": self.robot, "released": False, "reason": self.lost or "the task held no lease"}
        return await self.client.release(self.robot, self.name)
