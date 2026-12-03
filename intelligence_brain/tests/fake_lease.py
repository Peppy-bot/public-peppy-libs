"""A fake `brain_lease` node on 127.0.0.1: the HTTP API of
nodes-hub/brain_lease with the lease rules the Brain relies on, and switches
for a lease of another client, a halt and a node that stops answering."""

from __future__ import annotations

from aiohttp import web
from aiohttp.test_utils import TestServer


class FakeLeaseNode:
    def __init__(self) -> None:
        # robot -> name of the lease this node holds
        self.held: dict[str, str] = {}
        self.endings: dict[str, str] = {}
        # robot -> (holder, lease name) of a lease of another client
        self.other: dict[str, tuple[str, str]] = {}
        self.halted = False
        self.broken = False
        self.calls: list[tuple[str, dict]] = []
        self.server: TestServer | None = None

    @property
    def url(self) -> str:
        assert self.server is not None
        return str(self.server.make_url("")).rstrip("/")

    async def start(self) -> "FakeLeaseNode":
        app = web.Application()
        app.add_routes([web.post("/hold", self._hold), web.post("/renew", self._renew), web.post("/release", self._release)])
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()
        return self

    async def close(self) -> None:
        if self.server is not None:
            await self.server.close()

    def end(self, robot: str, cause: str) -> None:
        """The daemon ended the lease of the node (a halt)."""
        self.held.pop(robot, None)
        self.endings[robot] = cause

    async def _body(self, request: web.Request, route: str) -> dict:
        body = await request.json()
        self.calls.append((route, body))
        return body

    async def _hold(self, request: web.Request) -> web.Response:
        body = await self._body(request, "hold")
        if self.broken:
            return web.json_response({"error": "daemon_silent", "message": "the daemon does not answer"}, status=503)
        robot, name = body["robot"], body["name"]
        if self.halted:
            return web.json_response({"error": "refused", "kind": "halted", "message": "the take was refused: the stack is halted (by `cli`)"}, status=409)
        if robot in self.other:
            holder, lease_name = self.other[robot]
            message = f"the take of robot `{robot}` was refused: robot `{robot}` is leased by `{holder}` on `cn-test` under the name `{lease_name}`"
            return web.json_response({"error": "refused", "kind": "leased", "message": message}, status=409)
        if robot in self.held and self.held[robot] != name:
            return web.json_response({"error": "held_by_another_task", "message": f"held for `{self.held[robot]}`"}, status=409)
        self.held[robot] = name
        return web.json_response({"robot": robot, "name": name, "open": True, "holder": "brain_lease_inst", "ttl_s": body.get("ttl_s")})

    async def _renew(self, request: web.Request) -> web.Response:
        body = await self._body(request, "renew")
        if self.broken:
            return web.json_response({"error": "daemon_silent", "message": "the daemon does not answer"}, status=503)
        robot = body["robot"]
        if robot not in self.held:
            reason = self.endings.get(robot, "this node holds no lease of the robot")
            return web.json_response({"error": "not_held", "message": f"the lease of robot `{robot}` is not held: {reason}"}, status=410)
        return web.json_response({"robot": robot, "name": self.held[robot], "open": True})

    async def _release(self, request: web.Request) -> web.Response:
        body = await self._body(request, "release")
        robot = body["robot"]
        if robot not in self.held:
            return web.json_response({"robot": robot, "released": False, "reason": self.endings.get(robot, "this node holds no lease of the robot")})
        name = self.held.pop(robot)
        self.endings[robot] = f"released by {name}"
        return web.json_response({"robot": robot, "released": True, "name": name})
