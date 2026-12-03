"""Client of the Brain's local task service (the product's own entry point).

The evaluator starts a task, follows its server-sent events until
`task_end`, reads its result and stops it when its time runs out, the same
way Studio Chat does. Nothing else of the Brain is reachable to it.
"""

from __future__ import annotations

import json
from typing import AsyncIterator, Iterable

import httpx

BRAIN_URL = "http://127.0.0.1:8910"
TERMINAL_KIND = "task_end"


class BrainError(Exception):
    """The Brain service refused a request or could not be reached."""

    def __init__(self, message: str, *, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


class SseParser:
    """Incremental parser of a text/event-stream: feed lines, get events as
    dicts (the JSON of `data`, with `kind` from `event` when the data has none)."""

    def __init__(self) -> None:
        self._event = ""
        self._data: list[str] = []

    def feed(self, line: str) -> dict | None:
        line = line.rstrip("\r\n")
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        name, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if name == "event":
            self._event = value
        elif name == "data":
            self._data.append(value)
        return None

    def finish(self) -> dict | None:
        return self._dispatch()

    def _dispatch(self) -> dict | None:
        if not self._data:
            self._event = ""
            return None
        text = "\n".join(self._data)
        kind = self._event
        self._event, self._data = "", []
        try:
            event = json.loads(text)
        except ValueError:
            event = {"kind": kind or "message", "text": text}
        if not isinstance(event, dict):
            event = {"kind": kind or "message", "value": event}
        event.setdefault("kind", kind or "message")
        return event


def parse_sse(lines: Iterable[str]) -> list[dict]:
    parser = SseParser()
    events = [event for event in (parser.feed(line) for line in lines) if event is not None]
    last = parser.finish()
    return events + ([last] if last is not None else [])


class BrainClient:
    def __init__(self, base_url: str = BRAIN_URL, *, token: str | None = None, transport: httpx.AsyncBaseTransport | None = None, timeout_s: float = 30.0):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.base_url, headers=headers, transport=transport, timeout=httpx.Timeout(timeout_s))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "BrainClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = await self._http.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise BrainError(f"{method} {path}: {type(error).__name__}: {error}") from error
        if response.status_code >= 300:
            raise BrainError(f"{method} {path}: HTTP {response.status_code}", status=response.status_code, body=response.text[:2000])
        try:
            return response.json()
        except ValueError as error:
            raise BrainError(f"{method} {path}: the answer is not JSON", status=response.status_code, body=response.text[:2000]) from error

    async def health(self) -> dict:
        return await self._request("GET", "/v1/health")

    async def start(self, task: str, *, robot: str = "alpha", options: dict | None = None, origin: str = "evaluation") -> dict:
        body = {"robot": robot, "task": task, "origin": origin, "options": dict(options or {})}
        return await self._request("POST", "/v1/tasks", json=body)

    async def get(self, task_id: str) -> dict:
        return await self._request("GET", f"/v1/tasks/{task_id}")

    async def stop(self, task_id: str, reason: str) -> dict:
        return await self._request("POST", f"/v1/tasks/{task_id}/stop", json={"reason": reason}, timeout=httpx.Timeout(120.0))

    async def events(self, task_id: str) -> AsyncIterator[dict]:
        """The task's events, the earlier ones first, until `task_end` or the
        end of the stream."""
        parser = SseParser()
        timeout = httpx.Timeout(30.0, read=None)
        try:
            async with self._http.stream("GET", f"/v1/tasks/{task_id}/events", timeout=timeout) as response:
                if response.status_code >= 300:
                    body = (await response.aread()).decode("utf-8", "replace")
                    raise BrainError(f"GET events: HTTP {response.status_code}", status=response.status_code, body=body[:2000])
                async for line in response.aiter_lines():
                    event = parser.feed(line)
                    if event is None:
                        continue
                    yield event
                    if event.get("kind") == TERMINAL_KIND:
                        return
        except httpx.HTTPError as error:
            raise BrainError(f"the event stream of {task_id} broke: {type(error).__name__}: {error}") from error
        last = parser.finish()
        if last is not None:
            yield last
