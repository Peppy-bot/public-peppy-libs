"""The Brain service over HTTP, with a stub task: the requests a web page could
send are refused, the service's own clients' requests pass."""

import asyncio

import pytest
from aiohttp.test_utils import TestClient, TestServer

from intelligence_brain import service as service_module
from intelligence_brain.service import BrainService, is_loopback_host


class StubRun:
    """A task that ends at once and never reaches a robot."""

    def __init__(self, spec, *, runs_root, **_kwargs):
        self.spec = spec
        self.task_id = "stub-task"
        self.status = "pending"
        self.run_dir = runs_root
        self.progress_messages: list[str] = []
        self.result = None

    async def run(self) -> dict:
        self.status = "finished"
        self.result = {"outcome": "success"}
        return self.result

    async def stop(self, reason: str) -> None:
        return None


@pytest.fixture
async def client(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module, "TaskRun", StubRun)
    service = BrainService(runs_root=tmp_path)
    async with TestClient(TestServer(service.app(), host="127.0.0.1")) as client:
        yield client


TASK = {"robot": "alpha", "task": "put the cup on the plate"}


async def test_a_json_post_from_a_local_client_starts_a_task(client):
    response = await client.post("/v1/tasks", json=TASK)
    assert response.status == 202
    assert (await response.json())["task_id"] == "stub-task"
    health = await client.get("/v1/health")
    assert health.status == 200


async def test_a_post_that_is_not_json_is_refused(client):
    # A CORS "simple" request: text/plain, which a page may send to any origin.
    response = await client.post("/v1/tasks", data='{"robot": "alpha", "task": "x"}', headers={"Content-Type": "text/plain"})
    assert response.status == 415
    no_type = await client.post("/v1/tasks/stub-task/stop", data=b"")
    assert no_type.status == 415


async def test_a_request_with_an_origin_is_refused(client):
    response = await client.post("/v1/tasks", json=TASK, headers={"Origin": "https://example.com"})
    assert response.status == 403
    read = await client.get("/v1/tasks", headers={"Origin": "null"})
    assert read.status == 403


@pytest.mark.parametrize("host", ["rebound.example.com", "rebound.example.com:8910", "192.0.2.7:8910", "127.0.0.1.example.com", ""])
async def test_a_host_that_is_not_loopback_is_refused(client, host):
    response = await client.get("/v1/tasks", headers={"Host": host})
    assert response.status == 403
    start = await client.post("/v1/tasks", json=TASK, headers={"Host": host})
    assert start.status == 403


@pytest.mark.parametrize(
    "host, loopback",
    [
        ("127.0.0.1", True),
        ("127.0.0.1:8910", True),
        ("localhost", True),
        ("LOCALHOST:8910", True),
        ("[::1]", True),
        ("[::1]:8910", True),
        ("::1", False),
        ("[::1]x", False),
        ("127.0.0.1:port", False),
        ("localhost.example.com", False),
        ("10.0.0.1:8910", False),
        ("", False),
    ],
)
def test_loopback_host_names(host, loopback):
    assert is_loopback_host(host) is loopback


class StoppableRun:
    """A running task that ends a few steps of the event loop after its stop,
    the way TaskRun releases its lease and writes its record after a stop."""

    def __init__(self, robot: str):
        self.spec = type("Spec", (), {"robot": robot})()
        self.task_id = f"task-{robot}"
        self.stopped = asyncio.Event()
        self.recorded = False

    async def run(self) -> dict:
        await self.stopped.wait()
        for _ in range(5):
            await asyncio.sleep(0)
        self.recorded = True
        return {}

    async def stop(self, reason: str) -> None:
        self.stopped.set()


async def test_shutdown_waits_for_stopped_tasks_to_end(tmp_path):
    service = BrainService(runs_root=tmp_path)
    run = StoppableRun("alpha")
    service.tasks[run.task_id] = run
    service.running["alpha"] = run.task_id
    background = service._spawn(service._run(run))
    await service._shutdown(None)
    assert run.recorded and background.done()
    assert service.running == {}
