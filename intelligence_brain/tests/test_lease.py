"""The lease client and the lease of one task against a fake brain_lease
node on loopback. The renewal loop runs on a sleep the test steps, so no
test depends on the speed of the host."""

import asyncio
import sys
from pathlib import Path

import pytest

from intelligence_brain.lease import LEASE_NAME_PREFIX, MAX_SILENT_RENEWALS, LeaseClient, LeaseError, TaskLease

sys.path.insert(0, str(Path(__file__).parent))
from fake_lease import FakeLeaseNode  # noqa: E402


class SteppedSleep:
    """A sleep that returns only when the test lets one renewal run."""

    def __init__(self) -> None:
        self.allowed = asyncio.Semaphore(0)
        self.waiting = asyncio.Event()

    async def __call__(self, seconds: float) -> None:
        self.waiting.set()
        await self.allowed.acquire()

    async def step(self) -> None:
        self.waiting.clear()
        self.allowed.release()
        await self.waiting.wait()


@pytest.fixture
async def node():
    fake = await FakeLeaseNode().start()
    yield fake
    await fake.close()


async def test_a_task_lease_is_taken_under_the_task_name_and_released(node):
    lease = TaskLease.for_task(LeaseClient(node.url), "alpha", "t-1", ttl_s=15.0)
    held = await lease.acquire()
    assert held["open"] is True and held["holder"] == "brain_lease_inst"
    assert node.held == {"alpha": LEASE_NAME_PREFIX + "t-1"}
    assert node.calls[0] == ("hold", {"robot": "alpha", "name": LEASE_NAME_PREFIX + "t-1", "ttl_s": 15.0})
    released = await lease.release()
    assert released["released"] is True and node.held == {}
    await lease.client.aclose()


async def test_a_lease_of_another_client_is_refused_with_the_holder(node):
    node.other["alpha"] = ("workflow_director_inst", "run 3")
    lease = TaskLease.for_task(LeaseClient(node.url), "alpha", "t-1")
    with pytest.raises(LeaseError) as refused:
        await lease.acquire()
    assert refused.value.code == "refused" and refused.value.kind == "leased"
    assert "workflow_director_inst" in refused.value.message and "run 3" in refused.value.message
    assert lease.held is False
    assert (await lease.release())["released"] is False
    assert [route for route, _ in node.calls] == ["hold"]
    await lease.client.aclose()


async def test_a_halt_refuses_the_lease(node):
    node.halted = True
    lease = TaskLease.for_task(LeaseClient(node.url), "alpha", "t-1")
    with pytest.raises(LeaseError) as refused:
        await lease.acquire()
    assert refused.value.kind == "halted"
    await lease.client.aclose()


async def test_a_node_that_does_not_answer_is_unavailable():
    client = LeaseClient("http://127.0.0.1:9", timeout_s=2.0)
    with pytest.raises(LeaseError) as refused:
        await client.hold("alpha", "t", None)
    assert refused.value.code == "unavailable"
    await client.aclose()


async def test_the_watch_renews_and_reports_a_lease_that_ended_once(node):
    sleep = SteppedSleep()
    lease = TaskLease.for_task(LeaseClient(node.url), "alpha", "t-1")
    await lease.acquire()
    lost: list[str] = []

    async def on_lost(reason: str) -> None:
        lost.append(reason)

    lease.watch(on_lost, sleep=sleep)
    await sleep.waiting.wait()
    await sleep.step()
    assert [route for route, _ in node.calls] == ["hold", "renew"]
    node.end("alpha", "the stack is halted (by `cli`)")
    sleep.allowed.release()
    await asyncio.wait_for(lease._watch, 5)
    assert len(lost) == 1 and "halted" in lost[0]
    assert lease.held is False
    released = await lease.release()
    assert released == {"robot": "alpha", "released": False, "reason": lost[0]}
    await lease.client.aclose()


async def test_the_watch_counts_a_silent_node_as_a_lost_lease(node):
    sleep = SteppedSleep()
    lease = TaskLease.for_task(LeaseClient(node.url), "alpha", "t-1")
    await lease.acquire()
    lost: list[str] = []

    async def on_lost(reason: str) -> None:
        lost.append(reason)

    lease.watch(on_lost, sleep=sleep)
    node.broken = True
    await sleep.waiting.wait()
    for _ in range(MAX_SILENT_RENEWALS - 1):
        await sleep.step()
        assert lost == []
    sleep.allowed.release()
    await asyncio.wait_for(lease._watch, 5)
    assert len(lost) == 1 and "does not answer" in lost[0]
    await lease.client.aclose()


async def test_release_ends_the_watch(node):
    sleep = SteppedSleep()
    lease = TaskLease.for_task(LeaseClient(node.url), "alpha", "t-1")
    await lease.acquire()

    async def on_lost(reason: str) -> None:
        raise AssertionError("the lease was not lost")

    lease.watch(on_lost, sleep=sleep)
    await sleep.waiting.wait()
    released = await lease.release()
    assert released["released"] is True
    assert lease._watch is None
    await lease.client.aclose()
