"""The existing Peppy brain backend withheld, against the running stack: a
scripted task (no model provider) whose cell calls `brain.scan_items` gets
the gateway's refusal, and the robot endpoint records no brain call.

Run under the shared simulation lock:
`flock /tmp/claude-1000/s/640017825447/scratchpad/sim.lock uv run pytest -m live tests/live/test_brain_backend_live.py -v -s`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from test_tools_live import endpoint_now

from intelligence_brain.runner import TaskOptions, TaskRun, TaskSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_runner import Scripted

pytestmark = pytest.mark.live

REASON = "live check: the backend's model provider is out of quota"
CELL = """\
try:
    brain.scan_items()
    print("scan answered")
except RobotError as error:
    print("scan:", error.operation, error.outcome, error.failure_kind, error.message)
print("policies:", policies.names())
"""


async def test_a_task_with_the_backend_off_is_refused_brain_calls(live_world, raw_mcp, tmp_path) -> None:
    since = await endpoint_now(raw_mcp)
    model = Scripted([[("python", {"code": CELL})], [("finish", {"outcome": "failed", "summary": "the brain backend is withheld", "evidence": "refused"})]])
    options = TaskOptions(brain_backend="off", brain_backend_reason=REASON, final_capture=False, max_wall_s=300.0)
    run = TaskRun(TaskSpec(task="scan the table with the brain backend", options=options, origin="live-test"), runs_root=tmp_path, model_factory=lambda *_: model)
    started = time.monotonic()
    result = await run.run()
    print(f"task {run.task_id}: {result['outcome']} in {time.monotonic() - started:.1f} s")
    shown = model.seen[1][1]["content"][0]["content"][0]["text"]
    print(shown[:600])
    assert "scan: brain.scan_items refused unavailable" in shown and REASON in shown
    assert "policies: ['skills.pick_place']" in shown
    assert "brain.scan_items" not in model.seen[0][0] and REASON in model.seen[0][0]
    events = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines()]
    refused = [event for event in events if event["kind"] == "op" and event.get("op") == "brain.scan_items"]
    assert len(refused) == 1 and refused[0]["outcome"] == "refused" and refused[0]["failure_kind"] == "unavailable"
    calls = (await raw_mcp.run_tool("robot.recent_calls", {}))["calls"]
    ours = [call for call in calls if call["started_at"] > since and (call.get("client") or {}).get("name") == "intelligence-brain"]
    print(f"endpoint calls of the task: {sorted({call['tool'] for call in ours})}")
    assert ours, "the task's own robot calls (the first observation) are recorded"
    assert not [call for call in ours if call["tool"].startswith("brain.")]
    assert result["brain_backend"] == {"setting": "off", "withheld_reason": REASON}
    assert result["outcome"] == "failed" and result["reason"] != "error"
