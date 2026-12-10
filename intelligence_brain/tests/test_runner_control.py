"""TaskRun's control paths without a worker container: a stop whose
reconciliation raises, and a cell that ends with the gateway's motion locked."""

import asyncio

from brainlib.errors import FAILED, RobotError
from intelligence_brain.runner import TaskRun, TaskSpec
from intelligence_brain.sandbox.host import CELL_TIMEOUT, CellResult

LOCK_REASON = "robot.move_arm was abandoned while it ran"


class ControlGateway:
    """The control surface of the gateway that TaskRun uses."""

    def __init__(self, *, motion_locked: bool = False, reconcile_error: Exception | None = None):
        self.calls: list[str] = []
        self.stopping = False
        self.motion_locked = motion_locked
        self.motion_lock_reason = LOCK_REASON if motion_locked else ""
        self.reconcile_error = reconcile_error

    def cancel(self, reason: str = "stop") -> None:
        self.calls.append("cancel")
        self.stopping = True

    async def stop_robot(self, reason: str = "") -> dict:
        self.calls.append("robot.stop")
        return {}

    async def reconcile(self) -> dict:
        self.calls.append("reconcile")
        if self.reconcile_error is not None:
            raise self.reconcile_error
        self.motion_locked = False
        self.motion_lock_reason = ""
        return {"timestamp": "t"}

    async def execute(self, op: str, args: dict) -> dict:
        self.calls.append(op)
        return {"grippers": {"left_gripper": 1.0}}

    def metrics(self) -> dict:
        return {"robot_actions": 1, "robot_actions_left": 10}


class OneCellWorker:
    def __init__(self, result: CellResult):
        self.result = result

    async def run_cell(self, code: str) -> CellResult:
        return self.result

    async def interrupt(self, reason: str = "") -> None:
        return None


def timed_out_cell() -> CellResult:
    return CellResult(
        cell_id=3,
        ok=False,
        stdout="",
        stderr="",
        error={"type": CELL_TIMEOUT, "message": "the cell ran longer than its deadline", "traceback": ""},
        value=None,
        duration_s=1.0,
        worker_duration_s=None,
        worker_lost=True,
    )


def make_run(tmp_path, gateway, worker=None) -> TaskRun:
    run = TaskRun(TaskSpec(task="move the cup"), runs_root=tmp_path)
    run._gateway = gateway
    run._worker = worker
    return run


def kinds(run: TaskRun) -> list[str]:
    return [event["kind"] for event in run.events.recent()]


async def test_a_stop_whose_reconcile_raises_still_ends_and_records_the_error(tmp_path):
    gateway = ControlGateway(reconcile_error=ValueError("an unexpected bug"))
    run = make_run(tmp_path, gateway)
    await run.stop("test stop")
    assert run._stopped.is_set()
    assert gateway.calls == ["cancel", "robot.stop", "reconcile"]
    (error,) = run.events.recent("stop_error")
    assert error["message"] == "ValueError: an unexpected bug"
    # A second stop and the end of run() wait for the first stop, which is done.
    await asyncio.wait_for(run.stop("again"), 5)
