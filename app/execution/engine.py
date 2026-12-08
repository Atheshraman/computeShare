import asyncio
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ValidationError

from app.execution.admission import ResourceLimitError, WorkerAdmission
from app.execution.operations import TaskResult, TaskSpec, task_output
from app.execution.worker import COMPUTATION_FAILED
from app.inference.registry import INFERENCE_EXIT_CODES
from app.resource_policy import WorkerLimits
from app.resources import ResourceMonitor

logger = logging.getLogger("uvicorn.error")
WORKER_ROOT = Path(__file__).resolve().parents[2]
ACTIVE_STATES = {"queued", "running"}
WORKER_INFERENCE_ERRORS = {code: name for name, code in INFERENCE_EXIT_CODES.items()}


class TaskState(BaseModel):
    task_id: UUID
    kind: str
    status: Literal["queued", "running", "completed", "failed", "cancelled", "timed_out"]
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None


@dataclass
class TaskRecord:
    state: TaskState
    result: TaskResult | None = None
    on_finish: Callable[["TaskRecord"], None] | None = None
    execution_seconds: float | None = None


class TaskFailure(Exception):
    pass


async def execute_in_worker(task: TaskSpec, timeout: float, model_dir: Path, device: str) -> TaskResult:
    with TemporaryDirectory(prefix="computeshare-worker-") as directory:
        return await run_isolated(task, timeout, model_dir, device, directory)


async def run_isolated(task: TaskSpec, timeout: float, model_dir: Path, device: str, directory: str) -> TaskResult:
    # The fixed worker entry point receives validated JSON through stdin.
    env = {key: value for key, value in os.environ.items() if key.upper() in ("SYSTEMROOT", "WINDIR")}
    env["COMPUTESHARE_WORKER_MODEL_DIR"] = str(model_dir.resolve())
    env["COMPUTESHARE_WORKER_DEVICE"] = device
    if device == "cuda":
        env.update({key: value for key, value in os.environ.items()
                    if key.upper() in ("PATH", "CUDA_PATH", "LD_LIBRARY_PATH")})
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_module('app.execution.worker', run_name='__main__')",
        str(WORKER_ROOT), cwd=directory, env=env, creationflags=flags,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    ))
    process = None
    exchange = None
    try:
        async with asyncio.timeout(timeout):
            process = await asyncio.shield(spawn)
            exchange = asyncio.create_task(process.communicate(task.model_dump_json().encode()))
            output, _ = await asyncio.shield(exchange)
    finally:
        if process is None:
            try:
                process = await spawn
            except OSError:
                pass
        if process is not None and process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        if exchange is not None:
            await asyncio.gather(exchange, return_exceptions=True)
        if process is not None:
            await process.wait()
    if process.returncode == COMPUTATION_FAILED:
        raise TaskFailure("computation_failed")
    if process.returncode in WORKER_INFERENCE_ERRORS:
        raise TaskFailure(WORKER_INFERENCE_ERRORS[process.returncode])
    if process.returncode != 0:
        raise TaskFailure("worker_failed")
    try:
        result = task_output.validate_json(output)
    except ValidationError:
        raise TaskFailure("invalid_worker_output") from None
    if result.kind != task.kind:
        raise TaskFailure("invalid_worker_output")
    return result


class TaskEngine:
    def __init__(self, capacity: int, timeout: float, history: int,
                 resources: ResourceMonitor, model_dir: Path, inference_device: Literal["cpu", "cuda", "dml"],
                 limits: WorkerLimits, resource_max_age: float):
        self.admission = WorkerAdmission(resources, limits, inference_device, resource_max_age)
        self.capacity = capacity
        self.timeout = timeout
        self.history = history
        self.resources = resources
        self.model_dir = model_dir
        self.inference_device = inference_device
        self.records: dict[UUID, TaskRecord] = {}
        self.runners: dict[UUID, asyncio.Task] = {}
        self.finished: dict[UUID, None] = {}

    def submit(self, task: TaskSpec, *, task_id: UUID | None = None,
               on_finish: Callable[[TaskRecord], None] | None = None,
               deadline: float | None = None) -> TaskState:
        state = TaskState(
            task_id=task_id or uuid4(), kind=task.kind, status="queued", created_at=datetime.now(UTC),
        )
        record = TaskRecord(state, on_finish=on_finish)
        self.records[state.task_id] = record
        runner = asyncio.create_task(self.run(task, record, deadline))
        self.runners[state.task_id] = runner
        runner.add_done_callback(lambda _: self.runners.pop(state.task_id, None))
        return state

    def finish(self, record: TaskRecord, status: Literal[
        "completed", "failed", "cancelled", "timed_out",
    ], error: str | None = None) -> None:
        record.state.status = status
        record.state.error = error
        record.state.finished_at = datetime.now(UTC)
        if record.on_finish is not None:
            record.on_finish(record)
        self.finished[record.state.task_id] = None
        if len(self.finished) > self.history:
            oldest = next(iter(self.finished))
            del self.finished[oldest]
            del self.records[oldest]

    async def run(self, task: TaskSpec, record: TaskRecord, deadline: float | None = None) -> None:
        try:
            async with asyncio.timeout_at(deadline) as lease:
                await self.admission.acquire(record.state.task_id, task)
                record.state.status = "running"
                record.state.started_at = datetime.now(UTC)
                self.resources.active_tasks += 1
                started_at = monotonic()
                try:
                    record.result = await execute_in_worker(
                        task, task.timeout_seconds or self.timeout, self.model_dir, self.inference_device,
                    )
                    record.execution_seconds = monotonic() - started_at
                finally:
                    self.resources.active_tasks -= 1
                    self.admission.release(record.state.task_id)
        except TimeoutError:
            self.finish(record, "timed_out", "lease_expired" if lease.expired() else "execution_timeout")
        except (TaskFailure, ResourceLimitError) as error:
            self.finish(record, "failed", str(error))
        except Exception:
            logger.exception("Local worker execution failed for task %s", record.state.task_id)
            self.finish(record, "failed", "worker_failed")
        else:
            self.finish(record, "completed")

    def cancel(self, record: TaskRecord) -> asyncio.Task | None:
        if record.state.status not in ACTIVE_STATES:
            return None
        self.finish(record, "cancelled")
        runner = self.runners[record.state.task_id]
        runner.cancel()
        return runner

    async def close(self) -> None:
        runners = list(self.runners.items())
        for task_id, _ in runners:
            if record := self.records.get(task_id):
                self.cancel(record)
        await asyncio.gather(*(runner for _, runner in runners), return_exceptions=True)
