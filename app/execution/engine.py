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
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ValidationError

from app.execution.admission import ResourceLimitError, WorkerAdmission
from app.execution.operations import OnnxTask, TaskResult, TaskSpec, task_output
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


async def start_worker(model_dir: Path, device: str, directory: str, *arguments):
    # The fixed worker entry point receives validated JSON through stdin.
    env = {key: value for key, value in os.environ.items() if key.upper() in ("SYSTEMROOT", "WINDIR")}
    env["COMPUTESHARE_WORKER_MODEL_DIR"] = str(model_dir.resolve())
    env["COMPUTESHARE_WORKER_DEVICE"] = device
    if device == "cuda":
        env.update({key: value for key, value in os.environ.items()
                    if key.upper() in ("PATH", "CUDA_PATH", "LD_LIBRARY_PATH")})
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    return await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_module('app.execution.worker', run_name='__main__')",
        str(WORKER_ROOT), *arguments, cwd=directory, env=env, creationflags=flags,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=512 * 1024,
    )


async def run_isolated(task: TaskSpec, timeout: float, model_dir: Path, device: str, directory: str) -> TaskResult:
    spawn = asyncio.create_task(start_worker(model_dir, device, directory))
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
    return decode_result(task, process.returncode, output)


def decode_result(task: TaskSpec, returncode: int, output: bytes) -> TaskResult:
    if returncode == COMPUTATION_FAILED:
        raise TaskFailure("computation_failed")
    if returncode in WORKER_INFERENCE_ERRORS:
        raise TaskFailure(WORKER_INFERENCE_ERRORS[returncode])
    if returncode != 0:
        raise TaskFailure("worker_failed")
    try:
        result = task_output.validate_json(output)
    except ValidationError:
        raise TaskFailure("invalid_worker_output") from None
    if result.kind != task.kind:
        raise TaskFailure("invalid_worker_output")
    return result


class OnnxWorkers:
    def __init__(self, model_dir: Path, device: str):
        self.model_dir = model_dir
        self.device = device
        self.idle = []
        self.directory = None

    @staticmethod
    async def stop(process):
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.communicate()

    async def execute(self, task: OnnxTask, timeout: float) -> TaskResult:
        process = self.idle.pop() if self.idle else None
        spawn = None
        try:
            async with asyncio.timeout(timeout):
                if process is None or process.returncode is not None:
                    if self.directory is None:
                        self.directory = TemporaryDirectory(prefix="computeshare-onnx-")
                    spawn = asyncio.create_task(start_worker(
                        self.model_dir, self.device, self.directory.name, "--persistent-onnx",
                    ))
                    process = None
                    process = await asyncio.shield(spawn)
                    spawn = None
                process.stdin.write(task.model_dump_json().encode() + b"\n")
                await process.stdin.drain()
                response = await process.stdout.readline()
                if not response:
                    raise TaskFailure("worker_failed")
                code = int(response) if response.strip().isdigit() else 0
                if not code:
                    result = decode_result(task, 0, response)
                if len(self.idle) < 2:
                    self.idle.append(process)
                    process = None
                if code:
                    return decode_result(task, code, b"")
                return result
        finally:
            if spawn is not None:
                try:
                    process = await spawn
                except OSError:
                    pass
            if process is not None:
                await self.stop(process)

    async def close(self):
        await asyncio.gather(*(self.stop(process) for process in self.idle))
        self.idle.clear()
        if self.directory is not None:
            self.directory.cleanup()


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
        self.onnx_workers = OnnxWorkers(model_dir, inference_device)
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
                started_at = perf_counter()
                try:
                    timeout = task.timeout_seconds or self.timeout
                    if isinstance(task, OnnxTask):
                        record.result = await self.onnx_workers.execute(task, timeout)
                    else:
                        record.result = await execute_in_worker(task, timeout, self.model_dir, self.inference_device)
                    record.execution_seconds = perf_counter() - started_at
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
        await self.onnx_workers.close()
