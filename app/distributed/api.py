import asyncio
import json
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.distributed.coordinator import Coordinator
from app.distributed.integrity import IntegrityError, sha256
from app.distributed.predictive import InsufficientTrainingData
from app.distributed.scheduler import SchedulerName
from app.execution.api import MAX_REQUEST
from app.execution.operations import TaskResult, TaskSpec, task_output
from app.network import local_operator

router = APIRouter(prefix="/api/v1/jobs")
scheduler_router = APIRouter(prefix="/api/v1/scheduler")
MAX_JOB_BYTES = 4 * MAX_REQUEST


class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tasks: list[TaskSpec] = Field(min_length=1, max_length=256)
    mode: Literal["local", "cluster"] = "cluster"
    include_local: bool = True
    scheduler: SchedulerName = "round_robin"


def coordinator(request: Request) -> Coordinator:
    if not local_operator(request) or request.headers.get("origin"):
        raise HTTPException(403, "Local operator request required")
    return request.app.state.coordinator


def require_job(current: Coordinator, job_id: UUID) -> dict:
    job = current.store.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


@scheduler_router.get("/model")
async def scheduler_model(current: Coordinator = Depends(coordinator)) -> dict:
    if current.predictor is None:
        return {"status": "untrained", "fallback": "hardware_aware"}
    return current.predictor.report


@scheduler_router.post("/train")
async def train_scheduler(current: Coordinator = Depends(coordinator)) -> dict:
    try:
        return await current.train_predictor()
    except InsufficientTrainingData as error:
        raise HTTPException(409, str(error)) from None


@router.post("", status_code=202)
async def submit_job(request: Request, current: Coordinator = Depends(coordinator)) -> dict:
    data = bytearray()
    try:
        async with asyncio.timeout(5):
            async for chunk in request.stream():
                if len(data) + len(chunk) > MAX_JOB_BYTES:
                    raise HTTPException(413, "Job input too large")
                data.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "Job submission timed out") from None
    try:
        job = JobInput.model_validate_json(data)
    except ValidationError:
        raise HTTPException(422, "Invalid job input") from None
    if job.mode == "local" and not job.include_local:
        raise HTTPException(422, "Local jobs require the local worker")
    if any(len(task.model_dump_json().encode()) > MAX_REQUEST for task in job.tasks):
        raise HTTPException(413, "Task input too large for worker dispatch")
    job_id = current.submit(job.tasks, job.include_local, job.mode == "cluster", job.scheduler)
    return require_job(current, job_id)


@router.get("")
async def list_jobs(current: Coordinator = Depends(coordinator),
                    limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)) -> list[dict]:
    return current.store.list_jobs(limit, offset)


@router.get("/{job_id}")
async def job_detail(job_id: UUID, current: Coordinator = Depends(coordinator)) -> dict:
    job = require_job(current, job_id)
    return {**job, "tasks": current.store.tasks(job_id)}


@router.get("/{job_id}/progress")
async def progress(job_id: UUID, current: Coordinator = Depends(coordinator)) -> dict:
    job = require_job(current, job_id)
    return {"status": job["status"], **current.store.progress(job_id)}


@router.get("/{job_id}/tasks/{task_id}/result")
async def task_result(job_id: UUID, task_id: UUID, current: Coordinator = Depends(coordinator)) -> TaskResult:
    row = current.store.task(job_id, task_id)
    if row is None:
        raise HTTPException(404, "Job task not found")
    if row["status"] != "completed" or row["result"] is None:
        raise HTTPException(409, "Job task has no completed result")
    if row["attempt_id"] is not None and row["result_sha256"] != sha256(row["result"]):
        raise HTTPException(409, "Stored task result failed its checksum")
    return task_output.validate_json(row["result"])


@router.get("/{job_id}/tasks/{task_id}/attempts")
async def task_attempts(job_id: UUID, task_id: UUID,
                        current: Coordinator = Depends(coordinator)) -> list[dict]:
    if current.store.task(job_id, task_id) is None:
        raise HTTPException(404, "Job task not found")
    return current.store.attempts(job_id, task_id)


@router.get("/{job_id}/result")
async def job_result(job_id: UUID, current: Coordinator = Depends(coordinator)) -> StreamingResponse:
    job = require_job(current, job_id)
    if job["status"] != "completed":
        raise HTTPException(409, "Job has no complete result")
    expected_tasks = job["expected_tasks"]
    try:
        current.store.verify_result_set(job_id, expected_tasks)
        if expected_tasks is None:
            for row in current.store.result_rows(job_id):
                task_output.validate_json(row["result"])
    except (IntegrityError, ValidationError):
        raise HTTPException(409, "Stored job results failed validation") from None

    async def body():
        integrity = "legacy" if expected_tasks is None else "verified"
        yield f'{{"job_id":"{job_id}","integrity":"{integrity}","results":['
        for position, row in enumerate(current.store.result_rows(job_id)):
            metadata = json.dumps({
                "task_id": row["id"], "position": row["position"], "worker_id": row["worker_id"],
                "attempt_id": row["attempt_id"], "input_sha256": row["input_sha256"],
                "result_sha256": row["result_sha256"],
            })
            prefix = "," if position else ""
            yield prefix + metadata[:-1] + ',"result":' + row["result"] + "}"
        yield "]}"

    return StreamingResponse(body(), media_type="application/json")


@router.post("/{job_id}/cancel")
async def cancel_job(job_id: UUID, current: Coordinator = Depends(coordinator)) -> dict:
    job = require_job(current, job_id)
    if job["status"] not in ("queued", "running", "cancelled"):
        raise HTTPException(409, "Job is already terminal")
    await current.cancel(job_id)
    return require_job(current, job_id)
