import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import ValidationError

from app.execution.engine import TaskEngine, TaskRecord, TaskState
from app.execution.operations import TaskResult, task_input
from app.network import local_operator

MAX_REQUEST = 1024 * 1024


def task_engine(request: Request) -> TaskEngine:
    if not local_operator(request) or request.headers.get("origin"):
        raise HTTPException(403, "Local operator request required")
    return request.app.state.tasks


router = APIRouter(prefix="/api/v1/tasks")


def get_record(engine: TaskEngine, task_id: UUID) -> TaskRecord:
    record = engine.records.get(task_id)
    if record is None:
        raise HTTPException(404, "Task not found")
    return record


@router.post("", status_code=202)
async def submit_task(request: Request, engine: TaskEngine = Depends(task_engine)) -> TaskState:
    data = bytearray()
    try:
        async with asyncio.timeout(5):
            async for chunk in request.stream():
                if len(data) + len(chunk) > MAX_REQUEST:
                    raise HTTPException(413, "Task input too large")
                data.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "Task submission timed out") from None
    try:
        task = task_input.validate_json(data)
    except ValidationError:
        raise HTTPException(422, "Invalid task input") from None
    if task.timeout_seconds is not None and task.timeout_seconds > engine.timeout:
        raise HTTPException(422, "Requested timeout exceeds the node limit")
    rejection = engine.admission.permanent_rejection(task)
    if rejection:
        raise HTTPException(422, rejection)
    if len(engine.runners) >= engine.capacity:
        raise HTTPException(429, "Task queue is full", headers={"Retry-After": "1"})
    return engine.submit(task)


@router.get("")
async def list_tasks(engine: TaskEngine = Depends(task_engine),
                     limit: int = Query(100, ge=1, le=256), offset: int = Query(0, ge=0)) -> list[TaskState]:
    return [record.state for record in list(reversed(engine.records.values()))[offset:offset + limit]]


@router.get("/{task_id}")
async def task_status(task_id: UUID, engine: TaskEngine = Depends(task_engine)) -> TaskState:
    return get_record(engine, task_id).state


@router.get("/{task_id}/result")
async def task_result(task_id: UUID, engine: TaskEngine = Depends(task_engine)) -> TaskResult:
    record = get_record(engine, task_id)
    if record.state.status != "completed" or record.result is None:
        raise HTTPException(409, f"Task has no result ({record.state.status})")
    return record.result


@router.post("/{task_id}/cancel")
async def cancel_task(task_id: UUID, engine: TaskEngine = Depends(task_engine)) -> TaskState:
    record = get_record(engine, task_id)
    runner = engine.cancel(record)
    if runner is not None:
        await asyncio.shield(asyncio.gather(runner, return_exceptions=True))
    elif record.state.status != "cancelled":
        raise HTTPException(409, f"Task is already {record.state.status}")
    return record.state
