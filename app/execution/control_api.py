from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ValidationError

from app.execution.admission import WorkerAdmission
from app.network import local_operator
from app.resource_policy import WorkerAvailability, WorkerLimits

router = APIRouter(prefix="/api/v1/worker")


def admission(request: Request) -> WorkerAdmission:
    if not local_operator(request) or request.headers.get("origin"):
        raise HTTPException(403, "Local operator request required")
    return request.app.state.tasks.admission


def availability(control: WorkerAdmission) -> WorkerAvailability:
    return control.snapshot(control.resources.snapshot)


@router.get("/availability")
async def worker_availability(control: WorkerAdmission = Depends(admission)) -> WorkerAvailability:
    return availability(control)


@router.post("/pause")
async def pause_worker(control: WorkerAdmission = Depends(admission)) -> WorkerAvailability:
    control.set_paused(True)
    return availability(control)


@router.post("/resume")
async def resume_worker(control: WorkerAdmission = Depends(admission)) -> WorkerAvailability:
    control.set_paused(False)
    return availability(control)


@router.patch("/limits")
async def update_limits(changes: dict[str, int | float | None],
                        control: WorkerAdmission = Depends(admission)) -> WorkerAvailability:
    try:
        limits = WorkerLimits.model_validate(control.limits.model_dump() | changes)
    except ValidationError:
        raise HTTPException(422, "Invalid worker limits") from None
    control.set_limits(limits)
    return availability(control)
