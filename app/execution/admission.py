import asyncio
from dataclasses import dataclass
from time import monotonic
from typing import Literal
from uuid import UUID

from app.distributed.scheduler import MIB, describe
from app.execution.operations import ClassificationTask, OnnxTask, TaskSpec
from app.resource_policy import WorkerAvailability, WorkerLimits
from app.resources import ResourceMonitor, ResourceSnapshot


@dataclass(frozen=True)
class Reservation:
    ram_bytes: int
    vram_bytes: int


class ResourceLimitError(ValueError):
    pass


def requirement(task: TaskSpec, inference_device: str) -> Reservation:
    ram = describe(task).memory_bytes
    vram = 0
    if isinstance(task, ClassificationTask) and inference_device != "cpu":
        vram = (256 + 16 * len(task.images_base64)) * MIB
    if isinstance(task, OnnxTask) and inference_device != "cpu":
        vram = 256 * MIB
    return Reservation(ram, vram)


def exceeds_budget(reservation: Reservation, limits: WorkerLimits) -> str | None:
    if limits.ram_budget_mib is not None and reservation.ram_bytes > limits.ram_budget_mib * MIB:
        return "ram_budget_exceeded"
    if limits.vram_budget_mib is not None and reservation.vram_bytes > limits.vram_budget_mib * MIB:
        return "vram_budget_exceeded"
    return None


def task_fits(snapshot: ResourceSnapshot, task: TaskSpec) -> bool:
    availability = snapshot.worker_availability
    if availability is None:
        return True
    if availability.state != "available":
        return False
    needed = requirement(task, availability.inference_device)
    limits = availability.limits
    if exceeds_budget(needed, limits):
        return False
    return fits_memory(snapshot, needed, limits)


def fits_memory(snapshot: ResourceSnapshot, needed: Reservation, limits: WorkerLimits) -> bool:
    if snapshot.memory.available_bytes < limits.min_free_ram_mib * MIB + needed.ram_bytes:
        return False
    if needed.vram_bytes:
        if snapshot.gpu.devices:
            return snapshot.gpu.devices[0].memory.available_bytes >= (
                limits.min_free_vram_mib * MIB + needed.vram_bytes
            )
        if limits.min_free_vram_mib:
            return False
    return True


class WorkerAdmission:
    def __init__(self, resources: ResourceMonitor, limits: WorkerLimits,
                 inference_device: Literal["cpu", "cuda", "dml"], max_age: float):
        self.resources = resources
        self.limits = limits
        self.inference_device = inference_device
        self.max_age = max(max_age, resources.interval * 2 + 0.2)
        self.paused = False
        self.cpu_throttled = False
        self.reservations: dict[UUID, Reservation] = {}
        self.changed = asyncio.Event()
        resources.worker_availability = self.snapshot
        resources.on_sample = self.refresh

    def notify(self) -> None:
        changed, self.changed = self.changed, asyncio.Event()
        changed.set()

    def refresh(self) -> None:
        snapshot = self.resources.snapshot
        if snapshot is not None:
            limit = self.limits.cpu_limit_percent
            threshold = max(1, limit - 5) if self.cpu_throttled else limit
            self.cpu_throttled = limit < 100 and snapshot.cpu.utilization_percent >= threshold
        self.notify()

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.notify()

    def set_limits(self, limits: WorkerLimits) -> None:
        self.limits = limits
        self.cpu_throttled = False
        self.refresh()

    def reserved(self) -> Reservation:
        return Reservation(
            sum(item.ram_bytes for item in self.reservations.values()),
            sum(item.vram_bytes for item in self.reservations.values()),
        )

    def snapshot(self, resources: ResourceSnapshot) -> WorkerAvailability:
        reasons = []
        if self.paused:
            reasons.append("operator_paused")
        if self.cpu_throttled:
            reasons.append("cpu_pressure")
        if resources.memory.available_bytes < self.limits.min_free_ram_mib * MIB:
            reasons.append("low_memory")
        if monotonic() - self.resources.sample_clock > self.max_age:
            reasons.append("stale_resources")
        reserved = self.reserved()
        return WorkerAvailability(
            state="paused" if self.paused else ("throttled" if reasons else "available"),
            reasons=reasons, limits=self.limits, inference_device=self.inference_device,
            running_tasks=len(self.reservations),
            reserved_ram_bytes=reserved.ram_bytes, reserved_vram_bytes=reserved.vram_bytes,
        )

    def permanent_rejection(self, task: TaskSpec) -> str | None:
        return exceeds_budget(requirement(task, self.inference_device), self.limits)

    def permits(self, task: TaskSpec) -> bool:
        return task_fits(self.resources.reading().snapshot, task)

    async def acquire(self, task_id: UUID, task: TaskSpec) -> None:
        needed = requirement(task, self.inference_device)
        while True:
            changed = self.changed
            limits = self.limits
            reserved = self.reserved()
            error = exceeds_budget(needed, limits)
            if error is not None:
                raise ResourceLimitError(error)
            totals = Reservation(reserved.ram_bytes + needed.ram_bytes, reserved.vram_bytes + needed.vram_bytes)
            snapshot = self.resources.reading().snapshot
            if (
                len(self.reservations) < limits.concurrency
                and not exceeds_budget(totals, limits)
                and snapshot.worker_availability.state == "available"
                and fits_memory(snapshot, totals, limits)
            ):
                self.reservations[task_id] = needed
                return
            await changed.wait()

    def release(self, task_id: UUID) -> None:
        self.reservations.pop(task_id)
        self.notify()
