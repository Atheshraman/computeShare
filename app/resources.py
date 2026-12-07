import asyncio
import logging
import platform
from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic
from typing import Literal
from uuid import UUID

import psutil
import pynvml as nvml
from fastapi import APIRouter, Request
from pydantic import AwareDatetime, BaseModel, Field, model_validator

from app.inference.capability import CapabilityProbe, ModelCapability
from app.resource_policy import WorkerAvailability

router = APIRouter(prefix="/api/v1")
logger = logging.getLogger("uvicorn.error")


class CPUResources(BaseModel):
    model: str = Field(max_length=256)
    logical_cores: int = Field(ge=1)
    physical_cores: int | None = Field(default=None, ge=1)
    utilization_percent: float = Field(ge=0, le=100)


class MemoryResources(BaseModel):
    total_bytes: int = Field(ge=1)
    available_bytes: int = Field(ge=0)
    utilization_percent: float = Field(ge=0, le=100)

    @model_validator(mode="after")
    def check_available(self):
        if self.available_bytes > self.total_bytes:
            raise ValueError("available memory exceeds total memory")
        return self


class GPUDevice(BaseModel):
    name: str = Field(max_length=256)
    memory: MemoryResources
    utilization_percent: float | None = Field(default=None, ge=0, le=100)


class GPUResources(BaseModel):
    status: Literal["available", "unavailable", "disabled"]
    devices: list[GPUDevice] = Field(max_length=64)


class ResourceSnapshot(BaseModel):
    node_id: UUID
    sampled_at: AwareDatetime
    cpu: CPUResources
    memory: MemoryResources
    gpu: GPUResources
    active_tasks: int = Field(ge=0)
    models: list[ModelCapability] = Field(default_factory=list, max_length=64)
    worker_availability: WorkerAvailability | None = None


class ResourceReading(BaseModel):
    snapshot: ResourceSnapshot
    age_seconds: float = Field(ge=0, allow_inf_nan=False)


class ClusterResources(BaseModel):
    node_id: UUID
    node_name: str
    connection_state: str
    freshness: Literal["current", "stale", "unavailable"]
    resources: ResourceReading | None = None
    round_trip_ms: float | None = None


class ResourceMonitor:
    def __init__(self, node_id: UUID, interval: float, gpu_enabled: bool,
                 capability_probe: CapabilityProbe | None = None):
        self.node_id = node_id
        self.interval = interval
        self.gpu_enabled = gpu_enabled
        self.capability_probe = capability_probe
        self.worker_availability: Callable[[ResourceSnapshot], WorkerAvailability] | None = None
        self.on_sample: Callable[[], None] | None = None
        self.nvml_ready = False
        self.active_tasks = 0
        self.snapshot: ResourceSnapshot | None = None
        self.sample_clock = 0.0
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None
        self.cpu_model = (platform.processor() or platform.machine())[:256]
        self.logical_cores = psutil.cpu_count() or 1
        self.physical_cores = psutil.cpu_count(logical=False)

    def gpu_resources(self) -> GPUResources:
        if not self.gpu_enabled:
            return GPUResources(status="disabled", devices=[])
        try:
            if not self.nvml_ready:
                nvml.nvmlInit()
                self.nvml_ready = True
            devices = []
            for index in range(min(64, nvml.nvmlDeviceGetCount())):
                try:
                    handle = nvml.nvmlDeviceGetHandleByIndex(index)
                    name = nvml.nvmlDeviceGetName(handle)
                    if isinstance(name, bytes):
                        name = name.decode(errors="replace")
                    memory = nvml.nvmlDeviceGetMemoryInfo(handle)
                    if memory.total <= 0:
                        continue
                    try:
                        usage = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
                    except nvml.NVMLError:
                        usage = None
                    devices.append(GPUDevice(
                        name=name[:256], utilization_percent=usage,
                        memory=MemoryResources(
                            total_bytes=memory.total, available_bytes=memory.free,
                            utilization_percent=100 * (memory.total - memory.free) / memory.total,
                        ),
                    ))
                except nvml.NVMLError:
                    continue
            return GPUResources(status="available" if devices else "unavailable", devices=devices)
        except nvml.NVMLError:
            return GPUResources(status="unavailable", devices=[])

    def collect(self) -> ResourceSnapshot:
        cpu_usage = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        return ResourceSnapshot(
            node_id=self.node_id, sampled_at=datetime.now(UTC),
            cpu=CPUResources(
                model=self.cpu_model, logical_cores=self.logical_cores,
                physical_cores=self.physical_cores, utilization_percent=cpu_usage,
            ),
            memory=MemoryResources(
                total_bytes=memory.total, available_bytes=memory.available,
                utilization_percent=memory.percent,
            ),
            gpu=self.gpu_resources(), active_tasks=self.active_tasks,
            models=self.capability_probe.collect() if self.capability_probe else [],
        )

    async def sample(self) -> None:
        self.snapshot = await asyncio.to_thread(self.collect)
        self.sample_clock = monotonic()
        if self.on_sample is not None:
            self.on_sample()

    async def start(self) -> None:
        await self.sample()
        self.task = asyncio.create_task(self.run())

    async def run(self) -> None:
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=self.interval)
            except TimeoutError:
                try:
                    await self.sample()
                except (OSError, psutil.Error, ValueError):
                    logger.exception("Resource sampling failed")

    async def close(self) -> None:
        self.stop.set()
        if self.task is not None:
            await self.task
        if self.nvml_ready:
            try:
                nvml.nvmlShutdown()
            except nvml.NVMLError:
                logger.warning("NVML shutdown failed")

    def reading(self) -> ResourceReading:
        assert self.snapshot is not None
        snapshot = self.snapshot
        if self.worker_availability is not None:
            snapshot = snapshot.model_copy(update={
                "worker_availability": self.worker_availability(snapshot),
                "active_tasks": self.active_tasks,
            })
        return ResourceReading(snapshot=snapshot, age_seconds=monotonic() - self.sample_clock)


@router.get("/resources")
async def local_resources(request: Request) -> ResourceSnapshot:
    return request.app.state.resources.reading().snapshot


@router.get("/resources/cpu")
async def cpu_resources(request: Request) -> CPUResources:
    return request.app.state.resources.reading().snapshot.cpu


@router.get("/resources/memory")
async def memory_resources(request: Request) -> MemoryResources:
    return request.app.state.resources.reading().snapshot.memory


@router.get("/resources/gpu")
async def gpu_resources(request: Request) -> GPUResources:
    return request.app.state.resources.reading().snapshot.gpu


@router.get("/cluster/resources")
async def cluster_resources(request: Request) -> list[ClusterResources]:
    return request.app.state.network.cluster_resources(request.app.state.resource_max_age)
