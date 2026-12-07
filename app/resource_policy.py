from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class WorkerLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    concurrency: int = Field(default=2, ge=1, le=16)
    cpu_limit_percent: float = Field(default=100, ge=1, le=100)
    min_free_ram_mib: int = Field(default=128, ge=0, le=1_048_576)
    ram_budget_mib: int | None = Field(default=None, ge=1, le=1_048_576)
    min_free_vram_mib: int = Field(default=0, ge=0, le=1_048_576)
    vram_budget_mib: int | None = Field(default=None, ge=1, le=1_048_576)


class WorkerAvailability(BaseModel):
    state: Literal["available", "paused", "throttled"]
    reasons: list[Literal["operator_paused", "cpu_pressure", "low_memory", "stale_resources"]]
    limits: WorkerLimits
    inference_device: Literal["cpu", "cuda", "dml"]
    running_tasks: int = Field(ge=0)
    reserved_ram_bytes: int = Field(ge=0)
    reserved_vram_bytes: int = Field(ge=0)
