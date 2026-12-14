from dataclasses import dataclass
from typing import Literal

from app.execution.operations import (
    ClassificationTask, ChecksumTask, MatrixTask, OnnxTask, StatisticsTask, TaskSpec, TrainingTask,
)
from app.inference.registry import MODELS
from app.resources import ClusterResources

SchedulerName = Literal["round_robin", "equal", "hardware_aware", "predictive"]
MIB = 1024 * 1024


@dataclass(frozen=True)
class Workload:
    key: str
    memory_bytes: int
    compute_seconds: float


def describe(spec: TaskSpec) -> Workload:
    if isinstance(spec, TrainingTask):
        rows, columns = len(spec.train), len(spec.train[0].features)
        return Workload(f"logistic:{rows}:{columns}:{spec.epochs}", 96 * MIB,
                        rows * columns * spec.epochs / 20_000_000)
    if isinstance(spec, OnnxTask):
        return Workload(f"onnx:{spec.model_sha256}:{len(spec.values)}", 96 * MIB, 0.05)
    if isinstance(spec, ClassificationTask):
        count = len(spec.images_base64)
        return Workload(f"{spec.model_id}:{spec.model_version}:{count}", (384 + 8 * count) * MIB, 0.14 * count)
    if isinstance(spec, MatrixTask):
        rows, inner, columns = len(spec.left), len(spec.right), len(spec.right[0])
        return Workload(
            f"matrix:{rows}:{inner}:{columns}",
            96 * MIB + 64 * (rows * inner + inner * columns + rows * columns),
            rows * inner * columns / 8_000_000,
        )
    if isinstance(spec, ChecksumTask):
        length = len(spec.data_base64)
        return Workload(f"checksum:{length.bit_length()}", 96 * MIB + 4 * length, length / 150_000_000)
    if isinstance(spec, StatisticsTask):
        length = len(spec.values)
        return Workload(f"statistics:{length.bit_length()}", 96 * MIB + 64 * length, length / 1_000_000)
    return Workload("math", 96 * MIB, 0.001)


def model_ready(spec: TaskSpec, entry: ClusterResources) -> bool:
    if not isinstance(spec, OnnxTask):
        return True
    return entry.freshness == "current" and entry.resources is not None and any(
        model.model_version == "custom" and model.model_sha256 == spec.model_sha256
        for model in entry.resources.snapshot.models
    )


def estimate(spec: TaskSpec, workload: Workload, entry: ClusterResources,
             measured_seconds: float | None) -> float | None:
    if entry.freshness != "current" or entry.resources is None or not model_ready(spec, entry):
        return None
    snapshot = entry.resources.snapshot
    if snapshot.memory.available_bytes < workload.memory_bytes:
        return None
    utilization = snapshot.cpu.utilization_percent
    acceleration = 1.0
    if isinstance(spec, OnnxTask):
        capability = next(item for item in snapshot.models
                          if item.model_version == "custom" and item.model_sha256 == spec.model_sha256)
        if capability.device != "cpu" and snapshot.gpu.devices:
            gpu_utilization = snapshot.gpu.devices[0].utilization_percent
            if gpu_utilization is not None:
                utilization = gpu_utilization
    if isinstance(spec, ClassificationTask):
        model = MODELS.get((spec.model_id, spec.model_version))
        if model is None:
            return None
        capability = next((
            item for item in snapshot.models
            if (item.model_id, item.model_version, item.model_sha256, item.labels_sha256)
            == (model.model_id, model.version, model.weights.sha256, model.labels.sha256)
        ), None)
        if capability is None:
            return None
        if capability.device != "cpu":
            if capability.device == "cuda" and not snapshot.gpu.devices:
                return None
            if snapshot.gpu.devices:
                gpu = snapshot.gpu.devices[0]
                if gpu.memory.available_bytes < (256 + 16 * len(spec.images_base64)) * MIB:
                    return None
                if gpu.utilization_percent is not None:
                    utilization = gpu.utilization_percent
            acceleration = 4.0

    headroom = max(0.15, 1 - utilization / 100)
    active_penalty = 1 + 0.20 * snapshot.active_tasks
    if measured_seconds is not None:
        return max(0.02, measured_seconds) * active_penalty / max(0.5, headroom)
    cores = min(256, snapshot.cpu.physical_cores or snapshot.cpu.logical_cores)
    parallelism = min(2, cores) if isinstance(spec, ClassificationTask) else 1
    cpu_contention = max(1, min(8, cores) * headroom)
    transport = (entry.round_trip_ms or 0) / 1000
    return (0.20 + workload.compute_seconds / (parallelism * acceleration)) * (
        active_penalty * (1 + 1 / cpu_contention) / headroom
    ) + transport
