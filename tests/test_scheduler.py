from datetime import UTC, datetime
from uuid import uuid4

from app.distributed.scheduler import MIB, describe, estimate
from app.execution.operations import ClassificationTask
from app.inference.capability import ModelCapability
from app.inference.registry import RESNET18
from app.resources import (
    CPUResources, ClusterResources, GPUDevice, GPUResources, MemoryResources, ResourceReading, ResourceSnapshot,
)


def test_classification_estimate_requires_fresh_readings_and_gpu_memory():
    task = ClassificationTask(kind="image_classification", images_base64=["aW1hZ2U="])
    workload = describe(task)
    node_id = uuid4()
    capability = ModelCapability(
        model_id=RESNET18.model_id, model_version=RESNET18.version, model_sha256=RESNET18.weights.sha256,
        labels_sha256=RESNET18.labels.sha256, device="cuda",
    )
    device = GPUDevice(
        name="test GPU", utilization_percent=0,
        memory=MemoryResources(total_bytes=2048 * MIB, available_bytes=128 * MIB, utilization_percent=93.75),
    )
    snapshot = ResourceSnapshot(
        node_id=node_id, sampled_at=datetime.now(UTC), active_tasks=0,
        cpu=CPUResources(model="test CPU", logical_cores=8, physical_cores=4, utilization_percent=0),
        memory=MemoryResources(total_bytes=4096 * MIB, available_bytes=2048 * MIB, utilization_percent=50),
        gpu=GPUResources(status="available", devices=[device]), models=[capability],
    )
    entry = ClusterResources(
        node_id=node_id, node_name="worker", connection_state="AVAILABLE", freshness="current",
        resources=ResourceReading(snapshot=snapshot, age_seconds=1),
    )
    assert estimate(task, workload, entry, None) is None
    device.memory.available_bytes = 1024 * MIB
    unloaded = estimate(task, workload, entry, 0.5)
    assert unloaded == 0.5
    device.utilization_percent = 90
    assert estimate(task, workload, entry, 0.5) > unloaded
    entry.freshness = "stale"
    assert estimate(task, workload, entry, 0.5) is None
