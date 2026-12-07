from datetime import UTC, datetime
from time import monotonic
from uuid import uuid4

from app.distributed.scheduler import MIB
from app.execution.admission import WorkerAdmission, task_fits
from app.execution.operations import ClassificationTask, MathTask
from app.resource_policy import WorkerLimits
from app.resources import CPUResources, GPUDevice, GPUResources, MemoryResources, ResourceMonitor, ResourceSnapshot


def test_cpu_hysteresis_memory_floor_and_gpu_policy():
    node = uuid4()
    resources = ResourceMonitor(node, 1, False)
    resources.snapshot = ResourceSnapshot(
        node_id=node, sampled_at=datetime.now(UTC), active_tasks=0,
        cpu=CPUResources(model="test CPU", logical_cores=4, utilization_percent=80),
        memory=MemoryResources(total_bytes=2**30, available_bytes=2**30, utilization_percent=0),
        gpu=GPUResources(status="available", devices=[
            GPUDevice(
                name="test GPU", memory=MemoryResources(
                    total_bytes=1024 * MIB, available_bytes=400 * MIB, utilization_percent=60,
                ),
            )
        ]),
    )
    resources.sample_clock = monotonic()
    limits = WorkerLimits(cpu_limit_percent=75, vram_budget_mib=256)
    admission = WorkerAdmission(resources, limits, "dml", 20)
    admission.refresh()
    assert resources.reading().snapshot.worker_availability.reasons == ["cpu_pressure"]
    resources.snapshot.cpu.utilization_percent = 72
    admission.refresh()
    assert resources.reading().snapshot.worker_availability.state == "throttled"
    resources.snapshot.cpu.utilization_percent = 68
    admission.refresh()
    assert resources.reading().snapshot.worker_availability.state == "available"

    image_task = ClassificationTask(kind="image_classification", images_base64=["aW1hZ2U="])
    math = MathTask(kind="math", operation="add", left=1, right=2)
    assert admission.permanent_rejection(image_task) == "vram_budget_exceeded"
    assert admission.permanent_rejection(math) is None
    admission.set_limits(limits.model_copy(update={"vram_budget_mib": 512, "min_free_vram_mib": 160}))
    assert not task_fits(resources.reading().snapshot, image_task)
    assert task_fits(resources.reading().snapshot, math)
    resources.snapshot.memory.available_bytes = 64 * MIB
    admission.refresh()
    assert resources.reading().snapshot.worker_availability.reasons == ["low_memory"]
