from types import SimpleNamespace
from uuid import uuid4

from app import resources


def test_sample_with_missing_gpu_driver_and_no_available_ram(monkeypatch):
    def missing_driver():
        raise resources.nvml.NVMLError_DriverNotLoaded()

    monkeypatch.setattr(resources.nvml, "nvmlInit", missing_driver)
    monkeypatch.setattr(resources.psutil, "cpu_percent", lambda interval: 34.2)
    monkeypatch.setattr(
        resources.psutil, "virtual_memory",
        lambda: SimpleNamespace(total=1024, available=0, percent=100),
    )
    node_id = uuid4()
    monitor = resources.ResourceMonitor(node_id, 1.0, gpu_enabled=True)
    snapshot = monitor.collect()
    assert snapshot.node_id == node_id
    assert snapshot.cpu.utilization_percent == 34.2
    assert snapshot.gpu.model_dump() == {"status": "unavailable", "devices": []}
    assert snapshot.memory.available_bytes == 0
    assert snapshot.memory.utilization_percent == 100
