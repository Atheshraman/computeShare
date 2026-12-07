from datetime import UTC, datetime
from uuid import uuid4

from app.distributed.predictive import TrainedPredictor, features, training_group
from app.distributed.scheduler import describe, MIB
from app.execution.operations import MathTask
from app.resources import (
    CPUResources, ClusterResources, GPUResources, MemoryResources, ResourceReading, ResourceSnapshot,
)


def test_invalid_predictions_and_unknown_workers_fall_back():
    class Estimator:
        def predict(self, rows):
            return [rows[0]["duration"]]

    row = {"worker_id": "known", "workload": "math", "device": "cpu", "duration": 0.3}
    model = TrainedPredictor(Estimator(), frozenset({training_group(row)}), {})
    assert model.predict(row) == 0.3
    assert model.predict(row | {"worker_id": "unknown"}) is None
    assert model.predict(row | {"duration": float("nan")}) is None
    assert model.predict(row | {"duration": float("inf")}) is None
    assert model.predict(row | {"duration": -1}) is None


def test_live_load_is_passed_into_duration_prediction():
    class Estimator:
        def predict(self, rows):
            return [0.2 + rows[0]["cpu_load"]]

    node_id = uuid4()
    snapshot = ResourceSnapshot(
        node_id=node_id, sampled_at=datetime.now(UTC), active_tasks=0,
        cpu=CPUResources(model="CPU", logical_cores=8, physical_cores=4, utilization_percent=10),
        memory=MemoryResources(total_bytes=4096 * MIB, available_bytes=2048 * MIB, utilization_percent=50),
        gpu=GPUResources(status="unavailable", devices=[]),
    )
    worker = ClusterResources(
        node_id=node_id, node_name="worker", connection_state="AVAILABLE", freshness="current",
        resources=ResourceReading(snapshot=snapshot, age_seconds=0),
    )
    task = MathTask(kind="math", operation="add", left=1, right=2)
    idle = features(task, describe(task), worker, 64, 0.2)
    assert idle["historical_seconds"] == 0.2
    model = TrainedPredictor(Estimator(), frozenset({training_group(idle)}), {})
    snapshot.cpu.utilization_percent = 90
    busy = features(task, describe(task), worker, 64, 0.2)
    assert model.predict(busy) > model.predict(idle)
