import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from app.distributed.scheduler import MIB, Workload
from app.execution.operations import ClassificationTask, TaskSpec
from app.resources import ClusterResources

MIN_SAMPLES = 20
MIN_JOBS = 5
BYTES_PER_SECOND = 10 * MIB

Features = dict[str, str | float]


class Estimator(Protocol):
    def predict(self, rows: list[Features]): ...


def features(spec: TaskSpec, workload: Workload, worker: ClusterResources,
             input_bytes: int, history: float | None) -> Features | None:
    if worker.freshness != "current" or worker.resources is None:
        return None
    snapshot = worker.resources.snapshot
    gpu = snapshot.gpu.devices[0] if snapshot.gpu.devices else None
    kind = spec.kind
    device = "cpu"
    batch = 1
    if isinstance(spec, ClassificationTask):
        kind += f":{spec.model_id}:{spec.model_version}"
        batch = len(spec.images_base64)
        provider = next((
            model.device for model in snapshot.models
            if (model.model_id, model.model_version) == (spec.model_id, spec.model_version)
        ), None)
        device = provider or "unavailable"
    return {
        "worker_id": str(worker.node_id),
        "workload": kind,
        "device": device,
        "cpu_model": snapshot.cpu.model,
        "cpu_cores": float(min(snapshot.cpu.logical_cores, 256)),
        "cpu_load": snapshot.cpu.utilization_percent / 100,
        "available_ram_gib": min(snapshot.memory.available_bytes, 2**50) / 2**30,
        "gpu_reported": float(gpu is not None),
        "gpu_model": gpu.name if gpu else "unreported",
        "gpu_load": (gpu.utilization_percent or 0) / 100 if gpu else 0.0,
        "available_vram_gib": min(gpu.memory.available_bytes, 2**50) / 2**30 if gpu else 0.0,
        "peer_rtt_seconds": min(worker.round_trip_ms or 0.0, 60_000) / 1000,
        "active_tasks": float(min(snapshot.active_tasks, 256)),
        "input_mib": input_bytes / MIB,
        "batch_size": float(batch),
        "workload_complexity": workload.compute_seconds,
        "historical_seconds": history or 0.0,
    }


def training_group(row: Features) -> tuple[str | float, str | float, str | float]:
    return row["worker_id"], row["workload"], row["device"]


def valid_prediction(value: float) -> bool:
    return math.isfinite(value) and 0 < value <= 360


@dataclass(frozen=True)
class TrainedPredictor:
    estimator: Estimator
    groups: frozenset[tuple[str | float, str | float, str | float]]
    report: dict

    def predict(self, row: Features) -> float | None:
        if training_group(row) not in self.groups:
            return None
        try:
            prediction = float(self.estimator.predict([row])[0])
        except (ValueError, TypeError, IndexError, OverflowError, FloatingPointError):
            return None
        return prediction if valid_prediction(prediction) else None


class InsufficientTrainingData(ValueError):
    pass


def train(samples: list) -> TrainedPredictor:
    jobs = list(dict.fromkeys(sample["job_id"] for sample in samples))
    if len(samples) < MIN_SAMPLES or len(jobs) < MIN_JOBS:
        raise InsufficientTrainingData(f"Training requires {MIN_SAMPLES} successful tasks across {MIN_JOBS} completed jobs")
    held_out = set(jobs[-max(1, len(jobs) // 5):])
    inputs, observations, testing_inputs, testing_observations = [], [], [], []
    for sample in samples:
        row = json.loads(sample["features"])
        duration = sample["execution_seconds"]
        if sample["job_id"] in held_out:
            testing_inputs.append(row)
            testing_observations.append(duration)
        else:
            inputs.append(row)
            observations.append(duration)
    if len(inputs) < 8 or len(testing_inputs) < 2:
        raise InsufficientTrainingData("Training needs at least eight older and two held-out task samples")

    import numpy as np
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline

    estimators = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=48, max_depth=8, min_samples_leaf=2, n_jobs=1, random_state=17,
        ),
    }
    metrics = {}
    pipelines = {}
    for label, estimator in estimators.items():
        pipeline = make_pipeline(
            DictVectorizer(),
            TransformedTargetRegressor(regressor=estimator, func=np.log, inverse_func=np.exp),
        )
        pipeline.fit(inputs, observations)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            predictions = pipeline.predict(testing_inputs)
        if any(not valid_prediction(float(value)) for value in predictions):
            metrics[label] = {"mae_seconds": None, "rmse_seconds": None}
            continue
        errors = predictions - np.asarray(testing_observations)
        metrics[label] = {
            "mae_seconds": float(np.mean(np.abs(errors))),
            "rmse_seconds": float(np.sqrt(np.mean(errors**2))),
        }
        pipelines[label] = pipeline
    if not pipelines:
        raise InsufficientTrainingData("Neither model produced valid predictions on the held-out jobs")
    selected = min(pipelines, key=lambda label: metrics[label]["mae_seconds"])
    predictor = pipelines[selected]
    all_inputs = inputs + testing_inputs
    predictor.fit(all_inputs, observations + testing_observations)
    return TrainedPredictor(
        predictor, frozenset(training_group(row) for row in all_inputs),
        {
            "status": "ready", "selected_model": selected, "trained_at": datetime.now(UTC).isoformat(),
            "train_jobs": len(jobs) - len(held_out), "test_jobs": len(held_out),
            "train_samples": len(inputs), "test_samples": len(testing_inputs), "metrics": metrics,
        },
    )
