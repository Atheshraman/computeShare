from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.inference.registry import MODELS, InferenceError


class ModelCapability(BaseModel):
    model_id: str
    model_version: str
    model_sha256: str
    labels_sha256: str
    device: Literal["cpu", "cuda", "dml"]


class CapabilityProbe:
    def __init__(self, directory: Path, device: Literal["cpu", "cuda", "dml"]):
        self.directory = directory
        self.device = device
        self.cache: dict[tuple[str, str], tuple[tuple, ModelCapability | None]] = {}

    def collect(self) -> list[ModelCapability]:
        available = []
        for key, model in MODELS.items():
            try:
                stats = [(self.directory / asset.name).stat() for asset in (model.weights, model.labels)]
            except OSError:
                self.cache.pop(key, None)
                continue
            version = tuple((stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) for stat in stats)
            cached = self.cache.get(key)
            if cached is None or cached[0] != version:
                capability = None
                try:
                    weights = model.weights.read_verified(self.directory)
                    model.labels.read_verified(self.directory)
                    from app.inference.classifier import inference_session

                    inference_session(weights, self.device, 1)
                    capability = ModelCapability(
                        model_id=model.model_id, model_version=model.version,
                        model_sha256=model.weights.sha256, labels_sha256=model.labels.sha256,
                        device=self.device,
                    )
                except (ImportError, InferenceError):
                    pass
                self.cache[key] = (version, capability)
            else:
                capability = cached[1]
            if capability is not None:
                available.append(capability)
        return available
