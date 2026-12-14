import hashlib
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.inference.registry import MODELS, InferenceError
from app.inference.custom import MAX_MODEL_BYTES, read_model, session_for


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
        custom_keys = set()
        for path in sorted((self.directory / "custom").glob("*.onnx")):
            if len(available) >= 64:
                break
            digest = path.stem
            if not re.fullmatch(r"[a-f0-9]{64}", digest):
                continue
            key = (digest, "custom")
            custom_keys.add(key)
            try:
                stat = path.stat()
                if not path.is_file() or not 0 < stat.st_size <= MAX_MODEL_BYTES:
                    continue
                version = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                if key not in self.cache or self.cache[key][0] != version:
                    capability = None
                    try:
                        model = read_model(path)
                        if hashlib.sha256(model).hexdigest() == digest:
                            if self.device != "cpu":
                                session_for(model, self.device)
                            capability = ModelCapability(
                                model_id=digest, model_version="custom", model_sha256=digest,
                                labels_sha256="", device=self.device,
                            )
                    except (ImportError, ValueError):
                        pass
                    self.cache[key] = (version, capability)
                if capability := self.cache[key][1]:
                    available.append(capability)
            except OSError:
                self.cache.pop(key, None)
        for key in self.cache.keys() - MODELS.keys() - custom_keys:
            del self.cache[key]
        return available
