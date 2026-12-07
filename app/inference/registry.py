import argparse
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BLOCK_SIZE = 1024 * 1024


class InferenceError(ValueError):
    pass


INFERENCE_EXIT_CODES = {
    "model_missing": 10,
    "model_unreadable": 11,
    "model_checksum_mismatch": 12,
    "model_version_unsupported": 13,
    "invalid_image": 14,
    "inference_device_unavailable": 15,
    "inference_failed": 16,
}


@dataclass(frozen=True)
class Artifact:
    name: str
    url: str
    size: int
    sha256: str

    def read_verified(self, root: Path) -> bytes:
        try:
            with (root / self.name).open("rb") as file:
                data = file.read(self.size + 1)
        except FileNotFoundError:
            raise InferenceError("model_missing") from None
        except OSError:
            raise InferenceError("model_unreadable") from None
        if len(data) != self.size or hashlib.sha256(data).hexdigest() != self.sha256:
            raise InferenceError("model_checksum_mismatch")
        return data

    def fetch(self, root: Path) -> None:
        try:
            self.read_verified(root)
            return
        except InferenceError:
            pass
        root.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=root, delete=False) as target:
                temporary = Path(target.name)
                with urlopen(self.url, timeout=30) as response:
                    remaining = self.size
                    while remaining:
                        block = response.read(min(remaining, BLOCK_SIZE))
                        if not block:
                            break
                        target.write(block)
                        remaining -= len(block)
                    if remaining or response.read(1):
                        raise InferenceError("model_checksum_mismatch")
            with temporary.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != self.sha256:
                    raise InferenceError("model_checksum_mismatch")
            os.replace(temporary, root / self.name)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Model:
    model_id: str
    version: str
    weights: Artifact
    labels: Artifact


RESNET18 = Model(
    "resnet18", "v1-7",
    Artifact(
        "resnet18-v1-7.onnx",
        "https://huggingface.co/onnxmodelzoo/resnet18-v1-7/resolve/"
        "e7cb849a949bdceba02356b8b923d53cc01108e1/resnet18-v1-7.onnx",
        46820737,
        "4e8f8653e7a2222b3904cc3fe8e304cd8b339ce1d05fd24688162f86fb6df52c",
    ),
    Artifact(
        "imagenet-synset.txt", "https://s3.amazonaws.com/onnx-model-zoo/synset.txt", 31675,
        "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355",
    ),
)
MODELS = {(RESNET18.model_id, RESNET18.version): RESNET18}


def get_model(model_id: str, version: str) -> Model:
    model = MODELS.get((model_id, version))
    if model is None:
        raise InferenceError("model_version_unsupported")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Install an approved ComputeShare model into a local cache.")
    parser.add_argument("--directory", type=Path, default=Path(".computeshare/models"))
    options = parser.parse_args()
    for artifact in (RESNET18.weights, RESNET18.labels):
        artifact.fetch(options.directory)
    print(f"Verified {RESNET18.model_id} {RESNET18.version} in {options.directory}")


if __name__ == "__main__":
    main()
