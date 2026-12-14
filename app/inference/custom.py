"""Install and run locally approved, self-contained ONNX models."""

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.execution.operations import MAX_VALUES, OnnxResult, OnnxTask
from app.inference.registry import InferenceError

MAX_MODEL_BYTES = 64 * 1024 * 1024


def read_model(path: Path) -> bytes:
    try:
        with path.open("rb") as source:
            model = source.read(MAX_MODEL_BYTES + 1)
    except FileNotFoundError:
        raise InferenceError("model_missing") from None
    except OSError:
        raise InferenceError("model_unreadable") from None
    if not model or len(model) > MAX_MODEL_BYTES:
        raise InferenceError("model_unreadable")
    return model


def session_for(model: bytes):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    # Load from bytes so the worker does not provide a filesystem model path.
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1 or any(
        tensor.type != "tensor(float)" for tensor in (*inputs, *outputs)
    ):
        raise ValueError("Expected one float32 input tensor and one float32 output tensor")
    return session


def install(source: Path, model_dir: Path) -> str:
    model = read_model(source)
    session_for(model)
    digest = hashlib.sha256(model).hexdigest()
    directory = model_dir / "custom"
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, delete=False) as temporary:
        path = Path(temporary.name)
    try:
        path.write_bytes(model)
        path.replace(directory / f"{digest}.onnx")
    finally:
        path.unlink(missing_ok=True)
    return digest


@lru_cache(maxsize=1)
def verified_session(path: Path, digest: str, file_state):
    model = read_model(path)
    if hashlib.sha256(model).hexdigest() != digest:
        raise InferenceError("model_checksum_mismatch")
    return session_for(model)


def infer(task: OnnxTask, model_dir: Path) -> OnnxResult:
    import numpy as np

    path = model_dir / "custom" / f"{task.model_sha256}.onnx"
    try:
        stat = path.stat()
    except FileNotFoundError:
        raise InferenceError("model_missing") from None
    except OSError:
        raise InferenceError("model_unreadable") from None
    try:
        with np.errstate(over="raise"):
            values = np.asarray(task.values, dtype=np.float32).reshape(task.input_shape)
        session = verified_session(path, task.model_sha256, (
            stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
        ))
        output, = session.run(None, {session.get_inputs()[0].name: values})
        if output.size > MAX_VALUES or output.ndim > 8 or not np.isfinite(output).all():
            raise ValueError("Output exceeds the supported tensor limits")
    except InferenceError:
        raise
    except Exception as error:
        raise InferenceError("inference_failed") from error
    return OnnxResult(kind=task.kind, model_sha256=task.model_sha256,
                      output_shape=list(output.shape), values=output.ravel().tolist())


def main():
    from app.main import Settings

    parser = argparse.ArgumentParser(description="Install a trusted ONNX model on this ComputeShare node.")
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    settings = Settings()
    try:
        print(install(args.model, settings.model_dir or settings.data_dir / "models"))
    except Exception as error:
        parser.exit(1, f"Unable to install model: {error}\n")


if __name__ == "__main__":
    main()
