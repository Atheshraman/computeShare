import base64
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from app.execution.operations import ClassificationResult, ClassificationTask, ImageClass, ImagePrediction
from app.inference.registry import InferenceError, get_model

MAX_PIXELS = 4_194_304
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_bytes: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(image_bytes), formats=["JPEG", "PNG"]) as image:
            width, height = image.size
            shortest, longest = sorted((width, height))
            if (
                shortest < 1 or width * height > MAX_PIXELS
                or longest > shortest * 32 or getattr(image, "n_frames", 1) != 1
            ):
                raise InferenceError("invalid_image")
            oriented = ImageOps.exif_transpose(image).convert("RGB")
            width, height = oriented.size
            shortest = min(width, height)
            resized = oriented.resize(
                (round(width * 256 / shortest), round(height * 256 / shortest)),
                Image.Resampling.BILINEAR,
            )
            left, top = (resized.width - 224) // 2, (resized.height - 224) // 2
            crop = resized.crop((left, top, left + 224, top + 224))
            pixels = np.asarray(crop, dtype=np.float32) / np.float32(255)
            return np.ascontiguousarray(((pixels - MEAN) / STD).transpose(2, 0, 1))
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise InferenceError("invalid_image") from None


def inference_session(weights: bytes, device: Literal["cpu", "cuda", "dml"],
                      batch_size: int) -> ort.InferenceSession:
    provider = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "dml": "DmlExecutionProvider",
    }[device]
    if provider not in ort.get_available_providers():
        raise InferenceError("inference_device_unavailable")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    if device == "dml":
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_free_dimension_override_by_name("N", batch_size)
    try:
        if device == "cuda":
            ort.preload_dlls()
        session = ort.InferenceSession(weights, sess_options=options, providers=[provider])
    except Exception as error:
        reason = "inference_failed" if device == "cpu" else "inference_device_unavailable"
        raise InferenceError(reason) from error
    if session.get_providers()[0] != provider:
        raise InferenceError("inference_device_unavailable")
    session.disable_fallback()
    return session


def classify(task: ClassificationTask, root: Path,
             device: Literal["cpu", "cuda", "dml"]) -> ClassificationResult:
    model = get_model(task.model_id, task.model_version)
    weights = model.weights.read_verified(root)
    label_lines = model.labels.read_verified(root).decode("utf-8").splitlines()
    labels = [line.split(maxsplit=1) for line in label_lines]
    if len(labels) != 1000 or any(len(label) != 2 for label in labels):
        raise InferenceError("inference_failed")
    images = [base64.b64decode(value, validate=True) for value in task.images_base64]
    batch = np.stack([preprocess(data) for data in images])
    session = inference_session(weights, device, len(images))
    try:
        input_name = session.get_inputs()[0].name
        scores = np.asarray(session.run(None, {input_name: batch})[0], dtype=np.float64)
    except Exception as error:
        raise InferenceError("inference_failed") from error
    if scores.shape != (len(images), len(labels)) or not np.isfinite(scores).all():
        raise InferenceError("inference_failed")
    exponentials = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
    predictions = [
        ImagePrediction(
            image_sha256=hashlib.sha256(image).hexdigest(),
            classes=[
                ImageClass(
                    class_index=int(index), synset=labels[index][0], label=labels[index][1],
                    probability=float(row[index]),
                )
                for index in np.argsort(-row, kind="stable")[:task.top_k]
            ],
        )
        for image, row in zip(images, probabilities, strict=True)
    ]
    return ClassificationResult(
        kind="image_classification", model_id=model.model_id, model_version=model.version,
        model_sha256=model.weights.sha256, labels_sha256=model.labels.sha256,
        provider=session.get_providers()[0], predictions=predictions,
    )
