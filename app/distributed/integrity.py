import base64
import hashlib
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.execution.operations import (
    ChecksumResult, ChecksumTask, ClassificationResult, ClassificationTask, MatrixResult,
    MatrixTask, StatisticsResult, StatisticsTask, TaskResult, TaskSpec,
)
from app.inference.registry import InferenceError, get_model

SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class TaskAttempt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    job_id: UUID
    task_id: UUID
    attempt_id: UUID
    input_sha256: SHA256


class IntegrityError(ValueError):
    pass


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_result(spec: TaskSpec, result: TaskResult) -> None:
    if result.kind != spec.kind:
        raise IntegrityError("result_kind_mismatch")
    match spec, result:
        case MatrixTask(left=left, right=right), MatrixResult(value=matrix):
            if len(matrix) != len(left) or any(len(row) != len(right[0]) for row in matrix):
                raise IntegrityError("result_matrix_shape_mismatch")
        case ChecksumTask(data_base64=data), ChecksumResult(size_bytes=size):
            if len(base64.b64decode(data, validate=True)) != size:
                raise IntegrityError("result_file_size_mismatch")
        case StatisticsTask(values=values), StatisticsResult(
            count=count, minimum=minimum, maximum=maximum, mean=mean,
        ):
            if count != len(values) or not minimum <= mean <= maximum:
                raise IntegrityError("result_statistics_invalid")
        case ClassificationTask(), ClassificationResult():
            try:
                model = get_model(spec.model_id, spec.model_version)
            except InferenceError:
                raise IntegrityError("result_model_mismatch") from None
            if (result.model_id, result.model_version, result.model_sha256, result.labels_sha256) != (
                model.model_id, model.version, model.weights.sha256, model.labels.sha256,
            ):
                raise IntegrityError("result_model_mismatch")
            if len(result.predictions) != len(spec.images_base64):
                raise IntegrityError("result_image_count_mismatch")
            for encoded, prediction in zip(spec.images_base64, result.predictions, strict=True):
                image_sha256 = hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()
                if prediction.image_sha256 != image_sha256 or len(prediction.classes) != spec.top_k:
                    raise IntegrityError("result_image_mismatch")
                scores = [entry.probability for entry in prediction.classes]
                indices = {entry.class_index for entry in prediction.classes}
                if scores != sorted(scores, reverse=True) or len(indices) != spec.top_k or sum(scores) > 1.000001:
                    raise IntegrityError("result_class_scores_invalid")
