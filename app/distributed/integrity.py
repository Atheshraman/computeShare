import base64
import hashlib
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.execution.operations import (
    ChecksumResult, ChecksumTask, MatrixResult, MatrixTask, StatisticsResult,
    StatisticsTask, TaskResult, TaskSpec,
)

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
