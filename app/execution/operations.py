import base64
import hashlib
import math
from statistics import mean
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, field_validator, model_validator

MAX_MATRIX_SIZE = 192
MAX_VALUES = 8192
MAX_FILE_BYTES = 256 * 1024
MAX_FILE_BASE64 = ((MAX_FILE_BYTES + 2) // 3) * 4

Row = Annotated[list[FiniteFloat], Field(min_length=1, max_length=MAX_MATRIX_SIZE)]
Matrix = Annotated[list[Row], Field(min_length=1, max_length=MAX_MATRIX_SIZE)]


class TaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    timeout_seconds: float | None = Field(default=None, ge=0.05, le=120)


class MathTask(TaskInput):
    kind: Literal["math"]
    operation: Literal["add", "subtract", "multiply", "divide"]
    left: FiniteFloat
    right: FiniteFloat


class ChecksumTask(TaskInput):
    kind: Literal["checksum"]
    data_base64: str = Field(max_length=MAX_FILE_BASE64)

    @field_validator("data_base64")
    @classmethod
    def validate_file(cls, value: str) -> str:
        try:
            data = base64.b64decode(value, validate=True)
        except ValueError:
            raise ValueError("Expected base64-encoded file content") from None
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("File exceeds 256 KiB")
        return value


class MatrixTask(TaskInput):
    kind: Literal["matrix_multiply"]
    left: Matrix
    right: Matrix

    @model_validator(mode="after")
    def validate_dimensions(self):
        left_width = len(self.left[0])
        right_width = len(self.right[0])
        if any(len(row) != left_width for row in self.left):
            raise ValueError("Left matrix must be rectangular")
        if any(len(row) != right_width for row in self.right):
            raise ValueError("Right matrix must be rectangular")
        if left_width != len(self.right):
            raise ValueError("Matrix dimensions are incompatible")
        return self


class StatisticsTask(TaskInput):
    kind: Literal["statistics"]
    values: list[FiniteFloat] = Field(min_length=1, max_length=MAX_VALUES)


TaskSpec = Annotated[
    MathTask | ChecksumTask | MatrixTask | StatisticsTask, Field(discriminator="kind"),
]
task_input = TypeAdapter(TaskSpec)


class TaskOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MathResult(TaskOutput):
    kind: Literal["math"]
    value: FiniteFloat


class ChecksumResult(TaskOutput):
    kind: Literal["checksum"]
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(ge=0, le=MAX_FILE_BYTES)


class MatrixResult(TaskOutput):
    kind: Literal["matrix_multiply"]
    value: Matrix


class StatisticsResult(TaskOutput):
    kind: Literal["statistics"]
    count: int = Field(ge=1, le=MAX_VALUES)
    minimum: FiniteFloat
    maximum: FiniteFloat
    mean: FiniteFloat


TaskResult = Annotated[
    MathResult | ChecksumResult | MatrixResult | StatisticsResult, Field(discriminator="kind"),
]
task_output = TypeAdapter(TaskResult)


def execute(task: TaskSpec) -> TaskResult:
    match task:
        case MathTask(operation=operation, left=left, right=right):
            match operation:
                case "add":
                    value = left + right
                case "subtract":
                    value = left - right
                case "multiply":
                    value = left * right
                case "divide":
                    value = left / right
            return MathResult(kind=task.kind, value=value)
        case ChecksumTask(data_base64=encoded):
            data = base64.b64decode(encoded, validate=True)
            return ChecksumResult(
                kind=task.kind, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data),
            )
        case MatrixTask(left=left, right=right):
            columns = list(zip(*right, strict=True))
            values = [
                [math.fsum(a * b for a, b in zip(row, column, strict=True)) for column in columns]
                for row in left
            ]
            return MatrixResult(kind=task.kind, value=values)
        case StatisticsTask(values=values):
            count = len(values)
            return StatisticsResult(
                kind=task.kind, count=count, minimum=min(values), maximum=max(values),
                mean=mean(values),
            )
