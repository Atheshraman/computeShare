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
MAX_IMAGE_BATCH = 16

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


class ClassificationTask(TaskInput):
    kind: Literal["image_classification"]
    model_id: str = Field(default="resnet18", pattern=r"^[a-z][a-z0-9-]{0,31}$")
    model_version: str = Field(default="v1-7", pattern=r"^[a-z0-9][a-z0-9.-]{0,31}$")
    images_base64: list[Annotated[str, Field(min_length=4, max_length=MAX_FILE_BASE64)]] = Field(
        min_length=1, max_length=MAX_IMAGE_BATCH,
    )
    top_k: int = Field(default=5, ge=1, le=10)

    @field_validator("images_base64")
    @classmethod
    def validate_images(cls, images: list[str]) -> list[str]:
        for encoded in images:
            try:
                data = base64.b64decode(encoded, validate=True)
            except ValueError:
                raise ValueError("Expected a base64-encoded image") from None
            if not 0 < len(data) <= MAX_FILE_BYTES:
                raise ValueError("Image exceeds 256 KiB")
        return images


class OnnxTask(TaskInput):
    kind: Literal["onnx_inference"]
    model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_shape: list[Annotated[int, Field(ge=1, le=MAX_VALUES)]] = Field(max_length=8)
    values: list[FiniteFloat] = Field(min_length=1, max_length=MAX_VALUES)

    @model_validator(mode="after")
    def validate_shape(self):
        if math.prod(self.input_shape) != len(self.values):
            raise ValueError("Input shape does not match the number of values")
        return self


Feature = Annotated[float, Field(ge=-1_000_000, le=1_000_000, allow_inf_nan=False)]
FeatureRow = Annotated[list[Feature], Field(min_length=1, max_length=16)]


class LabeledRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    features: FeatureRow
    label: int = Field(ge=0, le=1)


class TrainingTask(TaskInput):
    kind: Literal["train_logistic"]
    train: list[LabeledRow] = Field(min_length=2, max_length=256)
    validation: list[LabeledRow] = Field(min_length=2, max_length=256)
    learning_rate: float = Field(ge=0.0001, le=2)
    epochs: int = Field(ge=1, le=500)

    @model_validator(mode="after")
    def validate_dataset(self):
        width = len(self.train[0].features)
        for rows in (self.train, self.validation):
            if {row.label for row in rows} != {0, 1}:
                raise ValueError("Training and validation each need examples from both classes")
            if any(len(row.features) != width for row in rows):
                raise ValueError("All examples must have the same feature count")
        return self


TaskSpec = Annotated[
    MathTask | ChecksumTask | MatrixTask | StatisticsTask | ClassificationTask | OnnxTask | TrainingTask,
    Field(discriminator="kind"),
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


class ImageClass(TaskOutput):
    class_index: int = Field(ge=0, lt=1000)
    synset: str = Field(pattern=r"^n[0-9]{8}$")
    label: str = Field(min_length=1, max_length=256)
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)


class ImagePrediction(TaskOutput):
    image_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    classes: list[ImageClass] = Field(min_length=1, max_length=10)


class ClassificationResult(TaskOutput):
    kind: Literal["image_classification"]
    model_id: str
    model_version: str
    model_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    labels_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    provider: Literal["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"]
    predictions: list[ImagePrediction] = Field(min_length=1, max_length=MAX_IMAGE_BATCH)


class OnnxResult(TaskOutput):
    kind: Literal["onnx_inference"]
    model_sha256: str
    output_shape: list[int]
    values: list[FiniteFloat] = Field(max_length=MAX_VALUES)
    provider: Literal["CPUExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider"] = "CPUExecutionProvider"


class TrainingResult(TaskOutput):
    kind: Literal["train_logistic"]
    learning_rate: float = Field(ge=0.0001, le=2)
    epochs: int = Field(ge=1, le=500)
    validation_loss: FiniteFloat = Field(ge=0)
    validation_accuracy: float = Field(ge=0, le=1)
    weights: list[FiniteFloat] = Field(min_length=1, max_length=16)
    bias: FiniteFloat


TaskResult = Annotated[
    MathResult | ChecksumResult | MatrixResult | StatisticsResult | ClassificationResult | OnnxResult | TrainingResult,
    Field(discriminator="kind"),
]
task_output = TypeAdapter(TaskResult)


def execute(task: MathTask | ChecksumTask | MatrixTask | StatisticsTask) -> TaskResult:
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
