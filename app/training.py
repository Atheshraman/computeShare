"""Built-in CPU training and portable export for binary tabular classification."""

import numpy as np

from app.execution.operations import TrainingResult, TrainingTask


def train_logistic(task: TrainingTask) -> TrainingResult:
    train = np.asarray([row.features for row in task.train], dtype=np.float64)
    labels = np.asarray([row.label for row in task.train], dtype=np.float64)
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-6)
    train = (train - center) / scale
    weights = np.zeros(train.shape[1], dtype=np.float64)
    bias = 0.0
    for _ in range(task.epochs):
        logits = train @ weights + bias
        gradient = np.exp(-np.logaddexp(0, -logits)) - labels
        weights -= task.learning_rate * (train.T @ gradient) / len(labels)
        bias -= task.learning_rate * gradient.mean()

    validation = np.asarray([row.features for row in task.validation], dtype=np.float64)
    expected = np.asarray([row.label for row in task.validation], dtype=np.float64)
    logits = ((validation - center) / scale) @ weights + bias
    loss = np.logaddexp(0, np.where(expected == 1, -logits, logits)).mean()
    # Fold training normalization into the exported linear layer.
    weights /= scale
    return TrainingResult(
        kind=task.kind, learning_rate=task.learning_rate, epochs=task.epochs,
        validation_loss=float(loss), validation_accuracy=float(((logits >= 0) == expected).mean()),
        weights=weights.tolist(), bias=float(bias - center @ weights),
    )


def export_onnx(result: TrainingResult) -> bytes:
    try:
        from onnx import TensorProto, checker, helper, numpy_helper
    except ModuleNotFoundError as error:
        raise RuntimeError("Install the export dependency with: python -m pip install onnx==1.23.2") from error

    count = len(result.weights)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "weights"], ["linear"]),
         helper.make_node("Add", ["linear", "bias"], ["logits"]),
         helper.make_node("Sigmoid", ["logits"], ["probability"])],
        "computeshare_binary_logistic",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, count])],
        [helper.make_tensor_value_info("probability", TensorProto.FLOAT, [None, 1])],
        [numpy_helper.from_array(np.asarray(result.weights, dtype=np.float32).reshape(count, 1), "weights"),
         numpy_helper.from_array(np.asarray([result.bias], dtype=np.float32), "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    checker.check_model(model)
    return model.SerializeToString()
