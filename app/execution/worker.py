import os
import sys
from pathlib import Path

from pydantic import ValidationError

from app.execution.operations import ClassificationTask, OnnxTask, TrainingTask, execute, task_input
from app.inference.registry import INFERENCE_EXIT_CODES, InferenceError

COMPUTATION_FAILED = 2


def run_task(data):
    try:
        task = task_input.validate_json(data)
        if isinstance(task, ClassificationTask):
            from app.inference.classifier import classify

            result = classify(
                task, Path(os.environ["COMPUTESHARE_WORKER_MODEL_DIR"]),
                os.environ["COMPUTESHARE_WORKER_DEVICE"],
            )
        elif isinstance(task, OnnxTask):
            from app.inference.custom import infer

            result = infer(task, Path(os.environ["COMPUTESHARE_WORKER_MODEL_DIR"]),
                           os.environ["COMPUTESHARE_WORKER_DEVICE"])
        elif isinstance(task, TrainingTask):
            from app.training import train_logistic

            result = train_logistic(task)
        else:
            result = execute(task)
    except InferenceError as error:
        return INFERENCE_EXIT_CODES.get(str(error), INFERENCE_EXIT_CODES["inference_failed"])
    except (ArithmeticError, ValidationError, ValueError):
        return COMPUTATION_FAILED
    return result.model_dump_json().encode()


def main() -> int:
    if sys.argv[-1] == "--persistent-onnx":
        for line in sys.stdin.buffer:
            output = run_task(line)
            if isinstance(output, int):
                output = str(output).encode("ascii")
            sys.stdout.buffer.write(output + b"\n")
            sys.stdout.buffer.flush()
        return 0
    output = run_task(sys.stdin.buffer.read())
    if isinstance(output, int):
        return output
    sys.stdout.buffer.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
