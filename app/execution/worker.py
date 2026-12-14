import os
import sys
from pathlib import Path

from pydantic import ValidationError

from app.execution.operations import ClassificationTask, OnnxTask, execute, task_input
from app.inference.registry import INFERENCE_EXIT_CODES, InferenceError

COMPUTATION_FAILED = 2


def main() -> int:
    try:
        task = task_input.validate_json(sys.stdin.buffer.read())
        if isinstance(task, ClassificationTask):
            from app.inference.classifier import classify

            result = classify(
                task, Path(os.environ["COMPUTESHARE_WORKER_MODEL_DIR"]),
                os.environ["COMPUTESHARE_WORKER_DEVICE"],
            )
        elif isinstance(task, OnnxTask):
            from app.inference.custom import infer

            result = infer(task, Path(os.environ["COMPUTESHARE_WORKER_MODEL_DIR"]))
        else:
            result = execute(task)
    except InferenceError as error:
        return INFERENCE_EXIT_CODES.get(str(error), INFERENCE_EXIT_CODES["inference_failed"])
    except (ArithmeticError, ValidationError, ValueError):
        return COMPUTATION_FAILED
    sys.stdout.buffer.write(result.model_dump_json().encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
