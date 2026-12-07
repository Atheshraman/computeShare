import sys

from pydantic import ValidationError

from app.execution.operations import execute, task_input

COMPUTATION_FAILED = 2


def main() -> int:
    try:
        task = task_input.validate_json(sys.stdin.buffer.read())
        result = execute(task)
    except (ArithmeticError, ValidationError, ValueError):
        return COMPUTATION_FAILED
    sys.stdout.buffer.write(result.model_dump_json().encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
