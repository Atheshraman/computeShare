import base64
import hashlib
from urllib.error import HTTPError

import httpx
import pytest

from .test_discovery import request, run_node, wait_for

SETTINGS = {
    "COMPUTESHARE_GPU_MONITORING": "false",
    "COMPUTESHARE_TASK_CONCURRENCY": "1",
    "COMPUTESHARE_TASK_CAPACITY": "2",
    "COMPUTESHARE_TASK_TIMEOUT": "10",
    "COMPUTESHARE_TASK_HISTORY": "3",
}
MATH = {"kind": "math", "operation": "multiply", "left": 6, "right": 7}


def submit(port, payload):
    return request(port, "tasks", method="POST", payload=payload)


def finish(port, task_id):
    return wait_for(lambda: request(port, f"tasks/{task_id}"),
                    lambda task: task["status"] not in ("queued", "running"))


def matrix_task():
    matrix = [[1 + (index % 7)] * 192 for index in range(192)]
    return {"kind": "matrix_multiply", "left": matrix, "right": matrix}


def test_tasks_return_correct_results_and_bound_history(tmp_path):
    binary = b"ComputeShare\x00\xff"
    examples = [
        (MATH, {"kind": "math", "value": 42}),
        (
            {"kind": "checksum", "data_base64": base64.b64encode(binary).decode()},
            {"kind": "checksum", "sha256": hashlib.sha256(binary).hexdigest(),
             "size_bytes": len(binary)},
        ),
        (
            {"kind": "matrix_multiply", "left": [[1, 2, 3], [4, 5, 6]], "right": [[7], [8], [9]]},
            {"kind": "matrix_multiply", "value": [[50], [122]]},
        ),
        (
            {"kind": "statistics", "values": [-3, 2, 7]},
            {"kind": "statistics", "count": 3, "minimum": -3, "maximum": 7, "mean": 2},
        ),
    ]
    with run_node(tmp_path, "tasks", settings=SETTINGS) as (port, _):
        ids = []
        for payload, expected in examples:
            with httpx.Client(trust_env=False) as client:
                response = client.post(f"http://127.0.0.1:{port}/api/v1/tasks", json=payload)
            assert response.status_code == 202
            task_id = response.json()["task_id"]
            ids.append(task_id)
            state = finish(port, task_id)
            assert state["status"] == "completed", state
            assert state["created_at"] <= state["started_at"] <= state["finished_at"]
            assert request(port, f"tasks/{task_id}/result") == expected
        assert [task["task_id"] for task in request(port, "tasks?limit=2&offset=1")] == ids[1:3][::-1]
        with pytest.raises(HTTPError) as old_task:
            request(port, f"tasks/{ids[0]}")
        assert old_task.value.code == 404


def test_validation_worker_failures_and_timeout(tmp_path):
    with run_node(tmp_path, "failures", settings=SETTINGS) as (port, _):
        invalid_tasks = [
            {"kind": "python", "script": "print(42)"},
            {"kind": "checksum", "data_base64": "invalid!"},
            {"kind": "matrix_multiply", "left": [[1, 2]], "right": [[1]]},
            {"kind": "statistics", "values": [0] * 8193},
            MATH | {"left": "6"},
            MATH | {"timeout_seconds": 11},
        ]
        for payload in invalid_tasks:
            with pytest.raises(HTTPError) as failure:
                submit(port, payload)
            assert failure.value.code == 422

        with httpx.Client(trust_env=False) as client:
            url = f"http://127.0.0.1:{port}/api/v1/tasks"
            assert client.post(url, content=b"x" * (1024 * 1024 + 1)).status_code == 413
            assert client.post(url, json=MATH, headers={"Origin": "http://example.test"}).status_code == 403
        assert request(port, "tasks") == []

        failed = submit(port, MATH | {"operation": "divide", "right": 0})
        state = finish(port, failed["task_id"])
        assert (state["status"], state["error"]) == ("failed", "computation_failed")

        elapsed = submit(port, matrix_task() | {"timeout_seconds": 0.05})
        state = finish(port, elapsed["task_id"])
        assert (state["status"], state["error"]) == ("timed_out", "execution_timeout")
        with pytest.raises(HTTPError) as no_result:
            request(port, f"tasks/{elapsed['task_id']}/result")
        assert no_result.value.code == 409
        successful = submit(port, MATH)
        assert finish(port, successful["task_id"])["status"] == "completed"


def test_queue_capacity_running_and_queued_cancellation(tmp_path):
    with run_node(tmp_path, "cancel", settings=SETTINGS) as (port, _):
        running = submit(port, matrix_task())["task_id"]
        wait_for(lambda: request(port, f"tasks/{running}"), lambda task: task["status"] == "running")
        queued = submit(port, MATH)["task_id"]
        assert request(port, f"tasks/{queued}")["status"] == "queued"
        assert request(port, "health")["status"] == "ok"
        with pytest.raises(HTTPError) as rejected:
            submit(port, MATH)
        assert rejected.value.code == 429
        for task_id in (queued, running):
            cancelled = request(port, f"tasks/{task_id}/cancel", method="POST")
            assert cancelled["status"] == "cancelled"
            assert (cancelled["started_at"] is None) == (task_id == queued)
            assert request(port, f"tasks/{task_id}/cancel", method="POST") == cancelled
        replacement = submit(port, MATH)
        assert finish(port, replacement["task_id"])["status"] == "completed"


def test_two_worker_processes_can_run_concurrently(tmp_path):
    settings = SETTINGS | {"COMPUTESHARE_TASK_CONCURRENCY": "2"}
    with run_node(tmp_path, "parallel", settings=settings) as (port, _):
        payload = matrix_task()
        first = submit(port, payload)["task_id"]
        second = submit(port, payload)["task_id"]
        states = [finish(port, task_id) for task_id in (first, second)]
        assert all(state["status"] == "completed" for state in states), states
        assert max(state["started_at"] for state in states) < min(
            state["finished_at"] for state in states
        )
