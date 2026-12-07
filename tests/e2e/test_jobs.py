import hashlib
import os
import time
from collections import Counter
from urllib.error import HTTPError

import pytest

from .test_discovery import request, run_node, wait_for
from .test_network import SETTINGS, add_peer, wait_for_state
from .test_tasks import matrix_task

JOB_SETTINGS = SETTINGS | {
    "COMPUTESHARE_PEER_TIMEOUT": "2",
    "COMPUTESHARE_GPU_MONITORING": "false",
}
WORKLOAD = 100 if os.getenv("COMPUTESHARE_TEST_100_TASKS") == "1" else 12


def arithmetic(count, *, offset=0):
    return [
        {"kind": "math", "operation": "multiply", "left": index + offset, "right": 2}
        for index in range(count)
    ]


def submit(port, tasks, **options):
    return request(port, "jobs", method="POST", payload={"tasks": tasks, **options})["id"]


def wait_job(port, job_id, status=None):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        detail = request(port, f"jobs/{job_id}")
        if detail["status"] not in ("queued", "running") or detail["status"] == status:
            return detail
        time.sleep(0.15)
    pytest.fail(f"Job {job_id} did not reach expected state")


def check_results(port, job, count, *, offset=0):
    assert job["status"] == "completed", job
    assert request(port, f"jobs/{job['id']}/progress") == {
        "status": "completed", "total": count, "queued": 0, "running": 0,
        "completed": count, "failed": 0, "cancelled": 0,
    }
    aggregate = request(port, f"jobs/{job['id']}/result")
    assert aggregate["job_id"] == job["id"]
    assert aggregate["integrity"] == "verified"
    assert len(aggregate["results"]) == count
    for position, task in enumerate(job["tasks"]):
        assert task["position"] == position
        assert request(port, f"jobs/{job['id']}/tasks/{task['id']}/result") == {
            "kind": "math", "value": (position + offset) * 2,
        }
        entry = aggregate["results"][position]
        assert (entry["position"], entry["task_id"], entry["attempt_id"]) == (
            position, task["id"], task["attempt_id"],
        )
        value = float((position + offset) * 2)
        expected = hashlib.sha256(f'{{"kind":"math","value":{value}}}'.encode()).hexdigest()
        assert entry["result_sha256"] == task["result_sha256"] == expected
        assert entry["input_sha256"] == task["input_sha256"]
        assert entry["result"] == {"kind": "math", "value": value}


def test_single_worker_job_and_results_survive_restart(tmp_path):
    with run_node(tmp_path, "single", settings=JOB_SETTINGS) as (port, node):
        job_id = submit(port, arithmetic(WORKLOAD), mode="local")
        job = wait_job(port, job_id)
        check_results(port, job, WORKLOAD)
        assert {task["worker_id"] for task in job["tasks"]} == {node}

    with run_node(tmp_path, "single", settings=JOB_SETTINGS) as (port, restarted):
        assert restarted == node
        assert request(port, "jobs")[0]["id"] == job_id
        check_results(port, request(port, f"jobs/{job_id}"), WORKLOAD)


def test_three_worker_round_robin_and_two_simultaneous_jobs(tmp_path):
    with (
        run_node(tmp_path, "coordinator", settings=JOB_SETTINGS) as (port, local_id),
        run_node(tmp_path, "remote-b", settings=JOB_SETTINGS) as (b, b_id),
        run_node(tmp_path, "remote-c", settings=JOB_SETTINGS) as (c, c_id),
    ):
        add_peer(port, b)
        add_peer(port, c)
        wait_for_state(port, b_id, "AVAILABLE")
        wait_for_state(port, c_id, "AVAILABLE")
        first = submit(port, arithmetic(WORKLOAD))
        second = submit(port, arithmetic(6, offset=1000))
        for job_id, count, offset in ((first, WORKLOAD, 0), (second, 6, 1000)):
            job = wait_job(port, job_id)
            check_results(port, job, count, offset=offset)
            workers = [local_id, *sorted((b_id, c_id))]
            actual = [task["worker_id"] for task in job["tasks"]]
            assert actual == [workers[index % 3] for index in range(count)]
            assert set(Counter(actual)) == set(workers)
        assert [job["id"] for job in request(port, "jobs")] == [second, first]
        for worker_port in (b, c):
            assert request(worker_port, "tasks")


def test_jobs_handle_invalid_input_no_workers_rejection_and_cancellation(tmp_path):
    with run_node(tmp_path, "coordinator", settings=JOB_SETTINGS) as (port, _):
        for inputs, options, code in (
            ([], {}, 422),
            ([{"kind": "script"}], {}, 422),
            (arithmetic(1), {"include_local": False}, 503),
        ):
            with pytest.raises(HTTPError) as rejected:
                submit(port, inputs, **options)
            assert rejected.value.code == code

        with run_node(
            tmp_path, "limited", settings=JOB_SETTINGS | {"COMPUTESHARE_TASK_TIMEOUT": "5"},
        ) as (worker, worker_id):
            add_peer(port, worker)
            wait_for_state(port, worker_id, "AVAILABLE")
            with pytest.raises(HTTPError) as unsigned:
                request(worker, "worker/tasks", method="POST", payload=arithmetic(1)[0])
            assert unsigned.value.code == 401
            rejected_job = submit(port, [arithmetic(1)[0] | {"timeout_seconds": 6}], include_local=False)
            failed = wait_job(port, rejected_job)
            assert failed["status"] == "failed"
            assert failed["tasks"][0]["error"] == "worker_rejected_422"
            remote_job = submit(port, [matrix_task()] * 3, include_local=False)
            remote_task = request(port, f"jobs/{remote_job}")["tasks"][0]["id"]
            wait_for(
                lambda: request(worker, f"tasks/{remote_task}"),
                lambda task: task["status"] == "running",
            )
            assert request(port, f"jobs/{remote_job}/cancel", method="POST")["status"] == "cancelled"
            assert request(worker, f"tasks/{remote_task}")["status"] == "cancelled"
            assert request(port, f"jobs/{remote_job}/progress")["cancelled"] == 3

        job_id = submit(port, [matrix_task()] + arithmetic(12), mode="local")
        assert wait_job(port, job_id, "running")["status"] == "running"
        assert request(port, f"jobs/{job_id}/cancel", method="POST")["status"] == "cancelled"
        progress = request(port, f"jobs/{job_id}/progress")
        assert (progress["queued"], progress["running"], progress["cancelled"]) == (0, 0, 13)
