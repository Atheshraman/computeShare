from datetime import datetime
from threading import Event

from .test_discovery import request, run_node, wait_for
from .test_inference import fixtures, model_directory, task
from .test_job_integrity import result_fixture
from .test_jobs import JOB_SETTINGS, arithmetic, check_results, submit, wait_job
from .test_network import add_peer, wait_for_state

DELAYED = """
import asyncio
from app import main
from app.execution import engine

execute = engine.execute_in_worker
subprocess_failure_simulated = False
async def delayed(spec, *args):
    global subprocess_failure_simulated
    if spec.kind == "math" and spec.left == 99 and not subprocess_failure_simulated:
        subprocess_failure_simulated = True
        raise engine.TaskFailure("worker_failed")
    if spec.kind == "image_classification" or (spec.kind == "math" and spec.left == 1):
        await asyncio.sleep(5)
    return await execute(spec, *args)

engine.execute_in_worker = delayed
main.main()
"""


def stop_process(processes):
    processes[-1].kill()
    processes[-1].wait(timeout=10)


def wait_task(port, job_id, position, status):
    return wait_for(
        lambda: request(port, f"jobs/{job_id}")["tasks"][position],
        lambda task: task["status"] == status,
    )


def test_worker_crash_redispatches_unfinished_inference_and_worker_can_rejoin(tmp_path, model_directory):
    workers = []
    settings = JOB_SETTINGS | {"COMPUTESHARE_MODEL_DIR": str(model_directory)}
    with (
        run_node(tmp_path, "coordinator", settings=settings) as (port, _),
        run_node(tmp_path, "backup", settings=settings) as (backup_port, backup_id),
    ):
        with run_node(
            tmp_path, "failing", settings=settings, bootstrap=DELAYED, on_process=workers.append,
        ) as (failed_port, failed_id):
            add_peer(port, failed_port)
            wait_for_state(port, failed_id, "AVAILABLE")
            payload = arithmetic(1) + [task(fixtures()[:3])]
            job_id = submit(port, payload, include_local=False)
            preserved = wait_task(port, job_id, 0, "completed")
            interrupted = wait_task(port, job_id, 1, "running")
            assert interrupted["worker_id"] == failed_id
            add_peer(port, backup_port)
            wait_for_state(port, backup_id, "AVAILABLE")
            stop_process(workers)
            job = wait_job(port, job_id)
            assert job["status"] == "completed", job
            assert job["tasks"][0] == preserved
            output = request(port, f"jobs/{job_id}/result")
            assert len(output["results"]) == 2
            assert len(output["results"][1]["result"]["predictions"]) == 3
            attempts = request(port, f"jobs/{job_id}/tasks/{interrupted['id']}/attempts")
            assert [row["worker_id"] for row in attempts] == [failed_id, backup_id]
            assert [row["status"] for row in attempts] == ["failed", "completed"]
            assert attempts[0]["error"] in ("worker_offline", "worker_unreachable")
            assert attempts[0]["id"] != attempts[1]["id"]
            wait_for_state(port, failed_id, "OFFLINE")

        with run_node(tmp_path, "failing", settings=settings, port=failed_port) as (_, returned_id):
            assert returned_id == failed_id
            wait_for_state(port, failed_id, "AVAILABLE")
            fresh = wait_job(port, submit(port, arithmetic(2), include_local=False))
            assert fresh["status"] == "completed", fresh
            assert {item["worker_id"] for item in fresh["tasks"]} == {backup_id, failed_id}


def test_coordinator_crash_recovers_remote_jobs_without_recomputing_accepted_tasks(tmp_path):
    processes = []
    with run_node(tmp_path, "remote", settings=JOB_SETTINGS, bootstrap=DELAYED) as (worker_port, worker_id):
        with run_node(
            tmp_path, "coordinator", settings=JOB_SETTINGS, on_process=processes.append,
        ) as (port, coordinator_id):
            add_peer(port, worker_port)
            wait_for_state(port, worker_id, "AVAILABLE")
            job_id = submit(port, arithmetic(3), include_local=False)
            first = wait_task(port, job_id, 0, "completed")
            interrupted = wait_task(port, job_id, 1, "running")
            wait_for(lambda: request(worker_port, f"tasks/{interrupted['id']}"),
                     lambda state: state["status"] == "running")
            stop_process(processes)

        with run_node(tmp_path, "coordinator", settings=JOB_SETTINGS, port=port) as (_, restarted_id):
            assert coordinator_id == restarted_id
            final = wait_job(port, job_id)
            check_results(port, final, 3)
            assert final["tasks"][0] == first
            assert final["tasks"][1]["id"] == interrupted["id"]
            assert final["tasks"][1]["attempt_id"] != interrupted["attempt_id"]
            attempts = request(port, f"jobs/{job_id}/tasks/{interrupted['id']}/attempts")
            assert [row["status"] for row in attempts] == ["failed", "completed"]
            assert attempts[0]["error"] == "coordinator_restarted"
            assert all(row["worker_id"] == worker_id for row in attempts)


def test_leased_jobs_stop_at_retry_limit_and_back_off(tmp_path):
    settings = JOB_SETTINGS | {
        "COMPUTESHARE_TASK_RETRIES": "2",
        "COMPUTESHARE_TASK_LEASE_SECONDS": "0.4",
        "COMPUTESHARE_RETRY_BACKOFF_SECONDS": "0.2",
    }
    with run_node(tmp_path, "limited", settings=settings, bootstrap=DELAYED) as (port, _):
        job_id = submit(port, arithmetic(1, offset=1), mode="local")
        job = wait_job(port, job_id)
        assert job["status"] == "failed"
        attempts = request(port, f"jobs/{job_id}/tasks/{job['tasks'][0]['id']}/attempts")
        assert len({entry["id"] for entry in attempts}) == 3
        assert [(entry["status"], entry["error"]) for entry in attempts] == [("failed", "lease_expired")] * 3
        for previous, new, delay in zip(attempts[:2], attempts[1:], (0.2, 0.4), strict=True):
            started = datetime.fromisoformat(new["started_at"]).timestamp()
            failed = datetime.fromisoformat(previous["finished_at"]).timestamp()
            assert started - failed >= delay - 0.03
        assert request(port, f"jobs/{job_id}/progress")["completed"] == 0


def test_worker_process_failure_retries_on_same_healthy_backend(tmp_path):
    with run_node(tmp_path, "subprocess-failure", settings=JOB_SETTINGS, bootstrap=DELAYED) as (port, _):
        job_id = submit(port, arithmetic(1, offset=99), mode="local")
        job = wait_job(port, job_id)
        task_id = job["tasks"][0]["id"]
        attempts = request(port, f"jobs/{job_id}/tasks/{task_id}/attempts")
        assert [(entry["status"], entry["error"]) for entry in attempts] == [
            ("failed", "worker_failed"), ("completed", None),
        ]
        assert attempts[0]["worker_id"] == attempts[1]["worker_id"]
        check_results(port, job, 1, offset=99)


def test_running_job_fails_explicitly_when_all_workers_disappear(tmp_path):
    workers = []
    settings = JOB_SETTINGS | {"COMPUTESHARE_WORKER_WAIT_SECONDS": "1"}
    with (
        run_node(tmp_path, "solo-coordinator", settings=settings) as (port, _),
        run_node(tmp_path, "solo-worker", settings=settings, bootstrap=DELAYED,
                 on_process=workers.append) as (worker, worker_id),
    ):
        add_peer(port, worker)
        wait_for_state(port, worker_id, "AVAILABLE")
        job_id = submit(port, arithmetic(2, offset=1), include_local=False)
        wait_task(port, job_id, 0, "running")
        stop_process(workers)
        job = wait_job(port, job_id)
        assert job["status"] == "failed"
        assert [row["error"] for row in job["tasks"]] == ["no_workers_available"] * 2


def test_late_signed_reply_cannot_replace_retried_result(tmp_path):
    late = Event()
    settings = JOB_SETTINGS | {"COMPUTESHARE_TASK_LEASE_SECONDS": "3", "COMPUTESHARE_PEER_TIMEOUT": "4"}
    with (
        result_fixture(delayed_result=late) as (slow, slow_id),
        run_node(tmp_path, "coordinator", settings=settings) as (port, _),
        run_node(tmp_path, "backup", settings=settings) as (backup, backup_id),
    ):
        add_peer(port, slow)
        wait_for_state(port, slow_id, "AVAILABLE")
        job_id = submit(port, arithmetic(1, offset=3), include_local=False)
        interrupted = wait_task(port, job_id, 0, "running")
        add_peer(port, backup)
        wait_for_state(port, backup_id, "AVAILABLE")
        job = wait_job(port, job_id)
        assert job["status"] == "completed", job
        assert late.wait(timeout=8)
        attempts = request(port, f"jobs/{job_id}/tasks/{interrupted['id']}/attempts")
        assert [(row["worker_id"], row["status"], row["error"]) for row in attempts] == [
            (slow_id, "failed", "lease_expired"), (backup_id, "completed", None),
        ]
        check_results(port, job, 1, offset=3)
