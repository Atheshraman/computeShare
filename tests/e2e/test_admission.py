import json
from urllib.error import HTTPError

import httpx
import pytest

from .test_discovery import request, run_node, wait_for
from .test_inference import fixtures, model_directory, task
from .test_jobs import JOB_SETTINGS, arithmetic, submit, wait_job
from .test_network import add_peer, wait_for_state
from .test_recovery import DELAYED, wait_task
from .test_scheduling import BOOTSTRAP
from .test_tasks import finish


def update_limits(port, **limits):
    return request(port, "worker/limits", method="PATCH", payload=limits)


def test_pause_drains_active_work_and_budgets_limit_concurrency(tmp_path):
    settings = JOB_SETTINGS | {"COMPUTESHARE_TASK_CONCURRENCY": "2", "COMPUTESHARE_WORKER_RAM_BUDGET_MIB": "128"}
    with run_node(tmp_path, "operator", settings=settings, bootstrap=DELAYED) as (port, _):
        workload = arithmetic(1, offset=1)[0]
        running = request(port, "tasks", method="POST", payload=workload)["task_id"]
        wait_for(lambda: request(port, f"tasks/{running}"), lambda row: row["status"] == "running")
        paused = request(port, "worker/pause", method="POST")
        assert (paused["state"], paused["running_tasks"]) == ("paused", 1)
        waiting = request(port, "tasks", method="POST", payload=workload)["task_id"]
        assert request(port, f"tasks/{waiting}")["status"] == "queued"
        assert request(port, "worker/resume", method="POST")["state"] == "available"
        assert request(port, f"tasks/{waiting}")["status"] == "queued"
        update_limits(port, ram_budget_mib=256, concurrency=1)
        assert request(port, f"tasks/{waiting}")["status"] == "queued"
        update_limits(port, ram_budget_mib=256, concurrency=2)
        wait_for(lambda: request(port, "worker/availability"), lambda state: state["running_tasks"] == 2)
        assert finish(port, running)["status"] == "completed"
        assert finish(port, waiting)["status"] == "completed"
        assert request(port, "worker/availability")["reserved_ram_bytes"] == 0

        update_limits(port, ram_budget_mib=64)
        with pytest.raises(HTTPError) as error:
            request(port, "tasks", method="POST", payload=workload)
        assert error.value.code == 422
        assert json.load(error.value)["error"]["message"] == "ram_budget_exceeded"
        assert request(port, "health")["status"] == "ok"


def test_cpu_pressure_moves_unstarted_inference_and_resumes_worker(tmp_path, model_directory):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"memory": 2**30, "utilization": 5}))
    general = JOB_SETTINGS | {"COMPUTESHARE_MODEL_DIR": str(model_directory)}
    loaded = general | {
        "SCHEDULER_TEST_PROFILE": str(profile), "SCHEDULER_TEST_DELAY": "4",
        "COMPUTESHARE_WORKER_CPU_LIMIT_PERCENT": "70", "COMPUTESHARE_RESOURCE_INTERVAL": "0.25",
    }
    with (
        run_node(tmp_path, "coordinator", settings=general) as (port, _),
        run_node(tmp_path, "loaded", settings=loaded, bootstrap=BOOTSTRAP) as (worker, worker_id),
        run_node(tmp_path, "backup", settings=general) as (backup, backup_id),
    ):
        add_peer(port, worker)
        wait_for_state(port, worker_id, "AVAILABLE")
        images = task(fixtures()[:2])
        job_id = submit(port, [images] * 3, include_local=False, scheduler="round_robin")
        first = wait_task(port, job_id, 0, "running")
        wait_for(lambda: request(worker, f"tasks/{first['id']}"), lambda state: state["status"] == "running")
        profile.write_text(json.dumps({"memory": 2**30, "utilization": 95}))
        wait_for(
            lambda: request(port, "cluster/resources"),
            lambda rows: any(
                row["node_id"] == worker_id and row["resources"]
                and row["resources"]["snapshot"]["worker_availability"]["state"] == "throttled"
                for row in rows
            ),
        )
        add_peer(port, backup)
        wait_for_state(port, backup_id, "AVAILABLE")
        job = wait_job(port, job_id)
        assert job["status"] == "completed", job
        assert [row["worker_id"] for row in job["tasks"]] == [worker_id, backup_id, backup_id]
        output = request(port, f"jobs/{job_id}/result")
        assert len(output["results"]) == 3 and all(len(row["result"]["predictions"]) == 2 for row in output["results"])

        profile.write_text(json.dumps({"memory": 2**30, "utilization": 40}))
        wait_for(
            lambda: request(port, "cluster/resources"),
            lambda rows: any(
                row["node_id"] == worker_id and row["resources"]
                and row["resources"]["snapshot"]["worker_availability"]["state"] == "available"
                for row in rows
            ),
        )
        rejoined = wait_job(port, submit(port, [images] * 2, include_local=False))
        assert rejoined["status"] == "completed", rejoined
        assert {row["worker_id"] for row in rejoined["tasks"]} == {worker_id, backup_id}


def test_vram_budget_invalid_controls_and_shutdown_of_paused_queue(tmp_path):
    config = JOB_SETTINGS | {"COMPUTESHARE_INFERENCE_DEVICE": "dml", "COMPUTESHARE_WORKER_VRAM_BUDGET_MIB": "256"}
    with run_node(tmp_path, "paused", settings=config) as (port, _):
        with pytest.raises(HTTPError) as error:
            request(port, "tasks", method="POST", payload=task(fixtures()[:1]))
        assert error.value.code == 422
        assert json.load(error.value)["error"]["message"] == "vram_budget_exceeded"
        with pytest.raises(HTTPError) as invalid:
            update_limits(port, concurrency=0)
        assert invalid.value.code == 422
        with httpx.Client(trust_env=False) as client:
            response = client.post(
                f"http://127.0.0.1:{port}/api/v1/worker/pause", headers={"Origin": "http://example.test"},
            )
        assert response.status_code == 403
        request(port, "worker/pause", method="POST")
        queued = request(port, "tasks", method="POST", payload=arithmetic(1)[0])
        assert request(port, f"tasks/{queued['task_id']}")["status"] == "queued"
