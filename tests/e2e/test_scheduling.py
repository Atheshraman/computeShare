import json
import time
from urllib.error import HTTPError

import pytest

from .test_discovery import request, run_node, wait_for
from .test_inference import fixtures, model_directory, task
from .test_jobs import JOB_SETTINGS, arithmetic, submit, wait_job
from .test_network import add_peer, wait_for_state

# The workers still execute real tasks. This fixture gives both workers equal
# reported hardware, then imposes a known delay on one execution path.
BOOTSTRAP = """
import asyncio
import json
import os
from pathlib import Path
from app import main
from app.execution import engine
from app.resources import ResourceMonitor

original_collect = ResourceMonitor.collect
original_execute = engine.execute_in_worker

def collect(self):
    snapshot = original_collect(self)
    config = json.loads(Path(os.environ["SCHEDULER_TEST_PROFILE"]).read_text())
    snapshot.cpu.utilization_percent = config.get("utilization", 0)
    snapshot.cpu.physical_cores = 4
    snapshot.cpu.logical_cores = 8
    snapshot.memory.available_bytes = min(config["memory"], snapshot.memory.total_bytes)
    return snapshot

async def execute(*args):
    await asyncio.sleep(float(os.environ["SCHEDULER_TEST_DELAY"]))
    return await original_execute(*args)

ResourceMonitor.collect = collect
engine.execute_in_worker = execute
main.main()
"""


def simulated_worker(tmp_path, name, delay):
    profile = tmp_path / f"{name}.json"
    profile.write_text(json.dumps({"memory": 2**30}))
    settings = JOB_SETTINGS | {
        "COMPUTESHARE_RESOURCE_INTERVAL": "0.25",
        "SCHEDULER_TEST_PROFILE": str(profile),
        "SCHEDULER_TEST_DELAY": str(delay),
    }
    return run_node(tmp_path, name, settings=settings, bootstrap=BOOTSTRAP), profile


def test_schedulers_measure_speed_weight_assignments_and_avoid_low_memory(tmp_path, capsys):
    fast_node, fast_profile = simulated_worker(tmp_path, "fast", 0)
    slow_node, slow_profile = simulated_worker(tmp_path, "slow", 1.1)
    with (
        run_node(tmp_path, "coordinator", settings=JOB_SETTINGS) as (port, _),
        fast_node as (fast, fast_id),
        slow_node as (slow, slow_id),
    ):
        for worker, worker_id in ((fast, fast_id), (slow, slow_id)):
            add_peer(port, worker)
            wait_for_state(port, worker_id, "AVAILABLE")

        durations = {}
        assignments = {}
        for scheduler in ("round_robin", "equal", "hardware_aware"):
            started = time.monotonic()
            job_id = submit(port, arithmetic(10), include_local=False, scheduler=scheduler)
            job = wait_job(port, job_id)
            durations[scheduler] = time.monotonic() - started
            assert job["status"] == "completed", job
            assert job["scheduler"] == scheduler
            assert all(task["elapsed_seconds"] > 0 for task in job["tasks"])
            results = request(port, f"jobs/{job_id}/result")["results"]
            assert [item["result"]["value"] for item in results] == list(range(0, 20, 2))
            assignments[scheduler] = [task["worker_id"] for task in job["tasks"]]

        first, second = sorted((fast_id, slow_id))
        assert assignments["round_robin"] == [first, second] * 5
        assert assignments["equal"] == [first] * 5 + [second] * 5
        assert assignments["hardware_aware"].count(fast_id) > 5
        assert durations["hardware_aware"] < max(durations["round_robin"], durations["equal"])
        with capsys.disabled():
            print("Controlled benchmark in seconds:", {key: round(value, 2) for key, value in durations.items()})
            print("Hardware-aware fast worker assignments:", assignments["hardware_aware"].count(fast_id))

        for profile, node_id in ((slow_profile, slow_id), (fast_profile, fast_id)):
            profile.write_text(json.dumps({"memory": 64 * 1024 * 1024}))
            wait_for(
                lambda: request(port, "cluster/resources"),
                lambda readings: any(
                    item["node_id"] == node_id and item["resources"] is not None
                    and item["resources"]["snapshot"]["memory"]["available_bytes"] == 64 * 1024 * 1024
                    for item in readings
                ),
            )
            if node_id == slow_id:
                job_id = submit(port, arithmetic(3), include_local=False, scheduler="hardware_aware")
                job = wait_job(port, job_id)
                assert job["status"] == "completed"
                assert {item["worker_id"] for item in job["tasks"]} == {fast_id}
        with pytest.raises(HTTPError) as failure:
            submit(port, arithmetic(1), include_local=False, scheduler="hardware_aware")
        assert failure.value.code == 503


def test_scheduler_requires_verified_model_for_image_tasks(tmp_path, model_directory):
    with (
        run_node(tmp_path, "coordinator", settings=JOB_SETTINGS) as (port, _),
        run_node(tmp_path, "missing", settings=JOB_SETTINGS) as (missing, missing_id),
        run_node(
            tmp_path, "ready", settings=JOB_SETTINGS | {"COMPUTESHARE_MODEL_DIR": str(model_directory)},
        ) as (ready, ready_id),
    ):
        for worker, worker_id in ((missing, missing_id), (ready, ready_id)):
            add_peer(port, worker)
            wait_for_state(port, worker_id, "AVAILABLE")
        job_id = submit(port, [task(fixtures()[:2])], scheduler="hardware_aware", include_local=False)
        job = wait_job(port, job_id)
        assert job["status"] == "completed", job
        assert job["tasks"][0]["worker_id"] == ready_id
        assert request(missing, "tasks") == []
        with pytest.raises(HTTPError) as failure:
            submit(port, [task(fixtures()[:2], model_version="v9")],
                   scheduler="hardware_aware", include_local=False)
        assert failure.value.code == 503
