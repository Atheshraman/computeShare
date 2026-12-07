import json
from urllib.error import HTTPError

import httpx
import pytest

from app.distributed.benchmark import benchmark

from .test_discovery import request, run_node, wait_for
from .test_jobs import JOB_SETTINGS, arithmetic, check_results, submit, wait_job
from .test_network import add_peer, wait_for_state
from .test_scheduling import simulated_worker


def test_train_validate_and_schedule_with_real_execution_timings(tmp_path, capsys):
    with (
        run_node(tmp_path, "coordinator", settings=JOB_SETTINGS) as (port, _),
        run_node(tmp_path, "trained-peer", settings=JOB_SETTINGS) as (peer, peer_id),
    ):
        base = f"http://127.0.0.1:{port}/api/v1"
        add_peer(port, peer)
        wait_for_state(port, peer_id, "AVAILABLE")
        assert request(port, "scheduler/model") == {"status": "untrained", "fallback": "hardware_aware"}
        with httpx.Client(base_url=base, trust_env=False, timeout=45) as client:
            assert client.post("/scheduler/train").status_code == 409

        fallback_id = submit(port, arithmetic(4), scheduler="predictive")
        fallback = wait_job(port, fallback_id)
        check_results(port, fallback, 4)
        assert {row["estimate_source"] for row in fallback["tasks"]} == {"hardware_aware"}

        for index in range(5):
            job_id = submit(port, arithmetic(4, offset=index * 10), scheduler="round_robin")
            job = wait_job(port, job_id)
            check_results(port, job, 4, offset=index * 10)
            assert all(0 < row["execution_seconds"] <= row["elapsed_seconds"] for row in job["tasks"])

        with httpx.Client(base_url=base, trust_env=False, timeout=45) as client:
            response = client.post("/scheduler/train")
            assert response.status_code == 200, response.text
            model = response.json()
        assert model["status"] == "ready"
        assert model["train_jobs"] == 5 and model["test_jobs"] == 1
        assert model["train_samples"] == 20 and model["test_samples"] == 4
        assert set(model["metrics"]) == {"linear_regression", "random_forest"}
        assert model["metrics"][model["selected_model"]]["mae_seconds"] >= 0
        assert request(port, "scheduler/model") == model
        report = benchmark(
            port, {"mode": "cluster", "tasks": arithmetic(8, offset=123)},
            rounds=1, timeout=60, policies=("hardware_aware", "predictive"),
        )
        assert report["hardware_aware"]["runs"][0]["estimate_sources"] == {"hardware_aware": 8}
        assert report["predictive"]["runs"][0]["estimate_sources"] == {"predictive": 8}
        with capsys.disabled():
            print("Held-out durations:", model["metrics"], "selected:", model["selected_model"])
            print("Job completion times:", {
                key: round(value["median_seconds"], 3) for key, value in report.items()
            })

        node, profile = simulated_worker(tmp_path, "new-peer", 0)
        with node as (new_peer, new_id):
            add_peer(port, new_peer)
            wait_for_state(port, new_id, "AVAILABLE")
            request(port, f"peers/{peer_id}", method="DELETE")
            cold_id = submit(port, arithmetic(2), scheduler="predictive", include_local=False)
            cold = wait_job(port, cold_id)
            check_results(port, cold, 2)
            assert {row["worker_id"] for row in cold["tasks"]} == {new_id}
            assert {row["estimate_source"] for row in cold["tasks"]} == {"hardware_aware"}
            profile.write_text(json.dumps({"memory": 32 * 1024 * 1024, "utilization": 95}))
            wait_for(
                lambda: request(port, "cluster/resources"),
                lambda rows: any(
                    row["node_id"] == new_id and row["resources"]["snapshot"]["cpu"]["utilization_percent"] == 95
                    for row in rows
                ),
            )
            with pytest.raises(HTTPError) as unavailable:
                submit(port, arithmetic(1), scheduler="predictive", include_local=False)
            assert unavailable.value.code == 503
