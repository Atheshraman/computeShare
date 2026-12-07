import os
import subprocess
import sys

from .test_discovery import request, run_node, wait_for
from .test_network import SETTINGS, add_peer

RESOURCE_SETTINGS = SETTINGS | {
    "COMPUTESHARE_RESOURCE_INTERVAL": "0.25",
    "COMPUTESHARE_PEER_TIMEOUT": "1",
    "COMPUTESHARE_GPU_MONITORING": "false",
}


def test_local_resource_endpoints_and_gpu_inventory(tmp_path):
    with run_node(
        tmp_path, "resources",
        settings=RESOURCE_SETTINGS | {"COMPUTESHARE_GPU_MONITORING": "true"},
    ) as (port, node_id):
        snapshot = request(port, "resources")
        assert snapshot["node_id"] == node_id
        assert snapshot["active_tasks"] == 0
        cpu = request(port, "resources/cpu")
        assert cpu["logical_cores"] == snapshot["cpu"]["logical_cores"] >= 1
        assert 0 <= cpu["utilization_percent"] <= 100
        memory = request(port, "resources/memory")
        assert memory["total_bytes"] == snapshot["memory"]["total_bytes"]
        assert 0 <= memory["available_bytes"] <= memory["total_bytes"]
        gpu = request(port, "resources/gpu")
        if os.getenv("COMPUTESHARE_TEST_REAL_GPU") == "1":
            assert gpu["status"] == "available"
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True, timeout=10,
            )
            for line in output.splitlines():
                name, memory_mib = line.rsplit(",", maxsplit=1)
                device = next(device for device in gpu["devices"] if device["name"] == name.strip())
                assert abs(device["memory"]["total_bytes"] / 2**20 - int(memory_mib)) <= 1
        elif gpu["status"] == "unavailable":
            assert gpu["devices"] == []
        else:
            assert gpu["status"] == "available" and gpu["devices"]


def test_cluster_receives_updated_resources_and_marks_offline_readings_stale(tmp_path):
    with run_node(tmp_path, "observer", settings=RESOURCE_SETTINGS) as (observer, observer_id):
        with run_node(tmp_path, "worker", settings=RESOURCE_SETTINGS) as (worker, worker_id):
            add_peer(observer, worker)

            def peer_reading():
                cluster = {entry["node_id"]: entry for entry in request(observer, "cluster/resources")}
                assert cluster[observer_id]["resources"]["snapshot"]["node_id"] == observer_id
                return cluster[worker_id]

            initial = wait_for(peer_reading, lambda entry: entry["freshness"] == "current")
            initial_snapshot = initial["resources"]["snapshot"]
            assert initial["round_trip_ms"] >= 0
            assert initial_snapshot["gpu"] == {"status": "disabled", "devices": []}
            assert initial_snapshot["memory"]["total_bytes"] == request(worker, "resources/memory")["total_bytes"]

            # Hashing uses real CPU time and can run in parallel across Python threads.
            workload = """
import hashlib, os, time
from concurrent.futures import ThreadPoolExecutor

def work():
    end = time.monotonic() + 6
    data = b'x' * (256 * 1024)
    while time.monotonic() < end:
        hashlib.sha256(data).digest()

with ThreadPoolExecutor(max_workers=min(os.cpu_count() or 1, 6)) as workers:
    list(workers.map(lambda _: work(), range(min(os.cpu_count() or 1, 6))))
"""
            updated = None
            with subprocess.Popen([sys.executable, "-c", workload]) as load:
                try:
                    def has_new_cpu_reading(entry):
                        snapshot = entry["resources"]["snapshot"]
                        return (
                            snapshot["sampled_at"] != initial_snapshot["sampled_at"]
                            and snapshot["cpu"]["utilization_percent"]
                            != initial_snapshot["cpu"]["utilization_percent"]
                        )

                    updated = wait_for(peer_reading, has_new_cpu_reading)
                    assert load.poll() is None
                finally:
                    if load.poll() is None:
                        load.terminate()

        stale = wait_for(peer_reading, lambda entry: entry["freshness"] == "stale")
        assert stale["connection_state"] in ("UNREACHABLE", "OFFLINE")
        assert stale["resources"]["snapshot"]["node_id"] == updated["node_id"] == worker_id

        with run_node(tmp_path, "worker", settings=RESOURCE_SETTINGS, port=worker) as (_, restarted_id):
            assert restarted_id == worker_id
            current = wait_for(peer_reading, lambda entry: entry["freshness"] == "current")
            assert current["resources"]["snapshot"]["sampled_at"] != stale["resources"]["snapshot"]["sampled_at"]
