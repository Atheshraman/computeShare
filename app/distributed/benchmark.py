import argparse
import json
import math
import ssl
from collections import Counter
from pathlib import Path
from statistics import median
from time import monotonic, sleep

import httpx

from app.distributed.api import JobInput

POLICIES = ("round_robin", "equal", "hardware_aware")


def matching_output(expected: dict, actual: dict) -> bool:
    if expected["kind"] != "image_classification":
        return expected == actual
    metadata = ("kind", "model_id", "model_version", "model_sha256", "labels_sha256")
    if any(expected[key] != actual[key] for key in metadata):
        return False
    if len(expected["predictions"]) != len(actual["predictions"]):
        return False
    for left, right in zip(expected["predictions"], actual["predictions"], strict=True):
        if left["image_sha256"] != right["image_sha256"] or len(left["classes"]) != len(right["classes"]):
            return False
        for a, b in zip(left["classes"], right["classes"], strict=True):
            if a["class_index"] != b["class_index"] or not math.isclose(
                a["probability"], b["probability"], rel_tol=0.01, abs_tol=0.0002,
            ):
                return False
    return True


def time_job(client: httpx.Client, payload: dict, policy: str, timeout: float) -> tuple[dict, list[dict]]:
    started = monotonic()
    response = client.post("/jobs", json={**payload, "scheduler": policy})
    response.raise_for_status()
    job_id = response.json()["id"]
    while monotonic() - started < timeout:
        response = client.get(f"/jobs/{job_id}/progress")
        response.raise_for_status()
        progress = response.json()
        if progress["status"] == "completed":
            elapsed = monotonic() - started
            detail = client.get(f"/jobs/{job_id}")
            detail.raise_for_status()
            response = client.get(f"/jobs/{job_id}/result")
            response.raise_for_status()
            aggregate = response.json()
            if aggregate["integrity"] != "verified" or len(aggregate["results"]) != len(payload["tasks"]):
                raise RuntimeError(f"{policy} did not return a complete verified result set")
            return {
                "job_id": job_id, "seconds": elapsed,
                "assignments": dict(Counter(row["worker_id"] for row in aggregate["results"])),
                "estimate_sources": dict(Counter(
                    task.get("estimate_source") or "none" for task in detail.json()["tasks"]
                )),
            }, [row["result"] for row in aggregate["results"]]
        if progress["status"] not in ("queued", "running"):
            raise RuntimeError(f"{policy} job {job_id} finished as {progress['status']}")
        sleep(0.1)
    try:
        client.post(f"/jobs/{job_id}/cancel")
    except httpx.RequestError:
        pass
    raise TimeoutError(f"{policy} job {job_id} exceeded the benchmark timeout")


def benchmark(port: int, payload: dict, rounds: int, timeout: float,
              policies: tuple[str, ...] = POLICIES, ca_file: Path | None = None) -> dict:
    report = {name: [] for name in policies}
    reference = None
    scheme = "https" if ca_file else "http"
    tls = ssl.create_default_context(cafile=str(ca_file)) if ca_file else True
    with httpx.Client(base_url=f"{scheme}://127.0.0.1:{port}/api/v1", verify=tls, trust_env=False, timeout=15) as client:
        if "predictive" in policies:
            status = client.get("/scheduler/model")
            status.raise_for_status()
            if status.json()["status"] != "ready":
                raise RuntimeError("Train the predictor before benchmarking predictive scheduling")
        for index in range(rounds):
            start = index % len(policies)
            for policy in policies[start:] + policies[:start]:
                sample, outputs = time_job(client, payload, policy, timeout)
                if reference is None:
                    reference = outputs
                elif not all(matching_output(left, right) for left, right in zip(reference, outputs, strict=True)):
                    raise RuntimeError(f"{policy} returned different outputs in job {sample['job_id']}")
                report[policy].append(sample)
    return {
        policy: {"median_seconds": median(run["seconds"] for run in runs), "runs": runs}
        for policy, runs in report.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare job scheduler timings and verify outputs.")
    parser.add_argument("job", type=Path, help="JSON job request with its tasks and worker options")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--ca-file", type=Path, help="Trusted CA PEM for a TLS coordinator")
    parser.add_argument("--policies", nargs="+", choices=(*POLICIES, "predictive"), default=POLICIES)
    options = parser.parse_args()
    if not 1 <= options.port <= 65535 or not math.isfinite(options.timeout) or options.timeout <= 0:
        parser.error("port must be valid and timeout must be positive")
    if len(set(options.policies)) != len(options.policies):
        parser.error("select each policy at most once")
    job = JobInput.model_validate_json(options.job.read_bytes()).model_dump(mode="json")
    print(json.dumps(benchmark(
        options.port, job, options.rounds, options.timeout, tuple(options.policies), options.ca_file,
    ), indent=2))


if __name__ == "__main__":
    main()
