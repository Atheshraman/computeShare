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
    if expected["kind"] != actual["kind"]:
        return False
    if expected["kind"] == "onnx_inference":
        return (
            expected["model_sha256"] == actual["model_sha256"]
            and expected["output_shape"] == actual["output_shape"]
            and len(expected["values"]) == len(actual["values"])
            and all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6)
                    for a, b in zip(expected["values"], actual["values"]))
        )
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


def time_job(client: httpx.Client, payload: dict, policy: str, timeout: float, *,
             system_metrics: bool = False) -> tuple[dict, list[dict]]:
    samples = []
    next_sample = 0.0
    coordinator_id = None
    if system_metrics:
        identity = client.get("/node/info")
        identity.raise_for_status()
        coordinator_id = identity.json()["node_id"]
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
            tasks = detail.json()["tasks"]
            outputs = [row["result"] for row in aggregate["results"]]
            run = {
                "job_id": job_id, "seconds": elapsed,
                "assignments": dict(Counter(row["worker_id"] for row in aggregate["results"])),
                "providers": dict(Counter(output["provider"] for output in outputs if "provider" in output)),
                "estimate_sources": dict(Counter(
                    task.get("estimate_source") or "none" for task in tasks
                )),
            }
            if system_metrics:
                errors = [
                    abs(row["estimated_seconds"] - row["elapsed_seconds"]) for row in tasks
                    if row["estimated_seconds"] is not None and row["elapsed_seconds"] is not None
                ]
                inputs = sum(len(row.get("images_base64", [None])) for row in payload["tasks"])
                remote_pairs = [
                    (spec, output) for row, spec, output in zip(tasks, payload["tasks"], outputs, strict=True)
                    if row["worker_id"] != coordinator_id
                ]
                run.update(
                    inputs=inputs, inputs_per_second=inputs / elapsed,
                    estimate_mae_seconds=sum(errors) / len(errors) if errors else None,
                    remote_payload_bytes_estimate=sum(
                        len(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode())
                        for pair in remote_pairs for item in pair
                    ),
                    resource_samples=samples,
                )
            return run, outputs
        if progress["status"] not in ("queued", "running"):
            raise RuntimeError(f"{policy} job {job_id} finished as {progress['status']}")
        if system_metrics and monotonic() >= next_sample:
            telemetry = client.get("/cluster/resources")
            telemetry.raise_for_status()
            samples.append({"seconds_since_submission": monotonic() - started, "nodes": telemetry.json()})
            next_sample = monotonic() + 1
        sleep(0.1)
    try:
        client.post(f"/jobs/{job_id}/cancel")
    except httpx.RequestError:
        pass
    raise TimeoutError(f"{policy} job {job_id} exceeded the benchmark timeout")


def benchmark(port: int, payload: dict, rounds: int, timeout: float,
              policies: tuple[str, ...] = POLICIES, ca_file: Path | None = None, *,
              system_metrics: bool = False, single_node_baseline: bool = False) -> dict:
    if single_node_baseline:
        policies = ("single_node", *policies)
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
                options = {**payload, "mode": "local", "include_local": True} if policy == "single_node" else payload
                scheduler = "round_robin" if policy == "single_node" else policy
                sample, outputs = time_job(client, options, scheduler, timeout, system_metrics=system_metrics)
                if reference is None:
                    reference = outputs
                elif not all(matching_output(left, right) for left, right in zip(reference, outputs, strict=True)):
                    raise RuntimeError(f"{policy} returned different outputs in job {sample['job_id']}")
                report[policy].append(sample)
    result = {
        policy: {"median_seconds": median(run["seconds"] for run in runs), "runs": runs}
        for policy, runs in report.items()
    }
    for record in result.values():
        record["tasks_per_second"] = len(payload["tasks"]) / record["median_seconds"]
    if single_node_baseline:
        baseline = result["single_node"]["median_seconds"]
        for record in result.values():
            record["speedup_vs_single_node"] = baseline / record["median_seconds"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare job scheduler timings and verify outputs.")
    parser.add_argument("job", type=Path, help="JSON job request with its tasks and worker options")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--ca-file", type=Path, help="Trusted CA PEM for a TLS coordinator")
    parser.add_argument("--policies", nargs="+", choices=(*POLICIES, "predictive"), default=POLICIES)
    parser.add_argument("--system-metrics", action="store_true", help="Sample resource telemetry during jobs")
    parser.add_argument("--single-node-baseline", action="store_true", help="Include a coordinator-only job")
    options = parser.parse_args()
    if not 1 <= options.port <= 65535 or not math.isfinite(options.timeout) or options.timeout <= 0:
        parser.error("port must be valid and timeout must be positive")
    if len(set(options.policies)) != len(options.policies):
        parser.error("select each policy at most once")
    job = JobInput.model_validate_json(options.job.read_bytes()).model_dump(mode="json")
    if options.single_node_baseline and job["mode"] != "cluster":
        parser.error("Use a cluster job request when comparing with the single-node baseline")
    print(json.dumps(benchmark(
        options.port, job, options.rounds, options.timeout, tuple(options.policies), options.ca_file,
        system_metrics=options.system_metrics, single_node_baseline=options.single_node_baseline,
    ), indent=2))


if __name__ == "__main__":
    main()
