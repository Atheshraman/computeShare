import json
import secrets
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path("tests").resolve()))
sys.path.insert(0, str(Path.cwd()))
from app.distributed.benchmark import benchmark, matching_output
from e2e.test_discovery import run_node, wait_for
from e2e.test_inference import fixtures, task
from e2e.test_security import certificates, client
from e2e.test_recovery import DELAYED
from time import monotonic

out = Path(".computeshare/phase14-local.json")
images = fixtures()

def payload(count):
    inputs = [images[i % len(images)] for i in range(count)]
    return {"mode": "cluster", "include_local": True,
            "tasks": [task(inputs[i:i + 16]) for i in range(0, count, 16)]}

def connect(left, left_id, right, right_id, port):
    secret = secrets.token_urlsafe(32)
    for operator, peer in ((left, right_id), (right, left_id)):
        operator.put(f"/security/peers/{peer}", json={"token": secret}).raise_for_status()
    left.post("/peers/connect", json={"host": "127.0.0.1", "port": port}).raise_for_status()
    wait_for(lambda: left.get("/network/peers").json(),
             lambda rows: {"node_id": right_id, "state": "AVAILABLE"} in rows)

with TemporaryDirectory(dir=".venv", prefix="phase14-") as temp:
    _, tls_settings = certificates.__wrapped__(Path(temp).resolve())
    root = Path(temp).resolve()
    def settings(name, device):
        return tls_settings(name, COMPUTESHARE_MODEL_DIR=str(Path(".computeshare/models").resolve()),
                            COMPUTESHARE_INFERENCE_DEVICE=device, COMPUTESHARE_TASK_TIMEOUT="30")
    a_config = settings("a", "cpu")
    from ssl import create_default_context
    tls = create_default_context(cafile=a_config["COMPUTESHARE_TLS_CA_FILE"])
    ca = Path(a_config["COMPUTESHARE_TLS_CA_FILE"])
    measurements = {}
    def save():
        out.write_text(json.dumps(measurements, indent=2), encoding="utf-8")

    with (
        run_node(root, "coordinator", settings=a_config) as (port, a_id),
        run_node(root, "gpu", settings=settings("b", "dml"),
                 python_executable=str(Path(".venv/phase8-dml/Scripts/python.exe").resolve())) as (gpu_port, b_id),
        client(port, tls) as a, client(gpu_port, tls) as b,
    ):
        connect(a, a_id, b, b_id, gpu_port)
        for size in (2, 4, 6, 8, 16, 16):
            job = {"tasks": [task([images[i % 8] for i in range(size)])] * 4}
            response = a.post("/jobs", json=job)
            response.raise_for_status()
            job_id = response.json()["id"]
            wait_for(lambda: a.get(f"/jobs/{job_id}").json(), lambda row: row["status"] == "completed")
        fit = a.post("/scheduler/train", timeout=60)
        fit.raise_for_status()
        measurements["training"] = fit.json()
        measurements["100_inputs"] = benchmark(port, payload(100), 2, 120,
            ("round_robin", "hardware_aware", "predictive"), ca, system_metrics=True, single_node_baseline=True)
        save()
        baseline_id = measurements["100_inputs"]["single_node"]["runs"][0]["job_id"]
        reference = {}
        for entry in a.get(f"/jobs/{baseline_id}/result").raise_for_status().json()["results"]:
            result = entry["result"]
            for pred in result["predictions"]:
                reference[pred["image_sha256"]] = {**result, "predictions": [pred]}
        print("100-input comparison complete", flush=True)
        with (
            run_node(root, "cpu", settings=settings("c", "cpu")) as (cpu_port, c_id),
            client(cpu_port, tls) as c,
        ):
            connect(a, a_id, c, c_id, cpu_port)
            measurements["100_inputs_three_workers"] = benchmark(port, payload(100), 2, 120,
                ("round_robin", "hardware_aware"), ca, system_metrics=True)
            save()
            for count in (500, 1000):
                measurements[f"{count}_inputs_three_workers"] = benchmark(port, payload(count), 1, 240,
                    ("round_robin",), ca, system_metrics=True)
                run = measurements[f"{count}_inputs_three_workers"]["round_robin"]["runs"][0]
                output = a.get(f"/jobs/{run['job_id']}/result").raise_for_status().json()
                checked = 0
                for entry in output["results"]:
                    result = entry["result"]
                    for pred in result["predictions"]:
                        assert matching_output(reference[pred["image_sha256"]], {**result, "predictions": [pred]})
                        checked += 1
                assert checked == count
                run["reference_predictions_verified"] = checked
                save()
                print(f"{count}-input run complete", flush=True)
            a.delete(f"/peers/{b_id}").raise_for_status()
            a.delete(f"/peers/{c_id}").raise_for_status()
            processes = []
            with (
                run_node(root, "interrupted", settings=settings("d", "cpu"), bootstrap=DELAYED,
                         on_process=processes.append) as (failed_port, failed_id),
                client(failed_port, tls) as failed,
            ):
                connect(a, a_id, failed, failed_id, failed_port)
                job = a.post("/jobs", json={"include_local": False, "tasks": [task(images[:2])]})
                job.raise_for_status()
                job_id = job.json()["id"]
                active = wait_for(lambda: a.get(f"/jobs/{job_id}").json(),
                                  lambda row: row["tasks"][0]["status"] == "running")
                task_id = active["tasks"][0]["id"]
                wait_for(lambda: failed.get(f"/tasks/{task_id}").json(),
                         lambda row: row.get("status") == "running")
                connect(a, a_id, c, c_id, cpu_port)
                started = monotonic()
                processes[0].kill()
                processes[0].wait(timeout=10)
                wait_for(lambda: a.get(f"/jobs/{job_id}").json(), lambda row: row["status"] == "completed")
                aggregate = a.get(f"/jobs/{job_id}/result")
                aggregate.raise_for_status()
                assert aggregate.json()["integrity"] == "verified"
                measurements["recovery"] = {"seconds": monotonic() - started,
                    "attempts": a.get(f"/jobs/{job_id}/tasks/{task_id}/attempts").json()}
    save()
    print(out, flush=True)
