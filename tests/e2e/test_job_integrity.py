import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import sleep
from urllib.error import HTTPError
from uuid import UUID, uuid4

import pytest

from .test_discovery import request, run_node
from .test_jobs import JOB_SETTINGS, arithmetic, submit, wait_job
from .test_network import SIGNATURE, add_peer, sign, wait_for_state
from .test_tasks import matrix_task


@contextmanager
def result_fixture(*, delayed_result=None):
    peer_id = str(uuid4())

    class WorkerFixture(BaseHTTPRequestHandler):
        def reply(self, value, signature=None):
            body = json.dumps(value, separators=(",", ":")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if signature is not None:
                self.send_header(SIGNATURE, sign(signature, body))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/v1/version":
                self.reply({"protocol_version": "1.0"})
            elif delayed_result is not None and self.path.startswith("/api/v1/worker/tasks/"):
                envelope = json.loads(self.headers["X-ComputeShare-Worker-Request"])
                sleep(5)
                result = {"kind": "math", "value": 999.0}
                checksum = hashlib.sha256(json.dumps(result, separators=(",", ":")).encode()).hexdigest()
                try:
                    self.reply({
                        "attempt": envelope["attempt"], "status": "completed",
                        "result": result, "result_sha256": checksum,
                    }, b"worker:response:" + UUID(envelope["request_id"]).bytes)
                except OSError:
                    pass
                finally:
                    delayed_result.set()
            else:
                self.reply({"node_id": peer_id, "node_name": "integrity-fixture"})

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/api/v1/network/messages":
                message = json.loads(body)
                self.reply({
                    "message_id": message["message_id"], "sender_id": peer_id,
                    "receiver_id": message["sender_id"],
                }, b"response:")
                return
            header = self.headers["X-ComputeShare-Worker-Request"]
            assert self.headers[SIGNATURE] == sign(b"worker:request:", header.encode() + b"\n" + body)
            envelope = json.loads(header)
            attempt = envelope["attempt"]
            if delayed_result is not None:
                self.reply({
                    "attempt": attempt,
                    "status": "cancelled" if envelope["operation"] == "cancel" else "running",
                }, b"worker:response:" + UUID(envelope["request_id"]).bytes)
                return
            selector = int(json.loads(body)["left"])
            result = {"kind": "math", "value": float(selector * 2)}
            checksum = hashlib.sha256(json.dumps(result, separators=(",", ":")).encode()).hexdigest()
            if selector == 1:
                checksum = "0" * 64
            if selector == 2:
                attempt["attempt_id"] = str(uuid4())
            if selector == 3:
                attempt["task_id"] = str(uuid4())
            if selector == 4:
                result = None
            if selector == 5:
                result = {"kind": "math", "value": "invalid"}
            self.reply({
                "attempt": attempt, "result": result, "result_sha256": checksum,
                "status": "completed",
            }, b"worker:response:" + UUID(envelope["request_id"]).bytes)

    with ThreadingHTTPServer(("127.0.0.1", 0), WorkerFixture) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, peer_id
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_wrong_attempt_and_bad_results_do_not_complete_jobs(tmp_path):
    with result_fixture() as (worker, worker_id), run_node(
        tmp_path, "coordinator", settings=JOB_SETTINGS,
    ) as (port, _):
        add_peer(port, worker)
        wait_for_state(port, worker_id, "AVAILABLE")
        job_id = submit(port, arithmetic(5, offset=1), include_local=False)
        job = wait_job(port, job_id)
        assert job["status"] == "failed"
        assert [task["error"] for task in job["tasks"]] == [
            "result_checksum_mismatch", "result_attempt_mismatch", "result_attempt_mismatch",
            "invalid_or_incomplete_result", "invalid_worker_response",
        ]
        assert request(port, f"jobs/{job_id}/progress")["completed"] == 0
        with pytest.raises(HTTPError) as incomplete:
            request(port, f"jobs/{job_id}/result")
        assert incomplete.value.code == 409

        mixed = submit(port, [matrix_task(), arithmetic(1, offset=6)[0]])
        job = wait_job(port, mixed)
        assert job["status"] == "completed", job
        first, second = job["tasks"]
        assert second["accepted_at"] < first["accepted_at"]
        aggregate = request(port, f"jobs/{mixed}/result")
        assert [row["task_id"] for row in aggregate["results"]] == [first["id"], second["id"]]
        assert aggregate["results"][1]["result"] == {"kind": "math", "value": 12}
        with closing(sqlite3.connect(tmp_path / "coordinator" / "jobs.sqlite3")) as database, database:
            database.execute(
                "UPDATE job_tasks SET result=? WHERE id=?", ('{"kind":"math","value":13.0}', second["id"]),
            )
        for endpoint in (f"jobs/{mixed}/result", f"jobs/{mixed}/tasks/{second['id']}/result"):
            with pytest.raises(HTTPError) as corrupted:
                request(port, endpoint)
            assert corrupted.value.code == 409


def test_phase_six_results_remain_readable_after_migration(tmp_path):
    state = tmp_path / "legacy"
    state.mkdir()
    job_id, task_id, worker_id = (str(uuid4()) for _ in range(3))
    output = '{"kind":"math","value":3.0}'
    with closing(sqlite3.connect(state / "jobs.sqlite3")) as database, database:
        database.executescript("""
            CREATE TABLE jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, created_at TEXT NOT NULL,
                finished_at TEXT, error TEXT
            );
            CREATE TABLE job_tasks (
                id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                position INTEGER NOT NULL, worker_id TEXT NOT NULL, input TEXT NOT NULL,
                status TEXT NOT NULL, result TEXT, error TEXT, UNIQUE(job_id, position)
            );
        """)
        database.execute(
            "INSERT INTO jobs (id, status, created_at) VALUES (?, 'completed', '2026-12-07T00:00:00+00:00')",
            (job_id,),
        )
        database.execute(
            "INSERT INTO job_tasks (id, job_id, position, worker_id, input, status, result) "
            "VALUES (?, ?, 0, ?, ?, 'completed', ?)",
            (task_id, job_id, worker_id, '{"kind":"math","operation":"add","left":1,"right":2}', output),
        )
    with run_node(tmp_path, "legacy", settings=JOB_SETTINGS) as (port, _):
        assert request(port, f"jobs/{job_id}/tasks/{task_id}/result") == json.loads(output)
        result = request(port, f"jobs/{job_id}/result")
        assert result["integrity"] == "legacy"
        assert result["results"][0]["result"] == json.loads(output)
        assert result["results"][0]["result_sha256"] is None
