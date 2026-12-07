import json
import sqlite3
from datetime import UTC, datetime
from collections.abc import Sequence
from pathlib import Path
from time import time
from uuid import UUID

from app.distributed.integrity import IntegrityError, TaskAttempt, sha256, validate_result
from app.execution.engine import TaskRecord
from app.execution.operations import TaskResult, TaskSpec, task_input


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


class JobStore:
    def __init__(self, directory: Path):
        self.session = sqlite3.connect(directory / "job-session.sqlite3", timeout=0)
        try:
            self.session.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            self.session.close()
            raise RuntimeError("Cannot obtain exclusive access to the job data directory") from error
        try:
            self.db = sqlite3.connect(directory / "jobs.sqlite3")
            try:
                self.initialize()
            except BaseException:
                self.db.close()
                raise
        except BaseException:
            self.session.close()
            raise

    def initialize(self) -> None:
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, created_at TEXT NOT NULL,
                finished_at TEXT, error TEXT
            );
            CREATE TABLE IF NOT EXISTS job_tasks (
                id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES jobs(id),
                position INTEGER NOT NULL, worker_id TEXT NOT NULL, input TEXT NOT NULL,
                status TEXT NOT NULL, result TEXT, error TEXT, UNIQUE(job_id, position)
            );
            CREATE TABLE IF NOT EXISTS worker_tasks (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, input TEXT NOT NULL,
                status TEXT NOT NULL, result TEXT, error TEXT
            );
            CREATE TABLE IF NOT EXISTS job_peers (
                job_id TEXT NOT NULL REFERENCES jobs(id), peer_id TEXT NOT NULL, peer TEXT NOT NULL,
                PRIMARY KEY (job_id, peer_id)
            );
            CREATE TABLE IF NOT EXISTS task_attempts (
                id TEXT PRIMARY KEY, task_id TEXT NOT NULL REFERENCES job_tasks(id), worker_id TEXT NOT NULL,
                started_at TEXT NOT NULL, lease_expires_at REAL NOT NULL,
                status TEXT NOT NULL, error TEXT, finished_at TEXT
            );
            CREATE INDEX IF NOT EXISTS attempts_by_task ON task_attempts (task_id, started_at);
            CREATE TABLE IF NOT EXISTS execution_samples (
                task_id TEXT PRIMARY KEY REFERENCES job_tasks(id), worker_id TEXT NOT NULL,
                workload_key TEXT NOT NULL, features TEXT NOT NULL, execution_seconds REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS execution_sample_history ON execution_samples (worker_id, workload_key);
        """)
        with self.db:
            self.add_columns("jobs", {
                "expected_tasks": "INTEGER", "scheduler": "TEXT NOT NULL DEFAULT 'round_robin'",
                "include_local": "INTEGER", "use_peers": "INTEGER",
            })
            self.add_columns("job_tasks", {
                "attempt_id": "TEXT", "input_sha256": "TEXT", "result_sha256": "TEXT", "accepted_at": "TEXT",
                "workload_key": "TEXT", "estimated_seconds": "REAL", "elapsed_seconds": "REAL",
                "attempt_count": "INTEGER NOT NULL DEFAULT 0", "lease_expires_at": "REAL",
                "estimate_source": "TEXT",
            })
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS task_timings ON job_tasks (worker_id, workload_key, accepted_at DESC)"
            )
            self.add_columns("worker_tasks", {
                "job_id": "TEXT", "attempt_id": "TEXT", "input_sha256": "TEXT",
                "result_sha256": "TEXT", "task_id": "TEXT", "lease_expires_at": "REAL",
                "execution_seconds": "REAL",
            })
            self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS worker_attempt_id ON worker_tasks (attempt_id)")
            self.db.execute(
                "UPDATE jobs SET status='failed', error='coordinator_restarted', finished_at=? "
                "WHERE status IN ('queued', 'running') AND include_local IS NULL", (timestamp(),),
            )
            self.db.execute(
                "UPDATE job_tasks SET status='failed', error='coordinator_restarted' "
                "WHERE status IN ('queued', 'running') AND job_id IN "
                "(SELECT id FROM jobs WHERE include_local IS NULL AND error='coordinator_restarted')"
            )
            self.db.execute(
                "UPDATE task_attempts SET status='failed', error='coordinator_restarted', finished_at=? "
                "WHERE status='running'", (timestamp(),),
            )
            self.db.execute(
                "UPDATE job_tasks SET status='queued', error='coordinator_restarted', lease_expires_at=NULL "
                "WHERE status='running'"
            )
            self.db.execute("UPDATE jobs SET status='queued' WHERE status='running'")
            self.db.execute(
                "UPDATE worker_tasks SET status='failed', error='worker_restarted' "
                "WHERE status IN ('queued', 'running')"
            )

    def add_columns(self, table: str, declarations: dict[str, str]) -> None:
        existing = {row["name"] for row in self.db.execute(f"PRAGMA table_info({table})")}
        for name, declaration in declarations.items():
            if name not in existing:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    def create_job(self, job_id: UUID, assignments: list[tuple[TaskAttempt, UUID, TaskSpec]],
                   scheduler: str = "round_robin",
                   estimates: list[tuple[str, float | None, str | None]] | None = None, *,
                   include_local: bool | None = None, use_peers: bool | None = None,
                   peers: Sequence[tuple[UUID, str]] = ()) -> None:
        measurements = estimates if estimates is not None else [(None, None, None)] * len(assignments)
        with self.db:
            self.db.execute(
                "INSERT INTO jobs (id, status, created_at, expected_tasks, scheduler, include_local, use_peers) "
                "VALUES (?, 'queued', ?, ?, ?, ?, ?)",
                (str(job_id), timestamp(), len(assignments), scheduler, include_local, use_peers),
            )
            self.db.executemany(
                "INSERT INTO job_tasks "
                "(id, job_id, position, worker_id, input, status, attempt_id, input_sha256, workload_key, "
                "estimated_seconds, estimate_source) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)",
                ((str(attempt.task_id), str(job_id), position, str(worker_id), spec.model_dump_json(),
                  str(attempt.attempt_id), attempt.input_sha256, key, seconds, source)
                 for position, ((attempt, worker_id, spec), (key, seconds, source))
                 in enumerate(zip(assignments, measurements, strict=True))),
            )
            self.db.executemany(
                "INSERT INTO job_peers (job_id, peer_id, peer) VALUES (?, ?, ?)",
                ((str(job_id), str(peer_id), peer) for peer_id, peer in peers),
            )

    def recoverable_jobs(self) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM jobs WHERE status='queued' AND include_local IS NOT NULL ORDER BY created_at"
        ).fetchall()

    def saved_peers(self, job_id: UUID) -> list[str]:
        return [row["peer"] for row in self.db.execute(
            "SELECT peer FROM job_peers WHERE job_id=?", (str(job_id),),
        )]

    def unfinished_tasks(self, job_id: UUID) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM job_tasks WHERE job_id=? AND status='queued' ORDER BY position",
            (str(job_id),),
        ).fetchall()

    def get_job(self, job_id: UUID) -> dict | None:
        row = self.db.execute("SELECT * FROM jobs WHERE id=?", (str(job_id),)).fetchone()
        return dict(row) if row else None

    def list_jobs(self, limit: int, offset: int) -> list[dict]:
        return [
            dict(row) for row in self.db.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (limit, offset),
            )
        ]

    def tasks(self, job_id: UUID) -> list[dict]:
        return [dict(row) for row in self.db.execute(
            "SELECT t.id, t.position, t.worker_id, t.status, t.error, t.attempt_id, t.input_sha256, "
            "t.result_sha256, t.accepted_at, t.estimated_seconds, t.elapsed_seconds, t.attempt_count, "
            "t.lease_expires_at, t.estimate_source, s.execution_seconds "
            "FROM job_tasks t LEFT JOIN execution_samples s ON s.task_id=t.id "
            "WHERE t.job_id=? ORDER BY t.position", (str(job_id),),
        )]

    def task(self, job_id: UUID, task_id: UUID) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM job_tasks WHERE job_id=? AND id=?",
            (str(job_id), str(task_id)),
        ).fetchone()

    def progress(self, job_id: UUID) -> dict[str, int]:
        counts = dict.fromkeys(("queued", "running", "completed", "failed", "cancelled"), 0)
        counts.update(dict(self.db.execute(
            "SELECT status, count(*) FROM job_tasks WHERE job_id=? GROUP BY status",
            (str(job_id),),
        ).fetchall()))
        return {"total": sum(counts.values()), **counts}

    def set_task(self, attempt: TaskAttempt, status: str, error: str | None = None) -> None:
        with self.db:
            self.db.execute(
                "UPDATE job_tasks SET status=?, error=? "
                "WHERE id=? AND job_id=? AND attempt_id=? AND status IN ('queued', 'running')",
                (status, error, str(attempt.task_id), str(attempt.job_id), str(attempt.attempt_id)),
            )

    def begin_attempt(self, attempt: TaskAttempt, worker_id: UUID, lease_until: float,
                      estimated_seconds: float | None, peer: str | None, estimate_source: str | None = None) -> bool:
        with self.db:
            changed = self.db.execute(
                "UPDATE job_tasks SET status='running', error=NULL, attempt_id=?, worker_id=?, "
                "attempt_count=attempt_count+1, lease_expires_at=?, estimated_seconds=?, estimate_source=? "
                "WHERE id=? AND job_id=? AND status='queued' "
                "AND EXISTS (SELECT 1 FROM jobs WHERE id=job_tasks.job_id AND status='running')",
                (str(attempt.attempt_id), str(worker_id), lease_until, estimated_seconds, estimate_source,
                 str(attempt.task_id), str(attempt.job_id)),
            ).rowcount
            if changed:
                self.db.execute(
                    "INSERT INTO task_attempts (id, task_id, worker_id, started_at, lease_expires_at, status) "
                    "VALUES (?, ?, ?, ?, ?, 'running')",
                    (str(attempt.attempt_id), str(attempt.task_id), str(worker_id), timestamp(), lease_until),
                )
                if peer is not None:
                    self.db.execute(
                        "INSERT INTO job_peers (job_id, peer_id, peer) VALUES (?, ?, ?) "
                        "ON CONFLICT(job_id, peer_id) DO UPDATE SET peer=excluded.peer",
                        (str(attempt.job_id), str(worker_id), peer),
                    )
        return bool(changed)

    def attempts(self, job_id: UUID, task_id: UUID) -> list[dict]:
        return [dict(row) for row in self.db.execute(
            "SELECT task_attempts.* FROM task_attempts JOIN job_tasks ON job_tasks.id=task_attempts.task_id "
            "WHERE job_tasks.job_id=? AND task_id=? ORDER BY started_at, task_attempts.id",
            (str(job_id), str(task_id)),
        )]

    def fail_attempt(self, attempt: TaskAttempt, error: str, retry: bool) -> None:
        with self.db:
            self.db.execute(
                "UPDATE job_tasks SET status=?, error=?, lease_expires_at=NULL "
                "WHERE id=? AND attempt_id=? AND status='running'",
                ("queued" if retry else "failed", error, str(attempt.task_id), str(attempt.attempt_id)),
            )
            self.db.execute(
                "UPDATE task_attempts SET status='failed', error=?, finished_at=? "
                "WHERE id=? AND status='running'", (error, timestamp(), str(attempt.attempt_id)),
            )

    def accept_result(self, attempt: TaskAttempt, worker_id: UUID,
                      result: TaskResult, result_sha256: str, elapsed_seconds: float | None = None,
                      *, sample: tuple[dict[str, str | float], float] | None = None) -> bool:
        encoded = result.model_dump_json()
        if sha256(encoded) != result_sha256:
            raise IntegrityError("result_checksum_mismatch")
        with self.db:
            row = self.task(attempt.job_id, attempt.task_id)
            if row is None or row["worker_id"] != str(worker_id):
                raise IntegrityError("result_identity_mismatch")
            if row["attempt_id"] != str(attempt.attempt_id):
                raise IntegrityError("stale_task_attempt")
            if row["input_sha256"] != attempt.input_sha256 or sha256(row["input"]) != attempt.input_sha256:
                raise IntegrityError("input_checksum_mismatch")
            if row["status"] == "completed":
                if row["result_sha256"] == result_sha256 and row["result"] == encoded:
                    return False
                raise IntegrityError("conflicting_task_result")
            if row["status"] != "running":
                raise IntegrityError("inactive_task_attempt")
            if row["lease_expires_at"] is not None and row["lease_expires_at"] <= time():
                raise IntegrityError("lease_expired")
            validate_result(task_input.validate_json(row["input"]), result)
            changed = self.db.execute(
                "UPDATE job_tasks SET status='completed', result=?, result_sha256=?, accepted_at=?, elapsed_seconds=?, error=NULL "
                "WHERE id=? AND attempt_id=? AND status='running' "
                "AND (lease_expires_at IS NULL OR lease_expires_at > ?) "
                "AND EXISTS (SELECT 1 FROM jobs WHERE id=job_tasks.job_id AND status='running')",
                (encoded, result_sha256, timestamp(), elapsed_seconds, str(attempt.task_id), str(attempt.attempt_id), time()),
            ).rowcount
            if changed != 1:
                raise IntegrityError("lease_expired" if row["lease_expires_at"] is not None else "inactive_task_attempt")
            self.db.execute(
                "UPDATE task_attempts SET status='completed', finished_at=? WHERE id=? AND status='running'",
                (timestamp(), str(attempt.attempt_id)),
            )
            if sample is not None and row["workload_key"]:
                features, duration = sample
                self.db.execute(
                    "INSERT INTO execution_samples (task_id, worker_id, workload_key, features, execution_seconds) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (str(attempt.task_id), str(worker_id), row["workload_key"], json.dumps(features), duration),
                )
            return True

    def prior_execution_seconds(self, worker_id: UUID, workload_key: str, cutoff: str) -> float | None:
        return self.db.execute(
            "SELECT avg(execution_seconds) FROM ("
            "SELECT s.execution_seconds FROM execution_samples s "
            "JOIN job_tasks t ON t.id=s.task_id JOIN jobs j ON j.id=t.job_id "
            "WHERE s.worker_id=? AND s.workload_key=? AND j.status='completed' AND j.finished_at < ? "
            "ORDER BY t.accepted_at DESC LIMIT 8)",
            (str(worker_id), workload_key, cutoff),
        ).fetchone()[0]

    def training_samples(self) -> list[sqlite3.Row]:
        return list(reversed(self.db.execute(
            "SELECT s.worker_id, s.features, s.execution_seconds, j.id AS job_id "
            "FROM execution_samples s JOIN job_tasks t ON t.id=s.task_id JOIN jobs j ON j.id=t.job_id "
            "WHERE j.status='completed' ORDER BY j.created_at DESC, j.id DESC, t.position DESC LIMIT 4096"
        ).fetchall()))

    def measured_seconds(self, worker_id: UUID, workload_key: str) -> float | None:
        return self.db.execute(
            "SELECT avg(elapsed_seconds) FROM ("
            "SELECT elapsed_seconds FROM job_tasks WHERE worker_id=? AND workload_key=? "
            "AND elapsed_seconds IS NOT NULL AND status='completed' ORDER BY accepted_at DESC LIMIT 8)",
            (str(worker_id), workload_key),
        ).fetchone()[0]

    def pending_seconds(self) -> dict[UUID, float]:
        return {
            UUID(row["worker_id"]): row["seconds"]
            for row in self.db.execute(
                "SELECT worker_id, sum(coalesce(estimated_seconds, 0.3)) AS seconds "
                "FROM job_tasks WHERE status IN ('queued', 'running') GROUP BY worker_id"
            )
        }

    def result_rows(self, job_id: UUID):
        cursor = self.db.execute(
            "SELECT id, position, worker_id, attempt_id, input, input_sha256, result, result_sha256 "
            "FROM job_tasks WHERE job_id=? AND status='completed' ORDER BY position", (str(job_id),),
        )
        try:
            yield from cursor
        finally:
            cursor.close()

    def start_job(self, job_id: UUID) -> None:
        with self.db:
            self.db.execute(
                "UPDATE jobs SET status='running' WHERE id=? AND status='queued'", (str(job_id),),
            )

    def end_job(self, job_id: UUID, status: str, error: str | None = None) -> bool:
        with self.db:
            changed = self.db.execute(
                "UPDATE jobs SET status=?, error=?, finished_at=? "
                "WHERE id=? AND status IN ('queued', 'running')",
                (status, error, timestamp(), str(job_id)),
            ).rowcount
            if changed:
                self.db.execute(
                    "UPDATE task_attempts SET status=?, error=?, finished_at=? WHERE status='running' "
                    "AND task_id IN (SELECT id FROM job_tasks WHERE job_id=?)",
                    (status, error, timestamp(), str(job_id)),
                )
                self.db.execute(
                    "UPDATE job_tasks SET status=?, error=?, lease_expires_at=NULL "
                    "WHERE job_id=? AND status IN ('queued', 'running')",
                    (status, error, str(job_id)),
                )
        return bool(changed)

    def finalize_job(self, job_id: UUID) -> None:
        with self.db:
            job = self.get_job(job_id)
            if job is None or job["status"] != "running":
                return
            try:
                self.verify_result_set(job_id, job["expected_tasks"])
            except IntegrityError:
                self.end_job(job_id, "failed", "one_or_more_tasks_failed")
            else:
                self.end_job(job_id, "completed")

    def verify_result_set(self, job_id: UUID, expected_tasks: int | None) -> None:
        progress = self.progress(job_id)
        total = progress["total"] if expected_tasks is None else expected_tasks
        if total < 1 or progress["total"] != total or progress["completed"] != total:
            raise IntegrityError("incomplete_job_results")
        for position, row in enumerate(self.result_rows(job_id)):
            if row["position"] != position or row["result"] is None:
                raise IntegrityError("incomplete_job_results")
            if expected_tasks is not None and (
                row["attempt_id"] is None or row["input_sha256"] != sha256(row["input"])
                or row["result_sha256"] != sha256(row["result"])
            ):
                raise IntegrityError("result_checksum_mismatch")

    def worker_task(self, attempt_id: UUID) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM worker_tasks WHERE attempt_id=?", (str(attempt_id),),
        ).fetchone()

    def worker_execution_id(self, attempt: TaskAttempt) -> UUID:
        if self.db.execute("SELECT 1 FROM worker_tasks WHERE id=?", (str(attempt.task_id),)).fetchone():
            return attempt.attempt_id
        return attempt.task_id

    def add_worker_task(self, attempt: TaskAttempt, owner: UUID, spec: str, execution_id: UUID,
                        lease_until: float | None) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO worker_tasks (id, owner, input, status, job_id, attempt_id, input_sha256, task_id, lease_expires_at) "
                "VALUES (?, ?, ?, 'queued', ?, ?, ?, ?, ?)",
                (str(execution_id), str(owner), spec, str(attempt.job_id), str(attempt.attempt_id),
                 attempt.input_sha256, str(attempt.task_id), lease_until),
            )

    def finish_worker_task(self, record: TaskRecord) -> None:
        output = record.result.model_dump_json() if record.result else None
        with self.db:
            self.db.execute(
                "UPDATE worker_tasks SET status=?, result=?, error=?, result_sha256=?, execution_seconds=? WHERE id=?",
                (record.state.status, output, record.state.error, sha256(output) if output else None,
                 record.execution_seconds, str(record.state.task_id)),
            )

    def close(self) -> None:
        try:
            self.db.close()
        finally:
            self.session.close()
