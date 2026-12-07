import sqlite3
from datetime import UTC, datetime
from pathlib import Path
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
        """)
        with self.db:
            self.add_columns("jobs", {
                "expected_tasks": "INTEGER", "scheduler": "TEXT NOT NULL DEFAULT 'round_robin'",
            })
            self.add_columns("job_tasks", {
                "attempt_id": "TEXT", "input_sha256": "TEXT", "result_sha256": "TEXT", "accepted_at": "TEXT",
                "workload_key": "TEXT", "estimated_seconds": "REAL", "elapsed_seconds": "REAL",
            })
            self.db.execute(
                "CREATE INDEX IF NOT EXISTS task_timings ON job_tasks (worker_id, workload_key, accepted_at DESC)"
            )
            self.add_columns("worker_tasks", {
                "job_id": "TEXT", "attempt_id": "TEXT", "input_sha256": "TEXT",
                "result_sha256": "TEXT",
            })
            self.db.execute(
                "UPDATE jobs SET status='failed', error='coordinator_restarted', finished_at=? "
                "WHERE status IN ('queued', 'running')", (timestamp(),),
            )
            self.db.execute(
                "UPDATE job_tasks SET status='failed', error='coordinator_restarted' "
                "WHERE status IN ('queued', 'running')"
            )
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
                   estimates: list[tuple[str, float | None]] | None = None) -> None:
        measurements = estimates if estimates is not None else [(None, None)] * len(assignments)
        with self.db:
            self.db.execute(
                "INSERT INTO jobs (id, status, created_at, expected_tasks, scheduler) VALUES (?, 'queued', ?, ?, ?)",
                (str(job_id), timestamp(), len(assignments), scheduler),
            )
            self.db.executemany(
                "INSERT INTO job_tasks "
                "(id, job_id, position, worker_id, input, status, attempt_id, input_sha256, workload_key, estimated_seconds) "
                "VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)",
                ((str(attempt.task_id), str(job_id), position, str(worker_id), spec.model_dump_json(),
                  str(attempt.attempt_id), attempt.input_sha256, key, seconds)
                 for position, ((attempt, worker_id, spec), (key, seconds))
                 in enumerate(zip(assignments, measurements, strict=True))),
            )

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
            "SELECT id, position, worker_id, status, error, attempt_id, input_sha256, result_sha256, accepted_at, "
            "estimated_seconds, elapsed_seconds FROM job_tasks "
            "WHERE job_id=? ORDER BY position", (str(job_id),),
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

    def accept_result(self, attempt: TaskAttempt, worker_id: UUID,
                      result: TaskResult, result_sha256: str, elapsed_seconds: float | None = None) -> bool:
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
            validate_result(task_input.validate_json(row["input"]), result)
            changed = self.db.execute(
                "UPDATE job_tasks SET status='completed', result=?, result_sha256=?, accepted_at=?, elapsed_seconds=?, error=NULL "
                "WHERE id=? AND attempt_id=? AND status='running' "
                "AND EXISTS (SELECT 1 FROM jobs WHERE id=job_tasks.job_id AND status='running')",
                (encoded, result_sha256, timestamp(), elapsed_seconds, str(attempt.task_id), str(attempt.attempt_id)),
            ).rowcount
            if changed != 1:
                raise IntegrityError("inactive_task_attempt")
            return True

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
                    "UPDATE job_tasks SET status=?, error=? "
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

    def worker_task(self, task_id: UUID) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM worker_tasks WHERE id=?", (str(task_id),),
        ).fetchone()

    def add_worker_task(self, attempt: TaskAttempt, owner: UUID, spec: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO worker_tasks (id, owner, input, status, job_id, attempt_id, input_sha256) "
                "VALUES (?, ?, ?, 'queued', ?, ?, ?)",
                (str(attempt.task_id), str(owner), spec, str(attempt.job_id),
                 str(attempt.attempt_id), attempt.input_sha256),
            )

    def finish_worker_task(self, record: TaskRecord) -> None:
        output = record.result.model_dump_json() if record.result else None
        with self.db:
            self.db.execute(
                "UPDATE worker_tasks SET status=?, result=?, error=?, result_sha256=? WHERE id=?",
                (record.state.status, output, record.state.error, sha256(output) if output else None,
                 str(record.state.task_id)),
            )

    def close(self) -> None:
        try:
            self.db.close()
        finally:
            self.session.close()
