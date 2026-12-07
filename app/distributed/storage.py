import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from app.execution.engine import TaskRecord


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

    def create_job(self, job_id: UUID, assignments: list[tuple]) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO jobs (id, status, created_at) VALUES (?, 'queued', ?)",
                (str(job_id), timestamp()),
            )
            self.db.executemany(
                "INSERT INTO job_tasks (id, job_id, position, worker_id, input, status) "
                "VALUES (?, ?, ?, ?, ?, 'queued')",
                ((str(task_id), str(job_id), position, str(worker_id), spec.model_dump_json())
                 for position, (task_id, worker_id, spec) in enumerate(assignments)),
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
            "SELECT id, position, worker_id, status, error FROM job_tasks "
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

    def set_task(self, task_id: UUID, status: str, result=None, error: str | None = None) -> None:
        with self.db:
            self.db.execute(
                "UPDATE job_tasks SET status=?, result=?, error=? "
                "WHERE id=? AND status IN ('queued', 'running')",
                (status, result.model_dump_json() if result else None, error, str(task_id)),
            )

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

    def worker_task(self, task_id: UUID) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM worker_tasks WHERE id=?", (str(task_id),),
        ).fetchone()

    def add_worker_task(self, task_id: UUID, owner: UUID, spec: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO worker_tasks (id, owner, input, status) VALUES (?, ?, ?, 'queued')",
                (str(task_id), str(owner), spec),
            )

    def finish_worker_task(self, record: TaskRecord) -> None:
        with self.db:
            self.db.execute(
                "UPDATE worker_tasks SET status=?, result=?, error=? WHERE id=?",
                (
                    record.state.status, record.result.model_dump_json() if record.result else None,
                    record.state.error, str(record.state.task_id),
                ),
            )

    def close(self) -> None:
        try:
            self.db.close()
        finally:
            self.session.close()
