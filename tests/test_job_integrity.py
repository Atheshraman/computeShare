from contextlib import closing
from time import time
from uuid import uuid4

import pytest

from app.distributed.integrity import IntegrityError, TaskAttempt, sha256
from app.distributed.storage import JobStore
from app.execution.operations import MathResult, MathTask


def test_result_acceptance_rejects_conflicts_and_preserves_pending_work(tmp_path):
    job_id, task_id, worker_id = uuid4(), uuid4(), uuid4()
    spec = MathTask(kind="math", operation="add", left=1, right=2)
    attempt = TaskAttempt(
        job_id=job_id, task_id=task_id, attempt_id=uuid4(), input_sha256=sha256(spec.model_dump_json()),
    )
    result = MathResult(kind="math", value=3)
    checksum = sha256(result.model_dump_json())
    with closing(JobStore(tmp_path)) as store:
        store.create_job(job_id, [(attempt, worker_id, spec)])
        store.start_job(job_id)
        store.set_task(attempt, "running")
        invalid_attempts = [
            (attempt.model_copy(update={"task_id": uuid4()}), worker_id, "result_identity_mismatch"),
            (attempt.model_copy(update={"job_id": uuid4()}), worker_id, "result_identity_mismatch"),
            (attempt, uuid4(), "result_identity_mismatch"),
            (attempt.model_copy(update={"attempt_id": uuid4()}), worker_id, "stale_task_attempt"),
            (attempt.model_copy(update={"input_sha256": "0" * 64}), worker_id, "input_checksum_mismatch"),
        ]
        for supplied, worker, message in invalid_attempts:
            with pytest.raises(IntegrityError, match=message):
                store.accept_result(supplied, worker, result, checksum)
        with pytest.raises(IntegrityError, match="result_checksum_mismatch"):
            store.accept_result(attempt, worker_id, result, "0" * 64)
        assert store.progress(job_id)["running"] == 1
        assert store.accept_result(attempt, worker_id, result, checksum)
        assert not store.accept_result(attempt, worker_id, result, checksum)
        conflict = MathResult(kind="math", value=4)
        with pytest.raises(IntegrityError, match="conflicting_task_result"):
            store.accept_result(attempt, worker_id, conflict, sha256(conflict.model_dump_json()))
        store.finalize_job(job_id)
        assert store.get_job(job_id)["status"] == "completed"
        assert store.progress(job_id)["completed"] == 1


def test_missing_and_corrupt_persisted_results_prevent_finalization(tmp_path):
    spec = MathTask(kind="math", operation="add", left=1, right=2)
    result = MathResult(kind="math", value=3)
    worker_id = uuid4()
    with closing(JobStore(tmp_path)) as store:
        for failure in ("missing", "corrupt"):
            job_id = uuid4()
            attempt = TaskAttempt(
                job_id=job_id, task_id=uuid4(), attempt_id=uuid4(),
                input_sha256=sha256(spec.model_dump_json()),
            )
            store.create_job(job_id, [(attempt, worker_id, spec)])
            store.start_job(job_id)
            store.set_task(attempt, "running")
            if failure == "corrupt":
                store.accept_result(attempt, worker_id, result, sha256(result.model_dump_json()))
                with store.db:
                    store.db.execute("UPDATE job_tasks SET result='{}' WHERE id=?", (str(attempt.task_id),))
            store.finalize_job(job_id)
            assert store.get_job(job_id)["status"] == "failed"


def test_expired_and_replaced_attempts_cannot_store_late_results(tmp_path):
    spec = MathTask(kind="math", operation="add", left=1, right=2)
    result = MathResult(kind="math", value=3)
    checksum = sha256(result.model_dump_json())
    worker_id = uuid4()
    attempt = TaskAttempt(
        job_id=uuid4(), task_id=uuid4(), attempt_id=uuid4(), input_sha256=sha256(spec.model_dump_json()),
    )
    with closing(JobStore(tmp_path)) as store:
        store.create_job(attempt.job_id, [(attempt, worker_id, spec)])
        store.start_job(attempt.job_id)
        assert store.begin_attempt(attempt, worker_id, time() - 1, None, None)
        with pytest.raises(IntegrityError, match="lease_expired"):
            store.accept_result(attempt, worker_id, result, checksum)
        store.fail_attempt(attempt, "lease_expired", retry=True)
        replacement = attempt.model_copy(update={"attempt_id": uuid4()})
        assert store.begin_attempt(replacement, worker_id, time() + 5, None, None)
        with pytest.raises(IntegrityError, match="stale_task_attempt"):
            store.accept_result(attempt, worker_id, result, checksum)
        assert store.accept_result(replacement, worker_id, result, checksum)
        assert not store.accept_result(replacement, worker_id, result, checksum)
        assert store.progress(attempt.job_id)["completed"] == 1
