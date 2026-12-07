import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass
from uuid import UUID, uuid4

from fastapi import HTTPException

from app.discovery import Peer
from app.distributed.integrity import IntegrityError, TaskAttempt, sha256
from app.distributed.storage import JobStore
from app.distributed.worker import Worker, WorkerRejected, call_worker
from app.execution.engine import ACTIVE_STATES
from app.execution.operations import TaskSpec
from app.network import Network

logger = logging.getLogger("uvicorn.error")
MAX_ACTIVE_JOBS = 8


@dataclass(frozen=True)
class Assignment:
    attempt: TaskAttempt
    worker_id: UUID
    peer: Peer | None
    spec: TaskSpec


class Coordinator:
    def __init__(self, store: JobStore, worker: Worker, network: Network):
        self.store = store
        self.worker = worker
        self.network = network
        self.node_id = network.discovery.node.node_id
        self.jobs: dict[UUID, asyncio.Task] = {}

    def submit(self, specs: list[TaskSpec], include_local: bool, use_peers: bool) -> UUID:
        if len(self.jobs) >= MAX_ACTIVE_JOBS:
            raise HTTPException(429, "Too many active jobs")
        targets = [(self.node_id, None)] if include_local else []
        if use_peers and self.network.key is not None:
            targets.extend(
                (peer.node_id, peer)
                for peer in sorted(self.network.discovery.peers.values(), key=lambda item: item.node_id)
                if self.network.state(peer) == "AVAILABLE"
            )
        if not targets:
            raise HTTPException(503, "No workers are available")
        job_id = uuid4()
        assignments = [
            Assignment(
                TaskAttempt(
                    job_id=job_id, task_id=uuid4(), attempt_id=uuid4(),
                    input_sha256=sha256(spec.model_dump_json()),
                ),
                *targets[index % len(targets)], spec,
            )
            for index, spec in enumerate(specs)
        ]
        self.store.create_job(
            job_id, [(item.attempt, item.worker_id, item.spec) for item in assignments],
        )
        runner = asyncio.create_task(self.run(job_id, assignments))
        self.jobs[job_id] = runner
        runner.add_done_callback(lambda _: self.jobs.pop(job_id, None))
        return job_id

    async def run(self, job_id: UUID, assignments: list[Assignment]) -> None:
        try:
            self.store.start_job(job_id)
            groups = defaultdict(list)
            for assignment in assignments:
                groups[assignment.worker_id].append(assignment)
            async with asyncio.TaskGroup() as group:
                for items in groups.values():
                    group.create_task(self.run_worker(items))
            self.store.finalize_job(job_id)
        except Exception:
            logger.exception("Coordinator failed for job %s", job_id)
            self.store.end_job(job_id, "failed", "coordinator_error")

    async def run_worker(self, items: list[Assignment]) -> None:
        for assignment in items:
            await self.run_task(assignment)

    async def run_task(self, item: Assignment) -> None:
        self.store.set_task(item.attempt, "running")
        try:
            async with asyncio.timeout(180):
                if item.peer is None:
                    result = self.worker.submit(item.attempt, self.node_id, item.spec)
                else:
                    result = await call_worker(self.network, item.peer, item.attempt, "submit", item.spec)
                while result.status in ACTIVE_STATES:
                    await asyncio.sleep(0.15)
                    if item.peer is None:
                        result = self.worker.status(item.attempt, self.node_id)
                    else:
                        result = await call_worker(self.network, item.peer, item.attempt, "status")
            if (
                result.status == "completed" and result.result is not None and result.result_sha256 is not None
            ):
                self.store.accept_result(result.attempt, item.worker_id, result.result, result.result_sha256)
            else:
                self.store.set_task(item.attempt, "failed", error=result.error or "invalid_or_incomplete_result")
        except IntegrityError as error:
            self.store.set_task(item.attempt, "failed", error=str(error))
        except asyncio.CancelledError:
            await self.cancel_worker(item)
            raise
        except TimeoutError:
            self.store.set_task(item.attempt, "failed", error="worker_poll_timeout")
            await self.cancel_worker(item)
        except WorkerRejected as error:
            self.store.set_task(item.attempt, "failed", error=str(error))
        except HTTPException as error:
            reason = "worker_busy" if error.status_code == 429 else f"worker_rejected_{error.status_code}"
            self.store.set_task(item.attempt, "failed", error=reason)

    async def cancel_worker(self, item: Assignment) -> None:
        try:
            if item.peer is None:
                await self.worker.cancel(item.attempt, self.node_id)
            else:
                await call_worker(self.network, item.peer, item.attempt, "cancel")
        except (HTTPException, WorkerRejected):
            # A disconnected worker can finish, but the coordinator has discarded the assignment.
            pass

    async def cancel(self, job_id: UUID) -> None:
        if self.store.end_job(job_id, "cancelled"):
            runner = self.jobs.get(job_id)
            if runner is not None:
                runner.cancel()
                await asyncio.shield(asyncio.gather(runner, return_exceptions=True))

    async def close(self) -> None:
        await asyncio.gather(*(self.cancel(job_id) for job_id in list(self.jobs)))
