import asyncio
import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from time import monotonic, time
from uuid import UUID, uuid4
from weakref import WeakValueDictionary

from fastapi import HTTPException

from app.discovery import Peer
from app.distributed.integrity import IntegrityError, TaskAttempt, sha256
from app.distributed.predictive import BYTES_PER_SECOND, TrainedPredictor, features, train
from app.distributed.scheduler import SchedulerName, Workload, describe, estimate, model_ready
from app.distributed.storage import JobStore, timestamp
from app.distributed.worker import Worker, WorkerRejected, call_worker
from app.execution.admission import task_fits
from app.execution.engine import ACTIVE_STATES
from app.execution.operations import TaskSpec, task_input
from app.network import Network
from app.resources import ClusterResources

logger = logging.getLogger("uvicorn.error")
MAX_ACTIVE_JOBS = 8
RETRYABLE = {
    "worker_unreachable", "worker_offline", "worker_restarted", "worker_busy", "worker_failed",
    "worker_rejected_404", "worker_rejected_408", "worker_rejected_500", "worker_rejected_502",
    "worker_rejected_503", "worker_rejected_504", "worker_resources_changed",
    "lease_expired", "execution_timeout",
}


@dataclass(frozen=True)
class Assignment:
    attempt: TaskAttempt
    worker_id: UUID
    peer: Peer | None
    spec: TaskSpec
    workload: Workload
    estimated_seconds: float | None
    estimate_source: str | None = None


@dataclass(frozen=True)
class JobPolicy:
    include_local: bool
    use_peers: bool
    scheduler: SchedulerName


class Coordinator:
    def __init__(self, store: JobStore, worker: Worker, network: Network, max_resource_age: float,
                 retries: int = 2, lease_seconds: float = 180, backoff_seconds: float = 0.25,
                 worker_wait_seconds: float = 3):
        self.store = store
        self.worker = worker
        self.network = network
        self.node_id = network.discovery.node.node_id
        self.max_resource_age = max_resource_age
        self.retries = retries
        self.lease_seconds = lease_seconds
        self.backoff_seconds = backoff_seconds
        self.worker_wait_seconds = worker_wait_seconds
        self.jobs: dict[UUID, asyncio.Task] = {}
        self.worker_locks: WeakValueDictionary[UUID, asyncio.Lock] = WeakValueDictionary()
        self.predictor: TrainedPredictor | None = None
        self.training_lock = asyncio.Lock()

    async def train_predictor(self) -> dict:
        if self.training_lock.locked():
            raise HTTPException(409, "Predictor training is already running")
        async with self.training_lock:
            samples = self.store.training_samples()
            predictor = await asyncio.to_thread(train, samples)
            self.predictor = predictor
            return predictor.report

    def targets(self, policy: JobPolicy) -> list[tuple[UUID, Peer | None]]:
        targets = []
        if policy.include_local and self.network.resources.reading().snapshot.worker_availability.state == "available":
            targets.append((self.node_id, None))
        if policy.use_peers and self.network.enabled:
            targets.extend(
                (peer.node_id, peer)
                for peer in sorted(self.network.discovery.peers.values(), key=lambda item: item.node_id)
                if self.network.state(peer) == "AVAILABLE" and self.peer_accepts_tasks(peer.node_id)
            )
        return targets

    def peer_accepts_tasks(self, node_id: UUID) -> bool:
        reading = self.network.peer_readings.get(node_id)
        availability = reading.resources.snapshot.worker_availability if reading else None
        return availability is None or availability.state == "available"

    def submit(self, specs: list[TaskSpec], include_local: bool, use_peers: bool,
               scheduler: SchedulerName = "round_robin") -> UUID:
        if len(self.jobs) >= MAX_ACTIVE_JOBS:
            raise HTTPException(429, "Too many active jobs")
        policy = JobPolicy(include_local, use_peers, scheduler)
        targets = self.targets(policy)
        if not targets:
            raise HTTPException(503, "No workers are available")
        job_id = uuid4()
        workloads = [describe(spec) for spec in specs]
        plan = self.plan(specs, workloads, targets, scheduler)
        assignments = [
            Assignment(
                TaskAttempt(
                    job_id=job_id, task_id=uuid4(), attempt_id=uuid4(),
                    input_sha256=sha256(spec.model_dump_json()),
                ),
                *target, spec, workload, seconds, source,
            )
            for spec, workload, (target, seconds, source) in zip(specs, workloads, plan, strict=True)
        ]
        self.store.create_job(
            job_id, [(item.attempt, item.worker_id, item.spec) for item in assignments],
            scheduler, [(item.workload.key, item.estimated_seconds, item.estimate_source) for item in assignments],
            include_local=include_local, use_peers=use_peers,
            peers=[(worker_id, peer.model_dump_json()) for worker_id, peer in targets if peer is not None],
        )
        self.start_job(job_id, assignments, policy)
        return job_id

    def start_job(self, job_id: UUID, assignments: list[Assignment], policy: JobPolicy) -> None:
        runner = asyncio.create_task(self.run(job_id, assignments, policy))
        self.jobs[job_id] = runner
        runner.add_done_callback(lambda _: self.jobs.pop(job_id, None))

    def recover(self) -> None:
        for job in self.store.recoverable_jobs():
            job_id = UUID(job["id"])
            policy = JobPolicy(bool(job["include_local"]), bool(job["use_peers"]), job["scheduler"])
            if policy.use_peers:
                for value in self.store.saved_peers(job_id):
                    peer = Peer.model_validate_json(value)
                    self.network.discovery.peers.setdefault(
                        peer.node_id, peer.model_copy(update={"status": "discovered"}),
                    )
            assignments = []
            for row in self.store.unfinished_tasks(job_id):
                spec = task_input.validate_json(row["input"])
                worker_id = UUID(row["worker_id"])
                assignments.append(Assignment(
                    TaskAttempt(
                        job_id=job_id, task_id=row["id"], attempt_id=row["attempt_id"],
                        input_sha256=row["input_sha256"],
                    ),
                    worker_id, self.network.discovery.peers.get(worker_id), spec, describe(spec),
                    row["estimated_seconds"], row["estimate_source"],
                ))
            self.start_job(job_id, assignments, policy)

    def plan(self, specs: list[TaskSpec], workloads: list[Workload],
             targets: list[tuple[UUID, Peer | None]], scheduler: SchedulerName):
        readings = {item.node_id: item for item in self.network.cluster_resources(self.max_resource_age)}
        if scheduler in ("round_robin", "equal"):
            groups = {}
            for position, spec in enumerate(specs):
                eligible = tuple(index for index, (worker, _) in enumerate(targets)
                                 if model_ready(spec, readings[worker]))
                if not eligible:
                    raise HTTPException(503, f"No available worker has the requested ONNX model for task {position}")
                groups.setdefault(eligible, []).append(position)
            by_position = {}
            for eligible, positions in groups.items():
                if scheduler == "round_robin":
                    workers = [eligible[index % len(eligible)] for index in range(len(positions))]
                else:
                    base, extra = divmod(len(positions), len(eligible))
                    workers = [worker for index, worker in enumerate(eligible)
                               for _ in range(base + (index < extra))]
                by_position.update((position, (targets[worker], None, None))
                                   for position, worker in zip(positions, workers, strict=True))
            return [by_position[position] for position in range(len(specs))]

        pending = self.store.pending_seconds()
        cutoff = timestamp()
        costs = {}
        assignments = []
        for position, (spec, workload) in enumerate(zip(specs, workloads, strict=True)):
            input_bytes = len(spec.model_dump_json().encode())
            candidates = []
            for index, target in enumerate(targets):
                worker_id, _ = target
                key = (worker_id, workload.key, input_bytes)
                if key not in costs:
                    costs[key] = self.estimate_cost(spec, workload, readings[worker_id], scheduler, input_bytes, cutoff)
                seconds, source = costs[key]
                if seconds is not None:
                    candidates.append((pending.get(worker_id, 0.0) + seconds, index, seconds, source))
            if not candidates:
                raise HTTPException(503, f"No compatible worker with current resources for task {position}")
            finish, index, seconds, source = min(candidates)
            target = targets[index]
            pending[target[0]] = finish
            assignments.append((target, seconds, source))
        return assignments

    def estimate_cost(self, spec: TaskSpec, workload: Workload, entry: ClusterResources,
                      scheduler: SchedulerName, input_bytes: int, cutoff: str) -> tuple[float | None, str | None]:
        if entry.resources is not None and not task_fits(entry.resources.snapshot, spec):
            return None, None
        fallback = estimate(spec, workload, entry, self.store.measured_seconds(entry.node_id, workload.key))
        if fallback is None:
            return None, None
        if scheduler == "predictive" and self.predictor is not None:
            history = self.store.prior_execution_seconds(entry.node_id, workload.key, cutoff)
            row = features(spec, workload, entry, input_bytes, history)
            predicted = self.predictor.predict(row) if row is not None else None
            if predicted is not None:
                transport = 0.0
                if entry.node_id != self.node_id:
                    transport = 2 * (entry.round_trip_ms or 0) / 1000 + input_bytes / BYTES_PER_SECOND
                return predicted + transport + 0.075, "predictive"
        return fallback, "hardware_aware"

    async def run(self, job_id: UUID, assignments: list[Assignment], policy: JobPolicy) -> None:
        try:
            self.store.start_job(job_id)
            groups = defaultdict(list)
            for assignment in assignments:
                groups[assignment.worker_id].append(assignment)
            async with asyncio.TaskGroup() as group:
                for items in groups.values():
                    group.create_task(self.run_worker(items, policy))
            self.store.finalize_job(job_id)
        except Exception:
            logger.exception("Coordinator failed for job %s", job_id)
            self.store.end_job(job_id, "failed", "coordinator_error")

    async def run_worker(self, items: list[Assignment], policy: JobPolicy) -> None:
        no_workers = False
        for assignment in items:
            await self.run_task(assignment, policy, wait=not no_workers)
            no_workers = not self.targets(policy)

    def select(self, item: Assignment, policy: JobPolicy, previous: UUID, count: int,
               cutoff: str) -> Assignment | None:
        targets = self.targets(policy)
        if not targets:
            return None
        readings = {item.node_id: item for item in self.network.cluster_resources(self.max_resource_age)}
        pending = self.store.pending_seconds() if count else {}
        candidates = []
        input_bytes = len(item.spec.model_dump_json().encode())
        for index, (worker_id, peer) in enumerate(targets):
            entry = readings[worker_id]
            if not model_ready(item.spec, entry):
                continue
            if entry.resources is not None and not task_fits(entry.resources.snapshot, item.spec):
                continue
            seconds = None
            source = None
            if policy.scheduler in ("hardware_aware", "predictive"):
                seconds, source = self.estimate_cost(
                    item.spec, item.workload, entry, policy.scheduler, input_bytes, cutoff,
                )
                if seconds is None:
                    continue
            priority = (worker_id == previous) if count else (worker_id != previous)
            candidate = replace(item, worker_id=worker_id, peer=peer,
                                estimated_seconds=seconds, estimate_source=source)
            candidates.append((priority, pending.get(worker_id, 0.0) + (seconds or 0.0), index, candidate))
        return min(candidates)[3] if candidates else None

    async def run_task(self, item: Assignment, policy: JobPolicy, *, wait: bool) -> None:
        row = self.store.task(item.attempt.job_id, item.attempt.task_id)
        cutoff = self.store.get_job(item.attempt.job_id)["created_at"]
        count = row["attempt_count"]
        previous = UUID(row["worker_id"])
        while count <= self.retries:
            if count:
                await asyncio.sleep(min(5, self.backoff_seconds * 2 ** (count - 1)))
            deadline = monotonic() + (self.worker_wait_seconds if wait else 0)
            while True:
                selected = self.select(item, policy, previous, count, cutoff)
                if selected is not None or monotonic() >= deadline:
                    break
                await asyncio.sleep(min(0.15, max(0, deadline - monotonic())))
            if selected is None:
                self.store.set_task(item.attempt, "failed", "no_workers_available")
                return
            # Every retry uses a new attempt ID while retaining the logical task ID.
            if count:
                item = replace(selected, attempt=item.attempt.model_copy(update={"attempt_id": uuid4()}))
            else:
                item = selected
            if item.estimated_seconds is None:
                error = await self.dispatch(item, cutoff)
            else:
                lock = self.worker_locks.setdefault(item.worker_id, asyncio.Lock())
                async with lock:
                    error = await self.dispatch(item, cutoff)
            if error is None:
                return
            count += 1
            previous = item.worker_id
            retry = error in RETRYABLE and count <= self.retries
            self.store.fail_attempt(item.attempt, error, retry)
            if not retry:
                return
        self.store.set_task(item.attempt, "failed", "retry_limit_exhausted")

    async def dispatch(self, item: Assignment, cutoff: str) -> str | None:
        lease_until = time() + self.lease_seconds
        if not self.store.begin_attempt(
            item.attempt, item.worker_id, lease_until, item.estimated_seconds,
            item.peer.model_dump_json() if item.peer else None,
            item.estimate_source,
        ):
            return None
        readings = self.network.cluster_resources(self.max_resource_age)
        entry = next((reading for reading in readings if reading.node_id == item.worker_id), None)
        if entry is not None and not model_ready(item.spec, entry):
            return "worker_resources_changed"
        if item.estimated_seconds is not None and (
            entry is None or estimate(item.spec, item.workload, entry, None) is None
        ):
            return "worker_resources_changed"
        row = None
        if entry is not None:
            history = self.store.prior_execution_seconds(item.worker_id, item.workload.key, cutoff)
            row = features(item.spec, item.workload, entry, len(item.spec.model_dump_json().encode()), history)
        started_at = monotonic()
        try:
            async with asyncio.timeout(max(0, lease_until - time())):
                if item.peer is None:
                    result = self.worker.submit(item.attempt, self.node_id, item.spec, lease_until)
                else:
                    result = await call_worker(self.network, item.peer, item.attempt, "submit", item.spec, lease_until)
                while result.status in ACTIVE_STATES:
                    await asyncio.sleep(0.15)
                    if item.peer is None:
                        result = self.worker.status(item.attempt, self.node_id)
                    else:
                        current = self.network.discovery.peers.get(item.peer.node_id)
                        if current is None or self.network.state(current) in ("OFFLINE", "UNREACHABLE"):
                            raise WorkerRejected("worker_offline")
                        result = await call_worker(self.network, item.peer, item.attempt, "status")
            if (
                result.status == "completed" and result.result is not None and result.result_sha256 is not None
            ):
                self.store.accept_result(
                    result.attempt, item.worker_id, result.result, result.result_sha256, monotonic() - started_at,
                    sample=(row, result.execution_seconds) if row is not None and result.execution_seconds else None,
                )
                return None
            else:
                return result.error or "invalid_or_incomplete_result"
        except IntegrityError as error:
            return str(error)
        except asyncio.CancelledError:
            await self.cancel_worker(item)
            raise
        except TimeoutError:
            await self.cancel_worker(item)
            return "lease_expired"
        except WorkerRejected as error:
            if str(error) in ("worker_unreachable", "worker_offline"):
                await self.cancel_worker(item)
            return str(error)
        except HTTPException as error:
            return "worker_busy" if error.status_code == 429 else f"worker_rejected_{error.status_code}"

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
        runners = list(self.jobs.values())
        for runner in runners:
            runner.cancel()
        await asyncio.gather(*runners, return_exceptions=True)
