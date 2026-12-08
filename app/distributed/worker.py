import asyncio
from datetime import UTC, datetime
from time import time
from typing import Literal
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from app.discovery import Peer
from app.distributed.integrity import SHA256, TaskAttempt, sha256
from app.distributed.storage import JobStore
from app.execution.api import MAX_REQUEST
from app.execution.engine import ACTIVE_STATES, TaskEngine
from app.execution.operations import TaskResult, TaskSpec, task_input, task_output
from app.network import REPLAY_WINDOW, SIGNATURE, Network
from app.security import matches, sign

ENVELOPE_HEADER = "X-ComputeShare-Worker-Request"
Operation = Literal["submit", "status", "cancel"]
router = APIRouter(prefix="/api/v1/worker/tasks")


class WorkerRequest(BaseModel):
    request_id: UUID
    attempt: TaskAttempt
    sender_id: UUID
    receiver_id: UUID
    timestamp: AwareDatetime
    operation: Operation
    lease_until: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class WorkerResult(BaseModel):
    attempt: TaskAttempt
    status: Literal["queued", "running", "completed", "failed", "cancelled", "timed_out"]
    error: str | None = None
    result: TaskResult | None = None
    result_sha256: SHA256 | None = None
    execution_seconds: float | None = Field(default=None, gt=0, le=360, allow_inf_nan=False)


class Worker:
    def __init__(self, engine: TaskEngine, store: JobStore):
        self.engine = engine
        self.store = store

    def submit(self, attempt: TaskAttempt, owner: UUID, spec: TaskSpec,
               lease_until: float | None = None) -> WorkerResult:
        existing = self.store.worker_task(attempt.attempt_id)
        remaining = lease_until - time() if lease_until is not None else None
        if remaining is not None and not 0 < remaining <= 360:
            raise HTTPException(409, "Worker task lease is invalid or expired")
        encoded = spec.model_dump_json()
        if sha256(encoded) != attempt.input_sha256:
            raise HTTPException(409, "Worker input checksum mismatch")
        if existing is not None:
            if (
                existing["owner"] != str(owner) or existing["input"] != encoded
                or existing["lease_expires_at"] != lease_until
            ):
                raise HTTPException(409, "Worker task identifier is already in use")
            return self.status(attempt, owner)
        execution_id = self.store.worker_execution_id(attempt)
        if execution_id in self.engine.records:
            raise HTTPException(409, "Task identifier is already in use")
        if spec.timeout_seconds is not None and spec.timeout_seconds > self.engine.timeout:
            raise HTTPException(422, "Worker timeout limit exceeded")
        rejection = self.engine.admission.permanent_rejection(spec)
        if rejection:
            raise HTTPException(422, rejection)
        if not self.engine.admission.permits(spec):
            raise HTTPException(429, "Worker is not accepting this task")
        if len(self.engine.runners) >= self.engine.capacity:
            raise HTTPException(429, "Worker queue is full")
        self.store.add_worker_task(attempt, owner, encoded, execution_id, lease_until)
        self.engine.submit(
            spec, task_id=execution_id, on_finish=self.store.finish_worker_task,
            deadline=asyncio.get_running_loop().time() + remaining if remaining is not None else None,
        )
        return WorkerResult(attempt=attempt, status="queued")

    def status(self, attempt: TaskAttempt, owner: UUID) -> WorkerResult:
        row = self.store.worker_task(attempt.attempt_id)
        if row is None or row["owner"] != str(owner):
            raise HTTPException(404, "Worker task not found")
        if (row["job_id"], row["task_id"] or row["id"], row["input_sha256"]) != (
            str(attempt.job_id), str(attempt.task_id), attempt.input_sha256,
        ):
            raise HTTPException(409, "Worker task attempt mismatch")
        live = self.engine.records.get(UUID(row["id"]))
        if live is not None and live.state.status in ACTIVE_STATES:
            return WorkerResult(attempt=attempt, status=live.state.status)
        return WorkerResult(
            attempt=attempt, status=row["status"], error=row["error"],
            result=task_output.validate_json(row["result"]) if row["result"] else None,
            result_sha256=row["result_sha256"],
            execution_seconds=row["execution_seconds"],
        )

    async def cancel(self, attempt: TaskAttempt, owner: UUID) -> WorkerResult:
        state = self.status(attempt, owner)
        if state.status in ACTIVE_STATES:
            row = self.store.worker_task(attempt.attempt_id)
            record = self.engine.records[UUID(row["id"])]
            runner = self.engine.cancel(record)
            if runner is not None:
                await asyncio.shield(asyncio.gather(runner, return_exceptions=True))
            return self.status(attempt, owner)
        return state


def signed_request(envelope: str, body: bytes) -> bytes:
    return envelope.encode() + b"\n" + body


async def handle(request: Request, operation: Operation, task_id: UUID | None = None) -> Response:
    network: Network = request.app.state.network
    worker: Worker = request.app.state.job_worker
    header = request.headers.get(ENVELOPE_HEADER, "")
    peer, key, signature = network.inbound_key(request)
    if not header or len(header) > 1024:
        raise HTTPException(401, "Worker authentication required")
    payload = bytearray()
    try:
        async with asyncio.timeout(network.timeout):
            async for chunk in request.stream():
                if len(payload) + len(chunk) > (MAX_REQUEST if operation == "submit" else 0):
                    raise HTTPException(413, "Worker input too large")
                payload.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "Worker request timed out") from None
    body = bytes(payload)
    if not matches(key, b"worker:request:", signed_request(header, body), signature):
        raise HTTPException(401, "Worker authentication failed")
    try:
        envelope = WorkerRequest.model_validate_json(header)
    except ValidationError:
        raise HTTPException(422, "Invalid worker request") from None
    if peer is not None and (envelope.sender_id != peer or network.key_for(peer) != key):
        raise HTTPException(403, "Peer identity mismatch")
    if (
        envelope.operation != operation or envelope.receiver_id != network.discovery.node.node_id
        or (task_id is not None and envelope.attempt.task_id != task_id)
        or abs((datetime.now(UTC) - envelope.timestamp).total_seconds()) > REPLAY_WINDOW
    ):
        raise HTTPException(409, "Worker request does not match this operation")
    if peer is not None:
        network.security.nonce("worker", peer, envelope.request_id)
    if operation == "submit":
        if envelope.lease_until is None:
            raise HTTPException(422, "Worker task lease required")
        try:
            spec = task_input.validate_json(body)
        except ValidationError:
            raise HTTPException(422, "Invalid worker task input") from None
        result = worker.submit(envelope.attempt, envelope.sender_id, spec, envelope.lease_until)
    elif operation == "cancel":
        result = await worker.cancel(envelope.attempt, envelope.sender_id)
    else:
        result = worker.status(envelope.attempt, envelope.sender_id)
    output = result.model_dump_json().encode()
    return Response(
        output, media_type="application/json",
        headers={SIGNATURE: sign(key, b"worker:response:" + envelope.request_id.bytes, output)},
        status_code=202 if operation == "submit" else 200,
    )


@router.post("", status_code=202)
async def submit_task(request: Request) -> Response:
    return await handle(request, "submit")


@router.get("/{task_id}")
async def task_status(task_id: UUID, request: Request) -> Response:
    return await handle(request, "status", task_id)


@router.post("/{task_id}/cancel")
async def cancel_task(task_id: UUID, request: Request) -> Response:
    return await handle(request, "cancel", task_id)


class WorkerRejected(Exception):
    pass


async def call_worker(network: Network, peer: Peer, attempt: TaskAttempt, operation: Operation,
                      spec: TaskSpec | None = None, lease_until: float | None = None) -> WorkerResult:
    client = network.client
    key = network.key_for(peer.node_id)
    if client is None or key is None:
        raise WorkerRejected("peer_communication_disabled")
    envelope = WorkerRequest(
        request_id=uuid4(), attempt=attempt, sender_id=network.discovery.node.node_id,
        receiver_id=peer.node_id, timestamp=datetime.now(UTC), operation=operation, lease_until=lease_until,
    )
    header = envelope.model_dump_json()
    body = spec.model_dump_json().encode() if spec is not None else b""
    headers = network.peer_headers(key, b"worker:request:", signed_request(header, body))
    headers[ENVELOPE_HEADER] = header
    path = "/api/v1/worker/tasks"
    if operation != "submit":
        path += f"/{attempt.task_id}"
    if operation == "cancel":
        path += "/cancel"
    try:
        async with asyncio.timeout(network.timeout):
            async with client.stream(
                "GET" if operation == "status" else "POST",
                network.url(peer, path), headers=headers, content=body,
            ) as response:
                if response.status_code == 429:
                    raise WorkerRejected("worker_busy")
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_raw():
                    if len(data) + len(chunk) > 2 * MAX_REQUEST:
                        raise WorkerRejected("invalid_worker_response")
                    data.extend(chunk)
                output = bytes(data)
                if network.key_for(peer.node_id) != key or not matches(
                    key, b"worker:response:" + envelope.request_id.bytes,
                    output, response.headers.get(SIGNATURE, ""),
                ):
                    raise WorkerRejected("invalid_worker_signature")
                result = WorkerResult.model_validate_json(output)
                if result.attempt != attempt:
                    raise WorkerRejected("result_attempt_mismatch")
                return result
    except httpx.HTTPStatusError as error:
        raise WorkerRejected(f"worker_rejected_{error.response.status_code}") from None
    except (httpx.RequestError, TimeoutError):
        raise WorkerRejected("worker_unreachable") from None
    except ValidationError:
        raise WorkerRejected("invalid_worker_response") from None
