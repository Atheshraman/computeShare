import asyncio
import hashlib
import hmac
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from app.discovery import Discovery, Peer
from app.resources import ClusterResources, ResourceMonitor, ResourceReading

MAX_MESSAGE = 4096
MAX_REPLY = 65536
REPLAY_WINDOW = 60
MAX_RECENT_MESSAGES = 4096
SIGNATURE = "X-ComputeShare-Signature"
router = APIRouter(prefix="/api/v1/network")


class EmptyPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: str = Field(max_length=16)
    message_id: UUID
    sender_id: UUID
    receiver_id: UUID
    message_type: Literal["HEARTBEAT", "PING"]
    timestamp: AwareDatetime
    payload: EmptyPayload


class Acknowledgement(BaseModel):
    message_id: UUID
    sender_id: UUID
    receiver_id: UUID
    resources: ResourceReading | None = None


@dataclass(frozen=True)
class Delivery:
    acknowledgement: Acknowledgement
    round_trip_ms: float


@dataclass(frozen=True)
class PeerReading:
    resources: ResourceReading
    received_at: float
    round_trip_ms: float


class PeerUnavailable(Exception):
    pass


class Network:
    def __init__(self, discovery: Discovery, key: str | None, interval: float,
                 timeout: float, resources: ResourceMonitor):
        self.discovery = discovery
        self.key = key.encode() if key else None
        self.interval = interval
        self.timeout = timeout
        self.resources = resources
        self.client: httpx.AsyncClient | None = None
        self.monitor: asyncio.Task | None = None
        self.failures: dict[UUID, int] = {}
        self.states: dict[UUID, str] = {}
        self.peer_readings: dict[UUID, PeerReading] = {}
        self.recent: dict[tuple[UUID, UUID], tuple[datetime, bytes, bytes]] = {}
        self.listeners: set[asyncio.Queue] = set()
        self.outgoing = asyncio.Semaphore(16)

    def signature(self, direction: bytes, body: bytes) -> str:
        assert self.key is not None
        return hmac.new(self.key, direction + body, hashlib.sha256).hexdigest()

    def authentic(self, direction: bytes, body: bytes, signature: str) -> bool:
        if self.key is None:
            return False
        return hmac.compare_digest(self.signature(direction, body).encode(), signature.encode())

    async def start(self) -> None:
        if self.key is not None:
            self.client = httpx.AsyncClient(trust_env=False, timeout=self.timeout)
            self.monitor = asyncio.create_task(self.monitor_peers())

    async def close(self) -> None:
        if self.monitor is not None:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
        if self.client is not None:
            await self.client.aclose()

    def publish(self, event: dict) -> None:
        for listener in self.listeners:
            if listener.full():
                listener.get_nowait()
            listener.put_nowait(event)

    def state(self, peer: Peer) -> str:
        if peer.status == "offline":
            return "OFFLINE"
        return self.states.get(peer.node_id, peer.status.upper())

    async def monitor_peers(self) -> None:
        while True:
            peers = self.discovery.peers.copy()
            self.states = {key: value for key, value in self.states.items() if key in peers}
            self.failures = {key: value for key, value in self.failures.items() if key in peers}
            self.peer_readings = {key: value for key, value in self.peer_readings.items() if key in peers}
            await asyncio.gather(*(self.probe(peer) for peer in peers.values()))
            await asyncio.sleep(self.interval)

    async def probe(self, peer: Peer) -> None:
        delivery = None
        if peer.status == "offline":
            self.failures.pop(peer.node_id, None)
            result = "OFFLINE"
        else:
            try:
                delivery = await self.send(peer, "HEARTBEAT")
                self.failures.pop(peer.node_id, None)
                result = "AVAILABLE"
            except PeerUnavailable:
                failures = min(2, self.failures.get(peer.node_id, 0) + 1)
                self.failures[peer.node_id] = failures
                result = "UNREACHABLE" if failures == 1 else "OFFLINE"
        if self.discovery.peers.get(peer.node_id) != peer:
            return
        if delivery is not None:
            resources = delivery.acknowledgement.resources
            if resources is None:
                self.peer_readings.pop(peer.node_id, None)
            else:
                self.peer_readings[peer.node_id] = PeerReading(
                    resources, monotonic(), delivery.round_trip_ms,
                )
        previous = self.states.get(peer.node_id)
        self.states[peer.node_id] = result
        if previous != result:
            self.publish({"type": "peer_state", "peer_id": str(peer.node_id), "state": result})

    def cluster_resources(self, max_age: float) -> list[ClusterResources]:
        local = self.resources.reading()
        entries = [
            ClusterResources(
                node_id=self.discovery.node.node_id, node_name=self.discovery.node.node_name,
                connection_state="AVAILABLE", resources=local,
                freshness="current" if local.age_seconds <= max_age else "stale",
            )
        ]
        now = monotonic()
        for peer in self.discovery.peers.values():
            state = self.state(peer)
            cached = self.peer_readings.get(peer.node_id)
            entry = ClusterResources(
                node_id=peer.node_id, node_name=peer.node_name, connection_state=state,
                freshness="unavailable",
            )
            if cached is not None:
                age = cached.resources.age_seconds + (now - cached.received_at)
                entry.resources = cached.resources.model_copy(update={"age_seconds": age})
                entry.round_trip_ms = cached.round_trip_ms
                entry.freshness = "current" if state == "AVAILABLE" and age <= max_age else "stale"
            entries.append(entry)
        return entries

    async def send(self, peer: Peer, kind: Literal["HEARTBEAT", "PING"]) -> Delivery:
        if self.client is None:
            raise PeerUnavailable
        async with self.outgoing:
            message = Message(
                protocol_version=self.discovery.protocol_version,
                message_id=uuid4(),
                sender_id=self.discovery.node.node_id,
                receiver_id=peer.node_id,
                message_type=kind,
                timestamp=datetime.now(UTC),
                payload=EmptyPayload(),
            )
            body = message.model_dump_json().encode()
            headers = {SIGNATURE: self.signature(b"request:", body), "Content-Type": "application/json"}
            url = f"http://{peer.host}:{peer.port}/api/v1/network/messages"
            for attempt in range(2):
                if attempt:
                    await asyncio.sleep(0.1)
                started_at = monotonic()
                try:
                    async with asyncio.timeout(self.timeout):
                        async with self.client.stream("POST", url, content=body, headers=headers) as response:
                            response.raise_for_status()
                            data = bytearray()
                            async for chunk in response.aiter_raw():
                                if len(data) + len(chunk) > MAX_REPLY:
                                    raise PeerUnavailable
                                data.extend(chunk)
                            reply = bytes(data)
                            if not self.authentic(b"response:", reply, response.headers.get(SIGNATURE, "")):
                                raise PeerUnavailable
                            ack = Acknowledgement.model_validate_json(reply)
                            if (ack.message_id, ack.sender_id, ack.receiver_id) != (
                                message.message_id, message.receiver_id, message.sender_id,
                            ):
                                raise PeerUnavailable
                            if ack.resources is not None and ack.resources.snapshot.node_id != peer.node_id:
                                raise PeerUnavailable
                            return Delivery(ack, (monotonic() - started_at) * 1000)
                except httpx.HTTPStatusError as error:
                    if error.response.status_code < 500:
                        break
                except (httpx.RequestError, TimeoutError):
                    continue
                except ValidationError:
                    break
        raise PeerUnavailable

    def receive(self, body: bytes, message: Message) -> bytes:
        now = datetime.now(UTC)
        if message.protocol_version != self.discovery.protocol_version:
            raise HTTPException(409, "Incompatible peer protocol")
        if message.receiver_id != self.discovery.node.node_id or message.sender_id == message.receiver_id:
            raise HTTPException(409, "Invalid sender or receiver")
        if abs((now - message.timestamp).total_seconds()) > REPLAY_WINDOW:
            raise HTTPException(409, "Message timestamp outside the acceptance window")
        self.recent = {
            key: value for key, value in self.recent.items()
            if (now - value[0]).total_seconds() <= REPLAY_WINDOW
        }
        key = (message.sender_id, message.message_id)
        digest = hashlib.sha256(body).digest()
        if key in self.recent:
            _, previous_digest, ack = self.recent[key]
            if digest != previous_digest:
                raise HTTPException(409, "Message identifier already used")
            return ack
        if len(self.recent) >= MAX_RECENT_MESSAGES:
            raise HTTPException(503, "Message cache is full")
        ack = Acknowledgement(
            message_id=message.message_id,
            sender_id=message.receiver_id,
            receiver_id=message.sender_id,
            resources=self.resources.reading() if message.message_type == "HEARTBEAT" else None,
        ).model_dump_json(exclude_none=True).encode()
        self.recent[key] = (message.timestamp, digest, ack)
        if message.message_type == "PING":
            self.publish({"type": "message", "message": message.model_dump(mode="json")})
        return ack


def local_operator(connection: Request | WebSocket) -> bool:
    return connection.client is not None and connection.client.host in ("127.0.0.1", "::1")


@router.post("/messages")
async def receive_message(request: Request) -> Response:
    network: Network = request.app.state.network
    signature = request.headers.get(SIGNATURE, "")
    if network.key is None or len(signature) != 64:
        raise HTTPException(401, "Peer authentication required")
    data = bytearray()
    try:
        async with asyncio.timeout(network.timeout):
            async for chunk in request.stream():
                if len(data) + len(chunk) > MAX_MESSAGE:
                    raise HTTPException(413, "Message too large")
                data.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "Message receive timed out") from None
    body = bytes(data)
    if not network.authentic(b"request:", body, signature):
        raise HTTPException(401, "Peer authentication failed")
    try:
        message = Message.model_validate_json(body)
    except ValidationError:
        raise HTTPException(422, "Invalid message") from None
    ack = network.receive(body, message)
    return Response(ack, media_type="application/json", headers={SIGNATURE: network.signature(b"response:", ack)})


@router.post("/peers/{node_id}/ping", response_model_exclude_none=True)
async def ping_peer(node_id: UUID, request: Request) -> Acknowledgement:
    if not local_operator(request) or request.headers.get("origin"):
        raise HTTPException(403, "Local operator request required")
    network: Network = request.app.state.network
    if network.key is None:
        raise HTTPException(503, "Peer communication is disabled")
    peer = network.discovery.peers.get(node_id)
    if peer is None:
        raise HTTPException(404, "Peer not found")
    try:
        return (await network.send(peer, "PING")).acknowledgement
    except PeerUnavailable:
        raise HTTPException(502, "Peer did not acknowledge the message") from None


@router.get("/peers")
async def peer_states(request: Request) -> list[dict[str, str]]:
    network: Network = request.app.state.network
    return [
        {"node_id": str(peer.node_id), "state": network.state(peer)}
        for peer in network.discovery.peers.values()
    ]


@router.websocket("/events")
async def events(socket: WebSocket) -> None:
    if not local_operator(socket) or socket.headers.get("origin"):
        await socket.close(code=1008)
        return
    network: Network = socket.app.state.network
    queue: asyncio.Queue = asyncio.Queue(maxsize=64)
    await socket.accept()
    network.listeners.add(queue)
    incoming = asyncio.create_task(socket.receive())
    event = asyncio.create_task(queue.get())
    try:
        await socket.send_json({"type": "ready"})
        while True:
            done, _ = await asyncio.wait((incoming, event), return_when=asyncio.FIRST_COMPLETED)
            if incoming in done:
                if incoming.result()["type"] == "websocket.disconnect":
                    return
                incoming = asyncio.create_task(socket.receive())
            if event in done:
                await socket.send_json(event.result())
                event = asyncio.create_task(queue.get())
    except (WebSocketDisconnect, OSError):
        return
    finally:
        network.listeners.discard(queue)
        incoming.cancel()
        event.cancel()
        await asyncio.gather(incoming, event, return_exceptions=True)
