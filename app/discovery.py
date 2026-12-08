import asyncio
import http.client
import json
import ssl
from ipaddress import IPv4Address, IPv4Network
from uuid import UUID

from pydantic import BaseModel, Field
from zeroconf import IPVersion, ServiceStateChange
from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

SERVICE_TYPE = "_computeshare._tcp.local."
LAN_NETWORKS = tuple(
    IPv4Network(network)
    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")
)


def is_lan_address(address: IPv4Address) -> bool:
    return any(address in network for network in LAN_NETWORKS)


class NodeIdentity(BaseModel):
    node_id: UUID
    node_name: str = Field(min_length=1, max_length=100)


class Peer(NodeIdentity):
    host: IPv4Address
    port: int = Field(ge=1, le=65535)
    source: str
    status: str


class PeerTarget(BaseModel):
    host: IPv4Address
    port: int = Field(ge=1, le=65535)


def read_node(target: PeerTarget, protocol_version: str, tls: ssl.SSLContext | None = None) -> NodeIdentity:
    if tls is None:
        connection = http.client.HTTPConnection(str(target.host), target.port, timeout=2)
    else:
        connection = http.client.HTTPSConnection(str(target.host), target.port, timeout=2, context=tls)
    try:
        def read(endpoint: str) -> dict:
            connection.request("GET", f"/api/v1/{endpoint}", headers={"Connection": "close"})
            with connection.getresponse() as response:
                if response.status != 200:
                    raise OSError(f"Peer returned HTTP {response.status}")
                body = response.read(4097)
            if len(body) > 4096:
                raise ValueError("Peer response exceeds size limit")
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError("Invalid peer response")
            return data

        if read("version").get("protocol_version") != protocol_version:
            raise IncompatiblePeer
        return NodeIdentity.model_validate(read("node/info"))
    finally:
        connection.close()


class IncompatiblePeer(Exception):
    pass


class Discovery:
    def __init__(self, node: NodeIdentity, protocol_version: str, port: int):
        self.node = node
        self.protocol_version = protocol_version
        self.port = port
        self.peers: dict[UUID, Peer] = {}
        self.pending: dict[str, asyncio.Task] = {}
        self.zeroconf: AsyncZeroconf | None = None
        self.browser: AsyncServiceBrowser | None = None
        self.service: AsyncServiceInfo | None = None

    async def start(self, address: IPv4Address) -> None:
        self.zeroconf = AsyncZeroconf(interfaces=[str(address)], ip_version=IPVersion.V4Only)
        service = AsyncServiceInfo(
            SERVICE_TYPE,
            f"{self.node.node_id}.{SERVICE_TYPE}",
            addresses=[address.packed],
            port=self.port,
            properties={
                b"name": self.node.node_name.encode(),
                b"protocol": self.protocol_version.encode(),
            },
            host_ttl=30,
            other_ttl=30,
        )
        announcement = await self.zeroconf.async_register_service(service)
        self.service = service
        self.browser = AsyncServiceBrowser(
            self.zeroconf.zeroconf, SERVICE_TYPE, handlers=[self.on_change]
        )
        await announcement

    def on_change(self, zeroconf, service_type, name, state_change):
        try:
            node_id = UUID(name.split(".", 1)[0])
        except ValueError:
            return
        if node_id == self.node.node_id:
            return
        previous = self.pending.pop(name, None)
        if previous:
            previous.cancel()
        if state_change == ServiceStateChange.Removed:
            existing = self.peers.get(node_id)
            if existing and existing.source == "mdns":
                self.peers[node_id] = existing.model_copy(update={"status": "offline"})
            return
        task = asyncio.create_task(self.resolve(zeroconf, service_type, name, node_id))
        self.pending[name] = task
        task.add_done_callback(lambda done: self.forget_resolution(name, done))

    def forget_resolution(self, name: str, task: asyncio.Task) -> None:
        if self.pending.get(name) is task:
            self.pending.pop(name)
        if not task.cancelled():
            task.result()

    async def resolve(self, zeroconf, service_type, name, node_id: UUID) -> None:
        info = AsyncServiceInfo(service_type, name)
        if not await info.async_request(zeroconf, 2000):
            return
        if info.properties.get(b"protocol") != self.protocol_version.encode():
            return
        addresses = [IPv4Address(value) for value in info.parsed_addresses(IPVersion.V4Only)]
        address = next((value for value in addresses if is_lan_address(value)), None)
        if address is None:
            return
        try:
            peer = Peer(
                node_id=node_id, node_name=info.properties.get(b"name"), host=address,
                port=info.port, source="mdns", status="discovered",
            )
        except ValueError:
            return
        self.peers[node_id] = peer

    async def close(self) -> None:
        if self.browser is not None:
            await self.browser.async_cancel()
        tasks = list(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self.zeroconf is not None:
            try:
                if self.service is not None:
                    goodbye = await self.zeroconf.async_unregister_service(self.service)
                    await goodbye
            finally:
                await self.zeroconf.async_close()
