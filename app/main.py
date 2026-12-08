import asyncio
import json
import logging
import ssl
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from http.client import HTTPException as PeerHTTPError
from ipaddress import IPv4Address
from pathlib import Path
from time import monotonic
from typing import Literal
from uuid import UUID

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException

from app.discovery import (
    Discovery, IncompatiblePeer, NodeIdentity, Peer, PeerTarget, is_lan_address, read_node,
)
from app.distributed.api import router as jobs_router
from app.distributed.api import scheduler_router
from app.distributed.coordinator import Coordinator
from app.distributed.storage import JobStore
from app.distributed.worker import Worker, router as worker_router
from app.execution.api import router as tasks_router
from app.execution.control_api import router as control_router
from app.execution.engine import TaskEngine
from app.identity import load_node_id
from app.inference.api import router as models_router
from app.inference.capability import CapabilityProbe
from app.network import Network, local_operator, router as network_router
from app.resource_policy import WorkerLimits
from app.resources import ResourceMonitor, router as resources_router
from app.security import SecurityMiddleware, SecurityStore, router as security_router

APP_VERSION = "0.1.0"
PROTOCOL_VERSION = "1.0"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="COMPUTESHARE_", env_file=".env", hide_input_in_errors=True,
    )

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    node_name: str = Field(default="local", min_length=1, max_length=100)
    data_dir: Path = Path(".computeshare")
    advertise_ip: IPv4Address | None = None
    peer_secret: SecretStr | None = Field(default=None, min_length=32)
    allow_legacy_peer_secret: bool = False
    tls_cert_file: Path | None = None
    tls_key_file: Path | None = None
    tls_ca_file: Path | None = None
    security_requests_per_minute: int = Field(default=6000, ge=1, le=60000)
    heartbeat_interval: float = Field(default=5.0, ge=0.25, le=300)
    peer_timeout: float = Field(default=2.0, ge=0.1, le=20)
    resource_interval: float = Field(default=1.0, ge=0.25, le=300)
    resource_max_age: float = Field(default=20.0, ge=0.25, le=3600)
    gpu_monitoring: bool = True
    worker_cpu_limit_percent: float = Field(default=100, ge=1, le=100)
    worker_min_free_ram_mib: int = Field(default=128, ge=0, le=1_048_576)
    worker_ram_budget_mib: int | None = Field(default=None, ge=1, le=1_048_576)
    worker_min_free_vram_mib: int = Field(default=0, ge=0, le=1_048_576)
    worker_vram_budget_mib: int | None = Field(default=None, ge=1, le=1_048_576)
    task_concurrency: int = Field(default=2, ge=1, le=16)
    task_capacity: int = Field(default=16, ge=1, le=64)
    task_timeout: float = Field(default=15, ge=0.05, le=120)
    task_history: int = Field(default=32, ge=1, le=128)
    task_retries: int = Field(default=2, ge=0, le=8)
    task_lease_seconds: float = Field(default=180, ge=0.25, le=300)
    retry_backoff_seconds: float = Field(default=0.25, ge=0.05, le=5)
    worker_wait_seconds: float = Field(default=3, ge=0, le=30)
    model_dir: Path | None = None
    inference_device: Literal["cpu", "cuda", "dml"] = "cpu"

    @field_validator("advertise_ip")
    @classmethod
    def require_lan_address(cls, value):
        if value is not None and not is_lan_address(value):
            raise ValueError("advertise_ip must be a private or loopback IPv4 address")
        return value

    @model_validator(mode="after")
    def validate_peer_transport(self):
        tls_files = (self.tls_cert_file, self.tls_key_file, self.tls_ca_file)
        if any(tls_files) and not all(tls_files):
            raise ValueError("TLS requires a certificate file, key file, and trusted CA file")
        if all(tls_files) and (self.peer_secret is not None or self.allow_legacy_peer_secret):
            raise ValueError("TLS pairing and legacy shared secrets must use separate configurations")
        if self.peer_secret is not None and not self.allow_legacy_peer_secret:
            raise ValueError("Legacy shared secrets require COMPUTESHARE_ALLOW_LEGACY_PEER_SECRET")
        return self


def create_app(settings: Settings) -> FastAPI:
    logger = logging.getLogger("uvicorn.error")
    tls_context = None
    if settings.tls_ca_file:
        tls_context = ssl.create_default_context(cafile=str(settings.tls_ca_file))
        tls_context.minimum_version = ssl.TLSVersion.TLSv1_2

    def log_event(event: str) -> None:
        logger.info(json.dumps({
            "timestamp": datetime.now(UTC).isoformat(),
            "level": "INFO",
            "event": event,
            "node_name": settings.node_name,
        }))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.node_id = load_node_id(settings.data_dir)
        app.state.started_at = datetime.now(UTC)
        app.state.start_clock = monotonic()
        discovery = Discovery(
            NodeIdentity(node_id=app.state.node_id, node_name=settings.node_name),
            PROTOCOL_VERSION, settings.port,
        )
        app.state.discovery = discovery
        model_dir = settings.model_dir or (settings.data_dir / "models")
        resources = ResourceMonitor(
            discovery.node.node_id, settings.resource_interval, settings.gpu_monitoring,
            CapabilityProbe(model_dir, settings.inference_device),
        )
        app.state.resources = resources
        app.state.resource_max_age = settings.resource_max_age
        network = Network(
            discovery, settings.peer_secret.get_secret_value() if settings.peer_secret else None,
            settings.heartbeat_interval, settings.peer_timeout, resources, tls_context,
        )
        app.state.network = network
        tasks = TaskEngine(
            settings.task_capacity, settings.task_timeout,
            settings.task_history, resources, model_dir,
            settings.inference_device,
            WorkerLimits(
                concurrency=settings.task_concurrency,
                cpu_limit_percent=settings.worker_cpu_limit_percent,
                min_free_ram_mib=settings.worker_min_free_ram_mib,
                ram_budget_mib=settings.worker_ram_budget_mib,
                min_free_vram_mib=settings.worker_min_free_vram_mib,
                vram_budget_mib=settings.worker_vram_budget_mib,
            ),
            settings.resource_max_age,
        )
        app.state.tasks = tasks
        try:
            async with AsyncExitStack() as cleanup:
                security = SecurityStore(settings.data_dir, settings.security_requests_per_minute)
                cleanup.callback(security.close)
                app.state.security = security
                network.security = security
                cleanup.push_async_callback(discovery.close)
                cleanup.push_async_callback(resources.close)
                cleanup.push_async_callback(network.close)
                store = JobStore(settings.data_dir)
                cleanup.callback(store.close)
                cleanup.push_async_callback(tasks.close)
                worker = Worker(tasks, store)
                coordinator = Coordinator(
                    store, worker, network, settings.resource_max_age, settings.task_retries,
                    settings.task_lease_seconds, settings.retry_backoff_seconds, settings.worker_wait_seconds,
                )
                app.state.job_worker = worker
                app.state.coordinator = coordinator
                cleanup.push_async_callback(coordinator.close)
                if settings.advertise_ip is not None:
                    try:
                        await discovery.start(settings.advertise_ip)
                    except (OSError, ValueError):
                        logger.warning("mDNS unavailable. Manual peer connection remains available.")
                await resources.start()
                await network.start()
                coordinator.recover()
                log_event("node_started")
                yield
        finally:
            log_event("node_stopped")

    app = FastAPI(title="ComputeShare", version=APP_VERSION, lifespan=lifespan)
    app.add_middleware(SecurityMiddleware, hardened=tls_context is not None)
    app.include_router(security_router)
    app.include_router(network_router)
    app.include_router(tasks_router)
    app.include_router(control_router)
    app.include_router(jobs_router)
    app.include_router(scheduler_router)
    app.include_router(worker_router)

    @app.exception_handler(HTTPException)
    async def http_error(_request, error):
        return JSONResponse(
            {"error": {"message": error.detail}},
            status_code=error.status_code,
            headers=error.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _error):
        return JSONResponse(
            {"error": {"message": "Invalid request"}}, status_code=422
        )

    @app.exception_handler(Exception)
    async def unexpected_error(_request, _error):
        return JSONResponse(
            {"error": {"message": "Internal server error"}}, status_code=500
        )

    @app.get("/api/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "node_name": settings.node_name}

    @app.get("/api/v1/node/info")
    async def node_info() -> dict[str, str]:
        return {"node_id": app.state.node_id, "node_name": settings.node_name}

    @app.get("/api/v1/node/status")
    async def node_status():
        return {
            "node_id": app.state.node_id,
            "status": "available",
            "started_at": app.state.started_at,
            "uptime_seconds": monotonic() - app.state.start_clock,
        }

    @app.get("/api/v1/version")
    async def version() -> dict[str, str]:
        return {"app_version": APP_VERSION, "protocol_version": PROTOCOL_VERSION}

    def require_local_operator(request: Request) -> None:
        if not local_operator(request) or request.headers.get("origin"):
            raise HTTPException(403, "Peer registry changes require a local request")

    def require_local_resources(request: Request) -> None:
        if not local_operator(request):
            raise HTTPException(403, "Resource views require a local request")

    app.include_router(resources_router, dependencies=[Depends(require_local_resources)])
    app.include_router(models_router, dependencies=[Depends(require_local_resources)])

    @app.get("/api/v1/peers")
    async def peers(request: Request) -> list[Peer]:
        require_local_operator(request)
        return list(app.state.discovery.peers.values())

    @app.get("/api/v1/peers/{node_id}")
    async def peer_info(node_id: UUID, request: Request) -> Peer:
        require_local_operator(request)
        peer = app.state.discovery.peers.get(node_id)
        if peer is None:
            raise HTTPException(404, "Peer not found")
        return peer

    @app.post("/api/v1/peers/connect")
    async def connect_peer(target: PeerTarget, request: Request) -> Peer:
        require_local_operator(request)
        if not is_lan_address(target.host):
            raise HTTPException(422, "A private or loopback IPv4 address is required")
        discovery = app.state.discovery
        try:
            node = await asyncio.to_thread(read_node, target, PROTOCOL_VERSION, tls_context)
        except IncompatiblePeer:
            raise HTTPException(409, "Incompatible peer protocol") from None
        except (OSError, ValueError, PeerHTTPError):
            raise HTTPException(502, "Unable to identify peer") from None
        if node.node_id == discovery.node.node_id:
            raise HTTPException(409, "Cannot connect a node to itself")
        peer = Peer(**node.model_dump(), **target.model_dump(), source="manual", status="connected")
        discovery.peers[node.node_id] = peer
        return peer

    @app.delete("/api/v1/peers/{node_id}", status_code=204)
    async def remove_peer(node_id: UUID, request: Request) -> None:
        require_local_operator(request)
        if app.state.discovery.peers.pop(node_id, None) is None:
            raise HTTPException(404, "Peer not found")

    return app


def main() -> None:
    settings = Settings()
    uvicorn.run(
        create_app(settings), host=settings.host, port=settings.port,
        proxy_headers=False, ws="websockets-sansio", ws_max_size=4096,
        ssl_certfile=str(settings.tls_cert_file) if settings.tls_cert_file else None,
        ssl_keyfile=str(settings.tls_key_file) if settings.tls_key_file else None,
    )


if __name__ == "__main__":
    main()
