import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException

from app.identity import load_node_id

APP_VERSION = "0.1.0"
PROTOCOL_VERSION = "1.0"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COMPUTESHARE_", env_file=".env")

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    node_name: str = Field(default="local", min_length=1, max_length=100)
    data_dir: Path = Path(".computeshare")


def create_app(settings: Settings) -> FastAPI:
    logger = logging.getLogger("uvicorn.error")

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
        log_event("node_started")
        try:
            yield
        finally:
            log_event("node_stopped")

    app = FastAPI(title="ComputeShare", version=APP_VERSION, lifespan=lifespan)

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

    return app


def main() -> None:
    settings = Settings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
