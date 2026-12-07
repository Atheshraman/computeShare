import json
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import uvicorn
from fastapi import FastAPI
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COMPUTESHARE_", env_file=".env")

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    node_name: str = Field(default="local", min_length=1, max_length=100)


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
    async def lifespan(_app: FastAPI):
        log_event("node_started")
        try:
            yield
        finally:
            log_event("node_stopped")

    app = FastAPI(title="ComputeShare", lifespan=lifespan)

    @app.get("/api/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "node_name": settings.node_name}

    return app


def main() -> None:
    settings = Settings()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
