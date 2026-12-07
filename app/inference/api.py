import asyncio
from pathlib import Path

from fastapi import APIRouter, Request

from app.inference.registry import MODELS, InferenceError

router = APIRouter(prefix="/api/v1/models")


def model_cache(directory: Path, device: str) -> list[dict]:
    records = []
    for model in MODELS.values():
        status = "verified"
        try:
            model.weights.read_verified(directory)
            model.labels.read_verified(directory)
        except InferenceError as error:
            status = str(error)
        records.append({
            "model_id": model.model_id,
            "model_version": model.version,
            "model_sha256": model.weights.sha256,
            "labels_sha256": model.labels.sha256,
            "requested_device": device,
            "cache_status": status,
        })
    return records


@router.get("")
async def models(request: Request) -> list[dict]:
    engine = request.app.state.tasks
    return await asyncio.to_thread(model_cache, engine.model_dir, engine.inference_device)
