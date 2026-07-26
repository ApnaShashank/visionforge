from __future__ import annotations

import uuid
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from app.ai.model_manager import get_model_manager
from app.ai.providers.yolo import YOLO_VARIANTS
from app.ai.registry import PROVIDER_REGISTRY
from app.dependencies import CurrentUser, DBSession
from app.models import ModelHealthStatus, ModelRegistry, ModelTaskType

router = APIRouter()


@router.get("/list")
async def list_models(db: DBSession, current_user: CurrentUser):
    """
    List all registered models. Seeds DB if empty from PROVIDER_REGISTRY.
    """
    result = await db.execute(select(ModelRegistry).order_by(ModelRegistry.name))
    models = result.scalars().all()

    # If DB table is empty, seed from PROVIDER_REGISTRY
    if not models:
        manager = get_model_manager()
        for model_name in PROVIDER_REGISTRY.keys():
            info = YOLO_VARIANTS.get(model_name, {"size_mb": 25.0, "gpu_mb": 300.0})
            entry = ModelRegistry(
                id=uuid.uuid4(),
                name=model_name,
                provider="yolo",
                version="ultralytics-v8.3",
                task_type=ModelTaskType.DETECTION,
                is_loaded=model_name in manager.list_loaded(),
                gpu_memory_mb=info["gpu_mb"],
                model_size_mb=info["size_mb"],
                avg_inference_ms=12.5,
                health_status=ModelHealthStatus.HEALTHY,
                supported_classes_json=["coco_80_classes"],
                is_enabled=True,
            )
            db.add(entry)
        await db.commit()

        result = await db.execute(select(ModelRegistry).order_by(ModelRegistry.name))
        models = result.scalars().all()

    manager = get_model_manager()
    loaded_names = manager.list_loaded()

    return [
        {
            "id": str(m.id),
            "name": m.name,
            "provider": m.provider,
            "version": m.version,
            "task_type": m.task_type.value,
            "is_loaded": m.name in loaded_names or m.is_loaded,
            "gpu_memory_mb": m.gpu_memory_mb,
            "model_size_mb": m.model_size_mb,
            "avg_inference_ms": m.avg_inference_ms,
            "health_status": m.health_status.value,
            "is_enabled": m.is_enabled,
        }
        for m in models
    ]


@router.post("/{model_name}/load")
async def load_model(model_name: str, db: DBSession, current_user: CurrentUser):
    manager = get_model_manager()
    try:
        await manager.load(model_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load model: {exc}")

    # Update DB status
    res = await db.execute(select(ModelRegistry).where(ModelRegistry.name == model_name))
    model_record = res.scalar_one_or_none()
    if model_record:
        model_record.is_loaded = True
        model_record.health_status = ModelHealthStatus.HEALTHY
        await db.commit()

    return {"status": "loaded", "model": model_name}


@router.post("/{model_name}/unload")
async def unload_model(model_name: str, db: DBSession, current_user: CurrentUser):
    manager = get_model_manager()
    await manager.unload(model_name)

    res = await db.execute(select(ModelRegistry).where(ModelRegistry.name == model_name))
    model_record = res.scalar_one_or_none()
    if model_record:
        model_record.is_loaded = False
        await db.commit()

    return {"status": "unloaded", "model": model_name}


@router.get("/{model_name}/health")
async def health_check(model_name: str, current_user: CurrentUser):
    manager = get_model_manager()
    healthy = await manager.health_check(model_name)
    return {"model": model_name, "healthy": healthy}
