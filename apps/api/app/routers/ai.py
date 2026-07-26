from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func, select

from app.dependencies import CurrentUser, DBSession
from app.models import AIQueue, Image, ImageStatus, JobStatus

router = APIRouter()


# ---------------------------------------------------------------------------
# AI Queue — enqueue images for inference
# ---------------------------------------------------------------------------
class EnqueueRequest(BaseModel):
    image_ids: list[str]
    model_name: str = "yolov10n"
    priority: int = 5


@router.post("/enqueue")
async def enqueue_images(
    body: EnqueueRequest,
    db: DBSession,
    current_user: CurrentUser,
):
    """
    Add images to the inference queue and dispatch Celery tasks.
    Returns list of queue entry IDs.
    """
    import uuid as _uuid
    from app.workers.inference_tasks import run_inference

    enqueued = []
    for image_id in body.image_ids:
        img_result = await db.execute(select(Image).where(Image.id == _uuid.UUID(image_id)))
        image = img_result.scalar_one_or_none()
        if not image:
            continue

        # Check not already queued
        existing = await db.execute(
            select(AIQueue).where(AIQueue.image_id == image.id)
        )
        if existing.scalar_one_or_none():
            continue

        # Create queue entry
        queue_entry = AIQueue(
            id=_uuid.uuid4(),
            image_id=image.id,
            model_name=body.model_name,
            status=JobStatus.PENDING,
            priority=body.priority,
        )
        db.add(queue_entry)
        image.status = ImageStatus.QUEUED
        await db.flush()

        # Dispatch Celery task
        task = run_inference.apply_async(
            kwargs={
                "image_id": str(image.id),
                "model_name": body.model_name,
                "dataset_id": str(image.dataset_id),
            },
            queue="inference",
            priority=body.priority,
        )
        queue_entry.celery_task_id = task.id
        enqueued.append(str(image.id))

    await db.commit()
    return {"enqueued": len(enqueued), "image_ids": enqueued}


@router.get("/queue/status")
async def get_queue_status(db: DBSession, current_user: CurrentUser):
    """Live queue depth and breakdown by status."""
    for job_status in [JobStatus.PENDING, JobStatus.RUNNING, JobStatus.DONE, JobStatus.FAILED]:
        count = await db.execute(
            select(func.count()).where(AIQueue.status == job_status)
        )

    counts = {}
    for job_status in [JobStatus.PENDING, JobStatus.RUNNING, JobStatus.DONE, JobStatus.FAILED]:
        c = await db.execute(select(func.count()).where(AIQueue.status == job_status))
        counts[job_status.value] = c.scalar() or 0

    return counts


# ---------------------------------------------------------------------------
# Server-Sent Events (SSE)
# ---------------------------------------------------------------------------
@router.get("/events")
async def stream_events(request: Request, current_user: CurrentUser):
    """
    SSE endpoint — streams real-time status updates for the dashboard.
    Clients connect and receive events as inference progresses.
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        import redis.asyncio as redis
        from app.config import get_settings
        settings = get_settings()

        r = redis.from_url(settings.REDIS_URL)
        pubsub = r.pubsub()
        await pubsub.subscribe("visionforge:events")

        try:
            while True:
                if await request.is_disconnected():
                    break
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if message and message["type"] == "message":
                    data = message["data"]
                    if isinstance(data, bytes):
                        data = data.decode()
                    yield f"data: {data}\n\n"
                else:
                    # Heartbeat
                    yield f"data: {json.dumps({'type': 'heartbeat', 'ts': datetime.now(timezone.utc).isoformat()})}\n\n"
                await asyncio.sleep(0.1)
        finally:
            await pubsub.unsubscribe("visionforge:events")
            await r.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
