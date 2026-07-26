from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Optional

from celery import shared_task
from celery.utils.log import get_task_logger

from app.workers.celery_app import celery_app

logger = get_task_logger(__name__)


@celery_app.task(
    bind=True,
    name="app.workers.inference_tasks.run_inference",
    queue="inference",
    max_retries=3,
    default_retry_delay=15,
    acks_late=True,
)
def run_inference(
    self,
    image_id: str,
    model_name: str,
    dataset_id: str,
    project_confidence_threshold: Optional[float] = None,
    project_iou_threshold: Optional[float] = None,
    class_mapping: Optional[dict] = None,
) -> dict:
    """
    Celery task: execute the full inference pipeline for a single image.
    Runs stages 7–14 of the 15-stage pipeline.
    """
    task_id = self.request.id
    logger.info(f"Starting inference: image={image_id} model={model_name} task={task_id}")

    try:
        result = asyncio.get_event_loop().run_until_complete(
            _run_inference_async(
                image_id=uuid.UUID(image_id),
                model_name=model_name,
                dataset_id=uuid.UUID(dataset_id),
                confidence_threshold=project_confidence_threshold,
                iou_threshold=project_iou_threshold,
                class_mapping=class_mapping,
                celery_task_id=task_id,
            )
        )
        logger.info(f"Inference complete: image={image_id} annotations={result['annotation_count']}")
        return result

    except Exception as exc:
        logger.error(f"Inference failed: image={image_id} error={exc!r}")
        # Update queue entry to failed
        asyncio.get_event_loop().run_until_complete(
            _mark_failed(uuid.UUID(image_id), str(exc))
        )
        raise self.retry(exc=exc, countdown=30)


async def _run_inference_async(
    image_id: uuid.UUID,
    model_name: str,
    dataset_id: uuid.UUID,
    confidence_threshold: Optional[float],
    iou_threshold: Optional[float],
    class_mapping: Optional[dict],
    celery_task_id: str,
) -> dict:
    import time

    from app.ai.model_manager import get_model_manager
    from app.ai.pipeline import InferencePipeline
    from app.database import AsyncSessionLocal
    from app.models import AIQueue, Image, ImageStatus, JobStatus
    from app.utils.storage import get_storage
    from sqlalchemy import select
    import tempfile
    import os

    t_start = time.perf_counter()

    async with AsyncSessionLocal() as db:
        # Fetch image
        result = await db.execute(select(Image).where(Image.id == image_id))
        image = result.scalar_one_or_none()
        if not image:
            raise ValueError(f"Image {image_id} not found")

        # Update queue status → running
        q_result = await db.execute(select(AIQueue).where(AIQueue.image_id == image_id))
        queue_entry = q_result.scalar_one_or_none()
        if queue_entry:
            queue_entry.status = JobStatus.RUNNING
            queue_entry.started_at = datetime.now(timezone.utc)
            queue_entry.celery_task_id = celery_task_id
            await db.flush()

        # Download inference image from storage
        storage = get_storage()
        inference_key = f"inference/{dataset_id}/{image_id}/inference.jpg"
        img_bytes = await storage.download_bytes(inference_key)

        # Save to temp file for provider (many providers need a file path)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(img_bytes)
            tmp_path = tmp.name

        try:
            # Get the loaded model provider
            manager = get_model_manager()
            provider = await manager.get_loaded_provider(model_name)

            # Run pipeline
            pipeline = InferencePipeline(db=db)
            annotations = await pipeline.run(
                image=image,
                provider=provider,
                class_mapping=class_mapping,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold,
                image_path=tmp_path,
            )
        finally:
            os.unlink(tmp_path)

        # Timing
        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        image.processing_time = elapsed_ms
        image.status = ImageStatus.NEEDS_REVIEW

        # Update queue → done
        if queue_entry:
            queue_entry.status = JobStatus.DONE
            queue_entry.completed_at = datetime.now(timezone.utc)

        await db.commit()

        return {
            "image_id": str(image_id),
            "annotation_count": len(annotations),
            "processing_time_ms": elapsed_ms,
            "model": model_name,
        }


async def _mark_failed(image_id: uuid.UUID, error: str) -> None:
    from app.database import AsyncSessionLocal
    from app.models import AIQueue, Image, ImageStatus, JobStatus
    from sqlalchemy import select

    async with AsyncSessionLocal() as db:
        q = await db.execute(select(AIQueue).where(AIQueue.image_id == image_id))
        entry = q.scalar_one_or_none()
        if entry:
            entry.status = JobStatus.FAILED
            entry.error_msg = error[:2000]
            entry.completed_at = datetime.now(timezone.utc)

        img = await db.execute(select(Image).where(Image.id == image_id))
        image = img.scalar_one_or_none()
        if image:
            image.status = ImageStatus.UPLOADED  # Reset for retry

        await db.commit()
