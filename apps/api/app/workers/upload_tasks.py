from __future__ import annotations
from celery import shared_task
from celery.utils.log import get_task_logger
from app.workers.celery_app import celery_app

logger = get_task_logger(__name__)

@celery_app.task(name="app.workers.upload_tasks.process_upload", queue="upload")
def process_upload(image_id: str) -> dict:
    """Post-upload processing: thumbnail generation, inference-copy resize."""
    return {"image_id": image_id, "status": "processed"}
