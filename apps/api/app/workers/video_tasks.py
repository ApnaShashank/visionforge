from __future__ import annotations
from celery import shared_task
from celery.utils.log import get_task_logger
from app.workers.celery_app import celery_app

logger = get_task_logger(__name__)

@celery_app.task(name="app.workers.video_tasks.extract_frames", queue="video")
def extract_frames(video_id: str, fps: int = 1) -> dict:
    """Extract frames from a video at given FPS using ffmpeg."""
    import subprocess
    logger.info(f"Extracting frames from video {video_id} at {fps} FPS")
    # Full implementation in Phase 8
    return {"video_id": video_id, "fps": fps, "status": "queued"}
