from __future__ import annotations

from celery import Celery

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "visionforge",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=[
        "app.workers.inference_tasks",
        "app.workers.export_tasks",
        "app.workers.upload_tasks",
        "app.workers.video_tasks",
    ],
)

celery_app.conf.update(
    # ── Serialization ──────────────────────────────────────────────────────
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],

    # ── Timezone ───────────────────────────────────────────────────────────
    timezone="UTC",
    enable_utc=True,

    # ── Task routing ───────────────────────────────────────────────────────
    task_routes={
        "app.workers.inference_tasks.*": {"queue": "inference"},
        "app.workers.export_tasks.*":    {"queue": "export"},
        "app.workers.upload_tasks.*":    {"queue": "upload"},
        "app.workers.video_tasks.*":     {"queue": "video"},
    },

    # ── Worker ─────────────────────────────────────────────────────────────
    worker_concurrency=settings.CELERY_WORKER_CONCURRENCY,
    worker_prefetch_multiplier=1,   # Fair scheduling — essential for GPU tasks
    task_acks_late=True,            # Acknowledge after completion, not before
    task_reject_on_worker_lost=True,

    # ── Result expiry ──────────────────────────────────────────────────────
    result_expires=3600,  # 1 hour

    # ── Retry defaults ─────────────────────────────────────────────────────
    task_max_retries=3,
    task_default_retry_delay=30,
)
