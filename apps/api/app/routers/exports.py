from __future__ import annotations

import asyncio
import uuid as uuid_module
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from app.dependencies import CurrentUser, DBSession

router = APIRouter()

LOCAL_STORAGE_DIR = Path("./storage_data")


@router.get("")
async def list_exports(db: DBSession, current_user: CurrentUser):
    from app.models import ExportJob
    from sqlalchemy import select
    result = await db.execute(select(ExportJob).order_by(ExportJob.created_at.desc()).limit(50))
    jobs = result.scalars().all()
    return [
        {
            "id": str(j.id),
            "dataset_id": str(j.dataset_id),
            "format": j.format.value,
            "status": j.status.value,
            "download_url": j.download_url,
            "annotation_count": j.annotation_count,
            "image_count": j.image_count,
            "created_at": j.created_at.isoformat(),
            "completed_at": j.completed_at.isoformat() if j.completed_at else None,
        }
        for j in jobs
    ]


@router.get("/{job_id}/download")
async def download_export(job_id: str, db: DBSession, current_user: CurrentUser):
    """Serve the export ZIP directly from local disk when MinIO is unavailable."""
    from app.models import ExportJob
    from app.utils.storage import LOCAL_STORAGE_DIR as STORAGE_DIR

    try:
        jid = uuid_module.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job ID")

    job = await db.get(ExportJob, jid)
    if not job:
        raise HTTPException(status_code=404, detail="Export job not found")

    if job.status.value != "DONE":
        raise HTTPException(status_code=400, detail=f"Export is not ready (status: {job.status.value})")

    # Try to find the file in local storage
    # s3_key format: exports/<job_id>/dataset_<fmt>.zip
    if job.s3_key:
        local_path = STORAGE_DIR / job.s3_key
        if local_path.exists():
            fmt = job.format.value.lower()
            filename = f"dataset_{fmt}.zip"
            return FileResponse(
                path=str(local_path),
                media_type="application/zip",
                filename=filename,
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )

    # Fallback: search for any zip in the exports/<job_id>/ directory
    export_dir = STORAGE_DIR / "exports" / job_id
    if export_dir.exists():
        zips = list(export_dir.glob("*.zip"))
        if zips:
            return FileResponse(
                path=str(zips[0]),
                media_type="application/zip",
                filename=zips[0].name,
                headers={"Content-Disposition": f'attachment; filename="{zips[0].name}"'},
            )

    raise HTTPException(
        status_code=404,
        detail="Export file not found on local disk. MinIO may be required for this export."
    )


@router.post("/create")
async def create_export(
    db: DBSession,
    current_user: CurrentUser,
    dataset_id: str,
    format: str,
):
    import uuid
    from app.models import ExportJob, ExportFormat, JobStatus
    from app.workers.export_tasks import run_export, _run_export_async

    job = ExportJob(
        id=uuid.uuid4(),
        dataset_id=uuid.UUID(dataset_id),
        format=ExportFormat(format),
        status=JobStatus.PENDING,
        created_by=current_user.id,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)

    try:
        run_export.apply_async(
            kwargs={"job_id": str(job.id), "dataset_id": dataset_id, "format": format},
            queue="export",
        )
    except Exception:
        # Fallback: execute export task directly in background task if Celery/Redis is offline
        asyncio.create_task(_run_export_async(str(job.id), dataset_id, format))

    return {"job_id": str(job.id), "status": "pending"}
