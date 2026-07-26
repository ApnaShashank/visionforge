from __future__ import annotations

from celery.utils.log import get_task_logger
from app.workers.celery_app import celery_app

logger = get_task_logger(__name__)


@celery_app.task(
    bind=True, name="app.workers.export_tasks.run_export",
    queue="export", max_retries=2,
)
def run_export(self, job_id: str, dataset_id: str, format: str) -> dict:
    """Celery task: build export ZIP and upload to S3."""
    import asyncio
    try:
        result = asyncio.get_event_loop().run_until_complete(
            _run_export_async(job_id, dataset_id, format)
        )
        return result
    except Exception as exc:
        logger.error(f"Export failed: job={job_id} error={exc!r}")
        raise self.retry(exc=exc, countdown=30)


async def _run_export_async(job_id: str, dataset_id: str, fmt: str) -> dict:
    import io, uuid, zipfile, json, datetime
    from app.database import AsyncSessionLocal
    from app.models import ExportJob, JobStatus, Annotation, Image, Dataset, LabelClass
    from app.utils.storage import get_storage
    from sqlalchemy import select

    async with AsyncSessionLocal() as db:
        job = await db.get(ExportJob, uuid.UUID(job_id))
        if not job:
            raise ValueError(f"Export job {job_id} not found")

        job.status = JobStatus.RUNNING
        await db.flush()

        # Fetch dataset images + annotations
        images_result = await db.execute(
            select(Image).where(Image.dataset_id == uuid.UUID(dataset_id))
        )
        images = images_result.scalars().all()

        total_annotations = 0

        # Build ZIP in memory
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            # Version manifest
            manifest = {
                "dataset_id": dataset_id,
                "export_format": fmt,
                "export_date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "image_count": len(images),
            }
            zf.writestr("version_manifest.json", json.dumps(manifest, indent=2))

            coco_images = []
            coco_annotations = []
            coco_categories = [{"id": 0, "name": "default"}]
            csv_lines = ["image_filename,class_id,x1,y1,x2,y2,confidence"]

            for idx, img in enumerate(images):
                anns_result = await db.execute(
                    select(Annotation).where(
                        Annotation.image_id == img.id,
                        Annotation.is_deleted == False,
                    )
                )
                anns = anns_result.scalars().all()
                total_annotations += len(anns)

                if fmt == "yolo":
                    lines = []
                    for a in anns:
                        g = a.geometry_json or {}
                        if g.get("type") == "bbox":
                            cx, cy, w, h = (
                                (g["x1"] + g["x2"]) / 2,
                                (g["y1"] + g["y2"]) / 2,
                                g["x2"] - g["x1"],
                                g["y2"] - g["y1"],
                            )
                            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    label_name = img.filename.rsplit(".", 1)[0] + ".txt"
                    zf.writestr(f"labels/{label_name}", "\n".join(lines))

                elif fmt == "coco":
                    coco_images.append({
                        "id": idx + 1,
                        "file_name": img.filename,
                        "width": img.width or 640,
                        "height": img.height or 480,
                    })
                    for a in anns:
                        g = a.geometry_json or {}
                        if g.get("type") == "bbox":
                            w = g["x2"] - g["x1"]
                            h = g["y2"] - g["y1"]
                            coco_annotations.append({
                                "id": len(coco_annotations) + 1,
                                "image_id": idx + 1,
                                "category_id": 0,
                                "bbox": [g["x1"], g["y1"], w, h],
                                "area": w * h,
                                "iscrowd": 0,
                            })

                elif fmt == "csv":
                    for a in anns:
                        g = a.geometry_json or {}
                        if g.get("type") == "bbox":
                            conf = a.confidence or 1.0
                            csv_lines.append(f"{img.filename},0,{g['x1']},{g['y1']},{g['x2']},{g['y2']},{conf:.4f}")

                elif fmt == "json":
                    img_ann_data = {
                        "filename": img.filename,
                        "width": img.width,
                        "height": img.height,
                        "annotations": [a.geometry_json for a in anns],
                    }
                    json_name = img.filename.rsplit(".", 1)[0] + ".json"
                    zf.writestr(f"annotations/{json_name}", json.dumps(img_ann_data, indent=2))

            if fmt == "coco":
                coco_data = {
                    "images": coco_images,
                    "annotations": coco_annotations,
                    "categories": coco_categories,
                }
                zf.writestr("annotations/instances_default.json", json.dumps(coco_data, indent=2))

            elif fmt == "csv":
                zf.writestr("annotations.csv", "\n".join(csv_lines))

        # Upload ZIP to storage (S3 or local disk fallback)
        zip_buf.seek(0)
        storage = get_storage()
        s3_key = f"exports/{job_id}/dataset_{fmt}.zip"
        await storage.upload_bytes(s3_key, zip_buf.read(), content_type="application/zip")
        download_url = await storage.get_export_signed_url(s3_key)

        job.status = JobStatus.DONE
        job.s3_key = s3_key
        job.download_url = download_url
        job.image_count = len(images)
        job.annotation_count = total_annotations
        job.completed_at = datetime.datetime.now(datetime.timezone.utc)
        await db.commit()

        return {"job_id": job_id, "status": "done", "download_url": download_url}
