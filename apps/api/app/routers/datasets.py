from __future__ import annotations

import asyncio
import io
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from pydantic import BaseModel
from sqlalchemy import func, select

from app.dependencies import CurrentUser, DBSession
from app.models import (
    AIQueue,
    Dataset,
    Image,
    ImageStatus,
    JobStatus,
    Project,
)
from app.utils.image_utils import (
    compute_md5,
    fix_exif_orientation,
    generate_thumbnail,
    make_inference_s3_key,
    make_s3_key,
    make_thumbnail_s3_key,
    normalize_image,
    resize_for_inference,
    validate_image_bytes,
)
from app.utils.storage import get_storage
from PIL import Image as PILImage

router = APIRouter()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class DatasetCreate(BaseModel):
    project_id: str
    name: str
    description: Optional[str] = None


class DatasetResponse(BaseModel):
    id: str
    project_id: str
    name: str
    description: Optional[str]
    image_count: int
    annotated_count: int
    approved_count: int
    created_at: datetime
    updated_at: datetime


class ImageUploadResponse(BaseModel):
    id: str
    filename: str
    status: str
    is_duplicate: bool
    width: Optional[int]
    height: Optional[int]
    file_size: Optional[int]


# ---------------------------------------------------------------------------
# Routes — Datasets
# ---------------------------------------------------------------------------
@router.post("", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
async def create_dataset(body: DatasetCreate, db: DBSession, current_user: CurrentUser):
    project = await db.get(Project, uuid.UUID(body.project_id))
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    dataset = Dataset(
        id=uuid.uuid4(),
        project_id=uuid.UUID(body.project_id),
        name=body.name,
        description=body.description,
    )
    db.add(dataset)
    await db.commit()
    await db.refresh(dataset)

    return DatasetResponse(
        id=str(dataset.id), project_id=str(dataset.project_id),
        name=dataset.name, description=dataset.description,
        image_count=0, annotated_count=0, approved_count=0,
        created_at=dataset.created_at, updated_at=dataset.updated_at,
    )


@router.get("/project/{project_id}", response_model=List[DatasetResponse])
async def list_datasets(project_id: str, db: DBSession, current_user: CurrentUser):
    result = await db.execute(
        select(Dataset).where(Dataset.project_id == uuid.UUID(project_id))
        .order_by(Dataset.created_at.desc())
    )
    datasets = result.scalars().all()
    return [
        DatasetResponse(
            id=str(d.id), project_id=str(d.project_id),
            name=d.name, description=d.description,
            image_count=d.image_count, annotated_count=d.annotated_count,
            approved_count=d.approved_count,
            created_at=d.created_at, updated_at=d.updated_at,
        )
        for d in datasets
    ]


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(dataset_id: str, db: DBSession, current_user: CurrentUser):
    dataset = await db.get(Dataset, uuid.UUID(dataset_id))
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return DatasetResponse(
        id=str(dataset.id), project_id=str(dataset.project_id),
        name=dataset.name, description=dataset.description,
        image_count=dataset.image_count, annotated_count=dataset.annotated_count,
        approved_count=dataset.approved_count,
        created_at=dataset.created_at, updated_at=dataset.updated_at,
    )


# ---------------------------------------------------------------------------
# Routes — Image Upload
# ---------------------------------------------------------------------------
@router.post("/{dataset_id}/images/upload", response_model=List[ImageUploadResponse])
async def upload_images(
    dataset_id: str,
    db: DBSession,
    current_user: CurrentUser,
    files: List[UploadFile] = File(...),
):
    """
    Multi-file image upload endpoint.
    Performs: validation → EXIF fix → normalize → MD5 dedup → S3 upload
    → thumbnail generation → inference-size copy.
    """
    dataset = await db.get(Dataset, uuid.UUID(dataset_id))
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    storage = get_storage()
    results: List[ImageUploadResponse] = []

    for upload in files:
        raw_bytes = await upload.read()

        # Stage 1: Magic-byte validation
        is_valid, fmt = validate_image_bytes(raw_bytes)
        if not is_valid:
            results.append(ImageUploadResponse(
                id="", filename=upload.filename or "unknown",
                status="rejected_invalid", is_duplicate=False,
                width=None, height=None, file_size=len(raw_bytes),
            ))
            continue

        # Stage 2: MD5 dedup
        md5 = compute_md5(raw_bytes)
        dup_result = await db.execute(
            select(Image).where(
                Image.hash_md5 == md5,
                Image.dataset_id == uuid.UUID(dataset_id),
            )
        )
        is_duplicate = dup_result.scalar_one_or_none() is not None

        # Open image
        pil_img = PILImage.open(io.BytesIO(raw_bytes))

        # Stage 3: EXIF orientation fix
        pil_img, exif_orientation = fix_exif_orientation(pil_img)

        # Stage 4: Normalize to RGB
        pil_img, color_space = normalize_image(pil_img)
        width, height = pil_img.size

        # Create DB record first to get the ID
        image_id = uuid.uuid4()
        safe_name = (upload.filename or f"{image_id}.jpg").replace(" ", "_")
        s3_key = make_s3_key("originals", dataset.id, image_id, safe_name)

        image = Image(
            id=image_id,
            dataset_id=dataset.id,
            filename=safe_name,
            original_name=upload.filename or safe_name,
            s3_key=s3_key,
            width=width,
            height=height,
            file_size=len(raw_bytes),
            status=ImageStatus.UPLOADED,
            hash_md5=md5,
            is_duplicate=is_duplicate,
            exif_orientation=exif_orientation,
            color_space=color_space,
        )
        db.add(image)
        await db.flush()

        # Stage 5: Upload original to S3
        content_type = upload.content_type or "image/jpeg"
        await storage.upload_bytes(s3_key, raw_bytes, content_type=content_type)

        # Stage 6: Generate thumbnails (async, non-blocking)
        asyncio.create_task(
            _generate_and_upload_thumbnails(storage, pil_img, dataset.id, image_id)
        )

        # Stage 7: Create inference-size copy and upload
        inference_img = resize_for_inference(pil_img, max_side=1280)
        inference_buf = io.BytesIO()
        inference_img.save(inference_buf, format="JPEG", quality=90)
        inference_key = make_inference_s3_key(dataset.id, image_id)
        await storage.upload_bytes(inference_key, inference_buf.getvalue(), content_type="image/jpeg")

        results.append(ImageUploadResponse(
            id=str(image_id),
            filename=safe_name,
            status=image.status.value,
            is_duplicate=is_duplicate,
            width=width,
            height=height,
            file_size=len(raw_bytes),
        ))

    # Update dataset image count
    count_result = await db.execute(
        select(func.count()).where(Image.dataset_id == uuid.UUID(dataset_id))
    )
    dataset.image_count = count_result.scalar() or 0
    await db.commit()

    return results


async def _generate_and_upload_thumbnails(
    storage, pil_img: PILImage.Image, dataset_id: uuid.UUID, image_id: uuid.UUID
) -> None:
    """Background thumbnail generation — does not block the upload response."""
    from app.config import get_settings
    settings = get_settings()

    for size in settings.THUMBNAIL_SIZES:
        try:
            thumb_bytes = generate_thumbnail(pil_img, size)
            thumb_key = make_thumbnail_s3_key(dataset_id, image_id, size)
            await storage.upload_bytes(thumb_key, thumb_bytes, content_type="image/webp")
        except Exception:
            pass  # Thumbnail failure is non-fatal
