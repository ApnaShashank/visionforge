from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select

from app.dependencies import CurrentUser, DBSession
from app.models import Image, ImageStatus
from app.utils.storage import get_storage

router = APIRouter()


class ImageResponse(BaseModel):
    id: str
    dataset_id: str
    filename: str
    original_name: str
    width: Optional[int]
    height: Optional[int]
    file_size: Optional[int]
    status: str
    is_duplicate: bool
    ai_model: Optional[str]
    processing_time: Optional[int]
    approved_at: Optional[datetime]
    thumbnail_url: Optional[str]
    signed_url: Optional[str]
    created_at: datetime


@router.get("/all", response_model=List[ImageResponse])
async def list_all_images(
    db: DBSession,
    current_user: CurrentUser,
    status: Optional[str] = Query(None),
    dataset_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    skip: int = Query(0, ge=0),
):
    """
    List all images across all datasets with optional status filtering.
    """
    query = select(Image)
    if dataset_id:
        query = query.where(Image.dataset_id == uuid.UUID(dataset_id))
    if status and status != "all":
        query = query.where(Image.status == status)

    query = query.order_by(Image.created_at.desc()).offset(skip).limit(limit)
    result = await db.execute(query)
    images = result.scalars().all()

    storage = get_storage()
    responses = []
    for img in images:
        thumb_url = None
        signed_url = None
        try:
            if img.thumbnail_s3_key:
                thumb_url = await storage.get_signed_url(img.thumbnail_s3_key)
            if img.s3_key:
                signed_url = await storage.get_signed_url(img.s3_key)
        except Exception:
            pass

        responses.append(
            ImageResponse(
                id=str(img.id),
                dataset_id=str(img.dataset_id),
                filename=img.filename,
                original_name=img.original_name,
                width=img.width,
                height=img.height,
                file_size=img.file_size,
                status=img.status.value,
                is_duplicate=img.is_duplicate,
                ai_model=img.ai_model,
                processing_time=img.processing_time,
                approved_at=img.approved_at,
                thumbnail_url=thumb_url,
                signed_url=signed_url,
                created_at=img.created_at,
            )
        )

    return responses


@router.get("/{dataset_id}", response_model=List[ImageResponse])
async def list_images(
    dataset_id: str,
    db: DBSession,
    current_user: CurrentUser,
    status: Optional[str] = Query(None),
    cursor: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    query = select(Image).where(Image.dataset_id == uuid.UUID(dataset_id))

    if status and status != "all":
        query = query.where(Image.status == status)

    if cursor:
        cursor_dt = datetime.fromisoformat(cursor)
        query = query.where(Image.created_at < cursor_dt)

    query = query.order_by(Image.created_at.desc()).limit(limit)
    result = await db.execute(query)
    images = result.scalars().all()

    storage = get_storage()
    responses = []
    for img in images:
        thumb_url = None
        signed_url = None
        try:
            if img.thumbnail_s3_key:
                thumb_url = await storage.get_signed_url(img.thumbnail_s3_key)
            if img.s3_key:
                signed_url = await storage.get_signed_url(img.s3_key)
        except Exception:
            pass

        responses.append(
            ImageResponse(
                id=str(img.id),
                dataset_id=str(img.dataset_id),
                filename=img.filename,
                original_name=img.original_name,
                width=img.width,
                height=img.height,
                file_size=img.file_size,
                status=img.status.value,
                is_duplicate=img.is_duplicate,
                ai_model=img.ai_model,
                processing_time=img.processing_time,
                approved_at=img.approved_at,
                thumbnail_url=thumb_url,
                signed_url=signed_url,
                created_at=img.created_at,
            )
        )

    return responses


@router.get("/detail/{image_id}", response_model=ImageResponse)
async def get_image(image_id: str, db: DBSession, current_user: CurrentUser):
    result = await db.execute(select(Image).where(Image.id == uuid.UUID(image_id)))
    img = result.scalar_one_or_none()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")

    storage = get_storage()
    thumb_url = None
    signed_url = None
    try:
        if img.thumbnail_s3_key:
            thumb_url = await storage.get_signed_url(img.thumbnail_s3_key)
        if img.s3_key:
            signed_url = await storage.get_signed_url(img.s3_key)
    except Exception:
        pass

    return ImageResponse(
        id=str(img.id),
        dataset_id=str(img.dataset_id),
        filename=img.filename,
        original_name=img.original_name,
        width=img.width,
        height=img.height,
        file_size=img.file_size,
        status=img.status.value,
        is_duplicate=img.is_duplicate,
        ai_model=img.ai_model,
        processing_time=img.processing_time,
        approved_at=img.approved_at,
        thumbnail_url=thumb_url,
        signed_url=signed_url,
        created_at=img.created_at,
    )


@router.patch("/detail/{image_id}/status")
async def update_image_status(
    image_id: str,
    db: DBSession,
    current_user: CurrentUser,
    new_status: str,
):
    result = await db.execute(select(Image).where(Image.id == uuid.UUID(image_id)))
    img = result.scalar_one_or_none()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")

    try:
        img.status = ImageStatus(new_status)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid status: {new_status}")

    if new_status == ImageStatus.APPROVED.value:
        from datetime import timezone
        img.approved_at = datetime.now(timezone.utc)
        img.reviewer_id = current_user.id

    await db.commit()
    return {"id": image_id, "status": new_status}
