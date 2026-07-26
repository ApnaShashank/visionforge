from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select

from app.dependencies import CurrentUser, DBSession
from app.models import Annotation, AnnotationSource, AnnotationTool, ReviewStatus

router = APIRouter()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class AnnotationCreate(BaseModel):
    image_id: str
    label_class_id: Optional[str] = None
    tool_type: str
    geometry_json: Dict[str, Any]
    attributes_json: Optional[Dict[str, Any]] = None


class AnnotationUpdate(BaseModel):
    label_class_id: Optional[str] = None
    geometry_json: Optional[Dict[str, Any]] = None
    attributes_json: Optional[Dict[str, Any]] = None
    review_status: Optional[str] = None


class AnnotationBatchUpdate(BaseModel):
    """Used by autosave — sends only changed annotation deltas."""
    updates: List[Dict[str, Any]]


class AnnotationResponse(BaseModel):
    id: str
    image_id: str
    label_class_id: Optional[str]
    tool_type: str
    geometry_json: Dict[str, Any]
    confidence: Optional[float]
    source: str
    ai_model: Optional[str]
    review_status: str
    revision_number: int
    attributes_json: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@router.get("/image/{image_id}", response_model=List[AnnotationResponse])
async def list_annotations(image_id: str, db: DBSession, current_user: CurrentUser):
    """Load all non-deleted annotations for a canvas."""
    result = await db.execute(
        select(Annotation).where(
            Annotation.image_id == uuid.UUID(image_id),
            Annotation.is_deleted == False,
        ).order_by(Annotation.created_at.asc())
    )
    annotations = result.scalars().all()
    return [_to_response(a) for a in annotations]


@router.post("", response_model=AnnotationResponse, status_code=status.HTTP_201_CREATED)
async def create_annotation(body: AnnotationCreate, db: DBSession, current_user: CurrentUser):
    """Create a single annotation (manual draw)."""
    annotation = Annotation(
        id=uuid.uuid4(),
        image_id=uuid.UUID(body.image_id),
        label_class_id=uuid.UUID(body.label_class_id) if body.label_class_id else None,
        tool_type=AnnotationTool(body.tool_type),
        geometry_json=body.geometry_json,
        source=AnnotationSource.MANUAL,
        review_status=ReviewStatus.APPROVED,  # Manual annotations are auto-approved
        revision_number=0,
        created_by=current_user.id,
        updated_by=current_user.id,
        attributes_json=body.attributes_json,
    )
    db.add(annotation)
    await db.commit()
    await db.refresh(annotation)
    return _to_response(annotation)


@router.patch("/{annotation_id}", response_model=AnnotationResponse)
async def update_annotation(
    annotation_id: str,
    body: AnnotationUpdate,
    db: DBSession,
    current_user: CurrentUser,
):
    """Update annotation geometry, class, or review status."""
    result = await db.execute(
        select(Annotation).where(Annotation.id == uuid.UUID(annotation_id))
    )
    annotation = result.scalar_one_or_none()
    if not annotation:
        raise HTTPException(status_code=404, detail="Annotation not found")

    if body.geometry_json is not None:
        annotation.geometry_json = body.geometry_json
        annotation.revision_number += 1
    if body.label_class_id is not None:
        annotation.label_class_id = uuid.UUID(body.label_class_id)
    if body.attributes_json is not None:
        annotation.attributes_json = body.attributes_json
    if body.review_status is not None:
        annotation.review_status = ReviewStatus(body.review_status)

    annotation.updated_by = current_user.id
    await db.commit()
    await db.refresh(annotation)
    return _to_response(annotation)


@router.patch("/batch/update", status_code=status.HTTP_200_OK)
async def batch_update_annotations(
    body: AnnotationBatchUpdate,
    db: DBSession,
    current_user: CurrentUser,
):
    """
    Autosave endpoint. Accepts a list of annotation deltas and applies them.
    Only sends changed fields — efficient debounced saves.
    """
    updated_ids = []
    for delta in body.updates:
        ann_id = delta.get("id")
        if not ann_id:
            continue
        result = await db.execute(
            select(Annotation).where(Annotation.id == uuid.UUID(ann_id))
        )
        annotation = result.scalar_one_or_none()
        if not annotation:
            continue

        if "geometry_json" in delta:
            annotation.geometry_json = delta["geometry_json"]
            annotation.revision_number += 1
        if "label_class_id" in delta:
            annotation.label_class_id = uuid.UUID(delta["label_class_id"]) if delta["label_class_id"] else None
        if "review_status" in delta:
            annotation.review_status = ReviewStatus(delta["review_status"])

        annotation.updated_by = current_user.id
        updated_ids.append(ann_id)

    await db.commit()
    return {"updated": len(updated_ids), "ids": updated_ids}


@router.delete("/{annotation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_annotation(annotation_id: str, db: DBSession, current_user: CurrentUser):
    """Soft delete an annotation."""
    result = await db.execute(
        select(Annotation).where(Annotation.id == uuid.UUID(annotation_id))
    )
    annotation = result.scalar_one_or_none()
    if not annotation:
        raise HTTPException(status_code=404, detail="Annotation not found")

    annotation.is_deleted = True
    annotation.updated_by = current_user.id
    await db.commit()


@router.post("/bulk/review", status_code=status.HTTP_200_OK)
async def bulk_review(
    db: DBSession,
    current_user: CurrentUser,
    annotation_ids: List[str],
    review_status: str,
):
    """Bulk approve or reject a list of annotations."""
    rs = ReviewStatus(review_status)
    updated = 0
    for ann_id in annotation_ids:
        result = await db.execute(
            select(Annotation).where(Annotation.id == uuid.UUID(ann_id))
        )
        annotation = result.scalar_one_or_none()
        if annotation:
            annotation.review_status = rs
            annotation.updated_by = current_user.id
            updated += 1
    await db.commit()
    return {"updated": updated}


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _to_response(a: Annotation) -> AnnotationResponse:
    return AnnotationResponse(
        id=str(a.id),
        image_id=str(a.image_id),
        label_class_id=str(a.label_class_id) if a.label_class_id else None,
        tool_type=a.tool_type.value,
        geometry_json=a.geometry_json,
        confidence=a.confidence,
        source=a.source.value,
        ai_model=a.ai_model,
        review_status=a.review_status.value,
        revision_number=a.revision_number,
        attributes_json=a.attributes_json,
        created_at=a.created_at,
        updated_at=a.updated_at,
    )
