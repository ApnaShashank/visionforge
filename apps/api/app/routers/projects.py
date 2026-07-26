from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import func, select

from app.dependencies import CurrentUser, DBSession
from app.models import Dataset, Project, ProjectMember, ProjectMemberRole, ProjectStatus

router = APIRouter()


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ProjectCreate(BaseModel):
    name: str
    description: Optional[str] = None


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    is_favorite: Optional[bool] = None
    status: Optional[str] = None
    confidence_threshold: Optional[float] = None
    iou_threshold: Optional[float] = None


class ProjectResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    owner_id: str
    status: str
    is_favorite: bool
    confidence_threshold: float
    iou_threshold: float
    dataset_count: int
    image_count: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@router.get("", response_model=List[ProjectResponse])
async def list_projects(
    db: DBSession,
    current_user: CurrentUser,
    search: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    favorites_only: bool = Query(False),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    """List all projects the current user owns or is a member of."""
    # Get project IDs where user is a member
    member_ids = await db.execute(
        select(ProjectMember.project_id).where(ProjectMember.user_id == current_user.id)
    )
    member_project_ids = {r[0] for r in member_ids}

    query = select(Project).where(
        (Project.owner_id == current_user.id) | (Project.id.in_(member_project_ids))
    )

    if search:
        query = query.where(Project.name.ilike(f"%{search}%"))
    if status:
        query = query.where(Project.status == status)
    if favorites_only:
        query = query.where(Project.is_favorite == True)

    query = query.order_by(Project.updated_at.desc()).offset(skip).limit(limit)
    result = await db.execute(query)
    projects = result.scalars().all()

    responses = []
    for proj in projects:
        # Count datasets
        ds_count = await db.execute(
            select(func.count()).where(Dataset.project_id == proj.id)
        )
        # Count images across all datasets
        from app.models import Image
        img_count_result = await db.execute(
            select(func.count())
            .select_from(Image)
            .join(Dataset, Image.dataset_id == Dataset.id)
            .where(Dataset.project_id == proj.id)
        )
        responses.append(ProjectResponse(
            id=str(proj.id),
            name=proj.name,
            description=proj.description,
            owner_id=str(proj.owner_id),
            status=proj.status.value,
            is_favorite=proj.is_favorite,
            confidence_threshold=proj.confidence_threshold,
            iou_threshold=proj.iou_threshold,
            dataset_count=ds_count.scalar() or 0,
            image_count=img_count_result.scalar() or 0,
            created_at=proj.created_at,
            updated_at=proj.updated_at,
        ))

    return responses


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    body: ProjectCreate,
    db: DBSession,
    current_user: CurrentUser,
):
    """Create a new project and add the creator as owner."""
    project = Project(
        id=uuid.uuid4(),
        name=body.name,
        description=body.description,
        owner_id=current_user.id,
        status=ProjectStatus.ACTIVE,
    )
    db.add(project)
    await db.flush()

    # Add owner as member
    member = ProjectMember(
        id=uuid.uuid4(),
        project_id=project.id,
        user_id=current_user.id,
        role=ProjectMemberRole.OWNER,
    )
    db.add(member)
    await db.commit()
    await db.refresh(project)

    return ProjectResponse(
        id=str(project.id),
        name=project.name,
        description=project.description,
        owner_id=str(project.owner_id),
        status=project.status.value,
        is_favorite=project.is_favorite,
        confidence_threshold=project.confidence_threshold,
        iou_threshold=project.iou_threshold,
        dataset_count=0,
        image_count=0,
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: str, db: DBSession, current_user: CurrentUser):
    result = await db.execute(select(Project).where(Project.id == uuid.UUID(project_id)))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    from app.models import Image
    ds_count = await db.execute(select(func.count()).where(Dataset.project_id == project.id))
    img_count = await db.execute(
        select(func.count()).select_from(Image)
        .join(Dataset, Image.dataset_id == Dataset.id)
        .where(Dataset.project_id == project.id)
    )

    return ProjectResponse(
        id=str(project.id),
        name=project.name,
        description=project.description,
        owner_id=str(project.owner_id),
        status=project.status.value,
        is_favorite=project.is_favorite,
        confidence_threshold=project.confidence_threshold,
        iou_threshold=project.iou_threshold,
        dataset_count=ds_count.scalar() or 0,
        image_count=img_count.scalar() or 0,
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: str,
    body: ProjectUpdate,
    db: DBSession,
    current_user: CurrentUser,
):
    result = await db.execute(select(Project).where(Project.id == uuid.UUID(project_id)))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")

    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(project, field, value)

    await db.commit()
    await db.refresh(project)

    from app.models import Image
    ds_count = await db.execute(select(func.count()).where(Dataset.project_id == project.id))
    img_count = await db.execute(
        select(func.count()).select_from(Image)
        .join(Dataset, Image.dataset_id == Dataset.id)
        .where(Dataset.project_id == project.id)
    )

    return ProjectResponse(
        id=str(project.id), name=project.name, description=project.description,
        owner_id=str(project.owner_id), status=project.status.value,
        is_favorite=project.is_favorite, confidence_threshold=project.confidence_threshold,
        iou_threshold=project.iou_threshold, dataset_count=ds_count.scalar() or 0,
        image_count=img_count.scalar() or 0, created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(project_id: str, db: DBSession, current_user: CurrentUser):
    result = await db.execute(select(Project).where(Project.id == uuid.UUID(project_id)))
    project = result.scalar_one_or_none()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")
    await db.delete(project)
    await db.commit()
