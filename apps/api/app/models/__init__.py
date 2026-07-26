from __future__ import annotations

import enum
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class UserRole(str, enum.Enum):
    ADMIN = "admin"
    USER = "user"


class ProjectStatus(str, enum.Enum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class ProjectMemberRole(str, enum.Enum):
    OWNER = "owner"
    ADMIN = "admin"
    ANNOTATOR = "annotator"
    REVIEWER = "reviewer"


class ImageStatus(str, enum.Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    NEEDS_REVIEW = "needs_review"
    APPROVED = "approved"
    EXPORTED = "exported"


class AnnotationTool(str, enum.Enum):
    BBOX = "bbox"
    POLYGON = "polygon"
    POLYLINE = "polyline"
    KEYPOINTS = "keypoints"
    BRUSH = "brush"
    TEXT = "text"


class AnnotationSource(str, enum.Enum):
    MANUAL = "manual"
    AI = "ai"


class ReviewStatus(str, enum.Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ExportFormat(str, enum.Enum):
    YOLO = "yolo"
    COCO = "coco"
    VOC = "voc"
    CSV = "csv"
    JSON = "json"


class JobStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class ModelTaskType(str, enum.Enum):
    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    OCR = "ocr"
    KEYPOINTS = "keypoints"


class ModelHealthStatus(str, enum.Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


# ---------------------------------------------------------------------------
# Mixins
# ---------------------------------------------------------------------------
class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class UUIDPrimaryKeyMixin:
    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------
class User(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "users"

    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    avatar_url: Mapped[Optional[str]] = mapped_column(String(512))
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole), default=UserRole.USER, nullable=False
    )
    hashed_password: Mapped[Optional[str]] = mapped_column(String(512))
    email_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Relationships
    owned_projects: Mapped[list["Project"]] = relationship(
        "Project", back_populates="owner", foreign_keys="Project.owner_id"
    )
    project_memberships: Mapped[list["ProjectMember"]] = relationship(
        "ProjectMember", back_populates="user"
    )


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------
class Project(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "projects"

    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[ProjectStatus] = mapped_column(
        Enum(ProjectStatus), default=ProjectStatus.ACTIVE, nullable=False
    )
    thumbnail_url: Mapped[Optional[str]] = mapped_column(String(512))
    is_favorite: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    settings_json: Mapped[Optional[dict]] = mapped_column(JSON)
    # Default confidence threshold for this project
    confidence_threshold: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    iou_threshold: Mapped[float] = mapped_column(Float, default=0.45, nullable=False)

    # Relationships
    owner: Mapped["User"] = relationship("User", back_populates="owned_projects", foreign_keys=[owner_id])
    members: Mapped[list["ProjectMember"]] = relationship("ProjectMember", back_populates="project")
    datasets: Mapped[list["Dataset"]] = relationship("Dataset", back_populates="project")
    label_classes: Mapped[list["LabelClass"]] = relationship("LabelClass", back_populates="project")


# ---------------------------------------------------------------------------
# Project Member
# ---------------------------------------------------------------------------
class ProjectMember(Base, TimestampMixin):
    __tablename__ = "project_members"
    __table_args__ = (UniqueConstraint("project_id", "user_id"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[ProjectMemberRole] = mapped_column(
        Enum(ProjectMemberRole), default=ProjectMemberRole.ANNOTATOR, nullable=False
    )

    # Relationships
    project: Mapped["Project"] = relationship("Project", back_populates="members")
    user: Mapped["User"] = relationship("User", back_populates="project_memberships")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class Dataset(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "datasets"

    project_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    annotated_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    approved_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    current_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True))

    # Relationships
    project: Mapped["Project"] = relationship("Project", back_populates="datasets")
    images: Mapped[list["Image"]] = relationship("Image", back_populates="dataset")
    versions: Mapped[list["DatasetVersion"]] = relationship("DatasetVersion", back_populates="dataset")
    export_jobs: Mapped[list["ExportJob"]] = relationship("ExportJob", back_populates="dataset")


# ---------------------------------------------------------------------------
# Dataset Version
# ---------------------------------------------------------------------------
class DatasetVersion(Base, UUIDPrimaryKeyMixin):
    __tablename__ = "dataset_versions"

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[Optional[str]] = mapped_column(String(255))
    snapshot_json: Mapped[Optional[dict]] = mapped_column(JSON)
    model_name: Mapped[Optional[str]] = mapped_column(String(128))
    model_version: Mapped[Optional[str]] = mapped_column(String(64))
    annotation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    export_format: Mapped[Optional[ExportFormat]] = mapped_column(Enum(ExportFormat))
    created_by: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    dataset: Mapped["Dataset"] = relationship("Dataset", back_populates="versions")


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
class Image(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "images"

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    original_name: Mapped[str] = mapped_column(String(512), nullable=False)
    s3_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    s3_url: Mapped[Optional[str]] = mapped_column(String(1024))
    thumbnail_s3_key: Mapped[Optional[str]] = mapped_column(String(1024))
    width: Mapped[Optional[int]] = mapped_column(Integer)
    height: Mapped[Optional[int]] = mapped_column(Integer)
    file_size: Mapped[Optional[int]] = mapped_column(BigInteger)
    status: Mapped[ImageStatus] = mapped_column(
        Enum(ImageStatus), default=ImageStatus.UPLOADED, nullable=False, index=True
    )
    hash_md5: Mapped[Optional[str]] = mapped_column(String(32), index=True)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # v2 fields
    processing_time: Mapped[Optional[int]] = mapped_column(Integer)  # ms
    ai_model: Mapped[Optional[str]] = mapped_column(String(128))
    dataset_version: Mapped[Optional[int]] = mapped_column(Integer)
    reviewer_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"))
    approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    exif_orientation: Mapped[Optional[int]] = mapped_column(Integer)
    color_space: Mapped[Optional[str]] = mapped_column(String(32))

    # Relationships
    dataset: Mapped["Dataset"] = relationship("Dataset", back_populates="images")
    annotations: Mapped[list["Annotation"]] = relationship(
        "Annotation", back_populates="image", cascade="all, delete-orphan"
    )
    ai_queue_entry: Mapped[Optional["AIQueue"]] = relationship(
        "AIQueue", back_populates="image", uselist=False
    )


# ---------------------------------------------------------------------------
# Label Class
# ---------------------------------------------------------------------------
class LabelClass(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "label_classes"

    project_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False
    )
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    color: Mapped[str] = mapped_column(String(7), default="#14B8A6", nullable=False)  # hex
    supercategory: Mapped[Optional[str]] = mapped_column(String(128))
    keypoint_names: Mapped[Optional[list]] = mapped_column(JSON)
    sort_order: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    # Relationships
    project: Mapped["Project"] = relationship("Project", back_populates="label_classes")
    annotations: Mapped[list["Annotation"]] = relationship("Annotation", back_populates="label_class")


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------
class Annotation(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "annotations"

    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("images.id", ondelete="CASCADE"), nullable=False, index=True
    )
    label_class_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("label_classes.id", ondelete="SET NULL")
    )
    tool_type: Mapped[AnnotationTool] = mapped_column(Enum(AnnotationTool), nullable=False)
    geometry_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    confidence: Mapped[Optional[float]] = mapped_column(Float)
    source: Mapped[AnnotationSource] = mapped_column(
        Enum(AnnotationSource), default=AnnotationSource.MANUAL, nullable=False
    )
    ai_model: Mapped[Optional[str]] = mapped_column(String(128))
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    attributes_json: Mapped[Optional[dict]] = mapped_column(JSON)
    # v2 fields
    review_status: Mapped[ReviewStatus] = mapped_column(
        Enum(ReviewStatus), default=ReviewStatus.PENDING, nullable=False, index=True
    )
    revision_number: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_by: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"))
    updated_by: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"))
    source_model: Mapped[Optional[str]] = mapped_column(String(256))

    # Relationships
    image: Mapped["Image"] = relationship("Image", back_populates="annotations")
    label_class: Mapped[Optional["LabelClass"]] = relationship("LabelClass", back_populates="annotations")


# ---------------------------------------------------------------------------
# Export Job
# ---------------------------------------------------------------------------
class ExportJob(Base, UUIDPrimaryKeyMixin):
    __tablename__ = "export_jobs"

    dataset_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    format: Mapped[ExportFormat] = mapped_column(Enum(ExportFormat), nullable=False)
    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus), default=JobStatus.PENDING, nullable=False
    )
    s3_key: Mapped[Optional[str]] = mapped_column(String(1024))
    download_url: Mapped[Optional[str]] = mapped_column(String(2048))
    dataset_version_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("dataset_versions.id")
    )
    annotation_count: Mapped[int] = mapped_column(Integer, default=0)
    image_count: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    created_by: Mapped[Optional[uuid.UUID]] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    # Relationships
    dataset: Mapped["Dataset"] = relationship("Dataset", back_populates="export_jobs")


# ---------------------------------------------------------------------------
# AI Queue
# ---------------------------------------------------------------------------
class AIQueue(Base, UUIDPrimaryKeyMixin):
    __tablename__ = "ai_queue"

    image_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("images.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus), default=JobStatus.PENDING, nullable=False, index=True
    )
    priority: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    celery_task_id: Mapped[Optional[str]] = mapped_column(String(128))
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    error_msg: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    image: Mapped["Image"] = relationship("Image", back_populates="ai_queue_entry")


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------
class ModelRegistry(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    __tablename__ = "model_registry"

    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[str] = mapped_column(String(64), default="latest", nullable=False)
    weight_path: Mapped[Optional[str]] = mapped_column(String(512))
    task_type: Mapped[ModelTaskType] = mapped_column(Enum(ModelTaskType), nullable=False)
    is_loaded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    gpu_memory_mb: Mapped[Optional[float]] = mapped_column(Float)
    model_size_mb: Mapped[Optional[float]] = mapped_column(Float)
    avg_inference_ms: Mapped[Optional[float]] = mapped_column(Float)
    last_loaded_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    health_status: Mapped[ModelHealthStatus] = mapped_column(
        Enum(ModelHealthStatus), default=ModelHealthStatus.UNAVAILABLE, nullable=False
    )
    supported_classes_json: Mapped[Optional[list]] = mapped_column(JSON)
    is_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
