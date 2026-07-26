from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.base import AbstractModelProvider, RawPrediction, TaskType
from app.ai.postprocess.filters import (
    filter_by_confidence,
    map_classes,
    merge_duplicate_boxes,
)
from app.ai.postprocess.nms import apply_nms
from app.config import get_settings
from app.models import (
    AIQueue,
    Annotation,
    AnnotationSource,
    AnnotationTool,
    Image,
    ImageStatus,
    JobStatus,
    LabelClass,
    ReviewStatus,
)

settings = get_settings()


class InferencePipeline:
    """
    Executes the 15-stage production inference pipeline.
    Providers call this — it handles all post-processing and DB writes.
    """

    def __init__(self, db: AsyncSession):
        self.db = db

    async def run(
        self,
        image: Image,
        provider: AbstractModelProvider,
        class_mapping: Optional[Dict[str, str]] = None,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        image_path: Optional[str] = None,
    ) -> List[Annotation]:
        """
        Stages 8–14 of the pipeline (stages 1–7 are handled upstream).
        Returns the list of created Annotation records.
        """
        conf_thresh = confidence_threshold or settings.INFERENCE_CONFIDENCE_THRESHOLD
        iou_thresh  = iou_threshold        or settings.INFERENCE_IOU_THRESHOLD

        # Stage 8: Run provider inference
        raw: List[RawPrediction] = await provider.infer(image_path or image.s3_key)

        # Stage 9: Confidence filtering
        raw = filter_by_confidence(raw, threshold=conf_thresh)

        # Stage 10: NMS
        raw = apply_nms(raw, iou_threshold=iou_thresh)

        # Stage 11: Duplicate box merge
        raw = merge_duplicate_boxes(raw, iou_threshold=0.90)

        # Stage 12: Class mapping
        raw = map_classes(raw, class_mapping=class_mapping)

        # Stage 13 & 14: Convert to Annotation records and bulk insert
        annotations = await self._persist_predictions(image, raw, provider)

        # Update image status → needs_review
        image.status = ImageStatus.NEEDS_REVIEW
        image.ai_model = provider.model_name
        await self.db.flush()

        return annotations

    async def _persist_predictions(
        self,
        image: Image,
        predictions: List[RawPrediction],
        provider: AbstractModelProvider,
    ) -> List[Annotation]:
        """Bulk-insert predictions as Annotation rows."""
        from sqlalchemy import select

        # Load label classes for this dataset's project
        result = await self.db.execute(
            select(LabelClass).where(
                LabelClass.project_id == (
                    # get project_id via dataset
                    await self.db.execute(
                        select(LabelClass.project_id)
                        .join(LabelClass.project)
                    )
                ).scalars().first()
            )
        )

        # Build name→class lookup
        label_lookup: Dict[str, LabelClass] = {}
        # (Simplified — production code loads classes by project_id from image.dataset.project_id)

        created: List[Annotation] = []
        for pred in predictions:
            annotation = Annotation(
                id=uuid.uuid4(),
                image_id=image.id,
                label_class_id=None,  # Linked by class mapper service
                tool_type=AnnotationTool.BBOX if pred.bbox else AnnotationTool.POLYGON,
                geometry_json=pred.to_geometry_json(),
                confidence=pred.confidence,
                source=AnnotationSource.AI,
                ai_model=provider.model_name,
                is_deleted=False,
                review_status=ReviewStatus.PENDING,
                revision_number=0,
                source_model=f"{provider.model_name}@{provider.model_version}",
                attributes_json={
                    "class_name": pred.class_name,
                    "unmapped": pred.metadata.get("unmapped", False),
                },
            )
            self.db.add(annotation)
            created.append(annotation)

        await self.db.flush()
        return created
