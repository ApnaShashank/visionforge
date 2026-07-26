from __future__ import annotations

from typing import List

from app.ai.base import RawPrediction


def apply_nms(
    predictions: List[RawPrediction],
    iou_threshold: float = 0.45,
) -> List[RawPrediction]:
    """
    Class-agnostic Non-Maximum Suppression.
    Sorts predictions by confidence (descending), removes any box whose
    IoU with a higher-confidence box exceeds iou_threshold.
    """
    if not predictions:
        return []

    # Only process predictions that have a bounding box
    bbox_preds = [p for p in predictions if p.bbox is not None]
    other_preds = [p for p in predictions if p.bbox is None]

    # Sort descending by confidence
    bbox_preds = sorted(bbox_preds, key=lambda p: p.confidence, reverse=True)

    kept: List[RawPrediction] = []
    suppressed = [False] * len(bbox_preds)

    for i, pred in enumerate(bbox_preds):
        if suppressed[i]:
            continue
        kept.append(pred)
        for j in range(i + 1, len(bbox_preds)):
            if suppressed[j]:
                continue
            iou = pred.bbox.iou(bbox_preds[j].bbox)  # type: ignore[union-attr]
            if iou > iou_threshold:
                suppressed[j] = True

    return kept + other_preds
