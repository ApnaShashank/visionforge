from __future__ import annotations

from typing import Dict, List, Optional
from app.ai.base import RawPrediction


def filter_by_confidence(
    predictions: List[RawPrediction],
    threshold: float = 0.25,
) -> List[RawPrediction]:
    """Drop all predictions below the confidence threshold."""
    return [p for p in predictions if p.confidence >= threshold]


def merge_duplicate_boxes(
    predictions: List[RawPrediction],
    iou_threshold: float = 0.90,
) -> List[RawPrediction]:
    """
    After NMS, merge near-identical boxes (IoU > 0.90) that survived due to
    floating-point differences across batch items.
    Keeps the highest-confidence box from each cluster.
    """
    if not predictions:
        return []

    bbox_preds = [p for p in predictions if p.bbox is not None]
    other_preds = [p for p in predictions if p.bbox is None]

    bbox_preds = sorted(bbox_preds, key=lambda p: p.confidence, reverse=True)

    kept: List[RawPrediction] = []
    merged = [False] * len(bbox_preds)

    for i, pred in enumerate(bbox_preds):
        if merged[i]:
            continue
        kept.append(pred)
        for j in range(i + 1, len(bbox_preds)):
            if merged[j]:
                continue
            if pred.bbox.iou(bbox_preds[j].bbox) > iou_threshold:  # type: ignore[union-attr]
                merged[j] = True

    return kept + other_preds


def map_classes(
    predictions: List[RawPrediction],
    class_mapping: Optional[Dict[str, str]] = None,
) -> List[RawPrediction]:
    """
    Rename class_names according to a project-level mapping.
    Unmapped classes are kept as-is with metadata["unmapped"] = True.
    """
    if not class_mapping:
        return predictions

    result = []
    for pred in predictions:
        mapped_name = class_mapping.get(pred.class_name)
        if mapped_name:
            pred.class_name = mapped_name
        else:
            pred.metadata["unmapped"] = True
        result.append(pred)
    return result
