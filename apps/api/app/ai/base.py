from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class TaskType(str, Enum):
    DETECTION    = "detection"
    SEGMENTATION = "segmentation"
    OCR          = "ocr"
    KEYPOINTS    = "keypoints"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class BoundingBox:
    """Normalized bounding box in [0, 1] coordinate space."""
    x1: float
    y1: float
    x2: float
    y2: float

    def to_xywh(self) -> tuple[float, float, float, float]:
        """COCO-style (x, y, width, height)."""
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1

    def to_yolo(self) -> tuple[float, float, float, float]:
        """YOLO-style (cx, cy, w, h) normalized."""
        cx = (self.x1 + self.x2) / 2
        cy = (self.y1 + self.y2) / 2
        w  = self.x2 - self.x1
        h  = self.y2 - self.y1
        return cx, cy, w, h

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def iou(self, other: "BoundingBox") -> float:
        """Intersection over Union."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area() + other.area() - inter
        return inter / union if union > 0 else 0.0


@dataclass
class RawPrediction:
    """
    Normalized output from any AI provider.
    The pipeline consumes this — providers never touch the database.
    All coordinates are in [0, 1] normalized space relative to image dims.
    """
    class_name:  str
    confidence:  float
    bbox:        Optional[BoundingBox] = None
    mask:        Optional[List[List[float]]] = None   # [[x,y], ...] polygon
    keypoints:   Optional[List[tuple]]       = None   # [(x, y, vis), ...]
    text:        Optional[str]               = None   # OCR output
    metadata:    Dict[str, Any]              = field(default_factory=dict)

    def to_geometry_json(self) -> dict:
        """
        Serialize geometry to the format stored in annotations.geometry_json.
        """
        if self.bbox:
            return {
                "type": "bbox",
                "x1": self.bbox.x1,
                "y1": self.bbox.y1,
                "x2": self.bbox.x2,
                "y2": self.bbox.y2,
            }
        if self.mask:
            return {"type": "polygon", "points": self.mask}
        if self.keypoints:
            return {"type": "keypoints", "points": self.keypoints}
        if self.text:
            return {"type": "text", "content": self.text}
        return {}


@dataclass
class ModelMetadata:
    """Returned by get_metadata() for registration in model_registry."""
    name:              str
    provider_key:      str          # registry key, e.g. "yolo"
    version:           str
    task_types:        List[TaskType]
    supported_classes: List[str]
    weight_path:       str
    model_size_mb:     float = 0.0
    gpu_memory_mb:     float = 0.0
    avg_inference_ms:  float = 0.0


@dataclass
class BenchmarkResult:
    avg_ms:         float
    p50_ms:         float
    p95_ms:         float
    p99_ms:         float
    throughput_fps: float
    iterations:     int


# ---------------------------------------------------------------------------
# Abstract Provider
# ---------------------------------------------------------------------------
class AbstractModelProvider(ABC):
    """
    Every AI model implements this interface.
    Adding a new model requires ONLY creating one new file in ai/providers/.
    The frontend and pipeline never know which provider ran.
    """

    model_name:    str
    model_version: str
    task_types:    List[TaskType]

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    @abstractmethod
    async def load_model(self) -> None:
        """
        Load model weights into memory (GPU if available, CPU fallback).
        Must be idempotent — calling twice should not cause errors.
        """

    @abstractmethod
    async def unload_model(self) -> None:
        """
        Free all memory occupied by this model.
        Must be idempotent.
        """

    @abstractmethod
    async def warmup(self, iterations: int = 3) -> None:
        """
        Run N dummy forward passes to prime CUDA kernels.
        Called automatically by ModelManager after load_model().
        """

    # ── Inference ─────────────────────────────────────────────────────────────

    @abstractmethod
    async def infer(self, image_path: str) -> List[RawPrediction]:
        """
        Run inference on a single image.
        image_path: local path to the inference-size image copy.
        Returns a list of raw predictions (pre-NMS, pre-filter).
        """

    @abstractmethod
    async def infer_batch(
        self, image_paths: List[str], batch_size: int = 8
    ) -> List[List[RawPrediction]]:
        """
        Run batch inference for GPU efficiency.
        Returns one List[RawPrediction] per input image, in order.
        """

    # ── Introspection ─────────────────────────────────────────────────────────

    @abstractmethod
    def get_supported_classes(self) -> List[str]:
        """Return all class labels this model can produce."""

    @abstractmethod
    def get_metadata(self) -> ModelMetadata:
        """Return full model metadata for registration in model_registry."""

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Verify model is loaded and operational.
        Should run a tiny dummy forward pass.
        Returns True if healthy.
        """

    @abstractmethod
    async def benchmark(
        self, image_path: str, iterations: int = 20
    ) -> BenchmarkResult:
        """
        Run N inference passes and return latency percentiles + throughput.
        """

    # ── Helpers (concrete, not overridable) ──────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        """Subclasses should set self._loaded = True/False in load/unload."""
        return getattr(self, "_loaded", False)

    def __repr__(self) -> str:
        status = "loaded" if self.is_loaded else "unloaded"
        return f"<{self.__class__.__name__} name={self.model_name!r} status={status}>"
