from __future__ import annotations

import asyncio
import statistics
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image as PILImage

from app.ai.base import (
    AbstractModelProvider,
    BenchmarkResult,
    BoundingBox,
    ModelMetadata,
    RawPrediction,
    TaskType,
)
from app.config import get_settings

settings = get_settings()

# YOLO model variants with approximate GPU memory usage (MB)
YOLO_VARIANTS: dict[str, dict] = {
    "yolov10n": {"size_mb": 7,   "gpu_mb": 150},
    "yolov10s": {"size_mb": 16,  "gpu_mb": 250},
    "yolov10m": {"size_mb": 32,  "gpu_mb": 450},
    "yolov10b": {"size_mb": 53,  "gpu_mb": 700},
    "yolov10l": {"size_mb": 100, "gpu_mb": 1200},
    "yolov10x": {"size_mb": 165, "gpu_mb": 1800},
}


class YOLOProvider(AbstractModelProvider):
    """
    YOLOv10 / YOLO11 provider using the ultralytics library.
    Supports detection task. One instance per model variant.
    """

    task_types = [TaskType.DETECTION]

    def __init__(self, model_name: str = "yolov10n"):
        if model_name not in YOLO_VARIANTS:
            raise ValueError(f"Unknown YOLO variant: {model_name!r}. Choose from {list(YOLO_VARIANTS)}")
        self.model_name    = model_name
        self.model_version = "ultralytics-latest"
        self._model        = None
        self._loaded       = False
        self._classes: List[str] = []
        self._model_size_mb = float(YOLO_VARIANTS[model_name]["size_mb"])
        self._gpu_mb        = float(YOLO_VARIANTS[model_name]["gpu_mb"])

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def load_model(self) -> None:
        if self._loaded:
            return

        from ultralytics import YOLO

        model_path = Path(settings.MODELS_DIR) / f"{self.model_name}.pt"
        loop = asyncio.get_event_loop()

        # Load is CPU-bound; run in executor to avoid blocking event loop
        def _load():
            return YOLO(str(model_path) if model_path.exists() else self.model_name)

        self._model = await loop.run_in_executor(None, _load)
        self._classes = list(self._model.names.values())
        self._loaded = True

    async def unload_model(self) -> None:
        if not self._loaded:
            return
        self._model = None
        self._loaded = False
        # Attempt to free CUDA memory
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    async def warmup(self, iterations: int = 3) -> None:
        if not self._loaded:
            await self.load_model()

        # Create a tiny dummy image
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        loop = asyncio.get_event_loop()

        for _ in range(iterations):
            await loop.run_in_executor(
                None,
                lambda: self._model.predict(dummy, verbose=False, conf=0.01),
            )

    # ── Inference ─────────────────────────────────────────────────────────────

    async def infer(self, image_path: str) -> List[RawPrediction]:
        if not self._loaded:
            raise RuntimeError(f"Model {self.model_name!r} is not loaded. Call load_model() first.")

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: self._model.predict(
                image_path,
                verbose=False,
                conf=settings.INFERENCE_CONFIDENCE_THRESHOLD,
            ),
        )
        return self._parse_results(results, image_path)

    async def infer_batch(
        self, image_paths: List[str], batch_size: int = 8
    ) -> List[List[RawPrediction]]:
        if not self._loaded:
            raise RuntimeError(f"Model {self.model_name!r} is not loaded.")

        all_results: List[List[RawPrediction]] = []
        loop = asyncio.get_event_loop()

        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            results = await loop.run_in_executor(
                None,
                lambda b=batch: self._model.predict(
                    b,
                    verbose=False,
                    conf=settings.INFERENCE_CONFIDENCE_THRESHOLD,
                ),
            )
            for j, result in enumerate(results):
                all_results.append(self._parse_results([result], batch[j]))

        return all_results

    def _parse_results(self, results, image_path: str) -> List[RawPrediction]:
        """Convert ultralytics Results → List[RawPrediction]."""
        predictions: List[RawPrediction] = []

        # Get image dimensions for normalization
        img = PILImage.open(image_path)
        img_w, img_h = img.size

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = self._model.names.get(cls_id, str(cls_id))

                # Normalize to [0, 1]
                bbox = BoundingBox(
                    x1=x1 / img_w,
                    y1=y1 / img_h,
                    x2=x2 / img_w,
                    y2=y2 / img_h,
                )
                predictions.append(
                    RawPrediction(
                        class_name=class_name,
                        confidence=conf,
                        bbox=bbox,
                        metadata={"cls_id": cls_id},
                    )
                )

        return predictions

    # ── Introspection ─────────────────────────────────────────────────────────

    def get_supported_classes(self) -> List[str]:
        return self._classes

    def get_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=self.model_name,
            provider_key="yolo",
            version=self.model_version,
            task_types=self.task_types,
            supported_classes=self._classes,
            weight_path=str(Path(settings.MODELS_DIR) / f"{self.model_name}.pt"),
            model_size_mb=self._model_size_mb,
            gpu_memory_mb=self._gpu_mb,
            avg_inference_ms=0.0,
        )

    async def health_check(self) -> bool:
        try:
            dummy = np.zeros((64, 64, 3), dtype=np.uint8)
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self._model.predict(dummy, verbose=False, conf=0.01),
            )
            return True
        except Exception:
            return False

    async def benchmark(
        self, image_path: str, iterations: int = 20
    ) -> BenchmarkResult:
        if not self._loaded:
            raise RuntimeError("Model not loaded")

        loop = asyncio.get_event_loop()
        times: List[float] = []

        for _ in range(iterations):
            t0 = time.perf_counter()
            await loop.run_in_executor(
                None,
                lambda: self._model.predict(image_path, verbose=False),
            )
            times.append((time.perf_counter() - t0) * 1000)  # ms

        times_sorted = sorted(times)
        avg = statistics.mean(times)
        p50 = statistics.median(times)
        p95 = times_sorted[int(0.95 * len(times_sorted))]
        p99 = times_sorted[int(0.99 * len(times_sorted))]

        return BenchmarkResult(
            avg_ms=avg,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            throughput_fps=1000.0 / avg if avg > 0 else 0.0,
            iterations=iterations,
        )
