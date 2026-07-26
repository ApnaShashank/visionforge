from __future__ import annotations

from typing import Dict, List, Optional, Type

from app.ai.base import AbstractModelProvider, TaskType
from app.ai.providers.yolo import YOLOProvider

# ---------------------------------------------------------------------------
# Registry: model_name → provider class + constructor kwargs
# ---------------------------------------------------------------------------
# To add a new provider:
#   1. Create apps/api/app/ai/providers/my_model.py implementing AbstractModelProvider
#   2. Import it here and add one entry to PROVIDER_REGISTRY
#   3. Done — the frontend discovers it via GET /api/models
# ---------------------------------------------------------------------------

_ProviderEntry = tuple[Type[AbstractModelProvider], dict]

PROVIDER_REGISTRY: Dict[str, _ProviderEntry] = {
    # ── YOLO variants ────────────────────────────────────────────────────────
    "yolov10n": (YOLOProvider, {"model_name": "yolov10n"}),
    "yolov10s": (YOLOProvider, {"model_name": "yolov10s"}),
    "yolov10m": (YOLOProvider, {"model_name": "yolov10m"}),
    "yolov10b": (YOLOProvider, {"model_name": "yolov10b"}),
    "yolov10l": (YOLOProvider, {"model_name": "yolov10l"}),
    "yolov10x": (YOLOProvider, {"model_name": "yolov10x"}),
    # ── Placeholder entries for future providers (add import + class) ─────────
    # "grounding_dino": (GroundingDINOProvider, {"model_name": "IDEA-Research/grounding-dino-tiny"}),
    # "sam2":           (SAM2Provider,           {"model_name": "facebook/sam2-hiera-large"}),
    # "florence2":      (Florence2Provider,      {"model_name": "microsoft/Florence-2-large"}),
    # "rtdetr":         (RTDETRProvider,         {"model_name": "PekingU/rtdetr_r50vd"}),
}


def get_provider(model_name: str) -> AbstractModelProvider:
    """
    Instantiate a provider by model name.
    Raises KeyError if model_name is not registered.
    """
    if model_name not in PROVIDER_REGISTRY:
        raise KeyError(
            f"Unknown model {model_name!r}. "
            f"Available: {list(PROVIDER_REGISTRY.keys())}"
        )
    cls, kwargs = PROVIDER_REGISTRY[model_name]
    return cls(**kwargs)


def list_registered_models() -> List[str]:
    return list(PROVIDER_REGISTRY.keys())
