from __future__ import annotations

from typing import Dict, Optional

from app.ai.base import AbstractModelProvider
from app.ai.registry import PROVIDER_REGISTRY, get_provider


class ModelManager:
    """
    Manages the lifecycle of all AI models:
    load, unload, warmup, health check, benchmark.
    Singleton — shared across the FastAPI process.
    """

    def __init__(self):
        self._loaded: Dict[str, AbstractModelProvider] = {}

    async def load(self, model_name: str) -> AbstractModelProvider:
        if model_name in self._loaded:
            return self._loaded[model_name]
        provider = get_provider(model_name)
        await provider.load_model()
        await provider.warmup()
        self._loaded[model_name] = provider
        return provider

    async def unload(self, model_name: str) -> None:
        if model_name in self._loaded:
            await self._loaded[model_name].unload_model()
            del self._loaded[model_name]

    async def unload_all(self) -> None:
        for name in list(self._loaded.keys()):
            await self.unload(name)

    async def reload(self, model_name: str) -> AbstractModelProvider:
        await self.unload(model_name)
        return await self.load(model_name)

    async def get_loaded_provider(self, model_name: str) -> AbstractModelProvider:
        if model_name not in self._loaded:
            return await self.load(model_name)
        return self._loaded[model_name]

    async def health_check(self, model_name: str) -> bool:
        if model_name not in self._loaded:
            return False
        return await self._loaded[model_name].health_check()

    def list_loaded(self) -> list[str]:
        return list(self._loaded.keys())

    def list_available(self) -> list[str]:
        return list(PROVIDER_REGISTRY.keys())

    def get_gpu_usage(self) -> dict:
        total_mb = 0.0
        per_model = {}
        for name, provider in self._loaded.items():
            meta = provider.get_metadata()
            per_model[name] = meta.gpu_memory_mb
            total_mb += meta.gpu_memory_mb
        return {"total_mb": total_mb, "per_model": per_model}


# Singleton
_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager
