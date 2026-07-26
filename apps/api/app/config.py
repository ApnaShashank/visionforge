from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ──────────────────────────────────────────────────────────
    APP_NAME: str = "VisionForge AI"
    APP_VERSION: str = "1.0.0"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_DEBUG: bool = False
    API_PREFIX: str = "/api"

    # ── Security ─────────────────────────────────────────────────────────────
    SECRET_KEY: str
    BETTER_AUTH_SECRET: str
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 24 hours
    ALGORITHM: str = "HS256"

    # ── Database ─────────────────────────────────────────────────────────────
    DATABASE_URL: str
    DB_POOL_SIZE: int = 20
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30

    # ── Redis ────────────────────────────────────────────────────────────────
    REDIS_URL: str
    REDIS_TTL_DEFAULT: int = 60  # seconds

    # ── Celery ───────────────────────────────────────────────────────────────
    CELERY_BROKER_URL: str
    CELERY_RESULT_BACKEND: str
    CELERY_WORKER_CONCURRENCY: int = 2

    # ── Storage ──────────────────────────────────────────────────────────────
    STORAGE_ENDPOINT: str
    STORAGE_ACCESS_KEY: str
    STORAGE_SECRET_KEY: str
    STORAGE_BUCKET: str = "visionforge-storage"
    STORAGE_REGION: str = "us-east-1"
    STORAGE_USE_SSL: bool = False
    SIGNED_URL_EXPIRY: int = 3600  # 1 hour
    EXPORT_URL_EXPIRY: int = 86400  # 24 hours

    # ── CORS ─────────────────────────────────────────────────────────────────
    CORS_ORIGINS: str = "http://localhost:3000"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors(cls, v: str) -> str:
        return v

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",")]

    # ── AI / Inference ───────────────────────────────────────────────────────
    MODELS_DIR: str = "./models"
    DEFAULT_YOLO_MODEL: str = "yolov10n"
    INFERENCE_CONFIDENCE_THRESHOLD: float = 0.25
    INFERENCE_IOU_THRESHOLD: float = 0.45
    INFERENCE_BATCH_SIZE: int = 8
    ENABLE_HEAVY_MODELS: bool = False

    # ── Upload ───────────────────────────────────────────────────────────────
    MAX_UPLOAD_SIZE_MB: int = 50
    CHUNK_SIZE_MB: int = 5
    ALLOWED_IMAGE_TYPES: List[str] = ["image/jpeg", "image/png", "image/webp", "image/tiff", "image/bmp"]
    THUMBNAIL_SIZES: List[int] = [64, 256, 512]

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def chunk_bytes(self) -> int:
        return self.CHUNK_SIZE_MB * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance. Call once per process lifetime."""
    return Settings()
