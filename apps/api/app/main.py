from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.database import db_lifespan
from app.routers import (
    annotations,
    auth,
    datasets,
    exports,
    images,
    models as models_router,
    monitoring,
    projects,
    system,
)

settings = get_settings()


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    # Database
    async with db_lifespan():
        # Storage bucket init check
        from app.utils.storage import StorageService
        storage = StorageService()
        await storage.ensure_bucket()

        yield  # App runs here

        # Cleanup: unload all AI models
        try:
            from app.ai.model_manager import get_model_manager
            manager = get_model_manager()
            await manager.unload_all()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Enterprise AI-powered Computer Vision Annotation Platform",
        docs_url="/api/docs" if settings.API_DEBUG else None,
        redoc_url="/api/redoc" if settings.API_DEBUG else None,
        openapi_url="/api/openapi.json" if settings.API_DEBUG else None,
        lifespan=lifespan,
    )

    # ── Middleware ──────────────────────────────────────────────────────────
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Total-Count", "X-Request-ID"],
    )

    # ── Routers ────────────────────────────────────────────────────────────
    prefix = settings.API_PREFIX
    app.include_router(auth.router,        prefix=f"{prefix}/auth",        tags=["Auth"])
    app.include_router(projects.router,    prefix=f"{prefix}/projects",    tags=["Projects"])
    app.include_router(datasets.router,    prefix=f"{prefix}/datasets",    tags=["Datasets"])
    app.include_router(images.router,      prefix=f"{prefix}/images",      tags=["Images"])
    app.include_router(annotations.router, prefix=f"{prefix}/annotations", tags=["Annotations"])
    app.include_router(exports.router,     prefix=f"{prefix}/exports",     tags=["Exports"])
    app.include_router(models_router.router, prefix=f"{prefix}/models",    tags=["Models"])
    app.include_router(monitoring.router,  prefix=f"{prefix}/monitoring",  tags=["Monitoring"])
    app.include_router(system.router,      prefix=f"{prefix}/system",      tags=["System"])

    # ── Health ─────────────────────────────────────────────────────────────
    @app.get("/health", tags=["Health"])
    async def health():
        return {"status": "ok", "version": settings.APP_VERSION}

    return app


app = create_app()
