from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from app.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)

# Primary engine (PostgreSQL or configured DB)
db_url = settings.DATABASE_URL
engine_kwargs: dict[str, Any] = {"echo": settings.API_DEBUG}

if "sqlite" not in db_url:
    engine_kwargs.update({
        "pool_size": settings.DB_POOL_SIZE,
        "max_overflow": settings.DB_MAX_OVERFLOW,
        "pool_timeout": settings.DB_POOL_TIMEOUT,
        "pool_pre_ping": True,
    })

engine = create_async_engine(db_url, **engine_kwargs)

AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@asynccontextmanager
async def db_lifespan():
    """Used in main.py lifespan for startup/shutdown DB checks."""
    global engine, AsyncSessionLocal
    import app.models  # noqa: F401

    try:
        async with engine.begin() as conn:
            if settings.API_DEBUG:
                await conn.run_sync(Base.metadata.create_all)
    except Exception as exc:
        logger.warning(f"PostgreSQL connection failed ({exc}). Falling back to local SQLite database...")
        # Fallback to local SQLite file
        sqlite_url = "sqlite+aiosqlite:///./visionforge.db"
        engine = create_async_engine(sqlite_url, echo=settings.API_DEBUG)
        AsyncSessionLocal = async_sessionmaker(
            engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
            autocommit=False,
        )
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    yield
    await engine.dispose()
