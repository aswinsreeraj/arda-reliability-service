"""Async database connection and session management using SQLAlchemy and asyncpg."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from arda_reliability_service.config import Settings, get_settings


class DatabaseManager:
    """Manages the async SQLAlchemy engine and session factory."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._engine: AsyncEngine | None = None
        self._sessionmaker: async_sessionmaker[AsyncSession] | None = None

    @property
    def engine(self) -> AsyncEngine:
        """Lazy-initialize and return the AsyncEngine."""
        if self._engine is None:
            self._engine = create_async_engine(
                self.settings.async_database_url,
                pool_size=self.settings.db_pool_size,
                max_overflow=self.settings.db_max_overflow,
                pool_timeout=self.settings.db_pool_timeout,
                pool_recycle=self.settings.db_pool_recycle_seconds,
                pool_pre_ping=True,
                connect_args=self.settings.async_connect_args,
                echo=False,
            )
        return self._engine

    def pool_metrics(self) -> dict[str, int]:
        """Return bounded connection-pool saturation counts if the engine is initialized."""
        if self._engine is None:
            return {"size": 0, "checked_in": 0, "checked_out": 0, "overflow": 0}
        pool = self._engine.sync_engine.pool
        return {
            "size": int(getattr(pool, "size", lambda: 0)()),
            "checked_in": int(getattr(pool, "checkedin", lambda: 0)()),
            "checked_out": int(getattr(pool, "checkedout", lambda: 0)()),
            "overflow": int(getattr(pool, "overflow", lambda: 0)()),
        }

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        """Lazy-initialize and return the async sessionmaker."""
        if self._sessionmaker is None:
            self._sessionmaker = async_sessionmaker(
                bind=self.engine,
                expire_on_commit=False,
                autoflush=False,
            )
        return self._sessionmaker

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession]:
        """Async context manager delivering an isolated database session."""
        async with self.session_factory() as sess:
            try:
                yield sess
                await sess.commit()
            except Exception:
                await sess.rollback()
                raise

    async def dispose(self) -> None:
        """Close engine and all pooled connections."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._sessionmaker = None
